"""Host CPU differential tests for extra/gemma SLOP=0 reference, adapter dispatch, and slopkernel UOps."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from tinygrad import Device, Tensor, dtypes
from tinygrad.codegen import to_program
from tinygrad.helpers import Context
from tinygrad.renderer.cstyle import QCOMCLRenderer
from tinygrad.renderer.nir import IR3Renderer
from tinygrad.uop.ops import AxisType, Ops, PatternMatcher, UPat, graph_rewrite
from extra.gemma import dp4, model
from slopkernels.src import gemma as gemma_kernels


def _round_i8_np(x: np.ndarray) -> np.ndarray:
  return np.rint(np.clip(x.astype(np.float32), -128.0, 127.0)).astype(np.int32)


def _pack_int4_litert(raw: np.ndarray) -> np.ndarray:
  n, k = raw.shape
  pairs = (raw.reshape(n, k // 2, 2) & 0xF).astype(np.uint8)
  b = (pairs[:, :, 0] | (pairs[:, :, 1] << 4)).reshape(n, k // 8, 4)
  lo = np.stack((b[:, :, 0], b[:, :, 0] >> 4, b[:, :, 1], b[:, :, 1] >> 4), axis=-1)
  hi = np.stack((b[:, :, 2], b[:, :, 2] >> 4, b[:, :, 3], b[:, :, 3] >> 4), axis=-1)
  return np.ascontiguousarray(((lo & 15) | (hi << 4)).view(np.float32).reshape(n, -1).T)


def _pack_int8_words(raw: np.ndarray) -> np.ndarray:
  return np.ascontiguousarray(raw.astype(np.int8).view(np.float32).T)


_LOOP_PM = PatternMatcher([
  (UPat(Ops.RANGE, name='r'), lambda r: r.replace(arg=(AxisType.LOOP, r.arg[1])) if r.arg[0] in (AxisType.GLOBAL, AxisType.LOCAL) else None),
])


def _run_uop_cpu(ast, out: Tensor, *ins: Tensor) -> tuple[Tensor, ...]:
  prg = to_program(graph_rewrite(ast, _LOOP_PM), Device.default.renderer)
  return out.custom_kernel(*ins, fxn=lambda *_: prg)


class TestGemmaReference(unittest.TestCase):
  def setUp(self):
    self.slop_patch = patch.object(dp4, 'SLOP', 0)
    self.slop_patch.start()
    self.rng = np.random.default_rng(1234)

  def tearDown(self):
    self.slop_patch.stop()

  def test_quant_i8_exact_integers_and_ties(self):
    vals = np.array(
      [-200.0, -128.5, -128.0, -127.6, -2.5, -1.5, -0.5, -0.0, 0.0, 0.5, 1.5, 2.5, 126.5, 127.0, 127.4, 127.5, 200.0],
      dtype=np.float32,
    )
    x = np.concatenate([vals, self.rng.uniform(-140.0, 140.0, size=256).astype(np.float32)])
    want = _round_i8_np(x)
    np.testing.assert_array_equal(model._quant_i8(Tensor(x)).numpy(), want)
    np.testing.assert_array_equal(dp4.round_i8(Tensor(x)).numpy(), want)

  def test_int4_projection_reference_exact_unit_and_scaled(self):
    m, k, n = 6, 32, 12
    raw_w = self.rng.integers(-8, 8, size=(n, k), dtype=np.int8)
    raw_w[0, :8] = np.array([-1, 0, 7, -8, -8, 7, -1, 0], dtype=np.int8)
    raw_w[1, :8] = np.array([7, -8, -1, 0, 0, -1, 7, -8], dtype=np.int8)
    packed_w = _pack_int4_litert(raw_w)

    # Exact integer check via unit scale and mx=127 (acc matches exact integer dot).
    x_int = self.rng.integers(-4, 5, size=(m, k)).astype(np.float16)
    x_int[:, 0] = 127.0
    x_int[0, 1] = -127.0
    got_exact = model.project(Tensor(x_int), (Tensor(packed_w), Tensor(np.ones(n, np.float32)))).numpy()
    acc_int = x_int.astype(np.int32) @ raw_w.astype(np.int32).T
    np.testing.assert_array_equal(got_exact, acc_int.astype(np.float16))

    # General scaled float16/float32 check (including zero-row 1e-8 floor).
    scales = self.rng.uniform(0.01, 0.05, size=(n,)).astype(np.float32)
    for dtype in (np.float16, np.float32):
      x = self.rng.standard_normal((m, k)).astype(dtype)
      x[-1] = 0.0
      got = model.project(Tensor(x), (Tensor(packed_w), Tensor(scales))).numpy()
      xf = x.astype(np.float32)
      mx = np.maximum(np.max(np.abs(xf), axis=1, keepdims=True), np.float32(1e-8))
      acc = (_round_i8_np(xf * (np.float32(127.0) / mx)) @ raw_w.astype(np.int32).T).astype(np.float32)
      want = (acc * scales * mx * np.float32(1 / 127)).astype(np.float16)
      np.testing.assert_array_equal(got, want)

  def test_int8_projection_reference_and_pack(self):
    m, k, n = 6, 32, 12
    raw_w = self.rng.integers(-128, 128, size=(n, k), dtype=np.int8)
    raw_w[0, :4] = np.array([-128, -1, 0, 127], dtype=np.int8)
    packed_w = _pack_int8_words(raw_w)
    inv = np.array([1.0 / 0.05], dtype=np.float32)
    factor = self.rng.uniform(1e-4, 2e-2, size=(n,)).astype(np.float32)
    out_scale = self.rng.uniform(0.01, 0.1, size=(n,)).astype(np.float32)

    x = (self.rng.standard_normal((m, k)) * 3.0).astype(np.float32)
    x[0, :4] = np.array([-10.0, 10.0, 0.0, 0.05 * 2.5], dtype=np.float32)
    got = model.project(Tensor(x), (Tensor(packed_w), [Tensor(inv), Tensor(factor), Tensor(out_scale)])).numpy()
    q = _round_i8_np(x * inv)
    acc = q @ raw_w.astype(np.int32).T
    want = (_round_i8_np(acc.astype(np.float32) * factor).astype(np.float32) * out_scale).astype(np.float16)
    np.testing.assert_array_equal(got, want)

    # dp4.pack byte layout matches transposed signed int8 words.
    np.testing.assert_array_equal(dp4.pack(Tensor(x), Tensor(inv)).numpy().T.copy().view(np.int8), q.astype(np.int8))

  def test_int8_full_width_3072_exact_above_2p24(self):
    m, k, n = 2, 3072, 2
    raw_w = self.rng.integers(-128, 128, size=(n, k), dtype=np.int8)
    x = self.rng.integers(-128, 128, size=(m, k)).astype(np.float32)
    # Row 0 sums > 2**24 in the first half (+24,758,015) and cancels in the second half, leaving 1.
    # FP32 accumulation loses the +1 once the running sum exceeds 2**24; exact int32 returns 1.
    x[0, :1535] = 127.0
    x[0, 1535:3070] = -127.0
    x[0, 3070] = 1.0
    x[0, 3071] = 0.0
    raw_w[0, :3070] = 127
    raw_w[0, 3070] = 1
    raw_w[0, 3071] = 0
    # Row 1 reaches > 2**25 (49,938,432) without cancellation.
    x[1] = 127.0
    raw_w[1] = -128
    assert int(x[0, :1535].astype(np.int32) @ raw_w[0, :1535].astype(np.int32)) > (1 << 24)
    assert abs(int(x[1].astype(np.int32) @ raw_w[1].astype(np.int32))) > (1 << 25)

    packed_w = _pack_int8_words(raw_w)
    inv = np.array([1.0], dtype=np.float32)
    factor = np.array([1.0, 1.0 / (1 << 20)], dtype=np.float32)
    out_scale = np.array([1.0, 1.0], dtype=np.float32)
    acc = _round_i8_np(x) @ raw_w.astype(np.int32).T
    want = (_round_i8_np(acc.astype(np.float32) * factor).astype(np.float32) * out_scale).astype(np.float16)
    self.assertEqual(want[0, 0], np.float16(1.0))

    for img, f16 in ((0, 0), (1, 1)):
      with Context(IMAGE=img, FLOAT16=f16):
        got = model.project(Tensor(x), (Tensor(packed_w), [Tensor(inv), Tensor(factor), Tensor(out_scale)])).numpy()
        np.testing.assert_array_equal(got, want)

  def test_adapter_dispatch_and_slop_gate(self):
    self.assertFalse(dp4.use_slop(SimpleNamespace(device='CPU')))
    self.assertFalse(dp4.use_slop(SimpleNamespace(device='QCOM:IR3')))
    with patch.object(dp4, 'SLOP', 1):
      with patch.object(Device, 'renderer_for', return_value=object.__new__(QCOMCLRenderer)):
        self.assertTrue(dp4.use_slop(SimpleNamespace(device='QCOM:CL')))
        self.assertEqual(dp4._int8_tile(SimpleNamespace(device='QCOM:CL'), 768),
                         dp4._int8_tile(SimpleNamespace(device='QCOM:CL'), 2304))
      with patch.object(Device, 'renderer_for', return_value=object.__new__(IR3Renderer)):
        self.assertTrue(dp4.use_slop(SimpleNamespace(device='QCOM:IR3')))
        self.assertNotEqual(dp4._int8_tile(SimpleNamespace(device='QCOM:IR3'), 768),
                            dp4._int8_tile(SimpleNamespace(device='QCOM:IR3'), 2304))

  def test_gemm_scores_attention_and_block(self):
    m, n, k = 8, 8, 8
    xg = self.rng.standard_normal((k, m)).astype(np.float16)
    wg = self.rng.standard_normal((k, n)).astype(np.float16)
    want_g = (xg.T.astype(np.float32) @ wg.astype(np.float32)).astype(np.float16)
    np.testing.assert_array_equal(model.gemm(Tensor(xg), Tensor(wg)).numpy(), want_g)
    got_g = _run_uop_cpu(gemma_kernels.gemm().specialize(m=m, n=n, k=k, a=2, b=2, q=2, lx=2, ly=2),
                         Tensor.empty(m, n, dtype=dtypes.half), Tensor(xg), Tensor(wg))[0].numpy()
    np.testing.assert_allclose(got_g, want_g, atol=1e-2, rtol=1e-2)

    h, qlen, d = 2, 16, 8
    q = self.rng.standard_normal((qlen, h, d)).astype(np.float16)
    k_t = self.rng.standard_normal((qlen, h, d)).astype(np.float16)
    v = (self.rng.standard_normal((qlen, h, d)) * 2.0).astype(np.float16)
    kt, qt, vt = (np.ascontiguousarray(a) for a in (k_t.transpose(1, 2, 0), q.transpose(1, 2, 0), v.transpose(1, 0, 2)))
    logits_np = np.matmul(kt.transpose(0, 2, 1).astype(np.float32), qt.astype(np.float32))
    shift_np = logits_np.max(axis=1)
    p = np.exp(logits_np - shift_np[:, None, :])
    y_np = (np.matmul(p.transpose(0, 2, 1), vt.astype(np.float32)) / p.sum(axis=1)[:, :, None]).transpose(1, 0, 2).reshape(qlen, h * d)
    np.testing.assert_allclose(model._attention_ref(Tensor(q), Tensor(k_t), Tensor(v)).numpy(), y_np.astype(np.float16), atol=2e-3, rtol=2e-3)

    inv = np.array([1.0 / 0.04], dtype=np.float32)
    logits_t, hi_t = _run_uop_cpu(gemma_kernels.scores().specialize(h=h, m=qlen, n=qlen, k=d, b=2, lx=2, ly=2),
                                  Tensor.empty(h, qlen, qlen, dtype=dtypes.half), Tensor.empty(h, qlen // 8, qlen, dtype=dtypes.half),
                                  Tensor(kt), Tensor(qt))[:2]
    shift_t = hi_t.max(1).float().contiguous()
    np.testing.assert_allclose(logits_t.numpy(), logits_np.astype(np.float16), atol=1e-2, rtol=1e-2)
    packed_t = _run_uop_cpu(gemma_kernels.attention().specialize(h=h, m=qlen, n=d, k=qlen, a=2, b=1, q=2, lx=2, ly=4),
                            Tensor.empty(h * d // 4, qlen, dtype=dtypes.float), logits_t, Tensor(vt), shift_t, Tensor(inv))[0]
    self.assertEqual(packed_t.numpy().T.copy().view(np.int8).shape, (qlen, h * d))

    # Vision block SLOP=0 smoke test.
    heads, dim = 12, 64
    hd = heads * dim
    x = self.rng.standard_normal((qlen, hd)).astype(np.float16) * 0.25
    ones, h_ones, inv_t = Tensor(np.ones((hd,), np.float16)), Tensor(np.ones((dim,), np.float16)), Tensor(np.array([1.0 / 0.05], np.float32))
    def mk_i8(nout):
      return (Tensor(_pack_int8_words(self.rng.integers(-64, 64, (nout, hd), np.int8))),
              [inv_t, Tensor(np.full((nout,), 1e-3, np.float32)), Tensor(np.full((nout,), 0.02, np.float32))])
    y = model.block(Tensor(x), Tensor(np.ones((qlen, 2, dim // 4), np.float16)), Tensor(np.zeros((qlen, 2, dim // 4), np.float16)),
                    0.0, None, ones, mk_i8(3 * hd), h_ones, h_ones, mk_i8(hd), ones, ones, mk_i8(2 * hd), mk_i8(hd), ones)
    self.assertEqual((y.shape, y.dtype), ((qlen, hd), dtypes.half))
    self.assertTrue(np.isfinite(y.numpy()).all())


if __name__ == '__main__':
  unittest.main()
