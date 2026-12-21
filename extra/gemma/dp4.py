"""Adreno packed projections, vision attention, and SLOP=1 tile/renderer adapter."""
from tinygrad import Device, Tensor, dtypes
from tinygrad.device import renderer_name
from tinygrad.helpers import SLOP
from tinygrad.llm.ops import _get_kernel


# For values clipped to int8, adding 1.5 * 2**23 rounds to the nearest even integer in FP32.
def round_i8(x):
  return (x.clip(-128.0, 127.0) + 12582912.0).bitcast(dtypes.int) - 0x4B400000


def pack(x, inv):
  # Four signed bytes per texture word. Float images let IR3 use isam without numerical conversion.
  return round_i8(x.float() * inv).cast(dtypes.int8).bitcast(dtypes.float).T.contiguous()


def use_slop(x):
  if not SLOP or not isinstance(x.device, str) or x.device.split(':')[0] != 'QCOM':
    return False
  return renderer_name(type(Device.renderer_for(x.device)), 'QCOM') in ('IR3', 'CL')


def _int8_tile(x, n):
  if renderer_name(type(Device.renderer_for(x.device)), 'QCOM') == 'CL':
    return (8, 8, 2, 16, 4)
  return {768: (12, 8, 1, 32, 2), 2304: (8, 12, 1, 32, 2)}.get(n, (8, 8, 2, 32, 2))


def _int4_tile(m, n):
  if m == 16 and n == 512:
    return (4, 2, 8, 32, 2)
  return (4, 4, 4, 16, 4) if m % 16 == 0 else (4, 2, 4, 64, 1) if n == 512 else (4, 8, 1, 64, 1)


def _kernel(name, **kw):
  ast = _get_kernel(name, **kw)
  if ast is None: raise RuntimeError(f'Missing {name}. Run python -m slopkernels first.')
  return ast


def projection(name, x, w, factor, scale, m, a, b, q, lx, ly):
  k, n = w.shape
  assert m % (a * ly) == n % (b * lx) == k % q == 0
  ast = _kernel(name, m=m, n=n, k=k, a=a, b=b, q=q, lx=lx, ly=ly)
  return Tensor.empty(m, n, dtype=dtypes.half, device=x.device).custom_kernel(x, w, factor, scale, fxn=lambda *_: ast)[0]


def gemm(x, w, factor, scale, *tile):
  return projection('adreno_int8', x, w, factor, scale, x.shape[1], *tile)


def int4(x, w, scale, a, b, q, lx, ly, wide=False):
  assert x.shape[1] == w.shape[0] * 8
  packed, mx = actpack(x, wide)
  return projection('adreno_int4', packed, w, scale, mx, x.shape[0], a, b, q, lx, ly)


def project_int4(x, w, scales, stored=False):
  return int4(x, w, scales, *_int4_tile(x.shape[0], w.shape[1]), not stored)


def project_int8(x, w, scales):
  inv, factor, out = scales
  return gemm(pack(x, inv), w, factor, out, *_int8_tile(x, w.shape[1]))


def ple_gemm(x, w):
  m, k = x.shape[::-1]
  n = w.shape[1]
  a, b, q, lx, ly = (4, 4, 16, 64, 1)
  assert m % (a * ly) == n % (b * lx) == k % q == 0
  ast = _kernel('gemma_gemm', m=m, n=n, k=k, a=a, b=b, q=q, lx=lx, ly=ly)
  return Tensor.empty(m, n, dtype=dtypes.half, device=x.device).custom_kernel(x, w, fxn=lambda *_: ast)[0]


def scores(left, right, a=8, b=4, lx=16, ly=4):
  h, k, m = left.shape
  n = right.shape[-1]
  assert a == 8 and m % (a * ly) == n % (b * lx) == k % 2 == 0
  ast = _kernel('gemma_scores', h=h, m=m, n=n, k=k, b=b, lx=lx, ly=ly)
  y, hi, *_ = Tensor.empty(h, m, n, dtype=dtypes.half, device=left.device).custom_kernel(
    Tensor.empty(h, m // a, n, dtype=dtypes.half, device=left.device), left.contiguous(), right.contiguous(), fxn=lambda *_: ast
  )
  return y, hi.max(1).float().contiguous()


def attention(logits, shift, values, inv, a=4, b=4, q=2, lx=4, ly=16):
  h, k, m = logits.shape
  n = values.shape[-1]
  assert m % (a * ly) == n % (4 * b * lx) == k % q == 0
  ast = _kernel('gemma_attention', h=h, m=m, n=n, k=k, a=a, b=b, q=q, lx=lx, ly=ly)
  out = Tensor.empty(h * n // 4, m, dtype=dtypes.float, device=logits.device)
  return out.custom_kernel(logits, values.contiguous(), shift, inv, fxn=lambda *_: ast)[0]


def vision_attention(q, k, v, wo):
  # Form KQ^T so adjacent threads reduce adjacent queries and the next matrix multiply reads directly.
  logits, shift = scores(k.permute(1, 2, 0), q.permute(1, 2, 0))
  inv, factor, out = wo[1]
  packed = attention(logits, shift, v.transpose(0, 1), inv)
  return gemm(packed, wo[0], factor, out, *_int8_tile(q, wo[0].shape[1]))


def actpack(x, wide=False):
  m, k = x.shape
  assert k % 256 == 0
  ast = _kernel('adreno_pack_f32' if wide else 'adreno_pack_f16', m=m, k=k)
  out = Tensor.empty(k//4, m, dtype=dtypes.float, device=x.device)
  hi = Tensor.empty(m, 1, dtype=dtypes.float, device=x.device)
  return out.custom_kernel(hi, (x.float() if wide else x).contiguous(), fxn=lambda *_: ast)[:2]
