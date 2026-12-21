import struct, unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch
from tinygrad import Device, Tensor, dtypes
from tinygrad.codegen.hcq2 import encode_words
from tinygrad.codegen.late.coalesce import image_valid_dims, pm_simplify_add_image
from tinygrad.codegen.opt import OptOps
from tinygrad.codegen.opt.postrange import Scheduler
from tinygrad.codegen.opt.heuristic import hand_coded_optimizations
from tinygrad.codegen.opt.search import get_kernel_actions
from tinygrad.helpers import Context, Target, round_up
from tinygrad.renderer.nir import IR3Renderer, _ir3_writable_images
from tinygrad.runtime.autogen import mesa
from tinygrad.runtime.support.ir3 import IR3Shader
from tinygrad.uop.ops import AxisType, KernelInfo, Ops, ProgramInfo, UOp, graph_rewrite

def make_ir3_shader(**kwargs) -> IR3Shader:
  base = dict(arch="a830,chip_id=0x44050001", build="build-hash", branchstack=2, pvtmem_size=0, shared_size=0, pvtmem_per_wave=False,
              early_preamble=False, mergedregs=False, instrlen=1, double_threadsize=False, constlen=4, wgsz=0xfc, wgid=4, lid=0, buf_off=0,
              imm_off=64, num_uavs=1, tex_to_image=(0,), fregs=4, hregs=0, round_robin_mode=False, params=(), writes=(0,))
  return IR3Shader(**(base | kwargs))

def mock_ir3_renderer(build:str="build-hash"):
  r = object.__new__(IR3Renderer)
  r.compiler = SimpleNamespace(build=build, max_branchstack=64)
  return r

class TestQCOMImages(unittest.TestCase):
  def test_image_layout_alignment_and_pitch_padding(self):
    from tinygrad.runtime.ops_qcom import qcom_image_layout
    half = qcom_image_layout(dtypes.half, (7, 17, 4))
    self.assertEqual((half.pitch_alignment, half.row_pitch, half.array_pitch, half.pitchalign), (128, 256, 4096, 1))
    wide_half = qcom_image_layout(dtypes.half, (17, 17, 4))
    self.assertEqual((wide_half.row_pitch, wide_half.array_pitch), (256, 8192))
    flt = qcom_image_layout(dtypes.float, (3, 17, 4))
    self.assertEqual((flt.pitch_alignment, flt.row_pitch, flt.array_pitch, flt.pitchalign), (256, 512, 4096, 2))
    for dt, shape, pitch in [(dtypes.int32, (4, 16, 4), None), (dtypes.half, (4, 16, 3), None),
                             (dtypes.half, (0, 16, 4), None), (dtypes.half, (4, 16, 4), 192)]:
      with self.assertRaises(ValueError): qcom_image_layout(dt, shape, pitch)

  def test_image_eligibility_and_alignment_modes(self):
    a8 = "a830,QCOM_IMAGE_PITCH_ALIGNMENT=16,chip_id=0x44050001"
    # 4096 halfs = 8192B (alloc_size=8192B); (1,1024) and (2,512) are excluded because round_up(h,4)*row_pitch > 8192B.
    self.assertEqual(image_valid_dims(dtypes.half, 4096, a8), [(64, 16), (32, 32), (16, 64), (8, 128), (4, 256)])
    self.assertEqual(image_valid_dims(dtypes.half, 60, a8), []) # 15 pixels fails 16-pixel A8xx pitch alignment
    # 7x16x4 = 448 floats (1792B) fits inside page-rounded 4096B with 4-row tail (round_up(7,4)*64*4 = 2048B)
    self.assertIn((7, 16), image_valid_dims(dtypes.float, 7 * 16 * 4, a8))
    self.assertIn((7, 16), image_valid_dims(dtypes.half, 7 * 16 * 4, a8)) # round_up(7,4)*128 = 1024B <= 4096B
    self.assertEqual(image_valid_dims(dtypes.half, 64, "a630,IMAGE_PITCH_ALIGNMENT=64"), [(1, 16)])

  def test_fp16_image_store_downcast_and_harmonization(self):
    # Verify pm_simplify_add_image harmonizes mixed f32/f16 WHERE/Binary and downcasts f32 -> f16 buffer stores.
    cond = UOp.const(True, dtypes.bool)
    f32 = UOp.param(0, dtypes.float, (4,), device="QCOM").index(UOp.const(0, dtypes.int)).load()
    f16_buf = UOp.param(1, dtypes.half, (16,), device="QCOM")
    f16 = f16_buf.index(UOp.const(0, dtypes.int)).load()
    ren = mock_ir3_renderer()
    ren.target = Target("QCOM", "IR3", "a830,QCOM_IMAGE_PITCH_ALIGNMENT=16,chip_id=0x44050001")
    ctx = ({}, ren, set())
    for expr in (cond.where(f32, f16), cond.where(f16, f32), f32 + f16, f16 * f32):
      rw = graph_rewrite(expr, pm_simplify_add_image, ctx=ctx)
      self.assertEqual(rw.dtype, dtypes.float)
      self.assertTrue(all(s.dtype == dtypes.float for s in (rw.src[1:] if rw.op is Ops.WHERE else rw.src)))
    st_idx = graph_rewrite(f16_buf.index(UOp.const(0, dtypes.int)).store(f32), pm_simplify_add_image, ctx=ctx)
    self.assertEqual(st_idx.src[1].dtype, dtypes.half)
    st_vec = graph_rewrite(UOp(Ops.SHRINK, src=(f16_buf, UOp.const(0, dtypes.int), UOp.const(4, dtypes.int))).store(
      UOp.stack(f32, f32, f32, f32)), pm_simplify_add_image, ctx=ctx)
    self.assertEqual(st_vec.src[1].dtype, dtypes.half)

  def test_automatic_image_lowering_and_a8xx_heuristics(self):
    ren = mock_ir3_renderer()
    ren.target = Target("QCOM", "IR3", "a830,QCOM_IMAGE_PITCH_ALIGNMENT=16,chip_id=0x44050001")
    with Context(IMAGE=1, FLOAT16=1):
      # Conv-like reduction: decoupled upcast + unroll optimizes activations and weights without group_reduce.
      a = Tensor.empty(1, 32, 8, 8, dtype=dtypes.half)
      w = Tensor.empty(32, 32, 3, 3, dtype=dtypes.half)
      ast = a.conv2d(w, padding=1).schedule_linear().src[-1].src[0]
      opt = hand_coded_optimizations(Scheduler(ast, ren))
      self.assertGreater(len(opt.applied_opts), 0)
      actions = get_kernel_actions(Scheduler(ast, ren), include_0=False)
      self.assertFalse(any(a.arg[1] is AxisType.LOCAL and len(a.arg) == 3 and a.arg[2]
                           for s in actions.values() for a in s.applied_opts if a.op is OptOps.SPLIT))

      # GEMM tiling triggers on A830 when not lowered to images (256x256 fits 4x8x4 half->f32 and 8x8x4 half->half).
      with Context(IMAGE=0):
        m0 = Tensor.empty(256, 256, dtype=dtypes.half)
        m1 = Tensor.empty(256, 256, dtype=dtypes.half)
        for out_dt, expected in ((dtypes.float, [4, 4, 8]), (dtypes.half, [4, 8, 8])):
          gemm_ast = m0.matmul(m1, dtype=out_dt).schedule_linear().src[-1].src[0]
          gemm_opt = hand_coded_optimizations(Scheduler(gemm_ast, ren))
          upcasts = sorted(a.arg[0] for a in gemm_opt.applied_opts if a.op is OptOps.SPLIT and a.arg[1] is AxisType.UPCAST)
          self.assertEqual(upcasts, expected)

  def test_image_and_sampler_descriptors(self):
    from tinygrad.runtime.ops_qcom import qcom_image_descriptor, qcom_sampler_descriptor, qcom_validate_image_counts
    addr = 0x1_0000_0040
    d8 = qcom_image_descriptor(8, dtypes.float, (4, 16, 4), addr, storage=False)
    self.assertEqual(len(d8), 16)
    self.assertEqual(d8[0], 0x40)
    self.assertEqual(d8[1] & 0x1ffff, 1)
    self.assertEqual(d8[2], 16 | (4 << 15))
    self.assertEqual(d8[6], (256 * 8) | (2 << 24))
    self.assertEqual(d8[7], round_up(256 * 4, 0x1000) >> 12)
    for bad_addr in (0x100000020, UOp.const(0x100000020, dtypes.uint64)):
      with self.assertRaisesRegex(ValueError, "unaligned"):
        qcom_image_descriptor(8, dtypes.float, (4, 16, 4), bad_addr)

    # Symbolic address words must stay 32-bit uint32 so layout_args packs 4 bytes/word cleanly.
    sym_addr = UOp.variable("va", 0x1000, 0x1_0000_0000, dtypes.uint64)
    sym_d8 = qcom_image_descriptor(8, dtypes.half, (4, 16, 4), sym_addr)
    self.assertTrue(all(w.dtype == dtypes.uint32 for w in sym_d8 if isinstance(w, UOp)))

    self.assertEqual(qcom_sampler_descriptor(8)[1:], [1 << 31, 1, 0])
    qcom_validate_image_counts(31, 32)
    with self.assertRaises(RuntimeError): qcom_validate_image_counts(32, 32)
    with self.assertRaises(RuntimeError): qcom_validate_image_counts(2, 1)

  @patch.object(mesa.dll, "_name", "<uninitialized>")
  def test_kernargs_interleaved_images_and_alias_rejection(self):
    from tinygrad.runtime.ops_qcom import QCOMProgramData, qcom_kernargs
    target = Target("QCOM", "IR3", "a830,chip_id=0x44050001")
    ren = mock_ir3_renderer()
    img0 = UOp.param(0, dtypes.float, (4 * 16 * 4,), device="QCOM")
    img0 = img0.replace(arg=replace(img0.arg, image=(4, 16)))
    buf1 = UOp.param(1, dtypes.float, (16,), device="QCOM")
    img2 = UOp.param(2, dtypes.float, (4 * 16 * 4,), device="QCOM")
    img2 = img2.replace(arg=replace(img2.arg, image=(4, 16)))
    ast = img0.index(UOp.const(0, dtypes.int), UOp.const(0, dtypes.int)).store(
      img2.index(UOp.const(0, dtypes.int), UOp.const(0, dtypes.int)).load()).sink(arg=KernelInfo("imgtest"))
    lib = make_ir3_shader(num_uavs=2, tex_to_image=(1,), buf_off=0, params=((1, 0, 8),), writes=(0,)).pack(b"", b"\x00" * 16)
    pinfo = ProgramInfo((1, 1, 1), (1, 1, 1), (img0, buf1, img2), (0, 1, 2), (0,), (2,), target)
    prg = UOp(Ops.PROGRAM, src=(ast, UOp(Ops.LINEAR), UOp(Ops.SOURCE, arg=""), UOp(Ops.BINARY, arg=lib)), arg=pinfo)
    b_out = UOp.alloc((4096,), dtypes.uint8, device="QCOM", name="b_out")
    b_mid = UOp.alloc((64,), dtypes.uint8, device="QCOM", name="b_mid")
    b_in = UOp.alloc((4096,), dtypes.uint8, device="QCOM", name="b_in")

    with Context(DEV="QCOM:IR3:a830,chip_id=0x44050001"), patch.object(Device, "renderer_for", return_value=ren), \
         patch.object(Device, "target_for", return_value=target):
      data = QCOMProgramData("QCOM", SimpleNamespace(signature=tuple((p.arg.name, p.arg.slot, p.dtype, p._shape) for p in prg.kernel_params),
                                                     name="imgtest", lib=lib, target=target))
      kern = qcom_kernargs(("QCOM",), prg.call(b_out, b_mid, b_in), prg, data, 8)
      self.assertEqual(kern.arg, "kernargs")

      # Alias between sampled image (img2, tex_to_image=(1,)) and writable image (img0, writes=(0,)) is rejected.
      with self.assertRaisesRegex(ValueError, "aliases a writable argument"):
        qcom_kernargs(("QCOM",), prg.call(b_out, b_mid, b_out), prg, data, 8)

      # Unaligned Gen8 image offset (& 0x3f != 0) is rejected.
      with self.assertRaisesRegex(ValueError, "unaligned QCOM image offset"):
        qcom_kernargs(("QCOM",), prg.call(b_out, b_mid, b_in[16:]), prg, data, 8)
      with self.assertRaisesRegex(ValueError, "unaligned QCOM image offset"):
        qcom_kernargs(("QCOM",), prg.call(b_out[16:], b_mid, b_in), prg, data, 8)

  def test_ir3_writable_images_helper(self):
    img_w = UOp.param(0, dtypes.float, (4, 16, 4), device="QCOM")
    img_r = UOp.param(1, dtypes.float, (4, 16, 4), device="QCOM")
    st = img_w.index(UOp.const(0, dtypes.int), UOp.const(0, dtypes.int)).store(
      img_r.index(UOp.const(0, dtypes.int), UOp.const(0, dtypes.int)).load())
    self.assertEqual(_ir3_writable_images([img_w, img_r, st]), {img_w})

  @patch.object(mesa.dll, "_name", "<uninitialized>")
  def test_qcomcl_mixed_bindless_images_a830_abi(self):
    from tinygrad.renderer import TinyELF
    from tinygrad.renderer.cstyle import QCOMCLRenderer
    from tinygrad.runtime.ops_qcom import QCOMProgramData, qcom_exec, qcom_image_descriptor, qcom_kernargs, qcom_sampler_descriptor
    from test.device.qcom.test_qcom import decode_pm4

    def make_v2(args:list[tuple[int, int, int]], nsamp:int=1) -> bytes:
      desc, bname = 0x120, b"test"
      bdoff = round_up(desc + 0x158 + len(bname), 4) + 8 * nsamp
      recs = bytearray()
      for slot, off_or_idx, typ in args:
        rec = bytearray(156 if typ == 0 else 160)
        struct.pack_into("<8I", rec, 0, len(rec), slot, 2 if typ == 0 else 5, off_or_idx, 0x40, 10 if typ == 0 else 9, 3, typ)
        recs += rec
      end = bdoff + len(recs) + 4
      lib = bytearray(end + 24)
      for off, val in ((0x34, 0x80), (0x94, 4), (0xc0, 0xe0), (0x100, 40), (0x110, desc), (0x114, end - desc),
                       (desc + 0xb0, len(args)), (desc + 0xdc, nsamp), (desc + 0x108, 2)):
        struct.pack_into("<I", lib, off, val)
      lib[desc + 0x158:desc + 0x158 + len(bname)] = bname # real A830 binaries omit NUL before sampler/arg records
      if nsamp: struct.pack_into("<2I", lib, round_up(desc + 0x158 + len(bname), 4), 0, 1)
      lib[bdoff:bdoff + len(recs)], lib[end:] = recs, struct.pack("<6I", 0, 2, 5, 0xcf, 0xc0, 0xcc)
      return bytes(lib)

    target, shape = Target("QCOM", "QCOMCL", "a830,QCOM_IMAGE_PITCH_ALIGNMENT=16,chip_id=0x44050001"), (4, 16, 4)
    def mk_p(slot:int, img:bool):
      p = UOp.param(slot, dtypes.float, (4 * 16 * 4 if img else 16,), device="QCOM")
      return p.replace(arg=replace(p.arg, image=shape[:2])) if img else p
    def run_case(params, bin_args, nsamp):
      lib = make_v2(bin_args, nsamp)
      pinfo = ProgramInfo((1, 1, 1), (16, 1, 1), params, tuple(range(len(params))), (0,), tuple(range(len(params))), target)
      prg = UOp(Ops.PROGRAM, src=(UOp.sink(*params, arg=KernelInfo("test")), UOp(Ops.LINEAR), UOp(Ops.SOURCE, arg=""), UOp(Ops.BINARY, arg=lib)),
                arg=pinfo)
      return prg, QCOMProgramData("QCOM", TinyELF.from_program(prg))

    addrs = [0x100001000, 0x200002000, 0x300003000, 0x400004000]
    cases = [
      ("wo_ro", (True, True), [(0, 2, 2), (1, 1, 1)], 1, 0x107, [], [1]),
      ("buf_ro", (False, True), [(0, 80, 0), (1, 1, 1)], 1, 0x103, [320], [1]),
      ("wo_buf", (True, False), [(0, 0, 2), (1, 80, 0)], 0, 0x104, [320], []),
      ("mixed", (True, False, True, True), [(0, 3, 2), (1, 80, 0), (2, 1, 1), (3, 2, 1)], 1, 0x107, [320], [2, 3]),
      ("samp_no_img", (False,), [(0, 80, 0)], 1, 0x102, [320], []),
    ]
    with patch.object(Device, "renderer_for", return_value=object.__new__(QCOMCLRenderer)), patch.object(Device, "target_for", return_value=target):
      for label, is_imgs, bin_args, nsamp, exp_cfg, exp_bufs, tex_slots in cases:
        with self.subTest(case=label):
          params = tuple(mk_p(i, img) for i, img in enumerate(is_imgs))
          prg, data = run_case(params, bin_args, nsamp)
          self.assertEqual((data.samp_cnt, data.buf_offs), (nsamp, exp_bufs))
          call = prg.call(*(UOp.const(a, dtypes.uint64) for a in addrs[:len(params)]))
          raw = b"".join(u.arg if u.op is Ops.BINARY else int(u).to_bytes(u.dtype.itemsize, "little")
                         for u in qcom_kernargs(("QCOM",), call, prg, data, 8).src)
          if nsamp: self.assertEqual(list(struct.unpack_from("<4I", raw, 2048)), qcom_sampler_descriptor(8))
          for slot, idx, typ in data.bindless:
            self.assertEqual(list(struct.unpack_from("<16I", raw, 2048 + idx * 64)),
                             qcom_image_descriptor(8, dtypes.float, shape, addrs[slot], storage=typ == 2, row_pitch=shape[1] * 16))
          for off, (slot, _, _) in zip(data.buf_offs, [a for a in bin_args if a[2] == 0]):
            self.assertEqual(struct.unpack_from("<Q", raw, off)[0], addrs[slot])
          blob, _ = encode_words(qcom_exec(("QCOM",), call, prg))
          pkts = decode_pm4(list(struct.unpack(f"<{len(blob)//4}I", blob)))
          regs = {r + i: v for k, r, p in pkts if k == 4 for i, v in enumerate(p)}
          self.assertEqual((regs[mesa.REG_A6XX_SP_CS_CONFIG], regs[mesa.REG_A6XX_SP_CS_WIE_CNTL_0]), (exp_cfg, 0xccc0cf))
          self.assertEqual(mesa.REG_A6XX_TPL1_CS_BORDER_COLOR_BASE in regs, bool(nsamp))
          self.assertNotIn(mesa.REG_A6XX_SP_CS_SAMPLER_BASE, regs)
          if tex_slots:
            allocs = [UOp.alloc((4096,), dtypes.uint8, device="QCOM", name=f"a{i}") for i in range(len(params))]
            for bad, regex in ((allocs[:tex_slots[0]] + [allocs[0]] + allocs[tex_slots[0]+1:], "aliases a writable argument"),
                               (allocs[:tex_slots[0]] + [allocs[tex_slots[0]][16:]] + allocs[tex_slots[0]+1:], "unaligned QCOM image offset")):
              with self.assertRaisesRegex(ValueError, regex): qcom_kernargs(("QCOM",), prg.call(*bad), prg, data, 8)
      for bad_args, regex in (([(1, 1, 1), (0, 80, 0)], "argument ordinals"), ([(0, 0, 2), (1, 2, 1)], "bindless descriptor indices")):
        with self.assertRaisesRegex(RuntimeError, regex):
          QCOMProgramData("QCOM", SimpleNamespace(signature=(), name="test", lib=make_v2(bad_args, 1), target=target))
      prg, data = run_case((mk_p(0, True), mk_p(1, False)), [(0, 80, 0), (1, 1, 1)], 1)
      with self.assertRaisesRegex(RuntimeError, "image arguments do not match"):
        qcom_kernargs(("QCOM",), prg.call(*(UOp.const(a, dtypes.uint64) for a in addrs[:2])), prg, data, 8)

if __name__ == '__main__':
  unittest.main()
