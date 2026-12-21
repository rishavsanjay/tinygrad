import ctypes, errno, platform, struct, unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch
from tinygrad import Device
from tinygrad.codegen import to_program
from tinygrad.codegen.hcq2 import encode_words, make_submit, queue_param
from tinygrad.device import BufferSpec, BufferStorage
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.helpers import Context, Target, ceildiv, round_up
from tinygrad.renderer.cstyle import ClangRenderer, QCOMCLRenderer
from tinygrad.renderer.nir import IR3Renderer
from tinygrad.runtime.autogen import kgsl, mesa
from tinygrad.runtime.support.ir3 import IR3Shader
from tinygrad.runtime.support.mesa_abi import MESA_VERSION
from tinygrad.uop.ops import KernelInfo, Ops, ProgramInfo, UOp

def make_ir3_shader(**kwargs) -> IR3Shader:
  base = dict(arch="a830,chip_id=0x44050001", build="build-hash", branchstack=2, pvtmem_size=0, shared_size=0, pvtmem_per_wave=False,
              early_preamble=False, mergedregs=False, instrlen=1, double_threadsize=False, constlen=4, wgsz=0xfc, wgid=4, lid=0, buf_off=0,
              imm_off=64, num_uavs=0, tex_to_image=(), fregs=4, hregs=0, round_robin_mode=False, params=((0, 0, 8), (1, 8, 8)), writes=(0,))
  return IR3Shader(**(base | kwargs))

def mock_ir3_renderer(build:str="build-hash", max_branchstack:int=64):
  r = object.__new__(IR3Renderer)
  r.compiler = SimpleNamespace(build=build, max_branchstack=max_branchstack)
  return r

def make_qcomcl_binary(name:str, branchstack:int, images:bool=True) -> bytes:
  lib = bytearray(1024)
  desc = 0x120
  for offset, val in ((0x34, 0x80), (0x94, 4), (0x98, 2), (0xc0, 0x340), (0x100, 128), (0x110, desc), (0x114, 0x220),
                      (desc + 0xb0, 4 if images else 2), (desc + 0xc8, 512), (desc + 0xd8, 64), (desc + 0xdc, int(images)),
                      (desc + 0x108, branchstack)):
    struct.pack_into("<I", lib, offset, val)
  start = round_up(desc + 0x158 + len(name), 4) + 8 * images
  for i, (typ, word_off) in enumerate(((2, 2), (0, 4), (1, 1), (0, 9)) if images else ((0, 4), (0, 9))):
    struct.pack_into("<8I", lib, start + 32 * i, 32, i, 0, word_off, 0, 0, 0, typ)
  return bytes(lib)

def decode_pm4(words:list[int]) -> list[tuple[int, int, list[int]]]:
  def parity(v:int) -> int:
    for i in range(4, 1, -1): v ^= v >> (1 << i)
    return (~0x6996 >> (v & 0xf)) & 1
  out, pos = [], 0
  while pos < len(words):
    hdr = words[pos]
    kind = hdr >> 28
    if kind == 4:
      cnt, op = hdr & 0x7f, (hdr >> 8) & 0x3ffff
      assert hdr == ((4 << 28) | cnt | (parity(cnt) << 7) | (op << 8) | (parity(op) << 27)), f"bad type4 parity {hdr:#x}"
    elif kind == 7:
      cnt, op = hdr & 0x3fff, (hdr >> 16) & 0x7f
      assert hdr == ((7 << 28) | cnt | (parity(cnt) << 15) | (op << 16) | (parity(op) << 23)), f"bad type7 parity {hdr:#x}"
    else: raise AssertionError(f"unexpected PM4 header {hdr:#x}")
    out.append((kind, op, words[pos+1:pos+1+cnt]))
    pos += 1 + cnt
  return out

class TestQCOM(unittest.TestCase):
  def test_a830_chip_caps_with_older_mesa(self):
    from tinygrad.runtime.ops_qcom import _qcom_parse_chip, qcom_target_info
    with patch.object(mesa.dll, "_name", "mesa"), patch.object(mesa, "fd_dev_info_raw", return_value=None):
      self.assertEqual(_qcom_parse_chip(0, 0x44050001), (8, 830, 0x44050001, None))
      self.assertEqual(qcom_target_info(Target("QCOM", "IR3", "a830")), (8, 830, 0x44050001, 4096, 6, 127, 32768, True))
      with self.assertRaisesRegex(RuntimeError, "device unsupported"): _qcom_parse_chip(840, 0x44060001)

  def test_ir3_branchstack_encoding(self):
    from tinygrad.runtime.ops_qcom import QCOMProgramData, qreg
    ren = mock_ir3_renderer(max_branchstack=8)
    cases = ((0, 0), (1, 0x4000), (3, 0x8000), (64, 0x10000)) if MESA_VERSION == "26.2.5" else ((0, 0), (1, 0x4000), (3, 0xc000))
    with patch.object(Device, "renderer_for", return_value=ren):
      for branchstack, expected in cases:
        with self.subTest(branchstack=branchstack):
          lib = make_ir3_shader(arch="a630", branchstack=branchstack).pack(b"", b"\x00" * 16)
          obj = SimpleNamespace(signature=(("buf0", 0, dtypes.uint64, (1,)), ("buf1", 1, dtypes.uint64, (1,))),
                                name="bs", lib=lib, target=Target("QCOM", "IR3", "a630"))
          data = QCOMProgramData("QCOM", obj)
          self.assertEqual(qreg.a6xx_sp_cs_cntl_0(branchstack=data.brnchstck), expected)

  def test_qcomcl_compiler_arch(self):
    from tinygrad.runtime.support import compiler_qcom
    from tinygrad.runtime.support.compiler_qcom import QCOMCompiler, qcom_parse_arch
    from tinygrad.runtime.autogen import llvm_qcom
    for arch, expected in (("a630", (630, 0x06030001)), ("a830", (830, 0x44050001)),
                           ("a830,QCOM_IMAGE_PITCH_ALIGNMENT=16,chip_id=0x44050001", (830, 0x44050001)),
                           ("a750,chip_id=0x43051401", (750, 0x43051401)), ("a630,IMAGE_PITCH_ALIGNMENT=64", (630, 0x06030001))):
      self.assertEqual(qcom_parse_arch(arch), expected)
    with patch.object(platform, "machine", return_value="x86_64"), patch("tinygrad.runtime.support.compiler_qcom.fetch") as fetch:
      partial = QCOMCompiler.__new__(QCOMCompiler)
      for arch in ("", "bad", "a750", "a750,chip_id=0x43050a01", "a830,chip_id=123", "a830,chip_id=0x0", "a830,chip_id=0x1,chip_id=0x2"):
        with self.assertRaisesRegex(RuntimeError, "QCOMCL"): partial.__init__(arch)
      with self.assertRaisesRegex(RuntimeError, "requires an aarch64 host"): partial.__init__("a830")
      partial.__del__()
      fetch.assert_not_called()
      with patch.object(QCOMCompiler, "server") as server:
        for qemu in ("/usr/bin/qemu-aarch64-static", None):
          with patch("shutil.which", return_value=qemu):
            compiler = QCOMCompiler("a630")
            self.assertEqual(server.call_args.args[1], "a630")
            self.assertTrue(server.call_args.args[0].startswith(qemu or "docker run"))
            del compiler
        self.assertEqual(server.return_value.kill.call_count, 2)
    with (patch.object(platform, "machine", return_value="aarch64"),
          patch.object(llvm_qcom, "cl_compiler_create_llvm_instance", return_value=1),
          patch.object(llvm_qcom, "cl_compiler_destroy_llvm_instance") as destroy,
          patch.object(compiler_qcom, "disas_adreno") as disas):
      ren = QCOMCLRenderer(Target("QCOM", "QCOMCL", "a830,chip_id=0x44050001"))
      self.assertEqual(ren.compiler.chip_id, 0x44050001)
      ren.compiler.disassemble(make_qcomcl_binary("k", 3))
      disas.assert_called_once_with(bytes(128), gpu_id=830)
      del ren
      destroy.assert_called_once_with(1)

  @patch.object(mesa.dll, "_name", "<uninitialized>")
  def test_qcomcl_program_data(self):
    from tinygrad.runtime.ops_qcom import QCOMProgramData, qcom_sampler_descriptor, qreg
    ren = object.__new__(QCOMCLRenderer)
    with patch.object(Device, "renderer_for", return_value=ren):
      for branchstack, expected in ((2, 0x4000), (3, 0x8000 if MESA_VERSION == "26.2.5" else 0x4000), (6, 0xc000)):
        for gen, arch, stack_bytes in ((6, "a630", 4 << 20), (8, "a830,chip_id=0x44050001", 12 << 20)):
          with self.subTest(arch=arch, branchstack=branchstack):
            obj = SimpleNamespace(signature=(), name="k", lib=make_qcomcl_binary("k", branchstack), target=Target("QCOM", "QCOMCL", arch))
            data = QCOMProgramData("QCOM", obj)
            self.assertFalse(data.NIR)
            self.assertEqual(data.samplers, qcom_sampler_descriptor(gen) + ([0]*4 if gen == 6 else []))
            self.assertEqual((data.samp_cnt, data.tex_cnt, data.ibo_cnt, data.buf_offs), (2 if gen == 6 else 1, 1, 1, [16, 36]))
            self.assertEqual((data.const_ram_mode, data.constlen_units, data.stack_bytes), (mesa.CONSTLEN_256, 64 if gen == 8 else 256, stack_bytes))
            self.assertEqual(qreg.a6xx_sp_cs_cntl_0(branchstack=data.brnchstck), expected)

  @patch.object(mesa.dll, "_name", "<uninitialized>")
  def test_qcomcl_pm4_and_kernargs(self):
    from tinygrad.runtime.ops_qcom import QCOMProgramData, qcom_exec, qcom_image_descriptor, qcom_kernargs, qreg
    from tinygrad.renderer import TinyELF
    shape = (4, 16, 4)
    ibo_param, buf_param, tex_param = (UOp.param(i, dtypes.float, (size,), device="QCOM") for i, size in enumerate((256, 16, 256)))
    params = (ibo_param.replace(arg=replace(ibo_param.arg, image=shape[:2])), buf_param,
              tex_param.replace(arg=replace(tex_param.arg, image=shape[:2])),
              UOp.param(3, dtypes.uint32, (), addrspace=AddrSpace.ALU, name="n"))
    for gen, arch in ((6, "a630"), (8, "a830,chip_id=0x44050001")):
      target = Target("QCOM", "QCOMCL", arch)
      ibo, buf, tex = 0x100001000, 0x200002000, 0x300003000
      active = params if gen == 6 else tuple(p.replace(arg=replace(p.arg, slot=i)) for i,p in enumerate((buf_param, params[-1])))
      ast = UOp.sink(*active, arg=KernelInfo("k"))
      pinfo = ProgramInfo((2, 1, 1), (4, 1, 1), active, (0, 1, 2) if gen == 6 else (0,), (0,), (2,) if gen == 6 else (), target)
      lib = make_qcomcl_binary("k", 3, images=gen == 6)
      prg = UOp(Ops.PROGRAM, src=(ast, UOp(Ops.LINEAR), UOp(Ops.SOURCE, arg=""), UOp(Ops.BINARY, arg=lib)), arg=pinfo)
      call = prg.call(*(UOp.const(addr, dtypes.uint64) for addr in ((ibo, buf, tex) if gen == 6 else (buf,))), UOp.const(42, dtypes.uint32))
      with patch.object(Device, "renderer_for", return_value=object.__new__(QCOMCLRenderer)), patch.object(Device, "target_for", return_value=target):
        data = QCOMProgramData("QCOM", TinyELF.from_program(prg))
        kern = qcom_kernargs(("QCOM",), call, prg, data, gen)
        args = b"".join(u.arg if u.op is Ops.BINARY else int(u).to_bytes(u.dtype.itemsize, "little") for u in kern.src)
        self.assertEqual(struct.unpack_from("<Q", args, 16), (buf,))
        self.assertEqual(struct.unpack_from("<I", args, 36), (42,))
        if gen == 6:
          self.assertEqual(list(struct.unpack_from("<8I", args, data.samp_off)), data.samplers)
          for addr, off, storage in ((ibo, data.ibo_off, True), (tex, data.tex_off, False)):
            self.assertEqual(list(struct.unpack_from("<16I", args, off)), qcom_image_descriptor(gen, dtypes.float, shape, addr, storage))
        else:
          image_data = QCOMProgramData("QCOM", replace(TinyELF.from_program(prg), lib=make_qcomcl_binary("k", 3)))
          with self.assertRaisesRegex(RuntimeError, "image arguments"): qcom_kernargs(("QCOM",), call, prg, image_data, gen)
        blob, _ = encode_words(qcom_exec(("QCOM",), call, prg))
      pkts = decode_pm4(list(struct.unpack(f"<{len(blob)//4}I", blob)))
      regs = {reg + i: val for kind, reg, payload in pkts if kind == 4 for i, val in enumerate(payload)}
      self.assertEqual(regs[mesa.REG_A6XX_SP_MODE_CNTL], qreg.a6xx_sp_mode_cntl(isammode=mesa.ISAMMODE_CL))
      self.assertEqual(regs[mesa.REG_A6XX_TPL1_MODE_CNTL], qreg.a6xx_tpl1_mode_cntl(isammode=mesa.ISAMMODE_CL))
      self.assertIn((7, mesa.CP_RUN_OPENCL, [0]), pkts)
      self.assertFalse(any(kind == 7 and opcode == mesa.CP_EXEC_CS for kind, opcode, _ in pkts))
      ndrange = mesa.REG_A7XX_SP_CS_NDRANGE_0 if gen == 8 else mesa.REG_A6XX_SP_CS_NDRANGE_0
      self.assertEqual([regs[ndrange + i] for i in range(1, 7)], [8, 0, 1, 0, 1, 0])
      if gen == 8:
        self.assertEqual(regs[mesa.REG_A6XX_SP_CS_WIE_CNTL_0], 0x00ccc0cf)
        self.assertEqual(regs[mesa.REG_A6XX_SP_CS_CNTL_1], 0x04000141)
        self.assertEqual(regs[mesa.REG_A7XX_SP_CS_CONST_CONFIG], 0x140)
      self.assertEqual(regs[mesa.REG_A6XX_SP_CS_CNTL_0], qreg.a6xx_sp_cs_cntl_0(threadsize=mesa.THREAD64, fullregfootprint=4,
                                                                            halfregfootprint=2, branchstack=data.brnchstck))

  @patch.object(mesa.dll, "_name", "<uninitialized>")
  def test_qcom_validate_launch_and_program_data_gen8(self):
    from tinygrad.runtime.ops_qcom import QCOMProgramData, qcom_validate_launch
    qcom_validate_launch((4, 2, 1), (8, 8, 1))
    for gs, ls in [((0, 1, 1), (1, 1, 1)), ((1, 1, 1), (32, 33, 1)), ((0x10000, 1, 1), (0x10001, 1, 1)), ((1, 1, 1), (1025, 1, 1))]:
      with self.assertRaises(ValueError): qcom_validate_launch(gs, ls)
    gx = UOp.variable("gx", 1, 2**31, dtypes.uint32)
    with self.assertRaises(ValueError): qcom_validate_launch((gx, 1, 1), (2, 1, 1))

    ren = mock_ir3_renderer()
    sig = (("out", 0, dtypes.float, (16,)), ("in", 1, dtypes.float, (16,)))
    with patch.object(Device, "renderer_for", return_value=ren):
      lib = make_ir3_shader(constlen=200, pvtmem_size=600, pvtmem_per_wave=True, mergedregs=True, early_preamble=True,
                            instrlen=200, round_robin_mode=True).pack(b"\x02\x00\x00\x00", b"\x00" * 32)
      data = QCOMProgramData("QCOM", SimpleNamespace(signature=sig, name="k", lib=lib, target=Target("QCOM", "IR3", "a830,chip_id=0x44050001")))
      self.assertEqual(data.const_ram_mode, mesa.CONSTLEN_256)
      self.assertEqual(data.constlen_units, ceildiv(200, 4))
      self.assertEqual(data.pvtmem_size_per_item, 1024 >> 9)
      # QCTDD10982019 doubles per-SP pvtmem for 128-lane per-wave layout on first-gen A8xx (chip_id 0x4405xxxx).
      expected_sp = round_up(1024 * 4096, 0x1000) * 2
      self.assertEqual(data.pvtmem_size_total, expected_sp >> 12)
      self.assertEqual(data.hw_stack_offset, expected_sp >> 11)
      self.assertEqual(data.stack_bytes, expected_sp * 6)
      self.assertTrue(data.round_robin_mode and data.early_preamble and data.mergedregs)

      bad_shmem = make_ir3_shader(shared_size=(32 << 10) + 1).pack(b"", b"\x00" * 8)
      with self.assertRaisesRegex(RuntimeError, "shared-memory"):
        QCOMProgramData("QCOM", SimpleNamespace(signature=sig, name="k", lib=bad_shmem, target=Target("QCOM", "IR3", "a830,chip_id=0x44050001")))

      bad_sig = make_ir3_shader(writes=(99,)).pack(b"", b"\x00" * 8)
      with self.assertRaisesRegex(ValueError, "outside the program signature"):
        QCOMProgramData("QCOM", SimpleNamespace(signature=sig, name="k", lib=bad_sig, target=Target("QCOM", "IR3", "a830,chip_id=0x44050001")))

  @patch.object(mesa.dll, "_name", "<uninitialized>")
  def test_qcom_compute_queue_gen8_pm4_and_submit(self):
    from tinygrad.runtime.ops_qcom import qcom_compute_submit, qcom_exec, qcom_signal, qcom_timestamp, qreg
    ren = mock_ir3_renderer()
    target = Target("QCOM", "IR3", "a830,chip_id=0x44050001")
    lib_bytes = make_ir3_shader(buf_off=16, imm_off=64, wgsz=12, instrlen=150, round_robin_mode=True,
                                params=((0, 0, 8), (2, 8, 4), (1, 16, 8))).pack(b"\x2a\x00\x00\x00", b"\x00" * 16)
    p0 = UOp.param(0, dtypes.float, (16,), device="QCOM")
    p1 = UOp.param(1, dtypes.float, (16,), device="QCOM")
    v = UOp.param(2, dtypes.int32, (), addrspace=AddrSpace.ALU, name="n")
    gx = UOp.variable("gx", 1, 8, dtypes.int32)
    # Build real PROGRAM UOp from params so kernel_params/signature match TinyELF.from_program.
    ast = p0.index(UOp.const(0, dtypes.int)).store(p1.index(UOp.const(0, dtypes.int)).load() + v.cast(dtypes.float)).sink(arg=KernelInfo("qgen8"))
    pinfo = replace(ProgramInfo.from_sink(ast, target=target), global_size=(gx, 1, 1), local_size=(4, 6, 1))
    prg = UOp(Ops.PROGRAM, src=(ast, UOp(Ops.LINEAR), UOp(Ops.SOURCE, arg=""), UOp(Ops.BINARY, arg=lib_bytes)), arg=pinfo)
    call = prg.call(UOp.alloc((64,), dtypes.uint8, device="QCOM", name="b0"),
                    UOp.alloc((64,), dtypes.uint8, device="QCOM", name="b1"), gx)
    sig = UOp.extern((2,), dtypes.uint64, "QCOM", "timeline")

    with Context(DEV="QCOM:IR3:a830,chip_id=0x44050001"), patch.object(Device, "renderer_for", return_value=ren), \
         patch.object(Device, "target_for", return_value=target):
      stream = qcom_exec(("QCOM",), call, prg) + qcom_timestamp(("QCOM",), sig) + qcom_signal(("QCOM",), sig, UOp.const(7, dtypes.uint64))
      blob, patches = encode_words(stream)
      pkts = decode_pm4(list(struct.unpack(f"<{len(blob)//4}I", blob)))
      opcodes = [op for kind, op, _ in pkts if kind == 7]
      regs = {op + i: val for kind, op, p in pkts if kind == 4 for i, val in enumerate(p)}
      self.assertIn(mesa.CP_SET_MARKER, opcodes)
      self.assertIn(getattr(mesa, "DEBUG_LABEL", 63), [p[0] & 0xff for k, o, p in pkts if k == 7 and o == mesa.CP_EVENT_WRITE7])
      self.assertIn(mesa.CP_EXEC_CS, opcodes)
      self.assertIn(mesa.CACHE_FLUSH7, [p[0] & 0xff for k, o, p in pkts if k == 7 and o == mesa.CP_EVENT_WRITE7])
      self.assertIn(mesa.CACHE_FLUSH_TS, [p[0] & 0xff for k, o, p in pkts if k == 7 and o == mesa.CP_EVENT_WRITE7])
      self.assertIn(mesa.REG_A7XX_SP_CS_NDRANGE_0, regs)
      self.assertIn(mesa.REG_A7XX_SP_CS_NDRANGE_7, regs)
      self.assertTrue(regs[mesa.REG_A6XX_SP_CS_CNTL_0] & (1 << 22))
      # Symbolic gx creates runtime patches for CP_EXEC_CS_1 and NDRANGE_1/7.
      self.assertGreater(len(patches), 0)
      self.assertEqual(regs[mesa.REG_A7XX_SP_CS_WGE_CNTL],
                       qreg.a7xx_sp_cs_wge_cntl(linearlocalidregid=0xfc, threadsize=mesa.THREAD64,
                                                workgrouprastorderzfirsten=True, wgtilewidth=4, wgtileheight=1 + 16 // 2))
      # Verify both KGSL submit (writes last_ts) and MSM submit (no last_ts) encode cleanly via hcq2 make_submit.
      submit = make_submit(call, q=queue_param("QCOM", "COMPUTE:0"), deps=())
      sub_kgsl = qcom_compute_submit(submit)
      self.assertTrue(any(u.op is Ops.EXTERN and u.arg.name == "last_ts" for u in sub_kgsl.toposort()))
      with patch.object(Device, "target_for", return_value=Target("QCOM", "IR3", "a830,chip_id=0x44050001", interface="MSM")):
        sub_msm = qcom_compute_submit(submit)
        self.assertFalse(any(u.op is Ops.EXTERN and u.arg.name == "last_ts" for u in sub_msm.toposort()))

  def test_qcom_compute_queue_gen6_pm4(self):
    from tinygrad.runtime.ops_qcom import qcom_exec, qreg
    target = Target("QCOM", "IR3", "a630")
    p = UOp.param(0, dtypes.float, (16,), device="QCOM")
    ast = p.index(UOp.const(0, dtypes.int)).store(UOp.const(1.0, dtypes.float)).sink(arg=KernelInfo("qgen6"))
    pinfo = replace(ProgramInfo.from_sink(ast, target=target), global_size=(4, 1, 1), local_size=(4, 1, 1))
    lib = make_ir3_shader(arch="a630", params=()).pack(b"", bytes(128))
    prg = UOp(Ops.PROGRAM, src=(ast, UOp(Ops.LINEAR), UOp(Ops.SOURCE, arg=""), UOp(Ops.BINARY, arg=lib)), arg=pinfo)
    with patch.object(Device, "renderer_for", return_value=mock_ir3_renderer()), patch.object(Device, "target_for", return_value=target):
      blob, _ = encode_words(qcom_exec(("QCOM",), prg.call(UOp.alloc((64,), dtypes.uint8, device="QCOM", name="b0")), prg))
      pkts = decode_pm4(list(struct.unpack(f"<{len(blob)//4}I", blob)))
    self.assertIn((7, mesa.CP_SET_MARKER, [qreg.a6xx_cp_set_marker_0(mode=mesa.RM6_COMPUTE)]), pkts)
    self.assertIn((7, mesa.CP_EXEC_CS, [0, 4, 1, 1]), pkts)
    self.assertIn(mesa.REG_A6XX_SP_CS_NDRANGE_0, [r for k,r,_ in pkts if k == 4])
    self.assertIn(mesa.CP_EVENT_WRITE, [op for k,op,_ in pkts if k == 7])

  def test_kgsl_alloc_iocoherent_fallback_and_mmap_cleanup(self):
    from tinygrad.runtime.ops_qcom import KGSLIface
    iface = object.__new__(KGSLIface)
    iface.gen, iface.fd = 8, SimpleNamespace()
    alloc_calls, freed_ids = [], []
    def fake_alloc(fd, size, flags, mmapsize):
      alloc_calls.append(flags)
      # Reject IOCOHERENT on first call (kernel clears bit), grant on UNCACHED retry.
      granted = flags & ~kgsl.KGSL_MEMFLAGS_IOCOHERENT if len(alloc_calls) == 1 else flags
      return SimpleNamespace(id=len(alloc_calls), flags=granted, mmapsize=mmapsize)
    iface.fd.mmap = lambda *a: 0x100000
    with patch.object(kgsl, "IOCTL_KGSL_GPUOBJ_ALLOC", side_effect=fake_alloc), \
         patch.object(kgsl, "IOCTL_KGSL_GPUOBJ_FREE", side_effect=lambda fd, **kw: freed_ids.append(kw["id"])), \
         patch.object(ctypes, "memset"):
      st = iface.alloc(128, BufferSpec())
      self.assertEqual(st.meta[0].id, 2)
      self.assertEqual(freed_ids, [1])
      self.assertTrue(alloc_calls[0] & kgsl.KGSL_MEMFLAGS_IOCOHERENT)
      self.assertTrue((alloc_calls[1] & kgsl.KGSL_CACHEMODE_MASK) == (kgsl.KGSL_CACHEMODE_UNCACHED << kgsl.KGSL_CACHEMODE_SHIFT))

    # mmap failure must free the KGSL object immediately.
    freed_ids.clear()
    iface.fd.mmap = lambda *a: (_ for _ in ()).throw(OSError(errno.ENOMEM, "mmap failed"))
    with patch.object(kgsl, "IOCTL_KGSL_GPUOBJ_ALLOC", return_value=SimpleNamespace(id=99, flags=0, mmapsize=4096)), \
         patch.object(kgsl, "IOCTL_KGSL_GPUOBJ_FREE", side_effect=lambda fd, **kw: freed_ids.append(kw["id"])):
      with self.assertRaises(OSError): iface.alloc(128, BufferSpec(uncached=True))
      self.assertEqual(freed_ids, [99])

    # EFAULT fallback in map() is Gen6 only.
    with patch("tinygrad.runtime.ops_qcom.dcache_flush", return_value=lambda *a: None), \
         patch.object(kgsl, "IOCTL_KGSL_MAP_USER_MEM", side_effect=OSError(errno.EFAULT, "efault")):
      with self.assertRaisesRegex(RuntimeError, "Failed to map"): iface.map(0x2000, 128)
      iface.gen = 6
      self.assertEqual(iface.map(0x2000, 128).meta, (None, False))

  def test_qcom_allocator_and_gen8_wait_signal_retirement(self):
    from tinygrad.runtime.ops_qcom import QCOMAllocator, QCOMDevice, KGSLIface
    def fake_buf(data:bytes):
      raw = bytearray(data)
      return SimpleNamespace(_raw=raw, host=SimpleNamespace(view=lambda fmt='B': memoryview(raw).cast(fmt)))
    dev = object.__new__(QCOMDevice)
    dev.gen, dev.wait_timeout_ms, dev.can_recover = 8, 500, False
    dev.iface = object.__new__(KGSLIface)
    dev.iface.fd, dev.iface.ctx = SimpleNamespace(), 7
    dev._last_ts = fake_buf(struct.pack("<Q", (1 << 32) | 42))
    dev.timeline = fake_buf(struct.pack("<QQ", 5, 5))
    dev.error_state = fake_buf(bytes(8))
    dev._old_stacks = []
    sync_calls, waits = 0, []
    def fake_sync():
      nonlocal sync_calls
      sync_calls += 1
    dev.synchronize = fake_sync  # type: ignore[method-assign]
    alloc = QCOMAllocator(dev)
    cached_storage = BufferStorage(0x1000, (SimpleNamespace(id=1), True), None)
    alloc.cache[(64, None)].append((cached_storage, {}))
    self.assertIs(alloc.alloc(64), cached_storage)
    self.assertEqual(sync_calls, 1)

    # Restore real synchronize logic for _wait_signal test.
    del dev.synchronize
    def fake_wait(fd, context_id, timestamp, timeout):
      waits.append((context_id, timestamp, timeout))
      if len(waits) == 1: raise OSError(errno.EINTR, "interrupted")
      if len(waits) == 2: return 0
      raise OSError(errno.EDEADLK, "gpu fault")
    with patch.object(kgsl, "IOCTL_KGSL_DEVICE_WAITTIMESTAMP_CTXTID", side_effect=fake_wait):
      dev._wait_signal(dev.timeline.host.view(fmt="Q"), 5)
      self.assertEqual([(c, t) for c, t, _ in waits], [(7, 42), (7, 42)])
      with self.assertRaisesRegex(RuntimeError, "fault at timestamp 42"):
        dev._wait_signal(dev.timeline.host.view(fmt="Q"), 5)

  def test_expand_native_scope(self):
    from tinygrad.codegen import build_range_map, expand_native, expander
    from tinygrad.uop.ops import AxisType, graph_rewrite
    def expand(ast): return graph_rewrite(ast, expander, ctx=build_range_map(ast))
    p0 = UOp.param(0, dtypes.int, (2,))
    r0 = UOp.range(2, 0, AxisType.UPCAST)
    x = p0.index(r0).load()
    dot = UOp.native("dot_4x8packed_ss_int({0},{1})", dtype=dtypes.int, fmt=True)
    # 1D UPCAST inline fmt scalar intrinsic expands into 2 scalar calls.
    exp_ok = expand(dot.call(x, UOp.const(1, dtypes.int), inline=True).sink()).src[0]
    self.assertEqual((exp_ok.op, exp_ok.shape), (Ops.STACK, (2,)))
    # Singleton (1,) UPCAST reduction expands into a 1-lane STACK with a scalar CALL (fixes Ops.RESHAPE crash in adreno_pack_*).
    sm = UOp.native("sub_group_reduce_max({0})", dtype=dtypes.float, fmt=True)
    red1 = UOp.param(1, dtypes.float, (2,)).index(r0).load().reduce(r0, arg=(Ops.MAX, 0))
    exp_one = expand(sm.call(red1, inline=True).sink()).src[0]
    self.assertEqual((exp_one.op, exp_one.shape, exp_one.src[0].op, exp_one.src[0].shape), (Ops.STACK, (1,), Ops.CALL, ()))
    # Zero-sized shape stays untouched (no empty UOp.stack()).
    self.assertIsNone(expand_native({r0.arg: 0}, dot.call(UOp.param(2, dtypes.int, (0,)), UOp.const(1, dtypes.int), inline=True)))
    # Void, non-fmt, unshaped-arg, explicit non-scalar shape, and scalar-only calls stay untouched.
    untouched = [
      UOp.native("side({0})", dtype=dtypes.void, fmt=True).call(x, inline=True),
      UOp.native("ext({0})", dtype=dtypes.int, fmt=False).call(x, inline=True),
      dot.call(r0, UOp.sink(), inline=True),
      UOp.native("foo({0})", shape=(2,), dtype=dtypes.int, fmt=True).call(x, inline=True),
      dot.call(UOp.const(1, dtypes.int), UOp.const(2, dtypes.int), inline=True),
    ]
    for call in untouched:
      with self.subTest(call=call.body.arg.code):
        self.assertIs(expand(call.sink()).src[0].op, Ops.CALL)

  @unittest.skipUnless(MESA_VERSION == "26.2.5", "a830 requires Mesa 26.2.5")
  def test_adreno_pack_no_reshape(self):
    from tinygrad.codegen import full_rewrite_to_sink
    from tinygrad.llm.ops import _get_kernel
    try: ren = IR3Renderer(Target("QCOM", "IR3", "a830,QCOM_IMAGE_PITCH_ALIGNMENT=16,chip_id=0x44050001"))
    except OSError: self.skipTest("mesa unavailable")
    with Context(SPEC=2):
      for dt, k in (("f16", 512), ("f32", 512), ("f32", 2048)):
        with self.subTest(dt=dt, k=k):
          sink = full_rewrite_to_sink(_get_kernel(f"adreno_pack_{dt}", m=16, k=k), ren, optimize=False)
          self.assertFalse(any(u.op is Ops.RESHAPE for u in sink.toposort()))

  def test_ir3_ndot_and_subgroup_validation(self):
    from tinygrad.renderer.nir import _ndot_plan
    p0, pf, p16, ph = UOp.param(0, dtypes.int, (4,)), UOp.param(1, dtypes.float, (4,)), \
      UOp.param(2, dtypes.short, (4,)), UOp.param(3, dtypes.half, (4,))
    def idx(i): return UOp.const(i, dtypes.long)
    a, b, c, af = p0.index(idx(0)).load(), p0.index(idx(1)).load(), p0.index(idx(2)).load(), pf.index(idx(0)).load()
    dot = UOp.native("dot_4x8packed_ss_int({0},{1})", dtype=dtypes.int, fmt=True)
    sm = UOp.native("sub_group_reduce_max({0})", dtype=dtypes.float, fmt=True)
    d0, d1, d2 = dot.call(a, b, inline=True), dot.call(b, c, inline=True), dot.call(c, a, inline=True)
    def count_sdots(sink):
      uops = list(sink.toposort())
      chains, skip = _ndot_plan(uops)
      return sum(len(chains[u][0]) for u in uops if u in chains and u not in skip)
    self.assertEqual(count_sdots(UOp.sink(p0.index(idx(3)).store((d0 + d1) + d2))), 3)
    self.assertEqual(count_sdots(UOp.sink(p0.index(idx(3)).store(d0 + d0))), 1)
    self.assertEqual(count_sdots(UOp.sink(p0.index(idx(3)).store(d0), p0.index(idx(2)).store(d0 + d1))), 2)
    s0 = d0 + d1
    self.assertEqual(count_sdots(UOp.sink(p0.index(idx(3)).store(s0), p0.index(idx(2)).store(s0 + d2))), 3)
    try: ren = IR3Renderer(Target("QCOM", "IR3", "a630"))
    except OSError: self.skipTest("mesa unavailable")
    self.assertTrue(ren.render(list(UOp.sink(p0.index(idx(3)).store((d0 + d1) + d2)).toposort())))
    self.assertTrue(ren.render(list(UOp.sink(pf.index(idx(3)).store(sm.call(af, inline=True))).toposort())))
    bad = [
      dot.call(a, inline=True), dot.call(a, b, c, inline=True),
      UOp.native("dot_4x8packed_ss_int({0},{1})", dtype=dtypes.int, fmt=False).call(a, b, inline=True),
      dot.call(p16.index(idx(0)).load(), p16.index(idx(1)).load(), inline=True),
      dot.call(UOp.stack(a, a), UOp.stack(b, b), inline=True),
      UOp.native("sub_group_reduce_max({0})", dtype=dtypes.float, fmt=False).call(af, inline=True),
      sm.call(ph.index(idx(0)).load(), inline=True), sm.call(UOp.stack(af, af), inline=True), sm.call(a, inline=True),
    ]
    for expr in bad:
      dst = pf if expr.dtype == dtypes.float else p0
      with self.subTest(expr=expr.body.arg.code), self.assertRaisesRegex(RuntimeError, "failed to render Ops.CALL"):
        ren.render(list(UOp.sink(dst.index(idx(3)).store(expr)).toposort()))

  # although part of the QCOM runtime, this tests flushing the CPU's dcache
  @unittest.skipUnless(isinstance(Device["CPU"].renderer, ClangRenderer) and platform.machine().lower() in {"arm64", "aarch64"},
                       "dcache_flush's inline asm needs ClangRenderer, and runs on arm64")
  def test_dcache_flush(self):
    from tinygrad.runtime.ops_qcom import dcache_flush
    buf = (ctypes.c_uint8 * 64)()
    dcache_flush()(ctypes.addressof(buf), 0)

  @unittest.skipUnless(isinstance(Device["CPU"].renderer, ClangRenderer) and platform.machine().lower() in {"arm64", "aarch64"},
                       "dcache_flush's inline asm needs ClangRenderer, and runs on arm64")
  def test_dcache_flush_offset_fits(self):
    from tinygrad.runtime.ops_qcom import dcache_flush
    with patch("tinygrad.codegen.to_program", wraps=to_program) as spy: dcache_flush.__wrapped__()
    for u in to_program(*spy.call_args.args).toposort():  # n lines of 64 bytes can be past 2 GiB
      if u.op is Ops.INDEX: self.assertLessEqual(u.src[1].vmax, u.src[1].dtype.max)

if __name__ == '__main__':
  unittest.main()
