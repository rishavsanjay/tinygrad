import ctypes, struct, platform, pathlib, shutil, re
from tinygrad.renderer import Compiler
from tinygrad.helpers import DEBUG, system, fetch
from tinygrad.runtime.support.compiler_mesa import disas_adreno
# see https://github.com/sirhcm/tinydreno
from tinygrad.runtime.autogen import llvm_qcom

def _read_lib(lib, off) -> int: return struct.unpack("I", lib[off:off+4])[0]

# KGSL chip ID -> compiler GPU ID and number of SPs. A702 and A704 use the A6xx command stream.
QCOM_CHIPS = {
  0x07000200:(702, 1), 0x07002000:(702, 1), 0x07000400:(704, 1), 0x07010000:(710, 1), 0x43020000:(720, 2),
  0x43020100:(722, 2), 0x07030002:(725, 4), 0x07030001:(730, 4), 0x43030c00:(735, 3), 0x43030b00:(735, 3),
  0x43030e01:(735, 3), 0x07040000:(740, 6), 0x43050a01:(740, 6), 0x43050c01:(740, 6), 0x43050a00:(740, 6),
  0x43050b00:(740, 6), 0x43051401:(750, 6), 0x43051701:(753, 6),
  0x44010000:(810, 1), 0x44010200:(812, 1), 0x44030000:(825, 4), 0x44030a20:(829, 4), 0x44050000:(830, 6),
  0x44050001:(830, 6), 0x44050100:(831, 6), 0x44050a31:(840, 6), 0x44050a21:(840, 4),
  0x44070031:(800, 6), 0x44060030:(800, 6), 0x44060020:(800, 4), 0x44070041:(800, 8),
}

def qcom_chip(chip_id:int) -> tuple[int, int]|None:
  if chip_id >> 8 in (0x070002, 0x070020, 0x070400): chip_id &= ~0xff
  return QCOM_CHIPS.get(chip_id)

def qcom_gen(gpu_id:int) -> int: return 6 if gpu_id in (702, 704) else gpu_id // 100

def qcom_parse_arch(arch:str) -> tuple[int, int]:
  name, *opts = arch.split(",")
  if not re.fullmatch(r"a[0-9]{1,10}", name) or not 0 < (gpu_id := int(name[1:])) <= 0xffffffff:
    raise RuntimeError(f"Invalid QCOMCL arch {arch!r}")
  chip_id = None
  for opt in opts:
    if chip_id is None and (match := re.fullmatch(r"chip_id=(0x[0-9a-fA-F]+)", opt)): chip_id = int(match[1], 16)
    elif not re.fullmatch(r"(?:QCOM_)?IMAGE_PITCH_ALIGNMENT=[0-9]+", opt): raise RuntimeError(f"Invalid QCOMCL option {opt!r}")
  if chip_id is None: chip_id = {630: 0x06030001, 830: 0x44050001}.get(gpu_id, 0)
  if not 0 < chip_id <= 0xffffffff: raise RuntimeError(f"QCOMCL arch {arch!r} requires a valid chip_id")
  if gpu_id >= 700 and (not (chip:=qcom_chip(chip_id)) or chip[0] != gpu_id): raise RuntimeError(f"Unsupported QCOMCL arch {arch!r}")
  return gpu_id, chip_id

class QCOMCompiler(Compiler):
  def __init__(self, arch:str):
    self.arch = arch
    self.gpu_id, self.chip_id = qcom_parse_arch(arch)
    if platform.machine().lower() in {"aarch64", "arm64"}: self.llvm_inst = llvm_qcom.cl_compiler_create_llvm_instance()
    else:
      if self.gpu_id != 630: raise RuntimeError(f"QCOMCL arch {arch!r} requires an aarch64 host with a matching libllvm-qcom.so")
      # extract once into the download cache, all processes share the rootfs (extract=True)
      fs, root = fetch('https://git.tinygrad.win/tinygrad/images/releases/download/v2/qcomcl.tar.gz', extract=True), pathlib.Path(__file__).parents[3]
      self.compiler_process = self.server(f"{qemu} -cpu max,pauth=off -L {fs} {fs}/usr/bin/python3" if (qemu:=shutil.which("qemu-aarch64-static"))
                                          else (f"docker run --rm -i --platform linux/aarch64 -v {fs}/usr:/usr -v {root}:{root} "
                                                f"-e PYTHONPATH={root} -e QEMU_CPU=max,pauth=off gcr.io/distroless/static python3"), arch)
    super().__init__(f"compile_qcomcl_{'v3_' if qcom_gen(self.gpu_id) >= 7 else ''}{arch}")

  def __del__(self):
    if inst := getattr(self, "llvm_inst", None): llvm_qcom.cl_compiler_destroy_llvm_instance(inst)
    if proc := getattr(self, "compiler_process", None): proc.kill()

  def __reduce__(self): return QCOMCompiler, (self.arch,)

  def checked(self, handle):
    if not handle or (data:=(hc.executable if (hc:=handle.contents).type == llvm_qcom.CL_HANDLE_LINKED else hc.compiled).contents).error_code != 0:
      llvm_qcom.cl_compiler_destroy_llvm_instance(self.llvm_inst)
      self.llvm_inst = llvm_qcom.cl_compiler_create_llvm_instance()
      raise RuntimeError("QCOM Compilation Error" + ("" if not handle else f": {ctypes.string_at(data.build_log).decode()}"))
    return handle

  def compile(self, src) -> bytes:
    if getattr(self, "compiler_process", None) is not None: return self.compile_server(src, self.compiler_process)
    opts = b"-qcom-disable-promote-pointer-to-texture -cl-std=CL2.0" if qcom_gen(self.gpu_id) >= 7 else b""
    ch = self.checked(llvm_qcom.cl_compiler_compile_source(self.llvm_inst, self.chip_id, llvm_qcom.CL_MODE_64BIT, opts, 0, 0, 0, src.encode(),
                                                           0, llvm_qcom.CL_SRC_STR, None))
    if DEBUG >= 8: print(system("llvm-dis", input=ctypes.string_at((comp:=ch.contents.compiled.contents).llvm_bitcode, comp.llvm_bitcode_size)))
    lh = self.checked(llvm_qcom.cl_compiler_link_program(self.llvm_inst, self.chip_id, llvm_qcom.CL_MODE_64BIT, b"", 1, ch))
    llvm_qcom.cl_compiler_handle_create_binary(lh, ctypes.byref(ptr:=ctypes.c_void_p()), ctypes.byref(sz:=ctypes.c_size_t()))
    for h in [ch, lh]: llvm_qcom.cl_compiler_free_handle(h)
    ret = ctypes.string_at(ptr, sz.value)
    llvm_qcom.cl_compiler_free_assembly(ptr)
    return ret

  def disassemble(self, lib: bytes): disas_adreno(lib[(ofs:=_read_lib(lib, 0xc0)):ofs+_read_lib(lib, 0x100)], gpu_id=self.gpu_id)

