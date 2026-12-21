from __future__ import annotations
import os, ctypes, functools, mmap, struct, array, math, select, contextlib, time, errno
from dataclasses import dataclass
from typing import Any, cast
from tinygrad.device import Compiled, BufferStorage, BufferSpec, Buffer, Device, Allocator
from tinygrad.renderer import TinyELF
from tinygrad.codegen.hcq2 import QueueRenderer, assemble, host_of, ccall, cstruct, patch, layout_args, pack_args, make_program
from tinygrad.codegen.hcq2 import get_call_kernel_args, unwrap_lane
from tinygrad.runtime.support.memory import MMIOInterface, TLSFAllocator
from tinygrad.runtime.support.system import FileIOInterface, System
from tinygrad.runtime.autogen import kgsl, msm_drm, mesa, libc
from tinygrad.runtime.support.compiler_qcom import qcom_chip, qcom_gen
from tinygrad.runtime.support.mesa_abi import MESA_VERSION
from tinygrad.renderer.cstyle import QCOMCLRenderer
from tinygrad.renderer.nir import IR3Renderer
from tinygrad.helpers import getenv, mv_address, round_up, unwrap, ceildiv, prod, is_image_shape, next_power2, flatten
from tinygrad.helpers import to_name, PROFILE, IMAGE, Target, data64_le
from tinygrad.dtype import dtypes, DType, AddrSpace
from tinygrad.uop.ops import sint, Ops, UOp, UPat, PatternMatcher, KernelInfo, uopfunc
if getenv("IOCTL"): import extra.qcom_gpu_driver.opencl_ioctl  # noqa: F401  # pylint: disable=unused-import

BUFTYPE_BUF, BUFTYPE_TEX, BUFTYPE_IBO = 0, 1, 2

@functools.cache
def dcache_flush():
  from tinygrad.codegen import to_program
  buf, n = UOp.param(0, dtypes.uint8, 1), UOp.param(1, dtypes.int, shape=(), name="n", addrspace=AddrSpace.ALU)
  i = UOp.range(n, 0)
  flush = UOp.native('__asm__ volatile("dc cvac, %0" :: "r"({0}) : "memory");', fmt=True).call(buf.index(i * 64))
  sink = UOp.sink(buf.after(flush.end(i)).after(UOp.native('__asm__ volatile("dsb sy" ::: "memory");', fmt=True).call()),
                  arg=KernelInfo(name="dcache_flush", opts_to_apply=()))
  prg = to_program(sink, Device["CPU"].renderer)
  return Device["CPU"].runtime(TinyELF.from_program(prg))

#Parse C-style defines: <regname>_<field_x>__SHIFT and <regname>_<field_y>__MASK from the adreno module into the following format:
# qreg.<regname>(<field_x>=..., <field_y>=..., ..., <field_n>=...)
def _qreg_exec(__reg, __val=0, **kwargs):
  for k, v in kwargs.items():
    reg_name = f"{__reg[4:]}_{k.removeprefix('_').upper()}"
    if type(v) is bool: __val |= getattr(mesa, reg_name) if v else 0
    else: __val |= (_u32(v) if isinstance(v, UOp) else v) << getattr(mesa, f'{reg_name}__SHIFT')
  return _u32(__val) if isinstance(__val, UOp) else __val
qreg: Any = type("QREG", (object,), {name[4:].lower().replace('tex_const', 'tex_memobj'): functools.partial(_qreg_exec, name)
                                  for name in mesa.__dict__.keys() if name[:4] == 'REG_'})

def ctz(v): return (v & -v).bit_length() - 1

def _u32(v:Any) -> Any: return v.cast(dtypes.uint32) if isinstance(v, UOp) else (v & 0xffffffff)

def _const_int(x:Any) -> int|None:
  while isinstance(x, UOp) and x.op is Ops.CAST: x = x.src[0]
  if isinstance(x, UOp) and x.op is Ops.CONST and isinstance(x.arg, int): return x.arg
  return x if isinstance(x, int) else None

def _unwrap_view(a:UOp) -> tuple[UOp, int]:
  base, _, off = unwrap_lane(a)
  return base, off

@dataclass(frozen=True)
class QCOMImageLayout:
  height:int
  width:int
  row_pitch:int
  array_pitch:int
  pitch_alignment:int
  @property
  def pitchalign(self): return ctz(self.pitch_alignment) - 6
  @property
  def size(self): return self.array_pitch

def qcom_image_layout(dtype:DType, shape:tuple[int, ...], row_pitch:int|None=None) -> QCOMImageLayout:
  if dtype not in (dtypes.half, dtypes.float): raise ValueError(f"unsupported QCOM image dtype {dtype}")
  if not is_image_shape(shape): raise ValueError(f"QCOM images require HxWx4 shape, got {shape}")
  height, width, _ = shape
  if not (0 < height <= 0x7fff and 0 < width <= 0x7fff): raise ValueError(f"QCOM image dimensions out of range: {shape}")
  pitch_alignment = 16 * 4 * dtype.itemsize
  if row_pitch is None: row_pitch = round_up(width * 4 * dtype.itemsize, pitch_alignment)
  if row_pitch < width * 4 * dtype.itemsize or row_pitch % pitch_alignment:
    raise ValueError(f"invalid QCOM image row pitch {row_pitch} for {shape} {dtype}; alignment is {pitch_alignment}")
  return QCOMImageLayout(height, width, row_pitch, round_up(row_pitch * round_up(height, 4), 0x1000), pitch_alignment)

def qcom_image_descriptor(gen:int, dtype:DType, shape:tuple[int, ...], addr, storage:bool=False, row_pitch:int|None=None) -> list:
  layout = qcom_image_layout(dtype, shape, row_pitch)
  if (val:=_const_int(addr)) is not None and val & (0x3f if gen == 8 else 0x1f): raise ValueError(f"unaligned QCOM image address {val:#x}")
  fmt = mesa.FMT6_32_32_32_32_FLOAT if dtype == dtypes.float else mesa.FMT6_16_16_16_16_FLOAT
  if gen in (6, 7):
    desc = [(fmt << 22) if storage else 0x8 | (1 << 7) | (2 << 10) | (3 << 13) | (fmt << 22),
            layout.width | (layout.height << 15), layout.pitchalign | (layout.row_pitch << 7) | (mesa.A6XX_TEX_2D << 29),
            0, *(_u32(w) for w in data64_le(addr)), 0x40000000, 13]
    return desc + [0] * (16 - len(desc))
  if gen != 8: raise ValueError(f"unsupported QCOM image descriptor generation {gen}")
  if layout.row_pitch * 8 >= 1 << 24: raise ValueError(f"QCOM image row pitch is too large: {layout.row_pitch}")
  desc = [_u32(addr & 0xffffffc0), _u32(((addr >> 32) & 0x1ffff) | (mesa.A6XX_TEX_2D << 17) | (1 << 20)),
          layout.width | (layout.height << 15), fmt | (3 << 10) | (4 << 13) | (5 << 16) | (6 << 19), 0, 0,
          layout.row_pitch * 8 | (layout.pitchalign << 24), (layout.array_pitch >> 12) & 0x7fffff]
  return desc + [0] * (16 - len(desc))

def qcom_sampler_descriptor(gen:int) -> list[int]:
  clamp = mesa.A6XX_TEX_CLAMP_TO_BORDER
  if gen in (6, 7):
    return [qreg.a6xx_tex_samp_0(wrap_s=clamp, wrap_t=clamp, wrap_r=clamp),
            qreg.a6xx_tex_samp_1(unnorm_coords=True, cubemapseamlessfiltoff=True), 0, 0]
  if gen == 8:
    return [(clamp << 6) | (clamp << 9) | (clamp << 12), 1 << 31, 1, 0]
  raise ValueError(f"unsupported QCOM sampler descriptor generation {gen}")

def qcom_validate_image_counts(sampled:int, total:int):
  if sampled < 0 or total < 0 or sampled > min(total, 31) or total > 32:
    raise RuntimeError(f"Too many images for QCOM dispatch: sampled={sampled}, total={total}")

def qcom_last_local_size(global_size, local_size) -> tuple[Any, Any, Any]:
  return ((global_size[0] - 1) % local_size[0] + 1, (global_size[1] - 1) % local_size[1] + 1, (global_size[2] - 1) % local_size[2] + 1)

def qcom_validate_launch(global_size, local_size):
  def bound(x, upper): return (x.vmax if upper else x.vmin) if isinstance(x, UOp) else x
  for upper in (False, True):
    gs, ls = tuple(bound(g, upper) for g in global_size), tuple(bound(l, upper) for l in local_size)
    if len(gs) != 3 or len(ls) != 3 or any(type(l) is not int or not 0 < l <= 1024 for l in ls) or prod(ls) > 1024 or any(
        not isinstance(g, (int, float)) or not 0 < g <= 0xffffffff or not 0 < g*l <= 0xffffffff or int(g*l) != g*l for g,l in zip(gs, ls)):
      raise ValueError(f"Invalid QCOM launch {global_size=} {local_size=}; limit 1024 threads and 32-bit extents")

def _qcom_parse_chip(gpu_id:int, chip_id:int) -> tuple[int, int, int, Any]:
  if not chip_id: chip_id = {630: 0x06030001, 830: 0x44050001}.get(gpu_id, 0)
  if chip:=qcom_chip(chip_id): gpu_id = chip[0]
  elif not gpu_id and (major:=chip_id >> 24) < 0x10:
    gpu_id = major * 100 + ((chip_id >> 16) & 0xff) * 10 + ((chip_id >> 8) & 0xff)
  if qcom_gen(gpu_id) == 6: return 6, gpu_id, chip_id, None
  dev_id = mesa.struct_fd_dev_id(gpu_id, chip_id)
  if getattr(mesa.dll, "_name", None) and mesa.dll._name != "<uninitialized>":
    try: raw_dev_info = mesa.fd_dev_info_raw(dev_id)
    except AttributeError as e: raise RuntimeError(f"tinymesa required or device unsupported: chip_id={chip_id:#x} gpu_id={gpu_id}") from e
    if raw_dev_info and raw_dev_info.contents.chip:
      gpu_id = dev_id.gpu_id or (830 if (chip_id & 0xffff0000) == 0x44050000 else raw_dev_info.contents.chip * 100)
      return raw_dev_info.contents.chip, gpu_id, chip_id, mesa.fd_dev_info(dev_id)
  if chip is None:
    raise RuntimeError(f"tinymesa required or device unsupported: chip_id={chip_id:#x} gpu_id={gpu_id}")
  return qcom_gen(gpu_id), gpu_id, chip_id, None

def qcom_target_info(target:Target) -> tuple[int, int, int, int, int, int, int, bool]:
  arch_name, *opts = (target.arch or "a630").split(',')
  gpu_id = int(arch_name[1:]) if arch_name.startswith('a') and arch_name[1:].isdigit() else 630
  chip_id = int(next((x.split('=', 1)[1] for x in opts if x.startswith('chip_id=')), '0'), 0)
  gen, gpu_id, chip_id, dev_info = _qcom_parse_chip(gpu_id, chip_id)
  if gen not in (6, 7, 8): raise RuntimeError(f"Unsupported GPU arch={target.arch!r}")
  if dev_info is not None:
    di = dev_info.contents if hasattr(dev_info, "contents") else dev_info
    props = di.props if hasattr(di, "props") else di.a6xx
    dbl_pvt = bool(getattr(getattr(di, "quirks", None), "QCTDD10982019_double_pvtmem_size", (chip_id & 0xffff0000) in (0x44010000, 0x44050000)))
    return gen, gpu_id, chip_id, di.fibers_per_sp, di.num_sp_cores, props.instr_cache_size, di.cs_shared_mem_size, dbl_pvt
  if gen == 6: return gen, gpu_id, chip_id, 256, 2, 128, 32768, False
  # Without tinymesa, fall back to A830 geometry (4096 fibers/SP, 127 icache) with chip-specific SP count.
  dbl_pvt = gen == 8 and (chip_id & 0xffff0000) in (0x44010000, 0x44050000)
  return gen, gpu_id, chip_id, 4096, unwrap(qcom_chip(chip_id))[1], 127, 32768, dbl_pvt

def parity(val: int):
  for i in range(4,1,-1): val ^= val >> (1 << i)
  return (~0x6996 >> (val & 0xf)) & 1

def pkt7_hdr(opcode: int, cnt: int): return mesa.CP_TYPE7_PKT | cnt & 0x3FFF | parity(cnt) << 15 | (opcode & 0x7F) << 16 | parity(opcode) << 23

def pkt4_hdr(reg: int, cnt: int): return mesa.CP_TYPE4_PKT | cnt & 0x7F | parity(cnt) << 7 | (reg & 0x3FFFF) << 8 | parity(reg) << 27

def _read_lib(lib, off) -> int: return struct.unpack("I", lib[off:off+4])[0]

@uopfunc
def qcom_submit(req:UOp, ret:UOp, fd:UOp, ioctl:functools.partial, last_ts:UOp|None=None, ts_off:int=0) -> UOp:
  idir, base, nr, struct_t = ioctl.args
  ioctl_cmd = (idir << 30) | (ctypes.sizeof(struct_t) << 16) | (base << 8) | nr
  rc = ccall(libc.dll.ioctl, fd, UOp.const(ioctl_cmd, dtypes.uint32), req.index(0))
  stores = [ret.index(0).store(rc)]
  if last_ts is not None:
    ts = req.after(stores[0]).bitcast(dtypes.uint32).index(ts_off // 4).load()
    stores.append(last_ts.index(0).store(rc.eq(0).where(ts.cast(dtypes.uint64) | UOp.const(1 << 32, dtypes.uint64), last_ts.index(0).load())))
  return UOp.group(*stores).sink()

def pkt7(op:int, *vals) -> list[sint]: return [pkt7_hdr(op, sum(x.dtype.itemsize // 4 if isinstance(x, UOp) else 1 for x in vals)), *vals]

def pkt4(reg:int, *vals) -> list[sint]: return [pkt4_hdr(reg, sum(x.dtype.itemsize // 4 if isinstance(x, UOp) else 1 for x in vals)), *vals]

def qcom_cache_flush(devs:tuple[str, ...], gen:int|None=None, write_back=True, invalidate=False, sync=True, memsync=False) -> list[sint]:
  if gen is None: gen = qcom_target_info(Device.target_for(devs[0]))[0]
  pkts: list[sint] = []
  if gen == 6:
    if write_back: # dirty cache write-back, into the device's dummy buffer
      pkts += pkt7(mesa.CP_EVENT_WRITE, mesa.CACHE_FLUSH_TS, UOp.extern((0x1000,), dtypes.uint8, devs[0], "dummy").getaddr(devs), 0)
    if invalidate: pkts += pkt7(mesa.CP_EVENT_WRITE, mesa.CACHE_INVALIDATE)
  else:
    if write_back: pkts += pkt7(mesa.CP_EVENT_WRITE7, qreg.cp_event_write7_0(event=mesa.CACHE_FLUSH7))
    if invalidate: pkts += pkt7(mesa.CP_EVENT_WRITE7, qreg.cp_event_write7_0(event=mesa.CACHE_INVALIDATE7))
  if memsync: pkts += pkt7(mesa.CP_WAIT_MEM_WRITES)
  if sync: pkts += pkt7(mesa.CP_WAIT_FOR_IDLE)
  return pkts

def qcom_signal(ctx:tuple[str, ...], sig:UOp, val:UOp) -> list[sint]:
  gen = qcom_target_info(Device.target_for(ctx[0]))[0]
  pkts = pkt7(mesa.CP_WAIT_FOR_IDLE)
  if gen == 6:
    pkts += pkt7(mesa.CP_EVENT_WRITE, qreg.cp_event_write_0(event=mesa.CACHE_FLUSH_TS), sig.getaddr(ctx), val.cast(dtypes.uint32))
    return pkts + qcom_cache_flush(ctx, gen, write_back=True, invalidate=False, sync=False, memsync=False)
  return pkts + pkt7(mesa.CP_EVENT_WRITE7, qreg.cp_event_write7_0(event=mesa.CACHE_FLUSH_TS, write_src=mesa.EV_WRITE_USER_32B,
                                                                 write_dst=mesa.EV_DST_RAM, write_enabled=True),
                     sig.getaddr(ctx), val.cast(dtypes.uint32))

def qcom_timestamp(ctx:tuple[str, ...], sig:UOp) -> list[sint]:
  gen = qcom_target_info(Device.target_for(ctx[0]))[0]
  reg = getattr(mesa, "REG_A8XX_CP_ALWAYS_ON_COUNTER", 0x8e7) if gen == 8 else mesa.REG_A6XX_CP_ALWAYS_ON_COUNTER
  return pkt7(mesa.CP_WAIT_FOR_IDLE) + pkt7(mesa.CP_REG_TO_MEM, qreg.cp_reg_to_mem_0(reg=reg, cnt=2, _64b=True),
                                             sig.getaddr(ctx) + UOp.const(8, dtypes.uint64))

def qcom_kernargs(devs:tuple[str, ...], call:UOp, prg:UOp, data:QCOMProgramData, gen:int|None=None) -> UOp:
  if gen is None: gen = qcom_target_info(Device.target_for(devs[0]))[0]
  kargs = list(zip(prg.kernel_params, get_call_kernel_args(call, prg, devs)))
  images = [(p.dtype, p._shape, a) for p, a in kargs if is_image_shape(p._shape)]
  if gen >= 7:
    if data.NIR:
      if len(images) != data.ibo_cnt or any(not 0 <= i < len(images) for i in data.tex_to_image):
        raise RuntimeError(f"IR3 image count mismatch: signature has {len(images)}, compiler requires {data.ibo_cnt}")
      ibos, texs = images, [images[i] for i in data.tex_to_image]
    else:
      ibos, texs = [], []
      if [p.arg.slot for p,_ in kargs if is_image_shape(p._shape)] != [slot for slot,_,_ in data.bindless]:
        raise RuntimeError("QCOMCL image arguments do not match the compiler signature")
    call_args = [call.src[1 + p.arg.slot] for p, _ in kargs]
    img_args = [_unwrap_view(a) for (p, _), a in zip(kargs, call_args) if is_image_shape(p._shape)]
    for base, off in img_args:
      off += _const_int(base) or 0
      if off & (0x3f if gen == 8 else 0x1f): raise ValueError(f"unaligned QCOM image offset {off:#x}")
    img_sizes = [a.max_numel() * a.dtype.itemsize for (p, _), a in zip(kargs, call_args) if is_image_shape(p._shape)]
    for idx in data.tex_to_image:
      s_buf, s_off = img_args[idx]
      for wslot in (data.write_slots if data.NIR else prg.arg.outs):
        w_arg = call_args[wslot] if data.NIR else call.src[1 + wslot]
        w_buf, w_off = _unwrap_view(w_arg)
        w_sz = w_arg.max_numel() * w_arg.dtype.itemsize
        if s_buf is w_buf and s_off < w_off + w_sz and w_off < s_off + img_sizes[idx]:
          raise ValueError("QCOM sampled image aliases a writable argument; use buffer lowering")
  else:
    ibos = images[:data.ibo_cnt]
    texs = [images[data.ibo_cnt + i] for i in data.tex_to_image]

  args = [(off, UOp.const(val, dtypes.uint32 if sz == 4 else dtypes.uint16)) for val,off,sz in data.consts_info]
  args += layout_args(data.samplers, data.samp_off)
  ubos = [a for p, a in kargs if not is_image_shape(p._shape)]
  if data.NIR:
    for slot, offset, size in data.param_layout:
      p, val_uop = kargs[slot]
      expected_size = p.dtype.itemsize if p.addrspace is AddrSpace.ALU else 8
      if size != expected_size: raise ValueError(f"IR3 argument {slot} width mismatch: {size} != {expected_size}")
      args.append((data.buf_off + offset, val_uop))
    if gen == 6 and not data.param_layout: args += layout_args(ubos, data.buf_off)
    if data.wgsz != 0xfc: args += layout_args([_u32(x) for x in prg.arg.launch_dims(call)[1]], data.wgsz * 4)
  else:
    if gen >= 7 and len(ubos) != len(data.buf_offs): raise RuntimeError("QCOMCL argument count mismatch")
    args += list(zip(data.buf_offs, ubos))

  def _tex(b, ibo=False):
    imgdt, shape, addr = b
    if gen >= 7: return qcom_image_descriptor(gen, imgdt, shape, addr, storage=ibo, row_pitch=shape[1]*4*imgdt.itemsize)
    pitch = shape[1] * 4 * imgdt.itemsize
    fmt = mesa.FMT6_32_32_32_32_FLOAT if imgdt.itemsize == 4 else mesa.FMT6_16_16_16_16_FLOAT
    return [qreg.a6xx_tex_memobj_0(fmt=fmt) if ibo else qreg.a6xx_tex_memobj_0(0x8, swiz_x=0, swiz_y=1, swiz_z=2, swiz_w=3, fmt=fmt),
            qreg.a6xx_tex_memobj_1(width=shape[1], height=shape[0]),
            qreg.a6xx_tex_memobj_2(type=mesa.A6XX_TEX_2D, pitch=pitch, pitchalign=ctz(pitch)-6), 0, addr,
            qreg.a6xx_tex_memobj_6(plane_pitch=0x400000), qreg.a6xx_tex_memobj_7(13), 0, 0, 0, 0, 0, 0, 0, 0]
  for img, (_, index, typ) in zip(images, data.bindless):
    args += layout_args(_tex(img, typ == BUFTYPE_IBO), data.samp_off + index * 64)
  args += layout_args(flatten(map(_tex, texs)), data.tex_off) + layout_args(flatten(map(functools.partial(_tex, ibo=True), ibos)), data.ibo_off)
  return UOp(Ops.LINEAR, src=tuple(pack_args(args, data.kernargs_alloc_size)), arg="kernargs")

def qcom_exec(ctx:tuple[str, ...], call:UOp, prg:UOp) -> list[sint]:
  pkts, (data, lib) = list[sint](), qcom_build_program(prg, ctx)
  chip = qcom_target_info(Device.target_for(ctx[0]))
  gen, icache_size = chip[0], chip[5]
  global_size, local_size = prg.arg.launch_dims(call)
  if gen >= 7: qcom_validate_launch(global_size, local_size)
  else:
    if data.max_threads < prod(local_size): raise RuntimeError("Too many resources requested for launch")
    if any(g*l>mx for g,l,mx in zip(global_size, local_size, [65536, 65536, 65536])) and any(l>mx for l,mx in zip(local_size, [1024, 1024, 1024])):
      raise RuntimeError(f"Invalid global/local dims {global_size=}, {local_size=}")

  def cast_int(x, ceil=False): return (math.ceil(x) if ceil else int(x)) if isinstance(x, float) else x
  global_size_mp = [cast_int(g*l) for g,l in zip(global_size, local_size)]
  group_counts = tuple(cast_int(g, ceil=True) for g in global_size) if gen >= 7 else ()

  args_addr, lib_addr = qcom_kernargs(ctx, call, prg, data, gen).getaddr(ctx), lib.getaddr(ctx)
  stack_addr = UOp.extern((data.stack_bytes,), dtypes.uint8, ctx[0], "stack").getaddr(ctx)
  isammode = mesa.ISAMMODE_GL if data.NIR else mesa.ISAMMODE_CL

  if gen == 6:
    pkts += pkt7(mesa.CP_SET_MARKER, qreg.a6xx_cp_set_marker_0(mode=mesa.RM6_COMPUTE))
    pkts += pkt4(mesa.REG_A6XX_SP_UPDATE_CNTL, qreg.a6xx_sp_update_cntl(cs_state=True, cs_uav=True))
    pkts += pkt4(mesa.REG_A6XX_SP_UPDATE_CNTL, 0x0)
    pkts += pkt4(mesa.REG_A6XX_SP_CS_TSIZE, qreg.a6xx_sp_cs_tsize(0x80))
    pkts += pkt4(mesa.REG_A6XX_SP_CS_USIZE, qreg.a6xx_sp_cs_usize(0x40))
    pkts += pkt4(mesa.REG_A6XX_SP_MODE_CNTL, qreg.a6xx_sp_mode_cntl(isammode=isammode, constant_demotion_enable=data.NIR))
    pkts += pkt4(mesa.REG_A6XX_SP_PERFCTR_SHADER_MASK, qreg.a6xx_sp_perfctr_shader_mask(cs=True))
    pkts += pkt4(mesa.REG_A6XX_TPL1_MODE_CNTL, qreg.a6xx_tpl1_mode_cntl(isammode=isammode))
    pkts += pkt4(mesa.REG_A6XX_TPL1_DBG_ECO_CNTL, 0)
  else:
    mk_fn = getattr(qreg, "a8xx_cp_set_marker_0", qreg.a6xx_cp_set_marker_0) if gen == 8 else qreg.a6xx_cp_set_marker_0
    up_fn = getattr(qreg, "a8xx_sp_update_cntl", qreg.a7xx_sp_update_cntl) if gen == 8 else qreg.a7xx_sp_update_cntl
    pkts += pkt7(mesa.CP_SET_MARKER, mk_fn(mode=mesa.RM6_COMPUTE))
    pkts += pkt4(mesa.REG_A7XX_SP_UPDATE_CNTL, up_fn(vs_state=True, hs_state=True, ds_state=True, gs_state=True, fs_state=True, cs_state=True))
    pkts += pkt4(mesa.REG_A7XX_SP_UPDATE_CNTL, 0)
    pkts += pkt4(mesa.REG_A6XX_SP_MODE_CNTL, qreg.a6xx_sp_mode_cntl(isammode=isammode, constant_demotion_enable=data.NIR))
    if not data.NIR: pkts += pkt4(mesa.REG_A6XX_TPL1_MODE_CNTL, qreg.a6xx_tpl1_mode_cntl(isammode=isammode))
  pkts += pkt7(mesa.CP_WAIT_FOR_IDLE)

  if gen >= 7 and data.instrlen > icache_size:
    pkts += pkt4(mesa.REG_A6XX_SP_PS_INSTR_SIZE, qreg.a6xx_sp_ps_instr_size(data.instrlen))
    pkts += pkt7(mesa.CP_EVENT_WRITE7, qreg.cp_event_write7_0(event=getattr(mesa, "DEBUG_LABEL", 63)))

  if gen == 6:
    pkts += pkt4(mesa.REG_A6XX_SP_CS_NDRANGE_0,
             qreg.a6xx_sp_cs_ndrange_0(kerneldim=3, localsizex=local_size[0] - 1, localsizey=local_size[1] - 1, localsizez=local_size[2] - 1),
             global_size_mp[0], 0, global_size_mp[1], 0, global_size_mp[2], 0, 0xccc0cf, 0xfc | qreg.a6xx_sp_cs_wge_cntl(threadsize=mesa.THREAD64),
             cast_int(global_size[0], ceil=True), cast_int(global_size[1], ceil=True), cast_int(global_size[2], ceil=True))
    cs_cntl_0 = qreg.a6xx_sp_cs_cntl_0(threadsize=mesa.THREAD64, halfregfootprint=data.hregs,
                                       fullregfootprint=data.fregs, branchstack=data.brnchstck)
    pvt_mem_size_reg = qreg.a6xx_sp_cs_pvt_mem_size(totalpvtmemsize=data.pvtmem_size_total)
  else:
    last_local_size = qcom_last_local_size(global_size_mp, local_size)
    if isinstance(local_y:=local_size[1], int): tile_height:Any = 1 + 16 // math.gcd(local_y, 8)
    else: tile_height = _u32((local_y % 8).ne(0).where((local_y % 4).ne(0).where((local_y % 2).ne(0).where(17, 9), 5), 3))
    pkts += pkt4(mesa.REG_A7XX_SP_CS_NDRANGE_0,
             qreg.a7xx_sp_cs_ndrange_0(kerneldim=3, localsizex=local_size[0] - 1, localsizey=local_size[1] - 1, localsizez=local_size[2] - 1),
             _u32(global_size_mp[0]), 0, _u32(global_size_mp[1]), 0, _u32(global_size_mp[2]), 0)
    pkts += pkt4(mesa.REG_A7XX_SP_CS_WGE_CNTL,
             qreg.a7xx_sp_cs_wge_cntl(linearlocalidregid=0xfc, threadsize=data.threadsize,
                                      workgrouprastorderzfirsten=True, wgtilewidth=4, wgtileheight=tile_height))
    pkts += pkt4(mesa.REG_A7XX_SP_CS_KERNEL_GROUP_X, *(_u32(g) for g in group_counts))
    pkts += pkt4(mesa.REG_A7XX_SP_CS_NDRANGE_7,
             qreg.a7xx_sp_cs_ndrange_7(localsizex=last_local_size[0] - 1, localsizey=last_local_size[1] - 1, localsizez=last_local_size[2] - 1))
    rr_kw = {'computerrmodeen' if hasattr(mesa, "A6XX_SP_CS_CNTL_0_COMPUTERRMODEEN") else 'unk22': True} if data.round_robin_mode else {}
    cs_cntl_0 = qreg.a6xx_sp_cs_cntl_0(threadsize=data.threadsize, halfregfootprint=data.hregs, fullregfootprint=data.fregs,
                                       branchstack=data.brnchstck, earlypreamble=data.early_preamble, mergedregs=data.mergedregs, **rr_kw)
    pvt_mem_size_reg = qreg.a6xx_sp_cs_pvt_mem_size(totalpvtmemsize=data.pvtmem_size_total, perwavememlayout=data.pvtmem_per_wave)

  # The A8xx OpenCL compiler uses the alternate local-memory encoding and enables shared access with bit 8.
  cl_lmem = (getattr(mesa, "A6XX_SP_CS_CNTL_1_ALT_LM_ENCODE", 1 << 26) | (bool(data.shmem) << 8)) if gen == 8 and not data.NIR else 0
  cs_cntl_1 = qreg.a6xx_sp_cs_cntl_1(cl_lmem, constantrammode=data.const_ram_mode if gen >= 7 else mesa.CONSTLEN_256, shared_size=data.shared_size)
  pkts += pkt4(mesa.REG_A6XX_SP_CS_CNTL_0, cs_cntl_0, cs_cntl_1, 0, data.prg_offset, lib_addr,
           qreg.a6xx_sp_cs_pvt_mem_param(memsizeperitem=data.pvtmem_size_per_item), stack_addr, pvt_mem_size_reg)
  if gen >= 7: pkts += pkt4(mesa.REG_A7XX_SP_CS_VGS_CNTL, 0)

  const_units = 1024 // 16 if gen >= 7 else data.kernargs_alloc_size // 16
  shader_units = min(data.instrlen, icache_size) if gen >= 7 else ceildiv(data.image_size, 128)
  pkts += pkt7(mesa.CP_LOAD_STATE6_FRAG, qreg.cp_load_state6_0(state_type=mesa.ST_CONSTANTS, state_src=mesa.SS6_INDIRECT,
                                                           state_block=mesa.SB6_CS_SHADER, num_unit=const_units), args_addr)
  pkts += pkt7(mesa.CP_LOAD_STATE6_FRAG, qreg.cp_load_state6_0(state_type=mesa.ST_SHADER, state_src=mesa.SS6_INDIRECT,
                                                           state_block=mesa.SB6_CS_SHADER, num_unit=shader_units), lib_addr)

  if gen == 6:
    pkts += pkt4(mesa.REG_A6XX_SP_REG_PROG_ID_0, 0xfcfcfcfc, 0xfcfcfcfc, 0xfcfcfcfc, 0xfc,
             qreg.a6xx_sp_cs_const_config(constlen=1024 // 4, enabled=True))
  else:
    pkts += pkt4(mesa.REG_A7XX_SP_REG_PROG_ID_0, 0xfcfcfcfc, 0xfcfcfcfc, 0xfcfcfcfc, 0xfc00)
    pkts += pkt4(mesa.REG_A7XX_SP_CS_CONST_CONFIG, qreg.a7xx_sp_cs_const_config(constlen=data.constlen_units, enabled=True))

  pkts += pkt4(mesa.REG_A6XX_SP_CS_PVT_MEM_STACK_OFFSET, qreg.a6xx_sp_cs_pvt_mem_stack_offset(data.hw_stack_offset))
  pkts += pkt4(mesa.REG_A6XX_SP_CS_INSTR_SIZE, qreg.a6xx_sp_cs_instr_size(data.instrlen if gen >= 7 else ceildiv(data.image_size, 128)))

  if data.bindless or (gen >= 7 and not data.NIR and data.samp_cnt):
    pkts += pkt4(mesa.REG_A7XX_SP_CS_BINDLESS_BASE(0), (args_addr + data.samp_off) | mesa.BINDLESS_DESCRIPTOR_64B)
    if gen == 7: pkts += pkt4(mesa.REG_A7XX_SP_UPDATE_CNTL, qreg.a7xx_sp_update_cntl(cs_bindless=1))
    if data.samp_cnt:
      pkts += pkt4(mesa.REG_A6XX_TPL1_CS_BORDER_COLOR_BASE, UOp.extern((0x1000,), dtypes.uint8, ctx[0], "border_color").getaddr(ctx))
    pkts += pkt4(mesa.REG_A6XX_SP_CS_CONFIG, qreg.a6xx_sp_cs_config(enabled=True, bindless_samp=bool(data.samp_cnt),
                                                                    bindless_tex=bool(data.tex_cnt), bindless_uav=bool(data.ibo_cnt)))
  else:
    if data.samp_cnt > 0:
      pkts += pkt7(mesa.CP_LOAD_STATE6_FRAG, qreg.cp_load_state6_0(state_type=mesa.ST_SHADER, state_src=mesa.SS6_INDIRECT,
                                                               state_block=mesa.SB6_CS_TEX, num_unit=data.samp_cnt), args_addr + data.samp_off)
      pkts += pkt4(mesa.REG_A6XX_SP_CS_SAMPLER_BASE, args_addr + data.samp_off)
      pkts += pkt4(mesa.REG_A6XX_TPL1_CS_BORDER_COLOR_BASE, UOp.extern((0x1000,), dtypes.uint8, ctx[0], "border_color").getaddr(ctx))

    if data.tex_cnt > 0:
      pkts += pkt7(mesa.CP_LOAD_STATE6_FRAG, qreg.cp_load_state6_0(state_type=mesa.ST_CONSTANTS, state_src=mesa.SS6_INDIRECT,
                                                               state_block=mesa.SB6_CS_TEX, num_unit=min(16, data.tex_cnt)), args_addr + data.tex_off)
      pkts += pkt4(mesa.REG_A6XX_SP_CS_TEXMEMOBJ_BASE, args_addr + data.tex_off)

    if data.ibo_cnt > 0:
      pkts += pkt7(mesa.CP_LOAD_STATE6_FRAG, qreg.cp_load_state6_0(state_type=mesa.ST6_UAV, state_src=mesa.SS6_INDIRECT,
                                                               state_block=mesa.SB6_CS_SHADER, num_unit=data.ibo_cnt), args_addr + data.ibo_off)
      pkts += pkt4(mesa.REG_A7XX_SP_CS_UAV_BASE if gen >= 7 else mesa.REG_A6XX_SP_CS_UAV_BASE, args_addr + data.ibo_off)

    if gen >= 7 and (data.tex_cnt or data.ibo_cnt):
      pkts += pkt4(mesa.REG_A6XX_SP_CS_TSIZE, qreg.a6xx_sp_cs_tsize(data.tex_cnt))
      pkts += pkt4(mesa.REG_A6XX_SP_CS_USIZE, qreg.a6xx_sp_cs_usize(data.ibo_cnt))

    pkts += pkt4(mesa.REG_A6XX_SP_CS_CONFIG, qreg.a6xx_sp_cs_config(enabled=True, nsamp=data.samp_cnt, ntex=data.tex_cnt, nuav=data.ibo_cnt))

  if gen >= 7:
    pkts += pkt4(mesa.REG_A7XX_SP_PS_WAVE_CNTL, qreg.a7xx_sp_ps_wave_cntl(threadsize=mesa.THREAD64))
    pkts += pkt4(mesa.REG_A6XX_SP_CS_WIE_CNTL_0,
             qreg.a6xx_sp_cs_wie_cntl_0(wgidconstid=data.wgid, wgsizeconstid=data.wgsz,
                                        wgoffsetconstid=0xfc if data.NIR else 0xcc, localidregid=data.lid))
    pkts += pkt4(mesa.REG_A7XX_SP_CS_WIE_CNTL_1,
             qreg.a7xx_sp_cs_wie_cntl_1(linearlocalidregid=0xfc, threadsize=data.threadsize, workitemrastorder=mesa.WORKITEMRASTORDER_LINEAR))
    if gen == 8: pkts += pkt4(getattr(mesa, "REG_A8XX_SP_CS_HYSTERESIS", 0xa9be), 0)
  elif data.NIR:
    pkts += pkt4(mesa.REG_A6XX_SP_CS_CONST_CONFIG_0,
             qreg.a6xx_sp_cs_const_config_0(wgidconstid=data.wgid, wgsizeconstid=data.wgsz, wgoffsetconstid=0xfc, localidregid=data.lid),
             qreg.a6xx_sp_cs_wge_cntl(linearlocalidregid=0xfc, threadsize=mesa.THREAD64))

  if data.NIR:
    g_x, g_y, g_z = group_counts if gen >= 7 else global_size
    pkts += pkt7(mesa.CP_EXEC_CS, 0,
             qreg.cp_exec_cs_1(ngroups_x=_u32(g_x)), qreg.cp_exec_cs_2(ngroups_y=_u32(g_y)), qreg.cp_exec_cs_3(_ngroups_z=_u32(g_z)))
  else: pkts += pkt7(mesa.CP_RUN_OPENCL, 0)

  return pkts + qcom_cache_flush(ctx, gen, write_back=True, sync=False, memsync=False)

pm_cp = PatternMatcher([
  (UPat(Ops.CALL, src=(UPat(Ops.PROGRAM, name="prg"),), name="call", allow_any_len=True), qcom_exec),
  (UPat(Ops.BARRIER, arg="system"), lambda ctx: qcom_cache_flush(ctx, write_back=True, invalidate=True, sync=True, memsync=True)),
  (UPat.var("sig").after(UPat(Ops.RANGE, name="r")).index(UPat.const(0)).load(name="x").backedge(UPat.var("r"), UPat.var("x") < UPat.var("val")),
   lambda ctx, sig, x, r, val: pkt7(mesa.CP_WAIT_REG_MEM, qreg.cp_wait_reg_mem_0(function=mesa.WRITE_GE, poll=mesa.POLL_MEMORY), sig.getaddr(ctx),
     val.cast(dtypes.uint32), qreg.cp_wait_reg_mem_4(mask=0xFFFFFFFF), qreg.cp_wait_reg_mem_5(delay_loop_cycles=32))),
  (UPat.native("timestamp").call(UPat.var("sig")), qcom_timestamp),
  (UPat.var("sig").index(UPat.const(0)).store(UPat.var("val")), qcom_signal),
])

class CPRenderer(QueueRenderer): isel_matcher = pm_cp

def qcom_compute_submit(s:UOp) -> UOp:
  devs, cmdbuf = (dev:=s.without_after.src[1].device,), assemble(s, CPRenderer)
  fd, ctx = [UOp.extern((), dt, None, to_name(dev, n)) for n, dt in (("fd", dtypes.i32), ("ctx", dtypes.u32))]
  iface = MSMIface if Device.target_for(dev).interface == "MSM" else KGSLIface
  req = iface.submit_req(cmdbuf.storage_base.getaddr(devs), cmdbuf.max_numel(), ctx)
  gen = qcom_target_info(Device.target_for(dev))[0]
  last_ts = UOp.extern((1,), dtypes.uint64, dev, "last_ts") if gen >= 7 and iface is KGSLIface else None
  ts_off = next(o for n,_,o,*_ in kgsl.struct_kgsl_gpu_command._real_fields_ if n == "timestamp") if last_ts is not None else 0
  return qcom_submit(req.after(cmdbuf), UOp.alloc((1,), dtypes.int32, device=dev, name="submit_ret"), fd, iface.submit_ioctl,
                     last_ts=last_ts, ts_off=ts_off)

class QCOMProgramData:
  def __init__(self, dev:str, obj:TinyELF):
    gen, _, _, fibers_per_sp, num_sp_cores, _, cs_shared_mem_size, dbl_pvt = qcom_target_info(obj.target)
    ren = Device.renderer_for(dev)
    self.signature, self.name, self.NIR = obj.signature, obj.name, isinstance(ren, IR3Renderer)
    self.bindless: tuple[tuple[int, int, int], ...] = ()
    self.param_layout: tuple[tuple[int, int, int], ...] = ()
    self.write_slots: tuple[int, ...] = ()
    self.round_robin_mode, self.early_preamble, self.mergedregs, self.pvtmem_per_wave = False, False, False, False

    if self.NIR:
      if gen == 7: raise RuntimeError("Adreno A7xx requires QCOMCL")
      from tinygrad.runtime.support.ir3 import IR3Shader
      v, imm_vals, self.image = IR3Shader.unpack(obj.lib)
      if v.arch != obj.target.arch: raise ValueError(f"IR3 shader target {v.arch} does not match {obj.target.arch}")
      self.param_layout, self.round_robin_mode, self.write_slots = v.params, v.round_robin_mode, v.writes
      if any(not 0 <= slot < len(self.signature) for slot in (*[p[0] for p in v.params], *v.writes)):
        raise ValueError("IR3 metadata refers to an argument outside the program signature")
      self.brnchstck = v.branchstack
      from tinygrad.runtime.support.compiler_mesa import IR3Compiler
      compiler = cast(IR3Compiler, ren.compiler)
      if v.build != compiler.build: raise ValueError("IR3 shader Mesa build mismatch; recompile shader")
      # Mesa 26.2.5 exposes bit 13 of the A6xx branchstack field. Use even values to preserve the hardware encoding.
      if MESA_VERSION == "26.2.5": self.brnchstck = round_up(min(v.branchstack, compiler.max_branchstack), 2)
      self.prg_offset, self.image_size, self.pvtmem, self.shmem = 0, len(self.image), v.pvtmem_size, v.shared_size
      self.pvtmem_per_wave, self.early_preamble, self.mergedregs = v.pvtmem_per_wave, v.early_preamble, v.mergedregs
      self.instrlen, self.threadsize = v.instrlen, mesa.THREAD128 if v.double_threadsize else mesa.THREAD64
      self.constlen_units = round_up(v.constlen, 4) // 4
      self.const_ram_mode = mesa.CONSTLEN_512 if v.constlen > 256 else mesa.CONSTLEN_256 if v.constlen > 192 else \
        mesa.CONSTLEN_192 if v.constlen > 128 else mesa.CONSTLEN_128
      self.wgsz, self.wgid, self.lid = v.wgsz, v.wgid, v.lid
      self.buf_off, imm_off = v.buf_off, v.imm_off
      self.consts_info = [(struct.unpack_from("<I", imm_vals, i)[0], imm_off + i, 4) for i in range(0, len(imm_vals), 4)]
      self.samp_cnt = self.tex_cnt = len(v.tex_to_image)
      self.ibo_cnt = v.num_uavs - self.tex_cnt if gen == 6 else v.num_uavs
      if gen == 8: qcom_validate_image_counts(self.tex_cnt, self.ibo_cnt)
      self.tex_to_image = v.tex_to_image
      self.samplers = qcom_sampler_descriptor(gen) * self.samp_cnt
      self.tex_off, self.ibo_off, self.samp_off = 2048, 2048 + 0x40 * self.tex_cnt, 2048 + 0x40 * (self.tex_cnt + self.ibo_cnt)
      self.fregs, self.hregs = v.fregs, v.hregs
    else: self._parse_lib(obj.lib, gen)

    if gen >= 7 and not 0 <= self.shmem <= cs_shared_mem_size:
      raise RuntimeError(f"Invalid shared-memory size {self.shmem}, device limit {cs_shared_mem_size}")
    self.shared_size: int = max(1, (self.shmem - 1) // 1024)
    if gen == 6:
      self.pvtmem_size_per_item: int = round_up(self.pvtmem, 512) >> 9
      self.pvtmem_size_total: int = self.pvtmem_size_per_item * 128 * 2
      self.hw_stack_offset: int = round_up(next_power2(round_up(self.pvtmem, 512)) * 128 * 16, 0x1000)
      self.max_threads = min(1024, ((384 * 32) // (max(1, (self.fregs + round_up(self.hregs, 2) // 2)) * 128)) * 128)
      self.stack_bytes = self.hw_stack_offset * 4
    else:
      pvtmem_per_fiber = round_up(self.pvtmem, 512)
      pvtmem_per_sp = round_up(pvtmem_per_fiber * fibers_per_sp, 0x1000)
      if self.pvtmem_per_wave and dbl_pvt: pvtmem_per_sp *= 2
      self.pvtmem_size_per_item = pvtmem_per_fiber >> 9
      self.pvtmem_size_total = pvtmem_per_sp >> 12
      self.hw_stack_offset = pvtmem_per_sp >> 11
      self.stack_bytes = max(pvtmem_per_sp * num_sp_cores, 0x1000)
      self.max_threads = 1024
    samp_bytes = self.samp_cnt * 64 if gen >= 7 and not self.NIR else len(self.samplers) * 4
    self.kernargs_alloc_size = round_up(2048 + (self.tex_cnt + self.ibo_cnt) * 64 + samp_bytes, 0x100)

  def _parse_lib(self, lib:bytes, gen:int):
    self.image_size = _read_lib(lib, 0x100)
    self.image = lib[(image_offset:=_read_lib(lib, 0xc0)):image_offset+self.image_size]
    image_desc_off = _read_lib(lib, 0x110)
    raw_bs = _read_lib(lib, image_desc_off + 0x108)
    self.prg_offset = _read_lib(lib, image_desc_off + 0xc4)
    self.brnchstck = round_up(raw_bs, 2) if MESA_VERSION == "26.2.5" else raw_bs // 2
    self.pvtmem, self.shmem = _read_lib(lib, image_desc_off + 0xc8), _read_lib(lib, image_desc_off + 0xd8)
    self.instrlen, self.threadsize = ceildiv(self.image_size, 128), mesa.THREAD64
    self.consts_info = []
    self.samp_cnt = _read_lib(lib, image_desc_off + 0xdc)
    if self.samp_cnt > 1: raise RuntimeError("QCOMCL supports one literal sampler")
    self.samplers = qcom_sampler_descriptor(gen) * self.samp_cnt
    bdoff = round_up(image_desc_off + 0x158 + len(self.name), 4) + 8 * self.samp_cnt
    end = image_desc_off + _read_lib(lib, 0x114) if gen >= 7 else len(lib)
    if not bdoff <= end <= len(lib): raise RuntimeError("Invalid QCOMCL descriptor section")
    binfos = []
    while bdoff + 32 <= end:
      length, slot, _, offset, _, _, _, typ = struct.unpack_from("<8I", lib, bdoff)
      if length == 0: break
      if length < 32 or bdoff + length > end: raise RuntimeError("Invalid QCOMCL argument record")
      binfos.append((slot, offset, typ))
      bdoff += length
    self.buf_offs = [off * 4 for _,off,typ in binfos if typ not in (BUFTYPE_TEX, BUFTYPE_IBO)]
    imgs = tuple(arg for arg in binfos if arg[2] in (BUFTYPE_TEX, BUFTYPE_IBO))
    self.tex_to_image = tuple(i for i,(_,_,typ) in enumerate(imgs) if typ == BUFTYPE_TEX)
    self.tex_cnt, self.ibo_cnt = len(self.tex_to_image), len(imgs) - len(self.tex_to_image)
    if gen >= 7:
      if [slot for slot,_,_ in binfos] != list(range(_read_lib(lib, image_desc_off + 0xb0))):
        raise RuntimeError("Invalid QCOMCL argument ordinals")
      # isam.base0 and stib.b share one 64-byte descriptor table. Only buffer/scalar offsets are in constant dwords.
      self.bindless = imgs
      if sorted(idx for _,idx,_ in imgs) != list(range(self.samp_cnt, self.samp_cnt + len(imgs))):
        raise RuntimeError("Invalid QCOMCL bindless descriptor indices")
      self.samp_off = self.tex_off = self.ibo_off = 2048
    else:
      self.tex_to_image = tuple(range(self.tex_cnt))
      if self.samp_cnt:
        self.samp_cnt += 1
        self.samplers += [0] * 4
      self.ibo_off, self.tex_off, self.samp_off = 2048, 2048 + 0x40 * self.ibo_cnt, 2048 + 0x40 * len(imgs)
    self.buf_off = 0
    self.const_ram_mode, self.constlen_units = mesa.CONSTLEN_256, 1024 // (16 if gen >= 7 else 4)
    # The OpenCL ABI supplies group ID, group size and group offset in shared registers and local ID in r0.xyz.
    self.wgid, self.wgsz, self.lid = (0xcf, 0xc0, 0) if gen >= 7 else (0xfc, 0xfc, 0xfc)
    if _read_lib(lib, 0xb0) != 0:
      cdoff = _read_lib(lib, 0xac)
      while cdoff + 40 <= image_offset:
        cnst, offset_words, _, is32 = struct.unpack("I", lib[cdoff:cdoff+4])[0], *struct.unpack("III", lib[cdoff+16:cdoff+28])
        self.consts_info.append((cnst, offset_words * (sz_bytes:=(2 << is32)), sz_bytes))
        cdoff += 40
    reg_desc_off = _read_lib(lib, 0x34)
    self.fregs, self.hregs = _read_lib(lib, reg_desc_off + 0x14), _read_lib(lib, reg_desc_off + 0x18)

def qcom_build_program(prg:UOp, devs:tuple[str, ...]) -> tuple[QCOMProgramData, UOp]:
  image = bytes((data:=QCOMProgramData(devs[0], TinyELF.from_program(prg))).image).ljust(round_up(len(data.image), 4), b"\x00")
  return data, patch(make_program(prg, len(image), devs[0]), [], image)

class QCOMAllocator(Allocator['QCOMDevice']):
  def alloc(self, size:int, options:BufferSpec|None=None) -> BufferStorage:
    if self.dev.gen >= 7 and isinstance(self.dev.iface, KGSLIface) and self.cache.get((size, options)): self.dev.synchronize()
    return super().alloc(size, options)

  def _alloc(self, size:int, options:BufferSpec) -> BufferStorage:
    return self.dev.iface.map(options.external_ptr, size) if options.external_ptr else self.dev.iface.alloc(size, options)

  def _free(self, storage:BufferStorage, options:BufferSpec):
    self.dev.synchronize()
    self.dev.iface.free(storage)
  def _offset(self, buf:int, size:int, offset:int) -> int: return buf + offset

def flag(nm, val): return (val << getattr(kgsl, f"{nm}_SHIFT")) & getattr(kgsl, f"{nm}_MASK")

class KGSLIface:
  count, submit_ioctl = 1, kgsl.IOCTL_KGSL_GPU_COMMAND

  def __init__(self, dev:QCOMDevice, device_id:int):
    self.fd = FileIOInterface('/dev/kgsl-3d0', os.O_RDWR)

    flags = kgsl.KGSL_CONTEXT_PREAMBLE | kgsl.KGSL_CONTEXT_PWR_CONSTRAINT | kgsl.KGSL_CONTEXT_NO_FAULT_TOLERANCE | kgsl.KGSL_CONTEXT_NO_GMEM_ALLOC \
      | flag("KGSL_CONTEXT_PRIORITY", 8) | flag("KGSL_CONTEXT_PREEMPT_STYLE", kgsl.KGSL_CONTEXT_PREEMPT_STYLE_FINEGRAIN)
    self.ctx = kgsl.IOCTL_KGSL_DRAWCTXT_CREATE(self.fd, flags=flags).drawctxt_id

    # Set max power
    struct.pack_into('IIQQ', pwr:=memoryview(bytearray(0x18)), 0, 1, self.ctx, mv_address(_:=memoryview(array.array('I', [1]))), 4)
    kgsl.IOCTL_KGSL_SETPROPERTY(self.fd, type=kgsl.KGSL_PROP_PWR_CONSTRAINT, value=mv_address(pwr), sizebytes=pwr.nbytes)

    # Load info about qcom device
    info = kgsl.struct_kgsl_devinfo()
    kgsl.IOCTL_KGSL_DEVICE_GETPROPERTY(self.fd, type=kgsl.KGSL_PROP_DEVICE_INFO, value=ctypes.addressof(info), sizebytes=ctypes.sizeof(info))
    self.chip_id, self.raw_gpu_id = info.chip_id, info.gpu_id
    self.gen, self.gpu_id, self.chip_id, self.dev_info = _qcom_parse_chip(self.raw_gpu_id, self.chip_id)

  def alloc(self, size:int, options:BufferSpec|None=None, flags:int=0, uncached=False, fill_zeroes=False) -> BufferStorage:
    if options is not None:
      uncached = uncached or options.uncached or (self.gen == 8 and (options.host or options.cpu_access))
    flags |= flag("KGSL_MEMALIGN", alignment_hint:=12) | kgsl.KGSL_MEMFLAGS_USE_CPU_MAP
    if uncached or self.gen == 7: flags |= flag("KGSL_CACHEMODE", kgsl.KGSL_CACHEMODE_UNCACHED)
    elif self.gen == 8: flags |= flag("KGSL_CACHEMODE", kgsl.KGSL_CACHEMODE_WRITEBACK) | kgsl.KGSL_MEMFLAGS_IOCOHERENT

    alloc = kgsl.IOCTL_KGSL_GPUOBJ_ALLOC(self.fd, size=(bosz:=round_up(size, 1<<alignment_hint)), flags=flags, mmapsize=bosz)
    if flags & kgsl.KGSL_MEMFLAGS_IOCOHERENT and not alloc.flags & kgsl.KGSL_MEMFLAGS_IOCOHERENT:
      kgsl.IOCTL_KGSL_GPUOBJ_FREE(self.fd, id=alloc.id)
      return self.alloc(size, None, flags & ~(kgsl.KGSL_CACHEMODE_MASK | kgsl.KGSL_MEMFLAGS_IOCOHERENT), uncached=True, fill_zeroes=fill_zeroes)
    try: va_addr = self.fd.mmap(0, bosz, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_SHARED, alloc.id * 0x1000)
    except BaseException:
      kgsl.IOCTL_KGSL_GPUOBJ_FREE(self.fd, id=alloc.id)
      raise

    if fill_zeroes: ctypes.memset(va_addr, 0, bosz)
    return BufferStorage(va_addr, (alloc, True), MMIOInterface(va_addr, size, fmt='B'))

  def map(self, ptr:int, size:int) -> BufferStorage:
    ptr_aligned, size_aligned = (ptr & ~0xfff), round_up(size + (ptr & 0xfff), 0x1000)
    dcache_flush()(ptr_line_aligned:=ptr & ~63, ceildiv(ptr + size - ptr_line_aligned, 64))
    try:
      mi = kgsl.IOCTL_KGSL_MAP_USER_MEM(self.fd, hostptr=ptr_aligned, len=size_aligned, memtype=kgsl.KGSL_USER_MEM_TYPE_ADDR)
      return BufferStorage(mi.gpuaddr + (ptr - ptr_aligned), (mi, False), MMIOInterface(ptr, size, fmt='B'))
    except OSError as e:
      if self.gen == 6 and e.errno == errno.EFAULT: return BufferStorage(ptr, (None, False), MMIOInterface(ptr, size, fmt='B'))
      raise RuntimeError("Failed to map external pointer to GPU memory") from e

  def wait_timestamp(self, timestamp:int, timeout_ms:int):
    deadline = time.perf_counter() + timeout_ms / 1000
    while True:
      rem_ms = 0 if timeout_ms == 0 else max(1, math.ceil((deadline - time.perf_counter()) * 1000))
      try:
        kgsl.IOCTL_KGSL_DEVICE_WAITTIMESTAMP_CTXTID(self.fd, context_id=self.ctx, timestamp=timestamp, timeout=rem_ms)
        return
      except OSError as e:
        if e.errno == errno.EDEADLK: raise RuntimeError(f"QCOM context {self.ctx} fault at timestamp {timestamp}") from e
        if e.errno in (errno.EINTR, errno.EAGAIN, errno.ETIMEDOUT) and time.perf_counter() < deadline: continue
        raise RuntimeError(f"QCOM KGSL wait timed out at timestamp {timestamp}") from e

  def free(self, storage:BufferStorage):
    if storage.meta[0] is None: return # external (gpu) ptr
    if not storage.meta[1]: kgsl.IOCTL_KGSL_SHAREDMEM_FREE(self.fd, gpuaddr=storage.meta[0].gpuaddr) # external (cpu) ptr
    else:
      kgsl.IOCTL_KGSL_GPUOBJ_FREE(self.fd, id=storage.meta[0].id)
      FileIOInterface.munmap(storage.buf, storage.meta[0].mmapsize)

  @staticmethod
  def submit_req(ib:UOp, size:int, ctx:UOp) -> UOp:
    obj = cstruct(kgsl.struct_kgsl_command_object, gpuaddr=ib, size=size, flags=kgsl.KGSL_CMDLIST_IB)
    return cstruct(kgsl.struct_kgsl_gpu_command, cmdlist=obj.getaddr(host_of()), cmdsize=obj.nbytes(), numcmds=1, context_id=ctx)

  def sleep(self, tm:int): # wait for the last queued command
    ts = kgsl.IOCTL_KGSL_CMDSTREAM_READTIMESTAMP_CTXTID(self.fd, context_id=self.ctx, type=kgsl.KGSL_TIMESTAMP_QUEUED).timestamp
    with contextlib.suppress(OSError, RuntimeError):
      kgsl.IOCTL_KGSL_DEVICE_WAITTIMESTAMP_CTXTID(self.fd, context_id=self.ctx, timestamp=ts, timeout=tm)

class MSMIface:
  count, submit_ioctl = 1, msm_drm.DRM_IOCTL_MSM_GEM_SUBMIT

  def __init__(self, dev:QCOMDevice, device_id:int):
    self.dev, self.fd = dev, FileIOInterface('/dev/dri/renderD128', os.O_RDWR)
    drv = ctypes.create_string_buffer(8)
    msm_drm.DRM_IOCTL_VERSION(self.fd, name_len=len(drv), name=drv) # the render node can belong to any drm driver
    if drv.value != b"msm": raise RuntimeError(f"renderD128 is {drv.value.decode()}, not msm")

    # vm_bind: the gpu addresses are ours, a submit runs a cmdbuf by its address with no bo list. enabled before anything creates the vm
    msm_drm.DRM_IOCTL_MSM_SET_PARAM(self.fd, pipe=msm_drm.MSM_PIPE_3D0, param=msm_drm.MSM_PARAM_EN_VM_BIND, value=1)
    self.chip_id = self._param(msm_drm.MSM_PARAM_CHIP_ID) & 0xffffffff # the upper bits can carry the speedbin
    self.gen, self.gpu_id, _, self.dev_info = _qcom_parse_chip(0, self.chip_id)
    self.va_allocator = TLSFAllocator(self._param(msm_drm.MSM_PARAM_VA_SIZE), base=self._param(msm_drm.MSM_PARAM_VA_START))
    self.ctx, self.bind_queue = [msm_drm.DRM_IOCTL_MSM_SUBMITQUEUE_NEW(self.fd, flags=f).id for f in (0, msm_drm.MSM_SUBMITQUEUE_VM_BIND)]

  def _param(self, param:int) -> int: return msm_drm.DRM_IOCTL_MSM_GET_PARAM(self.fd, pipe=msm_drm.MSM_PIPE_3D0, param=param).value

  def alloc(self, size:int, options:BufferSpec|None=None) -> BufferStorage:
    gem = msm_drm.DRM_IOCTL_MSM_GEM_NEW(self.fd, size=round_up(size, 0x1000), flags=msm_drm.MSM_BO_WC | msm_drm.MSM_BO_NO_SHARE)
    va_addr = self.va_allocator.alloc(gem.size)
    bind_op = msm_drm.struct_drm_msm_vm_bind_op(op=msm_drm.MSM_VM_BIND_OP_MAP, handle=gem.handle, iova=va_addr, range=gem.size)
    bind = msm_drm.DRM_IOCTL_MSM_VM_BIND(self.fd, flags=msm_drm.MSM_VM_BIND_FENCE_FD_OUT, nr_ops=1, queue_id=self.bind_queue, op=bind_op)
    select.select([bind.fence_fd], [], []) # binds are async and submits don't wait for them
    os.close(bind.fence_fd)

    mmap_off = msm_drm.DRM_IOCTL_MSM_GEM_INFO(self.fd, handle=gem.handle, info=msm_drm.MSM_INFO_GET_OFFSET).value
    cpu_addr = self.fd.mmap(0, gem.size, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_SHARED, mmap_off)
    return BufferStorage(va_addr, gem, MMIOInterface(cpu_addr, size, fmt='B'))

  def free(self, storage:BufferStorage):
    unmap_op = msm_drm.struct_drm_msm_vm_bind_op(op=msm_drm.MSM_VM_BIND_OP_UNMAP, iova=storage.buf, range=storage.meta.size)
    msm_drm.DRM_IOCTL_MSM_VM_BIND(self.fd, nr_ops=1, queue_id=self.bind_queue, op=unmap_op) # binds run in order: a map of this va waits for it
    self.va_allocator.free(storage.buf)
    FileIOInterface.munmap(unwrap(storage.host).addr, storage.meta.size)
    msm_drm.DRM_IOCTL_GEM_CLOSE(self.fd, handle=storage.meta.handle)

  @staticmethod
  def submit_req(ib:UOp, size:int, ctx:UOp) -> UOp:
    cmd = cstruct(msm_drm.struct_drm_msm_gem_submit_cmd, type=msm_drm.MSM_SUBMIT_CMD_BUF, size=size, iova=ib)
    return cstruct(msm_drm.struct_drm_msm_gem_submit, flags=msm_drm.MSM_PIPE_3D0, nr_cmds=1, cmds=cmd.getaddr(host_of()), queueid=ctx)

  def sleep(self, tm:int): # the timeout is absolute monotonic time
    fence = self.dev.timeline.host.view(fmt='Q')[1] # the queue numbers its submits from 1, so does the timeline: a batch is one submit
    deadline = msm_drm.struct_drm_msm_timespec(*divmod(time.monotonic_ns() + tm * 1000000, 1000000000))
    with contextlib.suppress(OSError, RuntimeError): msm_drm.DRM_IOCTL_MSM_WAIT_FENCE(self.fd, fence=fence, timeout=deadline, queueid=self.ctx)

Compiled.pm_encode += PatternMatcher([
  (UPat.sink(arg=KernelInfo("qcom_compute_submit")).call(UPat()).after(allow_any_len=True, name="s"), qcom_compute_submit),
])

class QCOMDevice(Compiled):
  renderers = [QCOMCLRenderer, IR3Renderer]
  ifaces = [KGSLIface, MSMIface]
  timestamp_divider = 19.2

  def __init__(self, device:str=""):
    self.iface = self._select_iface(device)
    self.gen, gpu_id, self.chip_id, self.dev_info = self.iface.gen, self.iface.gpu_id, self.iface.chip_id, self.iface.dev_info
    if self.gen not in (6, 7, 8): raise RuntimeError(f"Unsupported GPU: chip_id={self.chip_id:#x}")
    self._stack:Buffer|None = None # private-memory stack
    self._old_stacks:list[Buffer] = []

    if PROFILE and self.gen == 6 and isinstance(self.iface, KGSLIface):
      System.write_sysfs("/sys/class/kgsl/kgsl-3d0/idle_timer", value="4000000000", msg="Failed to disable suspend mode", expected="4294967276")

    arch = f"a{gpu_id}" + (",QCOM_IMAGE_PITCH_ALIGNMENT=16" if self.gen == 8 and IMAGE else ",IMAGE_PITCH_ALIGNMENT=64" if IMAGE else "")
    if gpu_id >= 700: arch += f",chip_id={self.chip_id:#x}"
    super().__init__(device, QCOMAllocator(self), None, arch=arch, props={"copy": 0})

    self._last_ts = Buffer(self.device, 8, options=BufferSpec(host=True, uncached=True, cpu_access=True, nolru=True),
                           initial_value=bytes(8), allocator=self.allocator)

    # the cache flush target, and zeros: the samplers clamp to a black border
    dummy = Buffer(self.device, 0x1000, options=BufferSpec(nolru=True, uncached=self.gen == 8), preallocate=True, allocator=self.allocator)
    border_color = Buffer(self.device, 0x1000, options=BufferSpec(nolru=True, uncached=self.gen == 8, cpu_access=self.gen == 8),
                          initial_value=bytes(0x1000), allocator=self.allocator)
    Compiled.link_bufs |= {to_name(self.device, "fd"): self.iface.fd.fd, to_name(self.device, "ctx"): self.iface.ctx,
                           to_name(self.device, "dummy"): dummy, to_name(self.device, "border_color"): border_color,
                           to_name(self.device, "last_ts"): self._last_ts,
                           to_name(self.device, "stack"): lambda b: self._ensure_stack_size(b.max_numel())}

  def _wait_signal(self, sig:MMIOInterface|memoryview, value:int, timeout:int|None=None):
    if self.gen == 6 and sig[0] < value: self.iface.sleep(int(timeout or self.wait_timeout_ms))
    super()._wait_signal(sig, value, timeout)
    if self.gen >= 7 and isinstance(self.iface, KGSLIface):
      if (ts_val:=self._last_ts.host.view(fmt='Q')[0]) >> 32:
        self.iface.wait_timestamp(ts_val & 0xffffffff, int(self.wait_timeout_ms if timeout is None else timeout))

  def synchronize(self, timeout:int|None=None):
    super().synchronize(timeout)
    self._old_stacks.clear()

  def _ensure_stack_size(self, sz:int) -> Buffer: # one stack for the device, grown to the deepest program's private memory
    if self._stack is None or self._stack.nbytes < sz:
      if self._stack is not None:
        if self.gen == 6: self.synchronize()
        else: self._old_stacks.append(self._stack)
      self._stack = Buffer(self.device, sz, options=BufferSpec(nolru=True), preallocate=True)
    return self._stack

  def _at_profile_finalize(self):
    super()._at_profile_finalize()
    if isinstance(self.iface, KGSLIface):
      with contextlib.suppress(RuntimeError): System.write_sysfs("/sys/class/kgsl/kgsl-3d0/idle_timer", "10", "Failed to reenable suspend mode")
