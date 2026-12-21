from __future__ import annotations
from dataclasses import asdict, dataclass
import hashlib, json, struct

IR3_MAGIC = b"IR3\x01"
IR3_HEADER = struct.Struct("<4sIII32s")

def _is_int(v, lo:int=0, hi:int=0xffffffff) -> bool: return type(v) is int and lo <= v <= hi

@dataclass(frozen=True)
class IR3Shader:
  arch: str
  build: str
  branchstack: int
  pvtmem_size: int
  shared_size: int
  pvtmem_per_wave: bool
  early_preamble: bool
  mergedregs: bool
  instrlen: int
  double_threadsize: bool
  constlen: int
  wgsz: int
  wgid: int
  lid: int
  buf_off: int
  imm_off: int
  num_uavs: int
  tex_to_image: tuple[int, ...]
  fregs: int
  hregs: int
  round_robin_mode: bool
  params: tuple[tuple[int, int, int], ...]
  writes: tuple[int, ...]

  def validate(self, nimm:int=0, nbin:int=1) -> IR3Shader:
    if not isinstance(self.arch, str) or not self.arch: raise ValueError("IR3 shader missing target arch")
    if not isinstance(self.build, str) or not self.build: raise ValueError("IR3 shader missing build identity")
    for b in (self.pvtmem_per_wave, self.early_preamble, self.mergedregs, self.double_threadsize, self.round_robin_mode):
      if type(b) is not bool: raise ValueError("IR3 boolean metadata flag must be bool")
    if not (_is_int(self.branchstack, 0, 64) and _is_int(self.constlen, 0, 512) and _is_int(self.fregs, 0, 256) and _is_int(self.hregs, 0, 256)):
      raise ValueError("IR3 shader register or constant footprint out of bounds")
    for name, val in (("pvtmem_size", self.pvtmem_size), ("shared_size", self.shared_size), ("instrlen", self.instrlen),
                      ("wgsz", self.wgsz), ("wgid", self.wgid), ("lid", self.lid), ("buf_off", self.buf_off), ("imm_off", self.imm_off)):
      if not _is_int(val): raise ValueError(f"IR3 metadata field {name} out of bounds: {val!r}")
    if not _is_int(self.num_uavs, 0, 32) or not 0 <= len(self.tex_to_image) <= min(self.num_uavs, 31):
      raise ValueError(f"IR3 image counts out of bounds: tex={len(self.tex_to_image)}, uavs={self.num_uavs}")
    if any(not _is_int(i, 0, self.num_uavs - 1) for i in self.tex_to_image):
      raise ValueError(f"IR3 tex_to_image out of bounds: {self.tex_to_image}")
    if nimm < 0 or nimm % 4 or nbin <= 0 or (nimm > 0 and self.imm_off + nimm > 1024):
      raise ValueError(f"IR3 constant/binary payload bounds invalid: nimm={nimm}, imm_off={self.imm_off}, nbin={nbin}")
    end = 0
    for p in self.params:
      if (len(p) != 3 or not _is_int(p[0]) or not _is_int(p[1], end, 1024) or type(p[2]) is not int or p[2] not in (1, 2, 4, 8)
          or p[1] % p[2] or self.buf_off + p[1] + p[2] > 1024):
        raise ValueError(f"IR3 parameter layout invalid: {p!r} at {end=} {self.buf_off=}")
      end = p[1] + p[2]
    if any(not _is_int(s) for s in self.writes): raise ValueError(f"IR3 writes invalid: {self.writes!r}")
    return self

  def pack(self, immediates:bytes, binary:bytes) -> bytes:
    self.validate(len(immediates), len(binary))
    meta = json.dumps(asdict(self), separators=(",", ":"), sort_keys=True).encode()
    if len(meta) > 65536: raise ValueError("IR3 metadata exceeds limit")
    digest = hashlib.sha256(meta + immediates + binary).digest()
    return IR3_HEADER.pack(IR3_MAGIC, len(meta), len(immediates), len(binary), digest) + meta + immediates + binary

  @staticmethod
  def unpack(blob:bytes) -> tuple[IR3Shader, bytes, bytes]:
    if len(blob) < IR3_HEADER.size: raise ValueError("Truncated IR3 shader artifact")
    magic, nmeta, nimm, nbin, digest = IR3_HEADER.unpack_from(blob, 0)
    if magic != IR3_MAGIC: raise ValueError(f"Invalid IR3 shader magic: {magic!r}")
    if not 0 < nmeta <= 65536 or nbin == 0 or len(blob) != IR3_HEADER.size + nmeta + nimm + nbin:
      raise ValueError("Corrupt IR3 shader section sizes")
    pos = IR3_HEADER.size
    meta, imms, binary = blob[pos:pos+nmeta], blob[pos+nmeta:pos+nmeta+nimm], blob[pos+nmeta+nimm:]
    if hashlib.sha256(meta + imms + binary).digest() != digest: raise ValueError("IR3 shader checksum mismatch")
    d = json.loads(meta)
    if not isinstance(d, dict): raise ValueError("IR3 metadata must be an object")
    for k in ("tex_to_image", "params", "writes"):
      if type(d.get(k)) is not list: raise ValueError(f"IR3 metadata field {k} must be list")
    if any(type(p) is not list for p in d["params"]): raise ValueError("IR3 parameters must be lists")
    d.update(tex_to_image=tuple(d["tex_to_image"]), params=tuple(tuple(p) for p in d["params"]), writes=tuple(d["writes"]))
    try: shader = IR3Shader(**d)
    except TypeError as e: raise ValueError("Invalid IR3 metadata fields") from e
    return shader.validate(nimm, nbin), imms, binary
