"""TinyJit EmbeddingGemma encoder using the INT4/INT8 tensors in the pinned LiteRT-LM package.

Transformer weights stay packed. Vision uses the package scales and text uses per-row activation scales.
Optional static UIR kernels accelerate QCOM IR3 and CL via extra/gemma/dp4.py.
"""

import hashlib
import json
import mmap
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from tokenizers import Tokenizer
from tinygrad import Tensor, TinyJit, dtypes
from extra.gemma import dp4

ROOT = Path(__file__).resolve().parent
PREFIX = 'task: search result | query: '
QUERY_LEN = 32
GRID = 24  # 384x384 -> 24x24 patches -> 8x8 soft tokens
BASE = [
  'input_layernorm',
  'self_attn.q_proj',
  'self_attn.k_proj',
  'self_attn.v_proj',
  'self_attn.q_norm',
  'self_attn.k_norm',
  'self_attn.o_proj',
  'post_attention_layernorm',
  'pre_feedforward_layernorm',
  'mlp.gate_proj',
  'mlp.up_proj',
  'mlp.down_proj',
  'post_feedforward_layernorm',
]
EXTRA = ['ple_block.per_layer_input_gate', 'ple_block.per_layer_projection', 'ple_block.post_per_layer_input_norm', 'layer_scalar']


def norm(x, w=1.0):
  y = x.float()
  return (y * (y.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * w).cast(x.dtype)


def base_project(x, w):
  return x.dot(w.T, dtype=dtypes.float32).cast(x.dtype)


def rotate(x, cos, sin):
  # For vision, rotate the horizontal and vertical halves independently.
  y = x.reshape(*x.shape[:2], cos.shape[1], 2, -1)
  a, b = y[:, :, :, 0], y[:, :, :, 1]
  cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
  return (a * cos - b * sin).stack(a * sin + b * cos, dim=3).flatten(2)


def pixel_patches(img):
  img = ImageOps.fit(ImageOps.exif_transpose(img).convert('RGB'), (GRID * 16,) * 2, method=Image.Resampling.BICUBIC)
  return np.asarray(img).reshape(GRID, 16, GRID, 16, 3).transpose(0, 2, 1, 3, 4).reshape(-1, 768)


class Weights:
  def __init__(self, path):
    manifest = json.loads((ROOT / 'litert-weights.json').read_text())
    with open(path / 'emb.litertlm', 'rb') as f:
      self.buf = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    if hashlib.sha256(self.buf).hexdigest() != manifest['sha256']:
      raise ValueError('Expected the pinned LiteRT-LM file')
    self.info = manifest['weights']

  def int8(self, name):
    kind, shape, offset, scale = self.info[name]
    assert kind == 'INT8'
    return np.ndarray(shape, np.int8, self.buf, offset), np.ndarray((shape[0],), np.float32, self.buf, scale)

  def int4(self, name):
    kind, (n, k), offset, scale = self.info[name]
    assert kind == 'INT4' and k % 8 == 0
    # Reorder the original eight nibbles so a mask selects four consecutive signed weights.
    b = np.ndarray((n, k // 8, 4), np.uint8, self.buf, offset)
    lo = np.stack((b[:, :, 0], b[:, :, 0] >> 4, b[:, :, 1], b[:, :, 1] >> 4), axis=-1)
    hi = np.stack((b[:, :, 2], b[:, :, 2] >> 4, b[:, :, 3], b[:, :, 3] >> 4), axis=-1)
    packed = ((lo & 15) | (hi << 4)).view(np.float32).reshape(n, -1).T
    return packed, np.ndarray((n,), np.float32, self.buf, scale)

  def read(self, name, rows=None):
    dt, shape, off, soff = self.info[name]
    if dt == 'FLOAT32':
      return np.ndarray(shape, np.float32, self.buf, off)
    n, k = shape
    s = np.ndarray((n, 1), np.float32, self.buf, soff)
    w = np.ndarray((n, k // 2 if dt == 'INT4' else k), np.int8, self.buf, off)
    if rows is not None:
      w, s = w[rows], s[rows]
    if dt == 'INT4':
      w = np.stack((w << 4 >> 4, w >> 4), axis=-1).reshape(-1, k)
    return w * s


def gemm(x, w):
  return dp4.ple_gemm(x, w) if dp4.use_slop(x) else x.T.dot(w, dtype=dtypes.float32).half()


def _quant_i8(x):
  return x.clip(-128.0, 127.0).round().int()


def _project_ref(x, w, scales):
  # Reconstruct signed lanes from the same transposed weight words as the packed kernels.
  weights = w.T.contiguous().bitcast(dtypes.int8).int()
  if isinstance(scales, Tensor):
    lanes = weights.reshape(w.shape[1], -1, 4)
    weights = (((lanes & 15) ^ 8) - 8).cat(lanes >> 4, dim=2).flatten(1)
    mx = x.float().abs().max(1, keepdim=True).maximum(1e-8)
    quant = _quant_i8(x.float() * (127.0 / mx))
  else:
    inv, factor, out = scales
    quant = _quant_i8(x.float() * inv)
  # Integer accumulation stays exact for full-width INT8 (k=3072 exceeds FP32 exact int range).
  acc = (quant.unsqueeze(1) * weights).sum(-1, dtype=dtypes.int32).float()
  if isinstance(scales, Tensor):
    return (acc * scales * mx * (1 / 127)).half()
  return (_quant_i8(acc * factor).float() * out).half()


def _attention_ref(q, k, v):
  logits = k.transpose(0, 1).dot(q.permute(1, 2, 0), dtype=dtypes.float32)
  p = logits.softmax(axis=1)
  return p.transpose(1, 2).dot(v.transpose(0, 1).float()).cast(q.dtype).transpose(0, 1).reshape(q.shape[0], -1)


def project(x, w, stored=False):
  w, scales = w
  if not dp4.use_slop(x):
    return _project_ref(x, w, scales)
  return dp4.project_int4(x, w, scales, stored) if isinstance(scales, Tensor) else dp4.project_int8(x, w, scales)


def block(x, cos, sin, mask, ple, ni, qkv, nq, nk, wo, na, nf, gateup, down, no, *extra):
  text = bool(extra)
  n, heads = x.shape[0], 4 if text else 12
  dim = wo[0].shape[0] * 8 // heads if text else 64
  y = project(norm(x, ni), qkv)
  h = heads * dim
  kv = (y.shape[1] - h) // 2
  q, k, v = (t.reshape(n, -1, dim) for t in y.split([h, kv, kv], dim=1))
  q = rotate(norm(q, nq), cos, sin)
  k = rotate(norm(k, nk), cos, sin)
  v = norm(v)

  def expand(t):
    return t.unsqueeze(2).expand(n, t.shape[1], heads // t.shape[1], dim).reshape(n, heads, dim).transpose(0, 1)

  if text:
    logits = q.transpose(0, 1).dot(expand(k).transpose(1, 2), dtype=dtypes.float32)
    att = (logits + mask).softmax().cast(x.dtype)
    y = att.dot(expand(v), dtype=dtypes.float32).cast(x.dtype).transpose(0, 1).reshape(n, -1)
  elif not dp4.use_slop(x):
    y = project(_attention_ref(q, k, v), wo)
  else:
    y = dp4.vision_attention(q, k, v, wo)
  x = x + norm(project(y, wo, stored=True) if text else y, na)
  y = norm(x, nf)
  gate, up = project(y, gateup).chunk(2, dim=1)
  x = x + norm(project(gate.gelu() * up, down), no)
  if text:
    g, p, scale, mult = extra
    x = (x + norm(project(project(x, g, stored=True).gelu() * ple, p), scale)) * mult
  return x.contiguous().realize()


class SearchModel:
  def __init__(self, path):
    self.dtype = np.float16
    self.scales = json.loads((ROOT / 'litert-activations.json').read_text())
    self.tokenizer = Tokenizer.from_file(str(path / 'tokenizer.json'))
    self.encoders = {}
    self.inputs = {}
    self.masks = {}
    self.vision_jit = TinyJit(self.encode_photo, prune=True)
    self.weights = Weights(path)
    self.start = self.tokens([2, 255999])
    self.w = {}
    w = self.weights.read
    pos = w('pos.x')[:, :GRID].T[None] + w('pos.y')[:, :GRID].T[:, None]
    # LiteRT's entry projection consumes [0,1] pixels. Our patches are centered on zero.
    proj = w('vision_tower.patch_embedder.input_proj') * 0.5
    self.position = self.tensor(pos.reshape(-1, 768) + w('bias') + proj.sum(1))
    for name in self.weights.info:
      if name in ['language_model.embed_tokens', 'pos.x', 'pos.y', 'bias']:
        continue
      if name == 'vision_tower.patch_embedder.input_proj':
        self.w[name] = self.tensor(proj)
      else:
        self.w[name] = self.load(name)
    self.end = self.w['end_of_vision'].reshape(1, 512).cat(self.tokens([1]), dim=0).realize()

  def upload(self, array):
    # Calls are serialized by the search worker. The previous result has been read back before reuse.
    key = array.shape, array.dtype
    if key not in self.inputs:
      self.inputs[key] = Tensor.empty(
        *array.shape, dtype={np.uint8: dtypes.uint8, np.float16: dtypes.half, np.float32: dtypes.float}[array.dtype.type]
      ).realize()
    t = self.inputs[key]
    buf = t.uop.buffer.ensure_allocated()
    if buf.get_storage().host is None:
      raise RuntimeError('Expected a host-mapped input buffer')
    buf.as_memoryview(allow_zero_copy=True)[:] = memoryview(array).cast('B')
    return t

  def image(self, img):
    return self.unit(self.vision_jit(self.upload(pixel_patches(img))).numpy())

  def encode_photo(self, pixels):
    # All 64 pooled patches and four special tokens are valid, so this capture needs no padding mask.
    x = self.vision((pixels.float() / 127.5 - 1.0).half().contiguous())
    n = x.shape[0]
    w = self.w
    ple = gemm(x.T.contiguous(), w['language_model.ple.per_layer_model_projection'].T.contiguous())
    ple = (
      norm(ple.reshape(n, 24, 512) * (512**-0.5), w['language_model.ple.per_layer_projection_norm'])
      .transpose(0, 1)
      .contiguous()
      .realize()
    )
    for i in range(24):
      x = self.layer(x, i, 0.0, ple[i].clone().realize())
    pooled = norm(x, w['language_model.norm']).float().mean(0)
    return base_project(pooled, w['language_model.embedding_projection'].float()).realize()

  def query(self, text):
    ids = self.tokenizer.encode(PREFIX + text.strip()).ids
    if len(ids) > QUERY_LEN:
      raise ValueError('Try a shorter phrase')
    size = 16 if len(ids) <= 16 else QUERY_LEN
    x = self.weights.read('language_model.embed_tokens', ids + [0] * (size - len(ids)))
    embeddings = self.upload((x * np.sqrt(512.0)).astype(np.float16))
    if len(ids) not in self.masks:
      self.masks[len(ids)] = Tensor(np.where(np.arange(size) < len(ids), 0, -1e9).astype(np.float32)).realize()
    mask = self.masks[len(ids)]
    if size not in self.encoders:
      self.encoders[size] = TinyJit(self.encode_tensor, prune=True)
    result = self.encoders[size](embeddings, mask)
    return self.unit(result.numpy())

  def tokens(self, ids):
    return self.tensor(self.weights.read('language_model.embed_tokens', ids) * np.sqrt(512.0))

  def load(self, name):
    if '.layers.' not in name or self.weights.info[name][0] == 'FLOAT32':
      w = self.weights.read(name)
      return self.tensor(w.reshape(-1) if w.size == 1 else w)
    leaf = name.split('.', 3 if name.startswith('language_model') else 4)[-1]
    prefix = name[: -len(leaf)]
    if leaf in ['self_attn.k_proj', 'self_attn.v_proj', 'mlp.up_proj']:
      return None
    leaves = {
      'self_attn.q_proj': ['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj'],
      'mlp.gate_proj': ['mlp.gate_proj', 'mlp.up_proj'],
    }.get(leaf, [leaf])
    names = [prefix + key for key in leaves]

    if name in self.scales:
      inputs, outputs = zip(*(self.scales[key] for key in names))
      assert len(set(inputs)) == 1
      raw, scale = zip(*(self.weights.int8(key) for key in names))
      packed = np.concatenate(raw).view(np.float32).T.copy()
      # Q/K/V and gate/up can have different output scales despite sharing the same input.
      out = np.repeat(np.asarray(outputs, np.float32), [len(x) for x in raw])
      factor = np.concatenate(scale) * inputs[0] / out
      return Tensor(packed).realize(), [Tensor(np.array(v, np.float32)).realize() for v in ([1 / inputs[0]], factor, out)]
    packed, scales = zip(*(self.weights.int4(key) for key in names))
    return Tensor(np.concatenate(packed, axis=1).copy()).realize(), Tensor(np.concatenate(scales)).realize()

  def layer(self, x, i, mask, ple=None):
    vision = ple is None
    full = not vision and i % 6 == 5
    d, base = (64, 100) if vision else ((512, 1e6) if full else (256, 1e4))
    prefix = ('vision_tower.encoder' if vision else 'language_model') + f'.layers.{i}.'
    args = [self.w[prefix + k] for k in BASE + ([] if vision else EXTRA) if self.w[prefix + k] is not None]
    return block(x, *self.rotary(x.shape[0], d, base), mask, ple, *args)

  def tensor(self, x):
    return Tensor(np.ascontiguousarray(x, dtype=self.dtype)).realize()

  @lru_cache(None)
  def rotary(self, n, d, base):
    pos = np.indices((GRID, GRID))[::-1].reshape(2, -1).T if d == 64 else np.arange(n)[:, None]
    half = d // (2 * pos.shape[1])
    angle = pos[:, :, None] * (base ** (-np.arange(half) / half))
    return self.tensor(np.cos(angle)), self.tensor(np.sin(angle))

  def encode_tensor(self, x, mask):
    n = x.shape[0]
    w = self.w
    ple = base_project(x, w['language_model.ple.per_layer_model_projection']).reshape(n, 24, 512) * (512**-0.5)
    ple = norm(ple, w['language_model.ple.per_layer_projection_norm']).transpose(0, 1).contiguous().realize()
    for i in range(24):
      x = self.layer(x, i, mask, ple[i].clone().realize())
    y = norm(x, w['language_model.norm']).float()
    pooled = (y * (mask == 0).reshape(n, 1)).mean(0)
    return base_project(pooled, w['language_model.embedding_projection'].float()).realize()

  @staticmethod
  def unit(x):
    mag = np.linalg.norm(x)
    if not np.isfinite(mag) or mag < 1e-8:
      raise ValueError('Invalid embedding')
    return x / mag

  def vision(self, pixels):
    x = base_project(pixels, self.w['vision_tower.patch_embedder.input_proj']) + self.position
    x = x.contiguous().realize()
    for i in range(16):
      x = self.layer(x, i, 0.0)
    x = x.float().reshape(GRID // 3, 3, GRID // 3, 3, 768).mean((1, 3)).reshape(-1, 768)
    x = base_project(norm(x * np.sqrt(768.0).item()).cast(self.position.dtype), self.w['embed_vision.embedding_projection'])
    return self.start.cat(x, self.end, dim=0).contiguous().realize()
