"""Gemma vision attention and per-layer FP16 projection for Adreno."""
from tinygrad import UOp, dtypes
from tinygrad.uop.ops import AxisType, KernelInfo, Ops


def _dims(*names):
  return (UOp.template(key, (1, 16384)) for key in names)


def _tile(m, n, k, base):
  a, b, q, lx, ly = _dims('a', 'b', 'q', 'lx', 'ly')
  gy, gx = UOp.range(m//(a*ly), base, AxisType.GLOBAL), UOp.range(n//(b*lx), base+1, AxisType.GLOBAL)
  loop = UOp.range(k//q, base+2, AxisType.WEAK)
  du, dy, dx = (UOp.range(sz, i, AxisType.UPCAST) for i, sz in enumerate((q, a, b), base+3))
  tx, ty = UOp.range(lx, base+6, AxisType.LOCAL), UOp.range(ly, base+7, AxisType.LOCAL)
  return (gy*ly+ty)*a+dy, (gx*lx+tx)*b+dx, loop*q+du, (loop, du), (gy, ty, dy, gx, tx, dx)


def gemm() -> UOp:
  m, n, k = _dims('m', 'n', 'k')
  o, u, v = (UOp.param(i, dtypes.half, size) for i, size in enumerate((m*n, k*m, k*n)))
  r, c, t, reduce, axes = _tile(m, n, k, 0)
  y = (u.index(t*m+r) * v.index(t*n+c)).cast(dtypes.float).reduce(*reduce, arg=Ops.ADD)
  return o.index(r*n+c).store(y.cast(dtypes.half)).end(*axes).sink(arg=KernelInfo(name='gemma_gemm', optimized=True))


def scores() -> UOp:
  h, m, n, k, b, lx, ly = _dims('h', 'm', 'n', 'k', 'b', 'lx', 'ly')
  # Eight logits share a partial maximum, stored once per query.
  o, hi, u, v = (UOp.param(i, dtypes.half, size) for i, size in enumerate((h*m*n, h*(m//8)*n, h*k*m, h*k*n)))
  z, gy, gx = (UOp.range(sz, i, AxisType.GLOBAL) for i, sz in enumerate((h, m//(8*ly), n//(b*lx))))
  loop, du, dx = UOp.range(k//2, 3, AxisType.WEAK), UOp.range(2, 4, AxisType.UPCAST), UOp.range(b, 5, AxisType.UPCAST)
  tx, ty = UOp.range(lx, 6, AxisType.LOCAL), UOp.range(ly, 7, AxisType.LOCAL)
  r, c, t = gy*ly+ty, (gx*lx+tx)*b+dx, loop*2+du
  axes = (z, gy, ty, gx, tx, dx)
  stores, high = [], None
  for j in range(8):
    mul = u.index((z*k+t)*m+r*8+j) * v.index((z*k+t)*n+c)
    y = mul.cast(dtypes.float).reduce(loop, du, arg=Ops.ADD).cast(dtypes.half)
    stores.append(o.index((z*m+r*8+j)*n+c).store(y).end(*axes))
    high = y if high is None else high.maximum(y)
  stores.append(hi.index((z*(m//8)+r)*n+c).store(high).end(*axes))
  return UOp.sink(*stores, arg=KernelInfo(name='gemma_scores', optimized=True))


def attention() -> UOp:
  h, m, n, k = _dims('h', 'm', 'n', 'k')
  o, u, v = UOp.param(0, dtypes.float, h*(n//4)*m), UOp.param(1, dtypes.half, h*k*m), UOp.param(2, dtypes.half, h*k*n)
  hi, scale = UOp.param(3, dtypes.float, h*m), UOp.param(4, dtypes.float, 1)
  z = UOp.range(h, 0, AxisType.GLOBAL)
  r, c, t, reduce, axes = _tile(m, n//4, k, 1)
  x = u.index((z*k+t)*m+r)
  p = ((x.cast(dtypes.float) - hi.index(z*m+r)) * 1.44269504).exp2()
  total = p.reduce(*reduce, arg=Ops.ADD)

  def channel(i):
    val = v.index((z*k+t)*n+c*4+i)
    y = (p * val.cast(dtypes.float)).reduce(*reduce, arg=Ops.ADD) / total
    # Preserve the original image store's ten fraction bits before rounding to signed bytes.
    trunc = (y.bitcast(dtypes.int) & -8192).bitcast(dtypes.float)
    y = (trunc * scale.index(0)).clip(-128.0, 127.0)
    return ((y + 12582912.0).bitcast(dtypes.int) - 0x4B400000) & 255

  word = channel(0) | (channel(1) << 8) | (channel(2) << 16) | (channel(3) << 24)
  store = o.index((z*(n//4)+c)*m+r).store(word.bitcast(dtypes.float)).end(z, *axes)
  return store.sink(arg=KernelInfo(name='gemma_attention', optimized=True))
