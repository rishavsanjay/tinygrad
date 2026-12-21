"""Adreno packed signed dot projections. K counts 32-bit weight words."""
from tinygrad import UOp, dtypes
from tinygrad.uop.ops import AxisType, KernelInfo, Ops


def projection(int4:bool) -> UOp:
  m,n,k,a,b,q,lx,ly = (UOp.template(key, (1, 8192)) for key in ('m','n','k','a','b','q','lx','ly'))
  out = UOp.param(0, dtypes.half, m*n)
  x = UOp.param(1, dtypes.float, k*m*(2 if int4 else 1))
  w = UOp.param(2, dtypes.float, k*n)
  fac = UOp.param(3, dtypes.float, n)
  scale = UOp.param(4, dtypes.float, m if int4 else n)
  # Each work item accumulates an a x b tile, unrolling q reduction steps.
  gy,gx = UOp.range(m//(a*ly), 0, AxisType.GLOBAL), UOp.range(n//(b*lx), 1, AxisType.GLOBAL)
  loop = UOp.range(k//q, 2, AxisType.WEAK)
  du,dy,dx = (UOp.range(sz, i, AxisType.UPCAST) for i,sz in enumerate((q,a,b), 3))
  tx,ty = UOp.range(lx, 6, AxisType.LOCAL), UOp.range(ly, 7, AxisType.LOCAL)
  r,c,t = (gy*ly+ty)*a+dy, (gx*lx+tx)*b+dx, loop*q+du

  def dot(i:UOp, word:UOp) -> UOp:
    op = UOp.native('dot_4x8packed_ss_int({0},{1})', dtype=dtypes.int, fmt=True)
    return op.call(x.index(i*m+r).bitcast(dtypes.int), word, inline=True)

  word = w.index(t*n+c).bitcast(dtypes.int)
  if int4:
    # Align each nibble's sign with bit 7 of its byte. The dot is now scaled by 16.
    mask = 0xf0f0f0f0 - (1 << 32)
    acc = (dot(2*t, (word << 4) & mask) + dot(2*t+1, word & mask)).reduce(loop, du, arg=Ops.ADD)
    y = acc.cast(dtypes.float)*fac.index(c)*scale.index(r)*(1/(127*16))
  else:
    acc = dot(t, word).reduce(loop, du, arg=Ops.ADD)
    z = (acc.cast(dtypes.float)*fac.index(c)).clip(-128.0, 127.0)
    # Round to nearest even before applying the output scale.
    y = ((z + 12582912.0).bitcast(dtypes.int) - 0x4b400000).cast(dtypes.float)*scale.index(c)
  store = out.index(r*n+c).store(y.cast(dtypes.half)).end(gy, ty, dy, gx, tx, dx)
  return store.sink(arg=KernelInfo(name='adreno_int4' if int4 else 'adreno_int8', optimized=True))


def maxpack(wide:bool) -> UOp:
  """Quantize a row in one wave. Each lane packs four contiguous activations per step."""
  m,k = UOp.template('m',(1,8192)), UOp.template('k',(256,8192))
  out = UOp.param(0, dtypes.float, m*k//4)
  hi = UOp.param(1, dtypes.float, m)
  x = UOp.param(2, dtypes.float if wide else dtypes.half, m*k)
  r,lane = UOp.range(m, 0, AxisType.GLOBAL), UOp.range(64, 1, AxisType.LOCAL)
  j = UOp.range(k//256, 2, AxisType.UPCAST)
  data = [x.index(r*k + j*256 + 4*lane + i).cast(dtypes.float) for i in range(4)]
  high = data[0].abs()
  for v in data[1:]: high = high.maximum(v.abs())
  mx = UOp.native('sub_group_reduce_max({0})', dtype=dtypes.float, fmt=True).call(high.reduce(j, arg=Ops.MAX), inline=True)
  # FP32 producers use the same ten fraction bits for the scale as the FP16 path.
  if wide: mx = (mx.bitcast(dtypes.int) & -8192).bitcast(dtypes.float)
  mx = mx.maximum(1e-8)
  def quant(v:UOp) -> UOp:
    return ((v*(127.0/mx)).clip(-128.0,127.0) + 12582912.0).bitcast(dtypes.int) & 255
  a,b,c,d = [quant(v) for v in data]
  word = a | (b << 8) | (c << 16) | (d << 24)
  packed = out.index((lane+j*64)*m+r).store(word.bitcast(dtypes.float)).end(r, lane, j)
  scale = hi.index((lane < 1).where(r, UOp.invalid())).store(mx).end(r, lane)
  return UOp.sink(packed, scale, arg=KernelInfo(name='adreno_maxpack', optimized=True))
