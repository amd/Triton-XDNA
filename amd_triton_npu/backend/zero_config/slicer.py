# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""Slice a Triton kernel into load / compute / store parts.

For kernels whose load and store addresses depend only on the program id,
loop indices and scalar arguments, the kernel's own source is rewritten into
four kernels with the original control flow:

  census   counts each load/store site's executions per program and records
           the tile's shape and dtype (stores are not performed)
  gather   performs the loads; tile n of load site i of program p goes to
           T_i[p, n] (stores are not performed)
  compute  reads its tiles from T_i instead of memory and writes the value of
           store site j's n-th execution to R_j[p, n], cast to the pointer's
           element type as tl.store would
  scatter  performs the stores, the value read from R_j

The kernel's masks, `other`, wraps and dtype conversions all stay in gather and
scatter; compute sees dense static tiles only. On triton-cpu,
gather -> compute -> scatter reproduces the kernel bit for bit.
"""

import ast
import functools
import importlib.util
import inspect
import math
import re
import os
import textwrap

import torch
import triton.language as tl

from .toolchain import (
    AIRCC_ARGS,
    air_text as _air,
    build_key,
    cache_dir,
    compile_device,
    dispatch,
    opened,
    toolchain_env,
)  # noqa: E402

DEVCACHE = cache_dir("dev")
GEN_DIR = cache_dir("gen")

#: the core kernels (the rest run on triton-cpu)
CORE_MODES = ("core", "lcore", "wcore", "score", "rcore")
#: the cores' arithmetic stand-ins for selects and math: exact on finite
#: values in their domain, non-finite where they would differ
INEXACT = (
    "_sl_where",
    "_sl_where0",
    "_sl_maximum",
    "_sl_minimum",
    "_sl_log2",
    "_sl_rsqrt",
    "_sl_sqrt",
)

HELPERS = """
@triton.jit
def _sl_flat(x):
    if len(x.shape) == 0:
        return tl.broadcast_to(x, [1])
    else:
        return tl.reshape(x, [x.numel])


@triton.jit
def _sl_unflat(v, like):
    if len(like.shape) == 0:
        return tl.sum(v, axis=0)
    else:
        return tl.reshape(v, like.shape)


@triton.jit
def _sl_dcode(x):
    dt = x.dtype
    if dt.is_fp32():
        return 1
    elif dt.is_fp16():
        return 2
    elif dt.is_bf16():
        return 3
    elif dt.is_fp64():
        return 4
    elif dt.is_int1():
        return 5
    elif dt.is_int8():
        return 6
    elif dt.is_int16():
        return 7
    elif dt.is_int32():
        return 8
    elif dt.is_int64():
        return 9
    elif dt.is_uint8():
        return 10
    elif dt.is_uint16():
        return 11
    elif dt.is_uint32():
        return 12
    elif dt.is_uint64():
        return 13
    else:
        return 0


@triton.jit
def _sl_meta(META, i, x):
    base = META + i * 8
    tl.store(base + 0, x.numel)
    tl.store(base + 1, _sl_dcode(x))
    tl.store(base + 2, len(x.shape))
    for d in tl.static_range(len(x.shape)):
        tl.store(base + 3 + d, x.shape[d])


@triton.jit
def _sl_offs(like):
    # a tile's row-major element offsets in its own shape: a 2-D tile is
    # stored and loaded as 2-D (flattening it is a collapse_shape of an L1
    # buffer, whose lowering loses the memory space)
    if len(like.shape) == 2:
        return tl.arange(0, like.shape[0])[:, None] * like.shape[1] + tl.arange(0, like.shape[1])[None, :]
    else:
        return tl.arange(0, like.numel)


@triton.jit
def _sl_putw(T, idx, x):
    # the wide route's store: a scalar as a 1-element tile computed by the
    # core (x + 0), which the schedule writes through L1 by a DMA like any
    # block; a scalar store would write DDR from the core
    # (16 copies in a slot of 16: a tile of one element at a run-time offset
    # is a loop of scalar stores to triton-shared; the host reads the first)
    if len(x.shape) == 0:
        tl.store(T + idx * 16 + tl.arange(0, 16), x + tl.zeros([16], x.dtype))
    else:
        _sl_put(T, idx, x)


@triton.jit
def _sl_getw(T, idx, like):
    # the wide route's result, as _sl_putw stores it
    if len(like.shape) == 0:
        return tl.load(T + idx * 16)
    else:
        return _sl_get(T, idx, like)


@triton.jit
def _sl_put(T, idx, x):
    # (a scalar as a scalar store: a 1-element tensor at a run-time offset
    # is not a structured access to triton-shared)
    if len(x.shape) == 0:
        tl.store(T + idx, x)
    elif len(x.shape) <= 2:
        n: tl.constexpr = x.numel
        tl.store(T + idx * n + _sl_offs(x), x)
    else:
        n: tl.constexpr = x.numel
        tl.store(T + idx * n + tl.arange(0, n), _sl_flat(x))


@triton.jit
def _sl_get(T, idx, like):
    if len(like.shape) == 0:
        return tl.load(T + idx)
    elif len(like.shape) <= 2:
        n: tl.constexpr = like.numel
        return tl.load(T + idx * n + _sl_offs(like))
    else:
        n: tl.constexpr = like.numel
        return _sl_unflat(tl.load(T + idx * n + tl.arange(0, n)), like)


@triton.jit
def _sl_exp2(x):
    # 2^x from the cores' arithmetic (no exp on AIE2P f32): 2^n by exponent
    # bits, 2^f (f in [0, 1)) by a degree-6 polynomial (rel. err ~1e-7)
    xc = tl.minimum(tl.maximum(x, -126.0), 127.0)
    n = xc.to(tl.int32)
    n = tl.where(n.to(tl.float32) > xc, n - 1, n)
    f = xc - n.to(tl.float32)
    p = 0.00021540509294780408
    p = p * f + 0.0012482881915497068
    p = p * f + 0.009674545854496952
    p = p * f + 0.055485322480046034
    p = p * f + 0.24022940018784514
    p = p * f + 0.6931470281974943
    p = p * f + 1.0
    s = ((n + 127) * 8388608).to(tl.float32, bitcast=True)
    return tl.where(x < -126.0, 0.0, p * s)


@triton.jit
def _sl_exp(x):
    return _sl_exp2(x * 1.4426950408889634)


@triton.jit
def _sl_maxop(a, b):
    return tl.where(a > b, a, b)


@triton.jit
def _sl_minop(a, b):
    return tl.where(a < b, a, b)


@triton.jit
def _sl_max(x, axis=None, keep_dims=False):
    # AIE2P has no f32 vector max/min: reduce in bf16 (monotonic rounding,
    # so this is the f32 max rounded to bf16)
    if x.dtype.is_fp32():
        return tl.reduce(x.to(tl.bfloat16), axis, _sl_maxop, keep_dims=keep_dims).to(tl.float32)
    else:
        return tl.max(x, axis, keep_dims=keep_dims)


@triton.jit
def _sl_min(x, axis=None, keep_dims=False):
    if x.dtype.is_fp32():
        return tl.reduce(x.to(tl.bfloat16), axis, _sl_minop, keep_dims=keep_dims).to(tl.float32)
    else:
        return tl.min(x, axis, keep_dims=keep_dims)


@triton.jit
def _sl_bfr(x):
    # an f32 value as the cores' bf16 ops see it
    if x.dtype.is_fp32():
        return x.to(tl.bfloat16).to(tl.float32)
    else:
        return x


@triton.jit
def _sl_exp_bf(x):
    return _sl_bfr(tl.exp(_sl_bfr(x)))


@triton.jit
def _sl_tanh_bf(x):
    return _sl_bfr(tl.extra.cuda.libdevice.tanh(_sl_bfr(x)))


@triton.jit
def _sl_rbf(x):
    # x rounded to bf16, as bf16. Through a select: mlir-aie's UPSOp::fold
    # drops a bare f32 -> bf16 -> f32 round trip (ups(srs(x)) -> x)
    b = x.to(tl.bfloat16)
    return tl.where(b == b, b, tl.zeros(b.shape, tl.bfloat16))


@triton.jit
def _sl_exp_core(x):
    # e^x on the cores to bf16 precision, as the decode kernels'
    # exp2_f32: the cores' exp2 is exact only at integers, so 2^n by it and
    # 2^f by a polynomial; t = x log2(e) to f32 precision from bf16 parts.
    # (x below -87: 2^-126, as good as 0 in bf16; the clamp on the bf16
    # parts, as the cores select bf16 only.)
    L2EH: tl.constexpr = 1.4453125
    L2EM: tl.constexpr = -0.00262451171875
    xf = x.to(tl.float32)
    xh0 = _sl_rbf(xf)
    xm0 = _sl_rbf(xf - xh0.to(tl.float32))
    small = xh0 < -87.0
    xh = tl.where(small, tl.full(xh0.shape, -87.0, tl.bfloat16), xh0).to(tl.float32)
    xm = tl.where(small, tl.zeros(xm0.shape, tl.bfloat16), xm0).to(tl.float32)
    t = (xm * L2EH + xh * L2EM) + xh * L2EH
    n = (t + 12582912.0) - 12582912.0
    fb = _sl_rbf(t - n).to(tl.float32)
    p = _sl_rbf(fb * 0.0096435546875 + 0.0555041).to(tl.float32)
    p = _sl_rbf(fb * p + 0.2402265).to(tl.float32)
    p = _sl_rbf(fb * p + 0.6931472).to(tl.float32)
    p = fb * p + 1.0
    e2n = _sl_rbf(tl.exp2(n)).to(tl.float32)
    return _sl_rbf(e2n * _sl_rbf(p).to(tl.float32)).to(x.dtype)


@triton.jit
def _sl_asf(x, F: tl.constexpr):
    # a float scalar reaches the cores as its bits (a herd's run-time
    # parameters are i32)
    if F:
        return x.to(tl.float32, bitcast=True)
    else:
        return x


@triton.jit
def _sl_cst(x, V: tl.constexpr, I: tl.constexpr):
    # a run-time scalar of the wide route's program, its value made a
    # constant (I): not a herd run-time parameter, which each launch
    # iteration would rewrite (mlir-air sets the herd's lock to 1)
    if I:
        return V
    else:
        return x


@triton.jit
def _sl_par(x, P, k: tl.constexpr, F: tl.constexpr, I: tl.constexpr):
    # a run-time scalar of the launch route's program (I), from the
    # parameter block its stream brings: not a herd run-time parameter,
    # which each launch iteration would rewrite before the core has read
    # the last (mlir-air sets the herd's lock to 1, it does not add 1)
    if I:
        v = tl.load(P + k)
        if F:
            return v.to(tl.float32, bitcast=True)
        else:
            return v
    else:
        return x


@triton.jit
def _sl_full(shape, value, dtype, z):
    # tl.full from a run-time zero: a constant tensor becomes a global in
    # DDR, which the cores cannot read; a fill of a run-time value is a core
    # buffer
    return tl.full(shape, z.to(dtype) + value, dtype)


@triton.jit
def _sl_putU(T, slot, U, x):
    # tile x in slot `slot` (U elements a slot) of a stream buffer; a scalar
    # in lane 0 of 16, the others -0.0 (the core reads it as their sum,
    # _sl_gets)
    if len(x.shape) == 0:
        r = tl.arange(0, 16)
        tl.store(T + slot * U + r, tl.where(r == 0, x, -0.0))
    elif len(x.shape) <= 2:
        tl.store(T + slot * U + _sl_offs(x), x)
    else:
        n: tl.constexpr = x.numel
        tl.store(T + slot * U + tl.arange(0, n), _sl_flat(x))


@triton.jit
def _sl_putg(T, idx, x):
    # the wide route's gather: a scalar in a slot of 16, lane 0, the others
    # -0.0 (the core reads the slot as a block into L1 and sums it, _sl_getg:
    # it reads no L2 or DDR itself)
    if len(x.shape) == 0:
        r = tl.arange(0, 16)
        tl.store(T + idx * 16 + r, tl.where(r == 0, x, -0.0))
    else:
        _sl_put(T, idx, x)


@triton.jit
def _sl_getg(T, idx, like):
    if len(like.shape) == 0:
        return tl.sum(tl.load(T + idx * 16 + tl.arange(0, 16)), axis=0)
    else:
        return _sl_get(T, idx, like)


@triton.jit
def _sl_gets(B, like):
    # a stream slot's tile; a scalar read as the sum of its 16 lanes (x and
    # -0.0s: x exactly), a block load: two scalar loads of the slot buffer,
    # one after each FIFO read into it, would be taken for one (the FIFO
    # read becomes a copy from a fixed address)
    if len(like.shape) == 0:
        return tl.sum(tl.load(B + tl.arange(0, 16)), axis=0)
    else:
        return _sl_get(B, 0, like)


@triton.jit
def _sl_getU(T, slot, U, like):
    if len(like.shape) == 0:
        return tl.load(T + slot * U)
    elif len(like.shape) <= 2:
        return tl.load(T + slot * U + _sl_offs(like))
    else:
        n: tl.constexpr = like.numel
        return _sl_unflat(tl.load(T + slot * U + tl.arange(0, n)), like)


@triton.jit
def _sl_stile32(ptr, value):
    # what tl.store(ptr, value) writes, as f32: the cores' results travel as
    # f32, the host's scatter rounds them to the pointer's type
    return tl.broadcast_to(value, ptr.shape).to(tl.float32)


@triton.jit
def _sl_mbits(c):
    # a data-free tl.where condition as the cores take it: 1.0 / 0.0
    return tl.where(c, 1.0, 0.0).to(tl.float32)


@triton.jit
def _sl_getm(B, like):
    if len(like.shape) == 0:
        return tl.load(B)
    else:
        n: tl.constexpr = like.numel
        return _sl_unflat(tl.load(B + tl.arange(0, n)), like)


@triton.jit
def _sl_where0(m, a):
    # tl.where(mask, a, 0.) on the cores (no f32 select; bitwise selects
    # turn into i64 vector ops llvm-aie cannot lower): a * mask, exact for
    # finite a (but -a 0 = -0, and inf / NaN where masked off give NaN)
    return a.to(tl.float32) * m


@triton.jit
def _sl_where(m, a, b, z):
    return a.to(tl.float32) * m + b * (1.0 - m)


@triton.jit
def _sl_rsqrt_newton(x):
    # 1 / sqrt(x) on the cores (no sqrt there), as the decode kernels'
    # rms_norm: the bit-level first guess, then Newton steps (three: f32
    # precision); not >> 1, which mlir-aie makes a rounding SRS. For x a
    # positive normal float only.
    xf = x.to(tl.float32)
    i = 0x5F3759DF - xf.to(tl.int32, bitcast=True) // 2
    r = i.to(tl.float32, bitcast=True)
    r = r * (1.5 - 0.5 * xf * r * r)
    r = r * (1.5 - 0.5 * xf * r * r)
    r = r * (1.5 - 0.5 * xf * r * r)
    return r


@triton.jit
def _sl_in(c):
    # a condition as 1.0 / 0.0 in f32, by a bf16 select (the cores have no
    # f32 select)
    return tl.where(c, tl.full(c.shape, 1.0, tl.bfloat16), tl.zeros(c.shape, tl.bfloat16)).to(tl.float32)


@triton.jit
def _sl_domain(x, zero: tl.constexpr):
    # 1.0 where x is at least the smallest normal float (or, with `zero`,
    # +-0), 0.0 for negatives, subnormals and NaN. A scalar by its exponent
    # bits (scalar code has integer compares), which also gives 0.0 for inf;
    # a vector by a bf16 select, the compare the cores' vector schedules
    # take. (_sl_off adds what makes an inf non-finite.)
    xf = x.to(tl.float32)
    if len(xf.shape) == 0:
        b = xf.to(tl.int32, bitcast=True)
        e = b // 8388608
        ok = (e >= 1) & (e <= 254)
        if zero:
            ok = ok | ((b & 2147483647) == 0)
        return ok.to(tl.float32)
    else:
        ok = _sl_in(xf >= 1.1754943508222875e-38)
        if zero:
            ok = ok + _sl_in(xf == 0.0)
        return ok


@triton.jit
def _sl_off(ok, x):
    # +0 where ok is 1 and x finite, non-finite elsewhere: added to a result,
    # it leaves it, or makes it non-finite. 2^127 squared overflows in f32
    # and in bf16 (the cores' vector multiplies), where FLT_MAX is already
    # inf; x - x is NaN for an inf or a NaN x. (No divide, which the cores
    # run a lane at a time; no inf constant, which Peano's opt does not
    # parse.)
    xf = x.to(tl.float32)
    return (1.0 - ok) * 1.7014118346046923e38 * 1.7014118346046923e38 + (xf - xf)


@triton.jit
def _sl_rsqrt(x):
    # non-finite unless x is a positive normal float
    return _sl_rsqrt_newton(x) + _sl_off(_sl_domain(x, False), x)


@triton.jit
def _sl_sqrt(x):
    # x / sqrt(x), and 0 at 0 (the guess is finite there); non-finite unless
    # x is 0 or a positive normal float
    return x.to(tl.float32) * _sl_rsqrt_newton(x) + _sl_off(_sl_domain(x, True), x)


@triton.jit
def _sl_allset(c, ok, track: tl.constexpr):
    # a data-free tl.where condition's tiles all set so far (tracked as the
    # sites' addresses are, for the wide route to take such a mask as 1)
    if not track:
        return ok * 0
    f = _sl_flat(c).to(tl.int32)
    n: tl.constexpr = f.numel
    return ok & (tl.sum(f) == n).to(tl.int32)


@triton.jit
def _sl_addr(ptr, mask, cnt, d0, d1, ok, track: tl.constexpr):
    # a site's addresses, for the direct route: the tile's first address on
    # the first two executions, and whether every execution so far was a
    # whole contiguous tile (mask all set) at d0 + cnt (d1 - d0). Off
    # (track False) for the other routes: on a 128x64 tile triton-cpu takes
    # minutes to compile these reductions
    if not track:
        return d0, d1, ok * 0
    pf = _sl_flat(ptr).to(tl.int64)
    n: tl.constexpr = pf.numel
    r = tl.arange(0, n).to(tl.int64)
    a = tl.sum(tl.where(r == 0, pf, 0))
    esz: tl.constexpr = ptr.dtype.element_ty.primitive_bitwidth // 8
    good = tl.sum(tl.where(pf - a == r * esz, 0, 1)) == 0
    if mask is not None:
        good = good & (tl.sum(_sl_flat(mask).to(tl.int32)) == n)
    good = good & ((cnt < 2) | (a == d0 + cnt * (d1 - d0)))
    d0 = tl.where(cnt == 0, a, d0)
    d1 = tl.where(cnt == 1, a, d1)
    return d0, d1, ok & good.to(tl.int32)


@triton.jit
def _sl_div(a, b):
    # a / b on the cores: a vector divide is a scalar inv a lane there (a
    # softmax row's 1024 of them cost 20x the rest of it); by a scalar b,
    # one reciprocal and a vector multiply (within an ulp of f32)
    bb = b + tl.zeros([], tl.float32)
    if len(bb.shape) == 0:
        return a * (1.0 / bb)
    else:
        return a / b


@triton.jit
def _sl_exp2_core(x):
    # 2^x on the cores to bf16 precision, as _sl_exp_core with t = x
    xf = x.to(tl.float32)
    xh = _sl_rbf(xf)
    small = xh < -126.0
    t = tl.where(small, tl.full(xh.shape, -126.0, tl.bfloat16), xh).to(tl.float32) + \
        tl.where(small, tl.zeros(xh.shape, tl.bfloat16), _sl_rbf(xf - xh.to(tl.float32))).to(tl.float32)
    n = (t + 12582912.0) - 12582912.0
    fb = _sl_rbf(t - n).to(tl.float32)
    p = _sl_rbf(fb * 0.0096435546875 + 0.0555041).to(tl.float32)
    p = _sl_rbf(fb * p + 0.2402265).to(tl.float32)
    p = _sl_rbf(fb * p + 0.6931472).to(tl.float32)
    p = fb * p + 1.0
    e2n = _sl_rbf(tl.exp2(n)).to(tl.float32)
    return _sl_rbf(e2n * _sl_rbf(p).to(tl.float32)).to(x.dtype)


@triton.jit
def _sl_log2(x):
    # log2(x) on the cores (no log there), x a positive normal float: the bits as a
    # number, 2^-23 bits - 127 = e + f (Mitchell); log2(1 + f) by a degree-6
    # polynomial (|err| < 5e-6); float ops only
    xf = x.to(tl.float32)
    y0 = xf.to(tl.int32, bitcast=True).to(tl.float32) * 1.1920928955078125e-07 - 127.0
    # floor by rounding y0 - 0.5 (no f32 select on the cores): an integer y0
    # may give e = y0 - 1, f = 1, where the polynomial is log2(2) = 1 too
    e = ((y0 - 0.5) + 12582912.0) - 12582912.0
    f = y0 - e
    p = -0.026067318216543067
    p = p * f + 0.12191687684142066
    p = p * f - 0.27736778756843805
    p = p * f + 0.456895418295587
    p = p * f - 0.7178986301307653
    p = p * f + 1.4425170503608593
    # non-finite unless x is a positive normal float (0, subnormals,
    # negatives, inf and NaN are not what the bits encode as e + f)
    return (e + p * f + _sl_off(_sl_domain(x, False), x)).to(x.dtype)


@triton.jit
def _sl_maximum(a, b):
    # tl.maximum on the cores (an f32 max lowers to compares OR-ed for NaN,
    # an i1 vector op llvm-aie cannot lower): the larger by a bf16 compare,
    # blended arithmetically
    af = a.to(tl.float32)
    bf = b.to(tl.float32)
    c = af > bf
    m = tl.where(c, tl.full(c.shape, 1.0, tl.bfloat16), tl.zeros(c.shape, tl.bfloat16)).to(tl.float32)
    return af * m + bf * (1.0 - m)


@triton.jit
def _sl_minimum(a, b):
    af = a.to(tl.float32)
    bf = b.to(tl.float32)
    c = af < bf
    m = tl.where(c, tl.full(c.shape, 1.0, tl.bfloat16), tl.zeros(c.shape, tl.bfloat16)).to(tl.float32)
    return af * m + bf * (1.0 - m)


@triton.jit
def _sl_stile_npu(ptr, value):
    # _sl_stile on the cores: an f16 tile as f32 (the cores have no f16; the
    # host's scatter rounds it to f16 as the store would)
    if ptr.dtype.element_ty.is_fp16():
        return tl.broadcast_to(value, ptr.shape).to(tl.float32)
    else:
        return tl.broadcast_to(value, ptr.shape).to(ptr.dtype.element_ty)


@triton.jit
def _sl_stile(ptr, value):
    # the tile tl.store(ptr, value) writes: broadcast to the pointer, cast to
    # its element type
    return tl.broadcast_to(value, ptr.shape).to(ptr.dtype.element_ty)
"""

DCODE = {
    1: torch.float32,
    2: torch.float16,
    3: torch.bfloat16,
    4: torch.float64,
    5: torch.bool,
    6: torch.int8,
    7: torch.int16,
    8: torch.int32,
    9: torch.int64,
    10: torch.uint8,
    11: torch.uint16,
    12: torch.uint32,
    13: torch.uint64,
}

LOAD_ARGS = (
    "pointer",
    "mask",
    "other",
    "boundary_check",
    "padding_option",
    "cache_modifier",
    "eviction_policy",
    "volatile",
)
STORE_ARGS = (
    "pointer",
    "value",
    "mask",
    "boundary_check",
    "cache_modifier",
    "eviction_policy",
)


class NotSliceable(Exception):
    """The kernel is outside the class the slicer handles."""


def _call_args(call, names):
    out = dict(zip(names, call.args))
    for kw in call.keywords:
        out[kw.arg] = kw.value
    return out


class _Sites(ast.NodeVisitor):
    """Number the tl.load / tl.store calls in source order."""

    def __init__(self, tl_names):
        self.tl_names = tl_names
        self.loads, self.stores, self.wheres, self.masks = [], [], [], []
        self.desc = set()

    def kind(self, node):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            return None
        a = node.func.attr
        if (
            isinstance(node.func.value, ast.Name)
            and node.func.value.id in self.tl_names
        ):
            if a in ("load", "store"):
                return a
            if a.startswith("atomic_"):
                raise NotSliceable(f"tl.{a} at line {node.lineno}")
            return None
        # a tensor descriptor's desc.load(offsets) / desc.store(offsets, v)
        if a in ("load", "store") and node.args:
            self.desc.add(id(node))
            return a
        return None

    def visit_Call(self, node):
        k = self.kind(node)
        self.generic_visit(node)
        if k == "load":
            self.loads.append(node)
        elif k == "store":
            self.stores.append(node)
        elif (
            isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in self.tl_names
            and node.func.attr == "where"
            and len(node.args) == 3
        ):
            self.wheres.append(node)

    def find_masks(self, fdef):
        """The tl.where conditions that read no loaded data (cols < N):
        computed by the host, they reach the cores as tiles."""
        lids = {id(c) for c in self.loads}
        data = set()

        def has_data(e):
            return any(
                id(n) in lids or (isinstance(n, ast.Name) and n.id in data)
                for n in ast.walk(e)
            )

        changed = True
        while changed:
            changed = False
            for n in ast.walk(fdef):
                if isinstance(n, ast.Assign):
                    tg, rhs = n.targets, n.value
                elif isinstance(n, (ast.AugAssign, ast.AnnAssign)):
                    tg, rhs = [n.target], n.value
                else:
                    continue
                if rhs is None or not has_data(rhs):
                    continue
                for t in tg:
                    for x in ast.walk(t):
                        if isinstance(x, ast.Name) and x.id not in data:
                            data.add(x.id)
                            changed = True
        self.masks = [w for w in self.wheres if not has_data(w.args[0])]
        self.data = data


def _has_sites(src):
    return any(
        x in src for x in ("tl.load", "tl.store", ".load(", ".store(", "tl.atomic")
    )


def _inline(fdef, g, depth=0):
    """Inline into fdef the jit functions it calls that load or store, so
    that every site is in the kernel's own body: a call as a statement of its
    own (x = f(...), a, b = f(...), f(...)); the callee's locals renamed, its
    parameters bound by assignments, its one return (at its end) an
    assignment to the call's targets."""
    from triton.runtime.jit import JITFunction

    if depth > 8:
        raise NotSliceable("jit callees nested too deep")
    count = [0]

    def callee(call):
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Name):
            f = g.get(call.func.id)
            if isinstance(f, JITFunction) and _has_sites(f.src):
                return f
        return None

    def expand(call, f, targets):
        k = count[0]
        count[0] += 1
        cdef = ast.parse(textwrap.dedent(f.src)).body[0]
        if f.fn.__globals__ is not g:
            raise NotSliceable(f"{f.fn.__name__}: a jit callee from another module")
        cdef = _inline(cdef, g, depth + 1)
        params = [a.arg for a in cdef.args.args]
        defaults = dict(
            zip(params[len(params) - len(cdef.args.defaults) :], cdef.args.defaults)
        )
        bind = dict(zip(params, call.args))
        for kw in call.keywords:
            bind[kw.arg] = kw.value
        for p in params:
            if p not in bind:
                if p not in defaults:
                    raise NotSliceable(f"{f.fn.__name__}: argument {p} missing")
                bind[p] = defaults[p]
        local = set(params)
        assigned = set()
        for n in ast.walk(cdef):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                local.add(n.id)
                assigned.add(n.id)
        pre = f"_il{depth}_{k}_"
        # a constexpr parameter never reassigned: its argument in its place
        # (a local copy would no longer be a constexpr to Triton)
        const = {
            a.arg
            for a in cdef.args.args
            if a.annotation is not None
            and "constexpr" in ast.unparse(a.annotation)
            and a.arg not in assigned
        }
        import copy

        class Ren(ast.NodeTransformer):
            def visit_Name(self, node):
                if node.id in const and isinstance(node.ctx, ast.Load):
                    return copy.deepcopy(bind[node.id])
                if node.id in local:
                    node.id = pre + node.id
                return node

        body = [Ren().visit(st) for st in cdef.body]
        params = [p for p in params if p not in const]
        rets = [
            n
            for n in ast.walk(ast.Module(body=body, type_ignores=[]))
            if isinstance(n, ast.Return)
        ]
        if rets and not (len(rets) == 1 and body[-1] is rets[0]):
            raise NotSliceable(f"{f.fn.__name__}: a return before its end")
        out = [ast.Assign([ast.Name(pre + p, ast.Store())], bind[p]) for p in params]
        if rets:
            body = body[:-1]
            out += body
            if targets is not None:
                out.append(ast.Assign(targets, rets[0].value))
        else:
            out += body
        return out

    def block(stmts):
        out = []
        for st in stmts:
            for fld in ("body", "orelse"):
                if isinstance(getattr(st, fld, None), list) and getattr(st, fld):
                    setattr(st, fld, block(getattr(st, fld)))
            if isinstance(st, ast.Assign) and callee(st.value):
                out += expand(st.value, callee(st.value), st.targets)
                continue
            if isinstance(st, ast.Expr) and callee(st.value):
                out += expand(st.value, callee(st.value), None)
                continue
            for n in ast.walk(st):
                if callee(n):
                    raise NotSliceable(
                        f"{n.func.id}: a loading jit callee inside an expression"
                    )
            out.append(st)
        return out

    fdef.body = block(fdef.body)
    return ast.fix_missing_locations(fdef)


def _parse(stmt):
    return ast.parse(textwrap.dedent(stmt)).body


def _dot_of(node, tl_names):
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "dot"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id in tl_names
    )


def _find_chains(fdef, sites, tl_names):
    """GEMM chains: in a for loop, acc = tl.dot(a, b, acc) or acc += tl.dot(a, b),
    a and b names assigned in the loop only by a tl.load, acc set to tl.zeros
    just before the loop and used in the loop by the dot only."""
    lid = {id(c): i for i, c in enumerate(sites.loads)}
    chains = []

    def blocks(node):
        for f in ("body", "orelse"):
            b = getattr(node, f, None)
            if isinstance(b, list):
                yield b

    def visit(node, in_loop=False):
        for b in blocks(node):
            for k, st in enumerate(b):
                if isinstance(st, ast.For):
                    c = chain_in(b, k, st)
                    if c:
                        if in_loop:
                            # (the template computes a program's chain once;
                            # an outer loop would run it again)
                            raise NotSliceable(
                                f"a tl.dot accumulation inside another loop, "
                                f"line {st.lineno}"
                            )
                        chains.append(c)
                visit(st, in_loop or isinstance(st, (ast.For, ast.While)))

    def chain_in(b, k, loop):
        for st in loop.body:
            acc = dot = None
            if (
                isinstance(st, ast.Assign)
                and len(st.targets) == 1
                and isinstance(st.targets[0], ast.Name)
                and _dot_of(st.value, tl_names)
            ):
                d = st.value
                if (
                    len(d.args) == 3
                    and isinstance(d.args[2], ast.Name)
                    and d.args[2].id == st.targets[0].id
                    and not d.keywords
                ):
                    acc, dot = st.targets[0].id, d
            elif (
                isinstance(st, ast.AugAssign)
                and isinstance(st.op, ast.Add)
                and isinstance(st.target, ast.Name)
                and _dot_of(st.value, tl_names)
                and len(st.value.args) == 2
                and not st.value.keywords
            ):
                acc, dot = st.target.id, st.value
            if acc is None:
                continue
            if not all(isinstance(x, ast.Name) for x in dot.args[:2]):
                return None
            ops = []
            for x in dot.args[:2]:
                defs = [
                    s2
                    for s2 in ast.walk(loop)
                    if isinstance(s2, (ast.Assign, ast.AugAssign, ast.AnnAssign))
                    and any(
                        isinstance(t, ast.Name) and t.id == x.id
                        for t in (
                            s2.targets if isinstance(s2, ast.Assign) else [s2.target]
                        )
                    )
                ]
                if (
                    len(defs) != 1
                    or not isinstance(defs[0], ast.Assign)
                    or id(defs[0].value) not in lid
                ):
                    return None
                ops.append(lid[id(defs[0].value)])
            uses = [
                n for n in ast.walk(loop) if isinstance(n, ast.Name) and n.id == acc
            ]
            if len(uses) != (2 if isinstance(st, ast.Assign) else 1):
                return None
            init = b[k - 1] if k > 0 else None
            if not (
                isinstance(init, ast.Assign)
                and len(init.targets) == 1
                and isinstance(init.targets[0], ast.Name)
                and init.targets[0].id == acc
                and isinstance(init.value, ast.Call)
                and isinstance(init.value.func, ast.Attribute)
                and init.value.func.attr == "zeros"
            ):
                return None
            return dict(loop=loop, stmt=st, acc=acc, a=ops[0], b=ops[1])
        return None

    visit(fdef)
    return chains


def _core_math(body, tln, emu):
    """What the cores' schedule does to the math: f32 max/min reduced in
    bf16; with emu (on the host), also its bf16 casts of exp / tanh and of
    compares' operands, so the host computes what the cores do."""

    class R(ast.NodeTransformer):
        def visit_Attribute(self, node):
            # f16 is storage only: the cores compute it
            # as bf16
            self.generic_visit(node)
            if (
                isinstance(node.value, ast.Name)
                and node.value.id == tln
                and node.attr == "float16"
            ):
                node.attr = "bfloat16"
            return node

        def visit_Call(self, node):
            self.generic_visit(node)
            f = node.func
            # float("inf") as the largest f32: aiecc's Peano-compat IR writes
            # +inf as "+0x7FF0...", which Peano's opt does not parse
            if (
                isinstance(f, ast.Name)
                and f.id == "float"
                and len(node.args) == 1
                and isinstance(node.args[0], ast.Constant)
                and str(node.args[0].value).lower().lstrip("+-") == "inf"
            ):
                neg = str(node.args[0].value).startswith("-")
                return ast.Constant(
                    -3.4028234663852886e38 if neg else 3.4028234663852886e38
                )
            # tl.math.exp2 / tl.math.log2 as the cores compute them
            if (
                isinstance(f, ast.Attribute)
                and f.attr in ("exp2", "log2")
                and (
                    (isinstance(f.value, ast.Name) and f.value.id == tln)
                    or (
                        isinstance(f.value, ast.Attribute)
                        and f.value.attr == "math"
                        and isinstance(f.value.value, ast.Name)
                        and f.value.value.id == tln
                    )
                )
            ):
                node.func = ast.Name(
                    "_sl_exp2_core" if f.attr == "exp2" else "_sl_log2", ast.Load()
                )
                return node
            if (
                isinstance(f, ast.Attribute)
                and isinstance(f.value, ast.Name)
                and f.value.id == tln
                and f.attr in ("maximum", "minimum")
                and not emu
            ):
                node.func = ast.Name("_sl_" + f.attr, ast.Load())
                return node
            if (
                isinstance(f, ast.Attribute)
                and isinstance(f.value, ast.Name)
                and f.value.id == tln
            ):
                if f.attr in ("max", "min"):
                    node.func = ast.Name("_sl_" + f.attr, ast.Load())
                elif f.attr in ("sqrt", "rsqrt", "sqrt_rn"):
                    node.func = ast.Name(
                        "_sl_rsqrt" if f.attr == "rsqrt" else "_sl_sqrt", ast.Load()
                    )
                elif f.attr == "exp":
                    # (on the host too: what the cores compute)
                    node.func = ast.Name("_sl_exp_core", ast.Load())
            return node

        def visit_BinOp(self, node):
            self.generic_visit(node)
            if (
                isinstance(node.op, ast.Div)
                and not isinstance(node.right, ast.Constant)
                and not isinstance(node.left, ast.Constant)
            ):
                return ast.Call(
                    ast.Name("_sl_div", ast.Load()), [node.left, node.right], []
                )
            return node

        def visit_Compare(self, node):
            self.generic_visit(node)
            if emu:
                w = lambda e: (
                    e
                    if isinstance(e, ast.Constant)
                    else ast.Call(ast.Name("_sl_bfr", ast.Load()), [e], [])
                )
                node.left = w(node.left)
                node.comparators = [w(c) for c in node.comparators]
            return node

    return [R().visit(st) for st in body]


def _spill_accumulators(body, tln):
    """A tensor made by tl.zeros / tl.full before a for loop and updated in
    it (an accumulator, `acc += x`) lives in an L1 buffer across the loop's
    trips: loaded at the top of a trip, stored at its end, under a name of
    its own in the loop. Carried as a loop value it becomes a memref
    iter_arg, which the cores' lowering does not take."""
    count = [0]

    def ctor(v):
        # tl.zeros(...) / tl.full(...), or one with scalars added (m = tl.zeros(..) - inf)
        while isinstance(v, ast.BinOp) and isinstance(
            v.op, (ast.Add, ast.Sub, ast.Mult)
        ):
            v = v.left
        if (
            isinstance(v, ast.Call)
            and isinstance(v.func, ast.Attribute)
            and isinstance(v.func.value, ast.Name)
            and v.func.value.id == tln
            and v.func.attr in ("zeros", "full")
        ):
            a = dict(
                zip(
                    (
                        ("shape", "value", "dtype")
                        if v.func.attr == "full"
                        else ("shape", "dtype")
                    ),
                    v.args,
                )
            )
            a.update({k.arg: k.value for k in v.keywords})
            return (
                a.get("shape"),
                a.get("dtype") or ast.parse("tl.float32", mode="eval").body,
            )
        return None

    def assigned(stmts):
        out = set()
        for st in stmts:
            for n in ast.walk(st):
                if isinstance(n, (ast.Assign, ast.AugAssign)):
                    for t in (n.targets if isinstance(n, ast.Assign) else [n.target]):
                        if isinstance(t, ast.Name):
                            out.add(t.id)
        return out

    def block(stmts, outer=None):
        # name -> (shape, dtype) of its last tl.zeros / tl.full, the
        # enclosing blocks' included (an inlined helper's loop sits in an if)
        made = dict(outer or {})
        out = []
        for st in stmts:
            for f in ("body", "orelse"):
                if (
                    isinstance(getattr(st, f, None), list)
                    and getattr(st, f)
                    and not isinstance(st, ast.For)
                ):
                    setattr(st, f, block(getattr(st, f), made))
            if isinstance(st, ast.For):
                st.body = block(st.body, {})
            if (
                isinstance(st, ast.Assign)
                and len(st.targets) == 1
                and isinstance(st.targets[0], ast.Name)
            ):
                c = ctor(st.value)
                # (an inlined helper's parameter: x = acc carries acc's shape)
                if c is None and isinstance(st.value, ast.Name) and st.value.id in made:
                    c = made[st.value.id]
                if (
                    c
                    and c[0] is not None
                    and not (isinstance(c[0], (ast.List, ast.Tuple)) and not c[0].elts)
                ):
                    made[st.targets[0].id] = c
                else:
                    made.pop(st.targets[0].id, None)
            if isinstance(st, ast.For):
                after = []
                for v in sorted(assigned(st.body) & set(made)):
                    shape, dt = made.pop(v)
                    k = count[0]
                    count[0] += 1
                    sh = ast.unparse(shape)
                    dims = (
                        shape.elts if isinstance(shape, (ast.List, ast.Tuple)) else None
                    )
                    n = (
                        " * ".join(f"({ast.unparse(e)})" for e in dims)
                        if dims
                        else f"_sl_numel({sh})"
                    )
                    buf, inner = f"_sl_acc{k}", f"_sl_av{k}"
                    out += _parse(
                        f"_sl_accn{k}: tl.constexpr = {n}\n"
                        f"{buf} = air.alloc([_sl_accn{k}], {ast.unparse(dt)}, memory_space=air.L1)\n"
                        f"tl.store({buf} + tl.arange(0, _sl_accn{k}), tl.reshape({v}, [_sl_accn{k}]))"
                    )

                    class Ren(ast.NodeTransformer):
                        def visit_Name(self, node):
                            if node.id == v:
                                node.id = inner
                            return node

                    st.body = (
                        [
                            *_parse(
                                f"{inner} = tl.reshape(tl.load({buf} + tl.arange(0, _sl_accn{k})), {sh})"
                            )
                        ]
                        + [Ren().visit(x) for x in st.body]
                        + _parse(
                            f"tl.store({buf} + tl.arange(0, _sl_accn{k}), tl.reshape({inner}, [_sl_accn{k}]))"
                        )
                    )
                    after += _parse(
                        f"{v} = tl.reshape(tl.load({buf} + tl.arange(0, _sl_accn{k})), {sh})"
                    )
                out.append(st)
                out += after
                continue
            out.append(st)
        return out

    return block(body)


def _split_rows(stmts, has=None, resets=()):
    """The launch route's split of a program over its herd, a row a core: the one top-level
    loop that holds every load and store of the program, its iterations
    independent, dealt to the cores in turn. The loop
    `for i in range(a, b, s)` becomes `for k in range(_sl_TR)` with
    i = a + (k _sl_NC + _sl_c) s: _sl_TR iterations a core, those past the
    program's last on padding slots the host drops. Returns whether it split
    (else the program runs whole on one core)."""
    # (resets: statements at the head of each iteration, as the wide route's
    # site counters in closed form)
    has = has or (lambda st: "air.Channel" in ast.unparse(st))  # noqa: E731
    at = [k for k, st in enumerate(stmts) if has(st)]
    if len(at) != 1 or not isinstance(stmts[at[0]], ast.For):
        return False
    f = stmts[at[0]]
    it = f.iter
    fn = ast.unparse(it.func) if isinstance(it, ast.Call) else ""
    if (
        not (fn == "range" or fn.endswith(".range"))
        or not isinstance(f.target, ast.Name)
        or f.orelse
    ):
        return False
    if any(isinstance(n, (ast.Break, ast.Continue, ast.Return)) for n in ast.walk(f)):
        return False
    a = {k.arg: k.value for k in it.keywords}
    pos = list(it.args)
    if len(pos) == 1:
        start, step = "0", "1"
    else:
        start = ast.unparse(pos[0])
        step = (
            ast.unparse(pos[2])
            if len(pos) > 2
            else (ast.unparse(a["step"]) if "step" in a else "1")
        )
    # independent iterations: nothing the body assigns is read before the
    # body assigns it, nor after the loop (the slicer's own counters aside:
    # a core counts its own stream's slots)
    names = lambda t, ctx: {
        n.id
        for n in ast.walk(t)
        if isinstance(n, ast.Name)  # noqa: E731
        and isinstance(n.ctx, ctx)
        and not n.id.startswith("_sl_")
    }
    assigned = names(f, ast.Store) - {f.target.id}
    seen = set()
    for st in f.body:
        if isinstance(st, ast.Assign):
            reads, writes = names(st.value, ast.Load), set().union(
                *(names(t, ast.Store) for t in st.targets)
            )
        else:
            # (conservative: a nested block's temporaries count as reads)
            reads, writes = names(st, ast.Load), names(st, ast.Store)
            if isinstance(st, ast.AugAssign):
                reads |= writes
        if (reads & assigned) - seen:
            return False
        seen |= writes
    after = {
        n.id
        for st in stmts[at[0] + 1 :]
        for n in ast.walk(st)
        if isinstance(n, ast.Name)
    }
    if after & assigned:
        return False
    new = ast.parse(
        f"for _sl_k in range(_sl_TR):\n    {f.target.id} = ({start}) + (_sl_k * _sl_NC + _sl_c) * ({step})\n"
    ).body[0]
    new.body += [st for r in resets for st in ast.parse(r).body] + f.body
    stmts[at[0]] = new
    return True


class _Rewrite:
    """Rewrite the kernel body for one mode."""

    def __init__(self, mode, sites, tl_name, chains=()):
        self.mode = mode
        self.sites = sites
        self.tl = tl_name
        self.lid = {id(c): i for i, c in enumerate(sites.loads)}
        self.sid = {id(c): j for j, c in enumerate(sites.stores)}
        self.chains = {id(c["loop"]): (d, c) for d, c in enumerate(chains)}
        self.mid = {id(c): k for k, c in enumerate(sites.masks)}
        self.desc = sites.desc

    # -- per-site code -------------------------------------------------
    def load_stmts(self, call, i):
        src = ast.unparse(call)
        v = f"_sl_v{i}"
        # the stream route: every load site through one stream a program, in
        # the order the program runs them, a slot of U elements a tile
        if self.mode == "gather1":
            body = f"{v} = {src}\n_sl_putU(_sl_TA, _sl_pid * _sl_QS + _sl_q, _sl_U, {v})\n_sl_q = _sl_q + 1\n"
            return _parse(body), ast.Name(v, ast.Load())
        if self.mode in ("score", "rcore"):
            body = (
                f'air.ChannelGet("slIn", _sl_B, indices=[_sl_c, 0], sizes=[_sl_U])\n'
                f"{v} = _sl_gets(_sl_B, {src})\n_sl_q = _sl_q + 1\n"
            )
            return _parse(body), ast.Name(v, ast.Load())
        if self.mode == "scatter1":
            return _parse(f"{v} = {src}\n"), ast.Name(v, ast.Load())
        if self.mode == "dcore":
            body = (
                f'air.ChannelGet("dIn{i}", _sl_B{i}, indices=[_sl_c, 0], sizes=[_sl_NM{i}])\n'
                f"{v} = _sl_get(_sl_B{i}, 0, {src})\n"
            )
            return _parse(body), ast.Name(v, ast.Load())
        if self.mode == "range":
            return _parse(f"{v} = {src}\n"), ast.Name(v, ast.Load())
        idx = f"(_sl_pid * _sl_C{i} + _sl_n{i})"
        if self.mode == "census" and id(call) in self.desc:
            # (a descriptor's addresses are not tracked: no direct route)
            body = (
                f"{v} = {src}\n_sl_meta(_sl_META, {i}, {v})\n"
                f"_sl_ok_{i} = _sl_ok_{i} * 0\n_sl_n{i} = _sl_n{i} + 1\n"
            )
            return _parse(body), ast.Name(v, ast.Load())
        if self.mode == "census":
            a = _call_args(call, LOAD_ARGS)
            p = ast.unparse(a["pointer"])
            m = ast.unparse(a["mask"]) if a.get("mask") is not None else "None"
            body = (
                f"{v} = {src}\n_sl_meta(_sl_META, {i}, {v})\n"
                f"_sl_d0_{i}, _sl_d1_{i}, _sl_ok_{i} = _sl_addr({p}, {m}, _sl_n{i}, _sl_d0_{i}, _sl_d1_{i}, _sl_ok_{i}, _sl_TRACK)\n"
            )
        elif self.mode == "gather":
            body = f"{v} = {src}\n_sl_put(_sl_T{i}, {idx}, {v})\n"
        elif self.mode == "gatherw":
            # (a small load packed with the program's others of its size,
            # _sl_KL of them, at _sl_KR: one array, one transfer an iteration)
            body = (
                f"{v} = {src}\n_sl_putg(_sl_T{i}, {idx} * _sl_KL{i} + _sl_KR{i}, {v})\n"
            )
        elif self.mode == "wcore":
            body = f"{v} = _sl_getg(_sl_T{i}, {idx} * _sl_KL{i} + _sl_KR{i}, {src})\n"
        elif self.mode in ("compute", "post", "emu", "lcore"):
            body = f"{v} = _sl_get(_sl_T{i}, {idx}, {src})\n"
        elif self.mode in ("core", "score", "rcore"):
            body = f"{v} = _sl_get(_sl_B{i}, _sl_n{i}, {src})\n"
        else:  # scatter: the loads only feed the (dead) compute
            body = f"{v} = {src}\n"
        body += f"_sl_n{i} = _sl_n{i} + 1\n"
        return _parse(body), ast.Name(v, ast.Load())

    def store_stmts(self, call, j):
        a = _call_args(call, STORE_ARGS)
        p, val = ast.unparse(a["pointer"]), ast.unparse(a["value"])
        L = len(self.sites.loads)
        if id(call) in self.desc:
            return self.desc_store_stmts(call, j, val)
        if self.mode == "gather1":
            return []
        if self.mode == "range":
            return _parse(ast.unparse(call) + "\n")
        if self.mode == "dcore":
            k = L + j
            return _parse(
                f"_sl_put(_sl_O{j}, 0, _sl_stile32({p}, {val}))\n"
                f'air.ChannelPut("dOut{j}", _sl_O{j}, indices=[_sl_c, 0], sizes=[_sl_NM{k}])\n'
            )
        if self.mode in ("score", "rcore"):
            return _parse(
                f"_sl_put(_sl_O, 0, _sl_stile32({p}, {val}))\n"
                f'air.ChannelPut("slOut", _sl_O, indices=[_sl_c, 0], sizes=[_sl_Uo])\n'
                f"_sl_qo = _sl_qo + 1\n"
            )
        if self.mode == "scatter1":
            new = ast.Call(call.func, list(call.args), list(call.keywords))
            g = ast.parse(
                f"_sl_getU(_sl_RA, _sl_pid * _sl_QSo + _sl_qo, _sl_Uo, _sl_stile32({p}, {val}))",
                mode="eval",
            ).body
            if len(new.args) >= 2:
                new.args[1] = g
            else:
                new.keywords = [
                    k if k.arg != "value" else ast.keyword("value", g)
                    for k in new.keywords
                ]
            return _parse(ast.unparse(new) + "\n_sl_qo = _sl_qo + 1\n")
        idx = f"(_sl_pid * _sl_C{L + j} + _sl_m{j})"
        if self.mode == "census":
            m = ast.unparse(a["mask"]) if a.get("mask") is not None else "None"
            k = L + j
            body = (
                f"_sl_meta(_sl_META, {k}, _sl_stile({p}, {val}))\n"
                f"_sl_d0_{k}, _sl_d1_{k}, _sl_ok_{k} = _sl_addr({p}, {m}, _sl_m{j}, _sl_d0_{k}, _sl_d1_{k}, _sl_ok_{k}, _sl_TRACK)\n"
            )
        elif self.mode in ("gather", "gatherw"):
            body = ""
        elif self.mode in ("compute", "emu"):
            body = f"_sl_put(_sl_R{j}, {idx}, _sl_stile({p}, {val}))\n"
        elif self.mode == "lcore":
            # (results as f32: the host's scatter rounds them to the pointer's type)
            body = f"_sl_put(_sl_R{j}, {idx}, _sl_stile32({p}, {val}))\n"
        elif self.mode == "wcore":
            # (a scalar result packed with the others of the program, _sl_KN
            # of them, at _sl_KQ: one array, one transfer an iteration)
            # (_sl_KC: its cap, or 0 for a packed result, which the cores
            # write to the program's L2 record)
            body = (
                f"_sl_putw(_sl_R{j}, (_sl_pid * _sl_KC{j} + _sl_m{j}) * _sl_KN{j} + _sl_KQ{j}, "
                f"_sl_stile32({p}, {val}))\n"
            )
        elif self.mode == "core":
            body = f"_sl_put(_sl_O{j}, _sl_m{j}, _sl_stile({p}, {val}))\n"
        elif self.mode == "score":
            body = f"_sl_put(_sl_O{j}, _sl_m{j}, _sl_stile_npu({p}, {val}))\n"
        elif self.mode == "post":
            body = ast.unparse(call) + "\n"
        else:
            # (scatter; scatterw reads the wide route's results)
            get = "_sl_getw" if self.mode == "scatterw" else "_sl_get"
            new = ast.Call(call.func, list(call.args), list(call.keywords))
            g = ast.parse(
                f"{get}(_sl_R{j}, {idx}, _sl_stile({p}, {val}))", mode="eval"
            ).body
            if len(new.args) >= 2:
                new.args[1] = g
            else:
                new.keywords = [
                    k if k.arg != "value" else ast.keyword("value", g)
                    for k in new.keywords
                ]
            body = ast.unparse(new) + "\n"
        body += f"_sl_m{j} = _sl_m{j} + 1\n"
        return _parse(body)

    def desc_store_stmts(self, call, j, val):
        """desc.store(offsets, value): the tile is the value as it is."""
        L = len(self.sites.loads)
        k = L + j
        m = self.mode
        idx = f"(_sl_pid * _sl_C{k} + _sl_m{j})"

        def with_value(expr):
            new = ast.Call(call.func, list(call.args), list(call.keywords))
            new.args[1] = ast.parse(expr, mode="eval").body
            return ast.unparse(new) + "\n"

        if m == "census":
            body = f"_sl_meta(_sl_META, {k}, {val})\n_sl_ok_{k} = _sl_ok_{k} * 0\n"
        elif m in ("gather", "gather1", "gatherw"):
            body = ""
        elif m in ("compute", "emu"):
            body = f"_sl_put(_sl_R{j}, {idx}, {val})\n"
        elif m == "core":
            body = f"_sl_put(_sl_O{j}, _sl_m{j}, {val})\n"
        elif m in ("score", "rcore"):
            return _parse(
                f"_sl_put(_sl_O, 0, ({val}).to(tl.float32))\n"
                f'air.ChannelPut("slOut", _sl_O, indices=[_sl_c, 0], sizes=[_sl_Uo])\n'
                f"_sl_qo = _sl_qo + 1\n"
            )
        elif m in ("post", "range"):
            body = ast.unparse(call) + "\n"
        elif m == "scatter1":
            return _parse(
                with_value(
                    f"_sl_getU(_sl_RA, _sl_pid * _sl_QSo + _sl_qo, _sl_Uo, {val}).to(({val}).dtype)"
                )
                + "_sl_qo = _sl_qo + 1\n"
            )
        elif m in ("scatter", "scatterw"):
            get = "_sl_getw" if m == "scatterw" else "_sl_get"
            body = with_value(f"{get}(_sl_R{j}, {idx}, {val})")
        else:
            # (a mode such kernels never run in: fails only if compiled)
            return _parse(f'tl.static_assert(False, "descriptor store in mode {m}")\n')
        if m in ("range",):
            return _parse(body)
        return _parse(body + f"_sl_m{j} = _sl_m{j} + 1\n")

    def mask_stmts(self, call, k):
        """A data-free tl.where condition: counted (census), sent as a tile
        in the program's input stream (gather1), selected by bits (score)."""
        L, S = len(self.sites.loads), len(self.sites.stores)
        cond = ast.unparse(call.args[0])
        if self.mode == "census":
            body = (
                f"_sl_meta(_sl_META, {L + S + k}, {cond})\n_sl_x{k} = _sl_x{k} + 1\n"
                f"_sl_okm{k} = _sl_allset({cond}, _sl_okm{k}, _sl_TRACK)\n"
            )
            return _parse(body), call
        if self.mode == "gather1":
            body = f"_sl_putU(_sl_TA, _sl_pid * _sl_QS + _sl_q, _sl_U, _sl_mbits({cond}))\n_sl_q = _sl_q + 1\n"
            return _parse(body), call
        if self.mode == "gatherw":
            # (the wide route: a mask's tiles in an array of their own, as a
            # load's)
            body = f"_sl_put(_sl_TM{k}, _sl_pid * _sl_CM{k} + _sl_x{k}, _sl_mbits({cond}))\n_sl_x{k} = _sl_x{k} + 1\n"
            return _parse(body), call
        if self.mode == "wcore":
            # (a mask whose tiles are all set in every program, _sl_KM: 1)
            body = (
                f"if _sl_KM{k} == 1:\n    _sl_mi{k} = 1.0\nelse:\n"
                f"    _sl_mi{k} = _sl_get(_sl_TM{k}, _sl_pid * _sl_CM{k} + _sl_x{k}, _sl_mbits({cond}))\n"
                f"_sl_x{k} = _sl_x{k} + 1\n"
            )
        else:
            body = (
                f'air.ChannelGet("slIn", _sl_B, indices=[_sl_c, 0], sizes=[_sl_U])\n'
                f"_sl_mi{k} = _sl_getm(_sl_B, {cond})\n_sl_q = _sl_q + 1\n"
            )
        ea, eb = call.args[1:]
        a, b = ast.unparse(ea), ast.unparse(eb)
        zero = (
            lambda e: isinstance(e, ast.Constant)
            and e.value == 0
            and not (isinstance(e.value, float) and str(e.value).startswith("-"))
        )
        if zero(eb):
            new = f"_sl_where0(_sl_mi{k}, {a})"
        elif zero(ea):
            new = f"_sl_where0(1.0 - _sl_mi{k}, {b})"
        else:
            new = f"_sl_where(_sl_mi{k}, {a}, {b}, _sl_z)"
        return _parse(body), ast.parse(new, mode="eval").body

    # -- statements ----------------------------------------------------
    def hoist(self, expr):
        """Replace the loads in expr by names; return (prefix stmts, expr)."""
        pre = []
        rw = self

        class T(ast.NodeTransformer):
            def visit_Call(self, node):
                self.generic_visit(node)
                if id(node) in rw.mid and rw.mode in (
                    "census",
                    "gather1",
                    "score",
                    "rcore",
                    "gatherw",
                    "wcore",
                ):
                    s, new = rw.mask_stmts(node, rw.mid[id(node)])
                    pre.extend(s)
                    return new
                if id(node) in rw.lid:
                    s, name = rw.load_stmts(node, rw.lid[id(node)])
                    pre.extend(s)
                    return name
                if id(node) in rw.sid:
                    raise NotSliceable(
                        f"tl.store inside an expression, line {node.lineno}"
                    )
                return node

        if isinstance(expr, ast.IfExp):
            raise NotSliceable("conditional expression")
        return pre, T().visit(expr)

    def no_sites(self, node, what):
        for n in ast.walk(node):
            if id(n) in self.lid or id(n) in self.sid:
                raise NotSliceable(f"tl.load/tl.store in {what}, line {n.lineno}")

    def block(self, stmts):
        out = []
        for s in stmts:
            out.extend(self.stmt(s))
        return out or [ast.Pass()]

    def stmt(self, s):
        if isinstance(s, ast.Expr) and id(s.value) in self.sid:
            call = s.value
            pre = []
            for n, x in enumerate(call.args):
                p, call.args[n] = self.hoist(x)
                pre.extend(p)
            for x in call.keywords:
                p, x.value = self.hoist(x.value)
                pre.extend(p)
            # (the hoisted loads' names replace them in place)
            return pre + self.store_stmts(call, self.sid[id(call)])
        if isinstance(s, (ast.For, ast.While)):
            self.no_sites(s.iter if isinstance(s, ast.For) else s.test, "a loop header")
            chain = self.chains.get(id(s)) if self.mode == "post" else None
            if chain:
                d, c = chain
                s.body = [x for x in s.body if x is not c["stmt"]] or [ast.Pass()]
            s.body = self.block(s.body)
            s.orelse = self.block(s.orelse) if s.orelse else []
            if chain:
                # the chain's result, from the template
                acc = c["acc"]
                return [s] + _parse(f"{acc} = _sl_get(_sl_D{d}, _sl_pid, {acc})")
            return [s]
        if isinstance(s, ast.If):
            self.no_sites(s.test, "an if condition")
            s.body = self.block(s.body)
            s.orelse = self.block(s.orelse) if s.orelse else []
            return [s]
        if isinstance(s, ast.With):
            s.body = self.block(s.body)
            return [s]
        if isinstance(s, ast.Return):
            pre = []
            if s.value is not None:
                pre, s.value = self.hoist(s.value)
            return pre + self.exit_stmts() + [s]
        pre, new = self.hoist(s)
        return pre + [new]

    def core_entry(self):
        L, S = len(self.sites.loads), len(self.sites.stores)
        r = []
        for i in range(L):
            r += [
                f"_sl_B{i} = air.alloc([_sl_K{i}], _sl_T{i}.dtype.element_ty, memory_space=air.L1)",
                f"tl.store(_sl_B{i} + tl.arange(0, _sl_K{i}), tl.load(_sl_T{i} + _sl_pid * _sl_K{i} + tl.arange(0, _sl_K{i})))",
            ]
        for j in range(S):
            r += [
                f"_sl_O{j} = air.alloc([_sl_K{L + j}], _sl_R{j}.dtype.element_ty, memory_space=air.L1)"
            ]
        return r

    def exit_stmts(self):
        if self.mode == "core":
            L, S = len(self.sites.loads), len(self.sites.stores)
            return _parse(
                "\n".join(
                    f"tl.store(_sl_R{j} + _sl_pid * _sl_K{L + j} + tl.arange(0, _sl_K{L + j}), "
                    f"tl.load(_sl_O{j} + tl.arange(0, _sl_K{L + j})))"
                    for j in range(S)
                )
            )
        if self.mode != "census":
            return []
        L, S = len(self.sites.loads), len(self.sites.stores)
        W = L + S + len(self.sites.masks)
        lines = [f"tl.store(_sl_CNT + _sl_pid * {W} + {i}, _sl_n{i})" for i in range(L)]
        lines += [
            f"tl.store(_sl_CNT + _sl_pid * {W} + {L + j}, _sl_m{j})" for j in range(S)
        ]
        lines += [
            f"tl.store(_sl_CNT + _sl_pid * {W} + {L + S + k}, _sl_x{k})"
            for k in range(len(self.sites.masks))
        ]
        M = len(self.sites.masks)
        row = 3 * (L + S) + M
        for k in range(L + S):
            lines += [
                f"tl.store(_sl_ADDR + _sl_pid * {row} + {3 * k}, _sl_d0_{k})",
                f"tl.store(_sl_ADDR + _sl_pid * {row} + {3 * k + 1}, _sl_d1_{k})",
                f"tl.store(_sl_ADDR + _sl_pid * {row} + {3 * k + 2}, _sl_ok_{k}.to(tl.int64))",
            ]
        lines += [
            f"tl.store(_sl_ADDR + _sl_pid * {row} + {3 * (L + S) + k}, _sl_okm{k}.to(tl.int64))"
            for k in range(M)
        ]
        return _parse("\n".join(lines)) if lines else []

    def lcore_function(self, fdef, name, extra):
        """One program's compute on a herd: a launch
        iteration is a program; its ids come in as arguments (a herd's kernel
        may not read tl.program_id); its schedule splits its work over the
        herd's cores. Tiles are read from and results written to DDR stream
        buffers, at the program's slots."""
        L, S = len(self.sites.loads), len(self.sites.stores)
        tln = self.tl

        class P(ast.NodeTransformer):
            def visit_Call(self, node):
                self.generic_visit(node)
                f = node.func
                if (
                    isinstance(f, ast.Attribute)
                    and isinstance(f.value, ast.Name)
                    and f.value.id == tln
                    and f.attr in ("program_id", "num_programs")
                ):
                    a = node.args[0] if node.args else node.keywords[0].value
                    return ast.Name(
                        ("_sl_p" if f.attr == "program_id" else "_sl_G")
                        + str(ast.literal_eval(a)),
                        ast.Load(),
                    )
                return node

        user = _spill_accumulators([P().visit(st) for st in fdef.body], tln)
        init = ["_sl_pid = (_sl_p0 + _sl_G0 * (_sl_p1 + _sl_G1 * _sl_p2)).to(tl.int64)"]
        init += [f"_sl_n{i} = tl.full([], 0, tl.int64)" for i in range(L)]
        init += [f"_sl_m{j} = tl.full([], 0, tl.int64)" for j in range(S)]
        body = _parse("\n".join(init)) + self.block(user)
        const = lambda n: n.startswith(("_sl_G", "_sl_C"))
        fdef.args = ast.arguments(
            posonlyargs=[],
            args=[
                ast.arg(
                    n, ast.parse("tl.constexpr", mode="eval").body if const(n) else None
                )
                for n in extra
            ]
            + fdef.args.args,
            vararg=None,
            kwonlyargs=[],
            kw_defaults=[],
            kwarg=None,
            defaults=fdef.args.defaults,
        )
        fdef.name = name
        fdef.body = body
        fdef.decorator_list = [ast.parse("triton.jit", mode="eval").body]
        return fdef

    def wcore_function(self, fdef, name, extra):
        """The wide route: one program a launch
        iteration, its row loop dealt over the herd (core c the iterations
        c, c + _sl_NC, ...), each core's tiles read from and results written
        to DDR, whose blocks the schedule (rowwise.mlir) moves through L1 a
        loop at a time, as matmul's K loop. The DMAs' offsets are the
        runtime's to compute: a site's index is in closed form (its
        iteration), the kernel's run-time scalars constants (_sl_cst)."""
        L, S = len(self.sites.loads), len(self.sites.stores)
        tln = self.tl

        class P(ast.NodeTransformer):
            def visit_Call(self, node):
                self.generic_visit(node)
                f = node.func
                if (
                    isinstance(f, ast.Attribute)
                    and isinstance(f.value, ast.Name)
                    and f.value.id == tln
                    and f.attr in ("program_id", "num_programs")
                ):
                    a = node.args[0] if node.args else node.keywords[0].value
                    return ast.Name(
                        ("_sl_p" if f.attr == "program_id" else "_sl_G")
                        + str(ast.literal_eval(a)),
                        ast.Load(),
                    )
                return node

        # (no accumulators spilled to L1: the schedule keeps a loop's
        # accumulator a block at a time)
        user = [P().visit(st) for st in fdef.body]
        # A loop whose bounds come from the program's id (a persistent row
        # loop, tl.range(pid, n_rows, num_programs)) would make the id a herd
        # run-time parameter, which each launch iteration rewrites before the
        # core has read the last (mlir-air sets the herd's lock to 1). When
        # every program runs it the same _sl_WT times (the host checks), its
        # bounds become constants: for _sl_wk in range(_sl_WT), its variable
        # start + _sl_wk * step, which only the dead address arithmetic reads.
        pids = {"_sl_p0", "_sl_p1", "_sl_p2"}
        names = lambda e: {
            n.id for n in ast.walk(e) if isinstance(n, ast.Name)
        }  # noqa: E731
        tainted, grew = set(pids), True
        while grew:
            grew = False
            for st in user:
                for a in ast.walk(st):
                    if (
                        isinstance(a, (ast.Assign, ast.AnnAssign))
                        and a.value is not None
                        and names(a.value) & tainted
                    ):
                        tg = a.targets if isinstance(a, ast.Assign) else [a.target]
                        new = set().union(*(names(t) for t in tg)) - tainted
                        if new:
                            tainted |= new
                            grew = True
        self.wpid = False

        class Rows(ast.NodeTransformer):
            def visit_For(self, node):
                self.generic_visit(node)
                it = node.iter
                if not (
                    names(it) & tainted
                    and isinstance(it, ast.Call)
                    and isinstance(node.target, ast.Name)
                    and ast.unparse(it.func) in ("range", f"{tln}.range")
                    and 1 <= len(it.args) <= 3
                ):
                    return node
                a = [ast.unparse(x) for x in it.args]
                start, step = (
                    ("0", "1") if len(a) == 1 else (a[0], a[2] if len(a) == 3 else "1")
                )
                Rows.found = True
                head = ast.parse(
                    f"{node.target.id} = ({start}) + _sl_wk * ({step})"
                ).body
                new = ast.For(
                    ast.Name("_sl_wk", ast.Store()),
                    ast.parse("range(_sl_WT)", mode="eval").body,
                    head + node.body,
                    node.orelse,
                )
                return ast.fix_missing_locations(ast.copy_location(new, node))

        Rows.found = False
        user = [Rows().visit(st) for st in user]
        self.wpid = Rows.found
        rebind = []
        for a in fdef.args.args:
            if a.annotation is None or "constexpr" not in ast.unparse(a.annotation):
                rebind.append(a.arg)
                a.arg = "_sl_u_" + a.arg
        init = [
            "_sl_c = air.herd_id(0)",
            "_sl_pid = (_sl_p0 + _sl_G0 * (_sl_p1 + _sl_G1 * _sl_p2)).to(tl.int64)",
        ]
        init += [f"{n} = _sl_cst(_sl_u_{n}, _sl_V_{n}, _sl_I_{n})" for n in rebind]
        M = len(self.sites.masks)
        init += [f"_sl_n{i} = tl.full([], 0, tl.int64)" for i in range(L)]
        init += [f"_sl_m{j} = tl.full([], 0, tl.int64)" for j in range(S)]
        init += [f"_sl_x{k} = tl.full([], 0, tl.int64)" for k in range(M)]
        body = self.block(user)
        # (a site the rewritten row loop runs once an iteration: directly in
        # its body, under no loop or if -- its count a program is the loop's
        # trips, which the host checks are the same in every program)
        self.wtsite = None
        if self.wpid:

            def direct(sts):
                for st in sts:
                    if isinstance(st, (ast.For, ast.While, ast.If)):
                        continue
                    m = re.search(
                        r"_sl_(?:get|put|putw|getU|putU)\(_sl_(T|R)(\d+)\b",
                        ast.unparse(st),
                    )
                    if m:
                        return int(m.group(2)) + (L if m.group(1) == "R" else 0)
                return None

            for a in (x for st in body for x in ast.walk(st)):
                if (
                    isinstance(a, ast.For)
                    and isinstance(a.target, ast.Name)
                    and a.target.id == "_sl_wk"
                ):
                    self.wtsite = direct(a.body)
                    break
            if self.wtsite is None:
                self.wpid = False
                self.wrows_unknown = True
        it = "(_sl_k * _sl_NC + _sl_c).to(tl.int64)"
        self.split = _split_rows(
            body,
            has=lambda st: re.search(r"_sl_(get|put)\(_sl_(T|R|TM)\d", ast.unparse(st))
            is not None,
            resets=(
                [f"_sl_n{i} = {it}" for i in range(L)]
                + [f"_sl_m{j} = {it}" for j in range(S)]
                + [f"_sl_x{k} = {it}" for k in range(M)]
            ),
        )
        const = lambda n: n in ("_sl_NC", "_sl_TR", "_sl_WT") or n.startswith(
            ("_sl_G", "_sl_C", "_sl_V_", "_sl_I_", "_sl_K")
        )  # noqa: E731
        fdef.args = ast.arguments(
            posonlyargs=[],
            args=[
                ast.arg(
                    n, ast.parse("tl.constexpr", mode="eval").body if const(n) else None
                )
                for n in extra
            ]
            + fdef.args.args,
            vararg=None,
            kwonlyargs=[],
            kw_defaults=[],
            kwarg=None,
            defaults=fdef.args.defaults,
        )
        fdef.name = name
        fdef.body = _parse("\n".join(init)) + body
        fdef.decorator_list = [ast.parse("triton.jit", mode="eval").body]
        return fdef

    def score_function(self, fdef, name, extra):
        """The streaming core: each wave, its program's tiles in over
        channels, the kernel's body on them, its results out."""
        L, S = len(self.sites.loads), len(self.sites.stores)
        if any(isinstance(n, ast.Return) for n in ast.walk(fdef)):
            raise NotSliceable("return in the kernel body (streaming core)")
        tln = self.tl

        class P(ast.NodeTransformer):
            def visit_Call(self, node):
                self.generic_visit(node)
                f = node.func
                if (
                    isinstance(f, ast.Attribute)
                    and isinstance(f.value, ast.Name)
                    and f.value.id == tln
                    and f.attr in ("program_id", "num_programs")
                ):
                    a = node.args[0] if node.args else node.keywords[0].value
                    return ast.Name(
                        ("_sl_p" if f.attr == "program_id" else "_sl_G")
                        + str(ast.literal_eval(a)),
                        ast.Load(),
                    )
                return node

        user = [P().visit(st) for st in fdef.body]
        user = _spill_accumulators(user, tln)
        if self.mode == "dcore":
            pre = ["_sl_c = air.herd_id(0)"]
            pre += [
                f"_sl_B{i} = air.alloc([_sl_NM{i}], tl.float32, memory_space=air.L1)"
                for i in range(L)
            ]
            pre += [
                f"_sl_O{j} = air.alloc([_sl_NM{L + j}], tl.float32, memory_space=air.L1)"
                for j in range(S)
            ]
        else:
            pre = [
                "_sl_c = air.herd_id(0)",
                "_sl_B = air.alloc([_sl_U], _sl_DT, memory_space=air.L1)",
                "_sl_O = air.alloc([_sl_Uo], tl.float32, memory_space=air.L1)",
            ]
        if self.mode == "rcore":
            # the program: the launch iteration's, its ids and run-time
            # scalars from its parameter block
            pre.append("_sl_P = air.alloc([_sl_NP], tl.int32, memory_space=air.L1)")
            head = [
                'air.ChannelGet("slPar", _sl_P, indices=[_sl_c, 0], sizes=[_sl_NP])',
                "_sl_p0 = tl.load(_sl_P + 0)",
                "_sl_p1 = tl.load(_sl_P + 1)",
                "_sl_p2 = tl.load(_sl_P + 2)",
                "_sl_z = tl.load(_sl_P + 3)",
                "_sl_pid = (_sl_p0 + _sl_G0 * (_sl_p1 + _sl_G1 * _sl_p2)).to(tl.int64)",
            ]
        else:
            head = [
                "_sl_pid = tl.minimum(_sl_pb + _sl_w * _sl_NC + _sl_c, _sl_G0 * _sl_G1 * _sl_G2 - 1)",
                "_sl_p0 = _sl_pid % _sl_G0",
                "_sl_p1 = _sl_pid // _sl_G0 % _sl_G1",
                "_sl_p2 = _sl_pid // (_sl_G0 * _sl_G1)",
                "_sl_pid = _sl_pid.to(tl.int64)",
            ]
        head += [
            "_sl_q = tl.full([], 0, tl.int32)",
            "_sl_qo = tl.full([], 0, tl.int32)",
        ]

        # the user's runtime parameters rebound each wave: a parameter the
        # body reassigns (X += row * stride) is then not carried from wave to
        # wave (a dead loop-carried pointer stops triton-shared)
        class Z(ast.NodeTransformer):
            def visit_Call(self, node):
                self.generic_visit(node)
                f = node.func
                if (
                    isinstance(f, ast.Attribute)
                    and isinstance(f.value, ast.Name)
                    and f.value.id == tln
                ):
                    if f.attr == "zeros":
                        a = dict(zip(("shape", "dtype"), node.args))
                        a.update({k.arg: k.value for k in node.keywords})
                        if "dtype" not in a:
                            a["dtype"] = ast.parse("tl.float32", mode="eval").body
                        return ast.Call(
                            ast.Name("_sl_full", ast.Load()),
                            [
                                a["shape"],
                                ast.Constant(0),
                                a["dtype"],
                                ast.Name("_sl_z", ast.Load()),
                            ],
                            [],
                        )
                    if f.attr == "full":
                        a = dict(zip(("shape", "value", "dtype"), node.args))
                        a.update({k.arg: k.value for k in node.keywords})
                        return ast.Call(
                            ast.Name("_sl_full", ast.Load()),
                            [
                                a["shape"],
                                a["value"],
                                a["dtype"],
                                ast.Name("_sl_z", ast.Load()),
                            ],
                            [],
                        )
                return node

        user = [Z().visit(st) for st in user]
        uargs = fdef.args.args
        rebind = []
        for k, a in enumerate(uargs):
            if a.annotation is None or "constexpr" not in ast.unparse(a.annotation):
                rebind.append(a.arg)
                a.arg = "_sl_u_" + a.arg
        if self.mode == "rcore":
            head += [
                f"{n} = _sl_par(_sl_u_{n}, _sl_P, {4 + k}, _sl_F_{n}, _sl_I_{n})"
                for k, n in enumerate(rebind)
            ]
        else:
            head += [f"{n} = _sl_asf(_sl_u_{n}, _sl_F_{n})" for n in rebind]
        # a program that ran fewer loads / stores than the most of any takes
        # the rest of its slots: the streams stay a fixed size a program
        tail = (
            []
            if self.mode == "dcore"
            else [
                "for _sl_d in range(_sl_QS - _sl_q):",
                '    air.ChannelGet("slIn", _sl_B, indices=[_sl_c, 0], sizes=[_sl_U])',
                "for _sl_d in range(_sl_QSo - _sl_qo):",
                '    air.ChannelPut("slOut", _sl_O, indices=[_sl_c, 0], sizes=[_sl_Uo])',
            ]
        )
        if self.mode == "rcore":
            prog = self.block(user)
            self.split = _split_rows(prog)
            loop = _parse("\n".join(head)) + prog + _parse("\n".join(tail))
        else:
            loop = ast.parse("for _sl_w in range(_sl_NW):\n    pass").body[0]
            loop.body = (
                _parse("\n".join(head))
                + self.block(user)
                + (_parse("\n".join(tail)) if tail else [])
            )
            loop = [loop]
        const = lambda n: n in (
            "_sl_NC",
            "_sl_NW",
            "_sl_QS",
            "_sl_U",
            "_sl_QSo",
            "_sl_Uo",
            "_sl_DT",
            "_sl_TR",
            "_sl_K",
            "_sl_Ko",
            "_sl_NP",
        ) or n.startswith(
            (
                "_sl_G",
                "_sl_F",
                "_sl_I_",
                "_sl_NM",
                "_sl_OF",
                "_sl_SP",
                "_sl_SN",
                "_sl_CP",
            )
        )
        fdef.args = ast.arguments(
            posonlyargs=[],
            args=[
                ast.arg(
                    n, ast.parse("tl.constexpr", mode="eval").body if const(n) else None
                )
                for n in extra
            ]
            + fdef.args.args,
            vararg=None,
            kwonlyargs=[],
            kw_defaults=[],
            kwarg=None,
            defaults=fdef.args.defaults,
        )
        fdef.name = name
        fdef.body = _parse("\n".join(pre)) + loop
        fdef.decorator_list = [ast.parse("triton.jit", mode="eval").body]
        return fdef

    def function(self, fdef, name, extra):
        L, S = len(self.sites.loads), len(self.sites.stores)
        if self.mode in ("core", "score", "dcore", "emu", "lcore", "rcore", "wcore"):
            fdef.body = _core_math(fdef.body, self.tl, emu=self.mode == "emu")
        if self.mode in ("score", "dcore", "rcore"):
            return self.score_function(fdef, name, extra)
        if self.mode == "lcore":
            return self.lcore_function(fdef, name, extra)
        if self.mode == "wcore":
            return self.wcore_function(fdef, name, extra)
        if self.mode in ("core", "gather1", "scatter1", "range"):
            if self.mode == "core":
                # one program a core a wave; the last wave's spare cores redo
                # the last program (the same values to the same slots)
                init = [
                    "_sl_pid = tl.minimum(_sl_wave * _sl_NC + air.herd_id(0), _sl_G0 * _sl_G1 * _sl_G2 - 1)",
                    "_sl_p0 = _sl_pid % _sl_G0",
                    "_sl_p1 = _sl_pid // _sl_G0 % _sl_G1",
                    "_sl_p2 = _sl_pid // (_sl_G0 * _sl_G1)",
                    "_sl_pid = _sl_pid.to(tl.int64)",
                ]
            else:
                # the stream's programs _sl_P0 on, one a host program; the
                # stream slot is the program's place in the chunk
                init = [
                    "_sl_lin = tl.program_id(0) + _sl_P0",
                    "_sl_p0 = _sl_lin % _sl_G0",
                    "_sl_p1 = _sl_lin // _sl_G0 % _sl_G1",
                    "_sl_p2 = _sl_lin // (_sl_G0 * _sl_G1)",
                    "_sl_pid = tl.program_id(0).to(tl.int64)",
                ]
            tln = self.tl

            class P(ast.NodeTransformer):
                def visit_Call(self, node):
                    self.generic_visit(node)
                    f = node.func
                    if (
                        isinstance(f, ast.Attribute)
                        and isinstance(f.value, ast.Name)
                        and f.value.id == tln
                        and f.attr in ("program_id", "num_programs")
                    ):
                        a = node.args[0] if node.args else node.keywords[0].value
                        ax = ast.literal_eval(a)
                        return ast.Name(
                            ("_sl_p" if f.attr == "program_id" else "_sl_G") + str(ax),
                            ast.Load(),
                        )
                    return node

            fdef.body = [P().visit(st) for st in fdef.body]

        else:
            init = [
                "_sl_pid = (tl.program_id(0) + tl.num_programs(0) * (tl.program_id(1)"
                " + tl.num_programs(1) * tl.program_id(2))).to(tl.int64)"
            ]
        if self.mode == "core":
            init += self.core_entry()
        init += [f"_sl_n{i} = tl.full([], 0, tl.int64)" for i in range(L)]
        init += [f"_sl_m{j} = tl.full([], 0, tl.int64)" for j in range(S)]
        init += [
            "_sl_q = tl.full([], 0, tl.int64)",
            "_sl_qo = tl.full([], 0, tl.int64)",
        ]
        init += [
            f"_sl_x{k} = tl.full([], 0, tl.int64)" for k in range(len(self.sites.masks))
        ]
        if self.mode == "census":
            for k in range(L + S):
                init += [
                    f"_sl_d0_{k} = tl.full([], 0, tl.int64)",
                    f"_sl_d1_{k} = tl.full([], 0, tl.int64)",
                    f"_sl_ok_{k} = tl.full([], 1, tl.int32)",
                ]
            init += [
                f"_sl_okm{k} = tl.full([], 1, tl.int32)"
                for k in range(len(self.sites.masks))
            ]
        body = _parse("\n".join(init)) + self.block(fdef.body)
        if not isinstance(body[-1], ast.Return):
            body += self.exit_stmts()
        args = fdef.args
        new_args = [
            ast.arg(
                n,
                (
                    ast.parse("tl.constexpr", mode="eval").body
                    if n in ("_sl_NC", "_sl_TRACK") or n.startswith("_sl_K")
                    else None
                ),
            )
            for n in extra
        ]
        fdef.args = ast.arguments(
            posonlyargs=[],
            args=new_args + args.args,
            vararg=None,
            kwonlyargs=[],
            kw_defaults=[],
            kwarg=None,
            defaults=args.defaults,
        )
        fdef.name = name
        fdef.body = body
        fdef.decorator_list = [ast.parse("triton.jit", mode="eval").body]
        return fdef


def _stream_aircc_args():
    """aircc arguments of the launch route's streaming devices."""
    return ("--air-channel-multiplexing=L1", "--omit-ping-pong-transform=L1")


def _classes(T):
    """Unique program rows of T [nprog, ...] by bits: (uniques, inverse)."""
    bits = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[
        T.element_size()
    ]
    u, inv = torch.unique(
        T.reshape(T.shape[0], -1).view(bits), dim=0, return_inverse=True
    )
    return u.view(T.dtype).reshape(len(u), *T.shape[1:]), inv


def kernel_deps(fn):
    """What JITFunction `fn`'s code depends on beyond its own text, as Triton
    keys it: its jit callees' sources (`cache_key`), and the values of the
    globals it reads now."""
    k = fn.cache_key
    return k, tuple(
        sorted(
            (name, repr(d.get(name)))
            for (name, _), (_, d) in fn.used_global_vals.items()
        )
    )


def _check_data_control(fdef, sites):
    """Raise NotSliceable when a loop's bounds or an if's condition depend on
    loaded data: how many times each site runs is counted once for a launch's
    shapes, and sizes the buffers of every later launch with them."""
    loads = {id(c) for c in sites.loads}
    for n in ast.walk(fdef):
        if isinstance(n, ast.For):
            head = n.iter
        elif isinstance(n, (ast.While, ast.If)):
            head = n.test
        else:
            continue
        for x in ast.walk(head):
            if id(x) in loads or (isinstance(x, ast.Name) and x.id in sites.data):
                raise NotSliceable(
                    f"control flow on loaded data, line {n.lineno} (the sites' "
                    "counts are taken once for the launch's shapes)"
                )


def _loads_after_stores(fdef, sites):
    """The arguments a load may read what the program stored before through
    them, with why: {name: reason}. The slices run every load (the gather)
    before any store (the scatter). A load after a store to the argument in
    the source, or with one in a loop around both (a later iteration's load),
    may. Programs are not ordered against one another, so only a program's
    own stores matter. (Which arguments are pointers the launch tells.)"""
    loads = {id(c) for c in sites.loads}

    def names(e):
        # (the names an address is computed from; loaded values are data)
        out, todo = set(), [e]
        while todo:
            n = todo.pop()
            if id(n) in loads:
                continue
            if isinstance(n, ast.Name):
                out.add(n.id)
            todo.extend(ast.iter_child_nodes(n))
        return out

    def address(call):
        if id(call) in sites.desc:  # desc.load(...) / desc.store(...)
            return call.func.value
        if call.args:
            return call.args[0]
        return next(k.value for k in call.keywords if k.arg == "pointer")

    params = [a.arg for a in fdef.args.args]
    derived = {p: {p} for p in params}
    changed = True
    while changed:
        changed = False
        for n in ast.walk(fdef):
            if isinstance(n, ast.Assign):
                targets, rhs = n.targets, n.value
            elif isinstance(n, (ast.AugAssign, ast.AnnAssign)) and n.value:
                targets, rhs = [n.target], n.value
            else:
                continue
            used = names(rhs)
            out = {
                x.id for t in targets for x in ast.walk(t) if isinstance(x, ast.Name)
            }
            for p in params:
                if used & derived[p] and not out <= derived[p]:
                    derived[p] |= out
                    changed = True
    parent = {}
    for n in ast.walk(fdef):
        for c in ast.iter_child_nodes(n):
            parent[id(c)] = n

    def loops(n):
        out = set()
        while id(n) in parent:
            n = parent[id(n)]
            if isinstance(n, (ast.For, ast.While)):
                out.add(id(n))
        return out

    def pos(n):
        return (n.lineno, n.col_offset)

    found = {}
    for p in params:
        st = [c for c in sites.stores if names(address(c)) & derived[p]]
        ld = [c for c in sites.loads if names(address(c)) & derived[p]]
        for s_ in st:
            for l_ in ld:
                if p not in found and (pos(s_) < pos(l_) or loops(s_) & loops(l_)):
                    found[p] = (
                        f"{p} is loaded (line {l_.lineno}) after a store to it "
                        f"(line {s_.lineno}): the slices load before they store"
                    )
    return found


class Sliced:
    def __init__(self, kernel):
        fn = (
            kernel.fn
            if hasattr(kernel, "fn") and not hasattr(kernel, "arg_names")
            else kernel
        )
        self.kernel = fn
        g = fn.fn.__globals__
        tl_names = tuple(k for k, v in g.items() if v is tl)
        src = textwrap.dedent(fn.src)
        tree = ast.parse(src)
        fdef = _inline(tree.body[0], g)
        src = ast.unparse(fdef)
        tree = ast.parse(src)
        fdef = tree.body[0]
        sites = _Sites(set(tl_names))
        sites.visit(fdef)
        sites.find_masks(fdef)
        self.M = len(sites.masks)
        # (the inlined kernel and its sites, for the templates' recognizers)
        self.fdef, self.sites = fdef, sites
        self._check_callees(fdef, g)
        self.L, self.S = len(sites.loads), len(sites.stores)
        if self.S == 0:
            raise NotSliceable("no tl.store")
        _check_data_control(fdef, sites)
        self.loads_after_stores = _loads_after_stores(fdef, sites)
        L, S = self.L, self.S
        caps = [f"_sl_C{k}" for k in range(L + S)]
        self.chains = _find_chains(fdef, sites, set(tl_names))
        modes = {
            "census": ["_sl_CNT", "_sl_META", "_sl_ADDR", "_sl_TRACK"] + caps,
            "gather": [f"_sl_T{i}" for i in range(L)] + caps,
            "gatherw": (
                [f"_sl_T{i}" for i in range(L)]
                + [f"_sl_TM{k}" for k in range(self.M)]
                + caps
                + [f"_sl_CM{k}" for k in range(self.M)]
                + [f"_sl_KL{i}" for i in range(L)]
                + [f"_sl_KR{i}" for i in range(L)]
            ),
            "compute": [f"_sl_T{i}" for i in range(L)]
            + [f"_sl_R{j}" for j in range(S)]
            + caps,
            "scatter": [f"_sl_R{j}" for j in range(S)] + caps,
            "scatterw": [f"_sl_R{j}" for j in range(S)] + caps,
        }
        modes["emu"] = list(modes["compute"])
        modes["range"] = ["_sl_P0", "_sl_G0", "_sl_G1", "_sl_G2"]
        modes["wcore"] = (
            [
                "_sl_p0",
                "_sl_p1",
                "_sl_p2",
                "_sl_NC",
                "_sl_TR",
                "_sl_WT",
                "_sl_G0",
                "_sl_G1",
                "_sl_G2",
            ]
            + [f"_sl_T{i}" for i in range(L)]
            + [f"_sl_R{j}" for j in range(S)]
            + [f"_sl_TM{k}" for k in range(self.M)]
            + caps
            + [f"_sl_CM{k}" for k in range(self.M)]
            + [f"_sl_KM{k}" for k in range(self.M)]
            + [f"_sl_KN{j}" for j in range(S)]
            + [f"_sl_KQ{j}" for j in range(S)]
            + [f"_sl_KC{j}" for j in range(S)]
            + [f"_sl_KL{i}" for i in range(L)]
            + [f"_sl_KR{i}" for i in range(L)]
            + [f"_sl_V_{p.name}" for p in fn.params if not p.is_constexpr]
            + [f"_sl_I_{p.name}" for p in fn.params if not p.is_constexpr]
        )
        modes["lcore"] = (
            ["_sl_p0", "_sl_p1", "_sl_p2", "_sl_G0", "_sl_G1", "_sl_G2"]
            + [f"_sl_T{i}" for i in range(L)]
            + [f"_sl_R{j}" for j in range(S)]
            + caps
        )
        modes["dcore"] = (
            ["_sl_NC", "_sl_NW", "_sl_G0", "_sl_G1", "_sl_G2"]
            + [f"_sl_NM{k}" for k in range(L + S)]
            + ["_sl_z", "_sl_pb"]
            + [f"_sl_F_{p.name}" for p in fn.params if not p.is_constexpr]
        )
        modes["gather1"] = [
            "_sl_TA",
            "_sl_QS",
            "_sl_U",
            "_sl_P0",
            "_sl_G0",
            "_sl_G1",
            "_sl_G2",
        ]
        modes["scatter1"] = [
            "_sl_RA",
            "_sl_QSo",
            "_sl_Uo",
            "_sl_P0",
            "_sl_G0",
            "_sl_G1",
            "_sl_G2",
        ]
        modes["score"] = (
            [
                "_sl_NC",
                "_sl_NW",
                "_sl_G0",
                "_sl_G1",
                "_sl_G2",
                "_sl_QS",
                "_sl_U",
                "_sl_QSo",
                "_sl_Uo",
                "_sl_DT",
            ]
            + ["_sl_z", "_sl_pb"]
            + [f"_sl_F_{p.name}" for p in fn.params if not p.is_constexpr]
        )
        modes["rcore"] = (
            [
                "_sl_p0",
                "_sl_p1",
                "_sl_p2",
                "_sl_NC",
                "_sl_TR",
                "_sl_K",
                "_sl_Ko",
                "_sl_G0",
                "_sl_G1",
                "_sl_G2",
                "_sl_QS",
                "_sl_U",
                "_sl_QSo",
                "_sl_Uo",
                "_sl_DT",
                "_sl_NP",
            ]
            + ["_sl_z", "_sl_pb"]
            + [f"_sl_F_{p.name}" for p in fn.params if not p.is_constexpr]
            + [f"_sl_I_{p.name}" for p in fn.params if not p.is_constexpr]
        )
        modes["core"] = (
            ["_sl_wave", "_sl_NC", "_sl_G0", "_sl_G1", "_sl_G2"]
            + [f"_sl_T{i}" for i in range(L)]
            + [f"_sl_R{j}" for j in range(S)]
            + caps
            + [f"_sl_K{k}" for k in range(L + S)]
        )
        if self.chains:
            modes["post"] = (
                [f"_sl_T{i}" for i in range(L)]
                + [f"_sl_D{d}" for d in range(len(self.chains))]
                + caps
            )
        self.extra = modes
        self.inexact = False
        out = [
            "import triton",
            "import triton.language as tl",
            "from triton.language.extra import air",
            HELPERS,
        ]
        for mode, extra in modes.items():
            t = ast.parse(src)
            s2 = _Sites(set(tl_names))
            s2.visit(t.body[0])
            s2.find_masks(t.body[0])
            ch = _find_chains(t.body[0], s2, set(tl_names)) if mode == "post" else ()
            rw = _Rewrite(mode, s2, tl_names[0] if tl_names else "tl", ch)
            f = rw.function(t.body[0], f"{fn.fn.__name__}__{mode}", extra)
            if mode == "rcore":
                self.rsplit = rw.split
            if mode == "wcore":
                self.wsplit = rw.split
                self.wpid = rw.wpid
                self.wtsite = rw.wtsite
                self.wrows_unknown = getattr(rw, "wrows_unknown", False)
            text = ast.unparse(ast.fix_missing_locations(f))
            if mode in CORE_MODES and any(h + "(" in text for h in INEXACT):
                self.inexact = True
            out.append(text)
        out.append(self._superkernel_src(fn, modes["core"]))
        out.append(self._launch_src(fn, modes["lcore"]))
        out.append(self._wide_src(fn, modes["wcore"]))
        out.append(self._stream_src(fn, modes["score"]))
        out.append(self._rstream_src(fn, modes["rcore"]))
        self.source = "\n\n\n".join(out) + "\n"
        os.makedirs(GEN_DIR, exist_ok=True)
        path = os.path.join(
            GEN_DIR, f"{fn.fn.__module__.replace('.', '_')}__{fn.fn.__name__}.py"
        )
        with open(path, "w") as fh:
            fh.write(self.source)
        spec = importlib.util.spec_from_file_location(os.path.basename(path)[:-3], path)
        mod = importlib.util.module_from_spec(spec)
        mod.__dict__.update({k: v for k, v in g.items() if not k.startswith("__")})
        spec.loader.exec_module(mod)
        self.k = {m: getattr(mod, f"{fn.fn.__name__}__{m}") for m in modes}
        self.k["sk"] = getattr(mod, f"{fn.fn.__name__}__sk")
        self.k["lsk"] = getattr(mod, f"{fn.fn.__name__}__lsk")
        self.k["wsk"] = getattr(mod, f"{fn.fn.__name__}__wsk")
        self.k["ssk"] = getattr(mod, f"{fn.fn.__name__}__ssk")
        self.k["rsk"] = getattr(mod, f"{fn.fn.__name__}__rsk")
        self.path = path

    @staticmethod
    def _launch_src(fn, lcore_extra):
        """The superkernel of the launch route: launched on the user's grid,
        an air.launch of it; each iteration one program, its compute on a
        herd of _sl_NC cores that the schedule _sl_S splits it over."""
        name = fn.fn.__name__
        user = []
        for p in fn.params:
            a = p.name + (": tl.constexpr" if p.is_constexpr else "")
            if p.default is not inspect.Parameter.empty:
                a += f" = {p.default!r}"
            user.append(a)
        rest = [n for n in lcore_extra if not n.startswith("_sl_p")]
        const = lambda n: n.startswith(("_sl_G", "_sl_C"))
        params = (
            ["_sl_NC: tl.constexpr", "_sl_S: tl.constexpr"]
            + [n + (": tl.constexpr" if const(n) else "") for n in rest]
            + user
        )
        hargs = ["_sl_q0", "_sl_q1", "_sl_q2"] + rest + [p.name for p in fn.params]
        return (
            f"@triton.jit\ndef {name}__lsk({', '.join(params)}):\n"
            f"    _sl_q0 = tl.program_id(0)\n    _sl_q1 = tl.program_id(1)\n    _sl_q2 = tl.program_id(2)\n"
            f"    air.herd({name}__lcore, ({', '.join(hargs)},), _sl_NC, _sl_S)\n"
        )

    @staticmethod
    def _superkernel_src(fn, core_extra):
        """The compute kernel on a herd of _sl_NC cores, a program a core,
        _sl_NW waves."""
        name = fn.fn.__name__
        user = []
        for p in fn.params:
            a = p.name + (": tl.constexpr" if p.is_constexpr else "")
            if p.default is not inspect.Parameter.empty:
                a += f" = {p.default!r}"
            user.append(a)
        rest = [n for n in core_extra if n not in ("_sl_wave", "_sl_NC")]
        params = (
            ["_sl_NW: tl.constexpr", "_sl_NC: tl.constexpr", "_sl_S: tl.constexpr"]
            + [n + (": tl.constexpr" if n.startswith("_sl_K") else "") for n in rest]
            + user
        )
        hargs = ["_sl_wave", "_sl_NC"] + rest + [p.name for p in fn.params]
        return (
            f"@triton.jit\ndef {name}__sk({', '.join(params)}):\n"
            f"    air.backend(stack_size=4096)\n"
            f"    for _sl_wave in range(_sl_NW):\n"
            f"        air.herd({name}__core, ({', '.join(hargs)},), _sl_NC, _sl_S)\n"
        )

    @staticmethod
    def _stream_src(fn, score_extra):
        """The streaming superkernel: per core, one
        strided DMA of its programs' input stream to a relay of two L2
        buffers in its column's memtile, on to the core, a slot (a tile) at a
        time; the output stream back the same way."""
        name = fn.fn.__name__
        user = []
        for p in fn.params:
            a = p.name + (": tl.constexpr" if p.is_constexpr else "")
            if p.default is not inspect.Parameter.empty:
                a += f" = {p.default!r}"
            user.append(a)
        const = lambda n: n in (
            "_sl_NC",
            "_sl_NW",
            "_sl_QS",
            "_sl_U",
            "_sl_QSo",
            "_sl_Uo",
            "_sl_DT",
        ) or n.startswith(
            ("_sl_G", "_sl_F", "_sl_NM", "_sl_OF", "_sl_SP", "_sl_SN", "_sl_CP")
        )
        params = (
            ["_sl_S: tl.constexpr"]
            + [n + (": tl.constexpr" if const(n) else "") for n in score_extra]
            + ["_sl_TA", "_sl_RA"]
            + user
        )
        hargs = score_extra + [p.name for p in fn.params]
        b = [
            "air.backend(stack_size=4096)",
            'air.Channel("slInL", size=[_sl_NC])',
            'air.Channel("slIn", size=[_sl_NC, 1])',
            'air.Channel("slOut", size=[_sl_NC, 1])',
            'air.Channel("slOutL", size=[_sl_NC])',
            "for _sl_c in tl.static_range(_sl_NC):",
            '    air.ChannelPut("slInL", _sl_TA, indices=[_sl_c], offsets=[0, 0, _sl_c * _sl_QS * _sl_U], '
            "sizes=[_sl_NW, _sl_QS, _sl_U], strides=[_sl_NC * _sl_QS * _sl_U, _sl_U, 1])",
            "for _sl_c in tl.static_range(_sl_NC):",
            "    _sl_a = air.alloc([_sl_U], _sl_DT, memory_space=air.L2, memtile_col=_sl_c)",
            "    _sl_b = air.alloc([_sl_U], _sl_DT, memory_space=air.L2, memtile_col=_sl_c)",
            '    air.ChannelGet("slInL", _sl_a, indices=[_sl_c], offsets=[0], sizes=[_sl_U])',
            '    air.ChannelGet("slInL", _sl_b, indices=[_sl_c], offsets=[0], sizes=[_sl_U])',
            '    air.ChannelPut("slIn", _sl_a, indices=[_sl_c, 0], offsets=[0], sizes=[_sl_U])',
            '    air.ChannelPut("slIn", _sl_b, indices=[_sl_c, 0], offsets=[0], sizes=[_sl_U])',
            f"air.herd({name}__score, ({', '.join(hargs)},), (_sl_NC, 1), _sl_S, name=\"{name}\", at=(0, 2))",
            "for _sl_c in tl.static_range(_sl_NC):",
            "    _sl_o = air.alloc([_sl_Uo], tl.float32, memory_space=air.L2, memtile_col=_sl_c)",
            '    air.ChannelGet("slOut", _sl_o, indices=[_sl_c, 0], offsets=[0], sizes=[_sl_Uo])',
            '    air.ChannelPut("slOutL", _sl_o, indices=[_sl_c], offsets=[0], sizes=[_sl_Uo])',
            "for _sl_c in tl.static_range(_sl_NC):",
            '    air.ChannelGet("slOutL", _sl_RA, indices=[_sl_c], offsets=[0, 0, _sl_c * _sl_QSo * _sl_Uo], '
            "sizes=[_sl_NW, _sl_QSo, _sl_Uo], strides=[_sl_NC * _sl_QSo * _sl_Uo, _sl_Uo, 1])",
        ]
        return f"@triton.jit\ndef {name}__ssk({', '.join(params)}):\n" + "".join(
            f"    {x}\n" for x in b
        )

    @staticmethod
    def _wide_src(fn, wcore_extra):
        """The wide route's superkernel: launched on the user's grid, an
        air.launch of it; each iteration one program on a herd of _sl_NC
        cores, its schedule _sl_S. A load site's tiles of the program (a
        row a core) come from DDR into an L2 buffer once, as matmul's A: the
        cores read their row's blocks from there as many times as their
        passes need (one DDR transfer an iteration, which the runtime folds
        over the launch; reading DDR once a pass does not fold)."""
        name = fn.fn.__name__
        user = []
        for p in fn.params:
            a = p.name + (": tl.constexpr" if p.is_constexpr else "")
            if p.default is not inspect.Parameter.empty:
                a += f" = {p.default!r}"
            user.append(a)
        rest = [
            n for n in wcore_extra if n not in ("_sl_p0", "_sl_p1", "_sl_p2", "_sl_NC")
        ]
        loads = [n for n in rest if re.fullmatch(r"_sl_TM?\d+", n)]
        xn = (
            lambda t: "_sl_X" + t[5:]
        )  # noqa: E731  (_sl_T3 -> _sl_X3, _sl_TM0 -> _sl_XM0)
        un = lambda t: "_sl_U" + t[5:]  # noqa: E731
        cn = lambda t: "_sl_C" + t[5:]  # noqa: E731
        const = lambda n: n in ("_sl_TR", "_sl_WT") or n.startswith(
            ("_sl_G", "_sl_C", "_sl_V_", "_sl_I_", "_sl_U", "_sl_K")
        )  # noqa: E731
        tiles = [t for t in loads if not t.startswith("_sl_TM")]
        results = [n for n in rest if re.fullmatch(r"_sl_R\d+", n)]
        params = (
            ["_sl_NC: tl.constexpr", "_sl_S: tl.constexpr"]
            + [n + (": tl.constexpr" if const(n) else "") for n in rest]
            + [f"{un(t)}: tl.constexpr" for t in loads]
            + [f"_sl_A{t[5:]}: tl.constexpr" for t in tiles]
            + [f"_sl_KG{t[5:]}: tl.constexpr" for t in tiles]
            + [f"_sl_KP{r[5:]}: tl.constexpr" for r in results]
            + [f"_sl_KS{r[5:]}: tl.constexpr" for r in results]
            + user
        )
        # (the loads' caps 0 in the cores: an L2 buffer holds this program's
        # tiles only, a core's at its index)
        hargs = (
            ["_sl_q0", "_sl_q1", "_sl_q2", "_sl_NC"]
            + [
                (
                    xn(n)
                    if n in loads
                    else (
                        "_sl_RR" + n[5:]
                        if n in results
                        else ("0" if n in [cn(t) for t in loads] else n)
                    )
                )
                for n in rest
            ]
            + [p.name for p in fn.params]
        )
        # (channels multiplexed into the cores: a block step's tiles of
        # several buffers through one; the passes over one buffer share a
        # channel by sequential loops -- the local mlir-air fix keeps the
        # multiplexing from interleaving those)
        mux = ', channel_multiplexing="L1"'
        b = [
            f"air.backend(stack_size=4096{mux})",
            "_sl_q0 = tl.program_id(0)",
            "_sl_q1 = tl.program_id(1)",
            "_sl_q2 = tl.program_id(2)",
            "_sl_l = _sl_q0 + _sl_G0 * (_sl_q1 + _sl_G1 * _sl_q2)",
        ]
        for t in loads:
            i, X, T = t[5:], xn(t), t
            # (rows of 1024 past 8192 elements: a buffer descriptor moves at
            # most 16383 words in one dimension)
            # (the program's tiles of the site: _sl_C of them, a trip each of
            # a loop over them, as for blocks of rows of a column reduction)
            # (_sl_KL small loads packed: the first's, _sl_KG, holds them all)
            n = f"(_sl_NC * {un(t)} * {cn(t)} * _sl_KL{i})"
            stage = [
                f'air.Channel("wIn{i}", size=[1])',
                f"{X} = air.alloc([{n}], tl.float32, memory_space=air.L2)",
                f"if {n} > 8192:",
                f'    air.ChannelPut("wIn{i}", {T}, indices=[0], offsets=[0, _sl_l * {n}], '
                f"sizes=[{n} // 1024, 1024], strides=[1024, 1])",
                f'    air.ChannelGet("wIn{i}", {X}, indices=[0], offsets=[0, 0], sizes=[{n} // 1024, 1024], '
                f"strides=[1024, 1])",
                "else:",
                f'    air.ChannelPut("wIn{i}", {T}, indices=[0], offsets=[_sl_l * {n}], sizes=[{n}], strides=[1])',
                f'    air.ChannelGet("wIn{i}", {X}, indices=[0], offsets=[0], sizes=[{n}])',
            ]
            if t in tiles:
                # a site whose tiles are another's (the same addresses, _sl_A
                # its index) reads that one's L2 buffer: one buffer, one
                # channel to the cores
                b += [f"if _sl_A{i} == {i} and _sl_KG{i} == {i}:"] + [
                    "    " + x for x in stage
                ]
                b += [
                    f"if _sl_A{i} == {u[5:]}:\n        {X} = {xn(u)}"
                    for u in tiles[: tiles.index(t)]
                ]
                b += [
                    f"if _sl_KG{i} == {u[5:]}:\n        {X} = {xn(u)}"
                    for u in tiles[: tiles.index(t)]
                ]
            else:
                # a mask set throughout (_sl_KM) is no data (its array no
                # argument of the device; the cores do not read it)
                b += [f"if _sl_KM{i[1:]} == 0:"] + ["    " + x for x in stage]
                b += ["else:", f"    {X} = {xn(tiles[0])}"]
        nl = len(tiles)
        for r in results:
            # scalar results packed (_sl_KN of them, _sl_KP the first): the
            # cores write the program's record to L2, sent on in one transfer
            # an iteration, which the runtime folds over the launch
            j = r[5:]
            n = f"(_sl_KN{j} * _sl_KS{j} * _sl_C{nl + int(j)})"
            b.append(f"_sl_RR{j} = {r}")
            b += [
                f"if _sl_KN{j} > 1 and _sl_KP{j} == {j}:",
                f'    air.Channel("wOut{j}", size=[1])',
                f"    _sl_YR{j} = air.alloc([{n}], tl.float32, memory_space=air.L2)",
                f"    _sl_RR{j} = _sl_YR{j}",
            ]
            b += [
                f"if _sl_KP{j} == {u[5:]} and _sl_KN{j} > 1:\n        _sl_RR{j} = _sl_YR{u[5:]}"
                for u in results[: results.index(r)]
            ]
        b.append(f"air.herd({name}__wcore, ({', '.join(hargs)},), _sl_NC, _sl_S)")
        for r in results:
            j = r[5:]
            n = f"(_sl_KN{j} * _sl_KS{j} * _sl_C{nl + int(j)})"
            # (a record past 8192 words in rows of 1024, as the loads)
            b += [
                f"if _sl_KN{j} > 1 and _sl_KP{j} == {j}:",
                f"    if {n} > 8192:",
                f'        air.ChannelPut("wOut{j}", _sl_YR{j}, indices=[0], offsets=[0, 0], '
                f"sizes=[{n} // 1024, 1024], strides=[1024, 1])",
                f'        air.ChannelGet("wOut{j}", {r}, indices=[0], offsets=[0, _sl_l * {n}], '
                f"sizes=[{n} // 1024, 1024], strides=[1024, 1])",
                "    else:",
                f'        air.ChannelPut("wOut{j}", _sl_YR{j}, indices=[0], offsets=[0], sizes=[{n}])',
                f'        air.ChannelGet("wOut{j}", {r}, indices=[0], offsets=[_sl_l * {n}], sizes=[{n}], strides=[1])',
            ]
        return f"@triton.jit\ndef {name}__wsk({', '.join(params)}):\n" + "".join(
            f"    {x}\n" for x in b
        )

    @staticmethod
    def _rstream_src(fn, rcore_extra):
        """The launch route's streaming superkernel:
        launched on the user's grid, a program a launch iteration. Its input
        stream holds _sl_NC _sl_TR iterations of _sl_K slots; core c takes
        iterations c, c + _sl_NC, ... (one strided DMA to a relay of two L2
        buffers in its column's memtile, on to the core a slot at a time),
        its results back the same way."""
        name = fn.fn.__name__
        user = []
        for p in fn.params:
            a = p.name + (": tl.constexpr" if p.is_constexpr else "")
            if p.default is not inspect.Parameter.empty:
                a += f" = {p.default!r}"
            user.append(a)
        rest = [n for n in rcore_extra if n not in ("_sl_p0", "_sl_p1", "_sl_p2")]
        const = lambda n: n in (
            "_sl_NC",
            "_sl_TR",
            "_sl_K",
            "_sl_Ko",
            "_sl_QS",
            "_sl_U",
            "_sl_QSo",
            "_sl_Uo",
            "_sl_DT",
            "_sl_NP",
        ) or n.startswith(
            ("_sl_G", "_sl_F", "_sl_I_")
        )  # noqa: E731
        params = (
            ["_sl_S: tl.constexpr"]
            + [n + (": tl.constexpr" if const(n) else "") for n in rest]
            + ["_sl_TA", "_sl_RA", "_sl_PA"]
            + user
        )
        hargs = ["_sl_q0", "_sl_q1", "_sl_q2"] + rest + [p.name for p in fn.params]
        b = [
            "air.backend(stack_size=4096)",
            "_sl_q0 = tl.program_id(0)",
            "_sl_q1 = tl.program_id(1)",
            "_sl_q2 = tl.program_id(2)",
            "_sl_l = _sl_q0 + _sl_G0 * (_sl_q1 + _sl_G1 * _sl_q2)",
            'air.Channel("slInL", size=[_sl_NC])',
            'air.Channel("slIn", size=[_sl_NC, 1])',
            'air.Channel("slOut", size=[_sl_NC, 1])',
            'air.Channel("slOutL", size=[_sl_NC])',
            'air.Channel("slParL", size=[_sl_NC])',
            'air.Channel("slPar", size=[_sl_NC, 1])',
            # the program's parameter block, to each core
            "for _sl_c in tl.static_range(_sl_NC):",
            '    air.ChannelPut("slParL", _sl_PA, indices=[_sl_c], offsets=[_sl_l * _sl_NP], sizes=[_sl_NP], strides=[1])',
            "for _sl_c in tl.static_range(_sl_NC):",
            "    _sl_e = air.alloc([_sl_NP], tl.int32, memory_space=air.L2, memtile_col=_sl_c)",
            '    air.ChannelGet("slParL", _sl_e, indices=[_sl_c], offsets=[0], sizes=[_sl_NP])',
            '    air.ChannelPut("slPar", _sl_e, indices=[_sl_c, 0], offsets=[0], sizes=[_sl_NP])',
            "for _sl_c in tl.static_range(_sl_NC):",
            '    air.ChannelPut("slInL", _sl_TA, indices=[_sl_c], '
            "offsets=[0, 0, _sl_l * (_sl_NC * _sl_QS * _sl_U) + _sl_c * (_sl_K * _sl_U)], "
            "sizes=[_sl_TR, _sl_K, _sl_U], strides=[_sl_NC * _sl_K * _sl_U, _sl_U, 1])",
            "for _sl_c in tl.static_range(_sl_NC):",
            "    _sl_a = air.alloc([_sl_U], _sl_DT, memory_space=air.L2, memtile_col=_sl_c)",
            "    _sl_b = air.alloc([_sl_U], _sl_DT, memory_space=air.L2, memtile_col=_sl_c)",
            '    air.ChannelGet("slInL", _sl_a, indices=[_sl_c], offsets=[0], sizes=[_sl_U])',
            '    air.ChannelGet("slInL", _sl_b, indices=[_sl_c], offsets=[0], sizes=[_sl_U])',
            '    air.ChannelPut("slIn", _sl_a, indices=[_sl_c, 0], offsets=[0], sizes=[_sl_U])',
            '    air.ChannelPut("slIn", _sl_b, indices=[_sl_c, 0], offsets=[0], sizes=[_sl_U])',
            f"air.herd({name}__rcore, ({', '.join(hargs)},), (_sl_NC, 1), _sl_S, name=\"{name}\", at=(0, 2))",
            "for _sl_c in tl.static_range(_sl_NC):",
            "    _sl_o = air.alloc([_sl_Uo], tl.float32, memory_space=air.L2, memtile_col=_sl_c)",
            '    air.ChannelGet("slOut", _sl_o, indices=[_sl_c, 0], offsets=[0], sizes=[_sl_Uo])',
            '    air.ChannelPut("slOutL", _sl_o, indices=[_sl_c], offsets=[0], sizes=[_sl_Uo])',
            "for _sl_c in tl.static_range(_sl_NC):",
            '    air.ChannelGet("slOutL", _sl_RA, indices=[_sl_c], '
            "offsets=[0, 0, _sl_l * (_sl_NC * _sl_QSo * _sl_Uo) + _sl_c * (_sl_Ko * _sl_Uo)], "
            "sizes=[_sl_TR, _sl_Ko, _sl_Uo], strides=[_sl_NC * _sl_Ko * _sl_Uo, _sl_Uo, 1])",
        ]
        return f"@triton.jit\ndef {name}__rsk({', '.join(params)}):\n" + "".join(
            f"    {x}\n" for x in b
        )

    @staticmethod
    def _check_callees(fdef, g):
        from triton.runtime.jit import JITFunction

        for n in ast.walk(fdef):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
                f = g.get(n.func.id)
                if isinstance(f, JITFunction) and any(
                    s in f.src for s in ("tl.load", "tl.store", ".load(", ".store(")
                ):
                    raise NotSliceable(f"{n.func.id} (a jit callee) loads or stores")

    def __getitem__(self, grid):
        return functools.partial(self.run, grid)

    # -- launch --------------------------------------------------------
    def deps_key(self):
        """`kernel_deps` of the kernel; part of every device's key."""
        return kernel_deps(self.kernel)

    def _guard(self, tensors, where):
        """Raise NotSliceable, so the launch runs on the host, when the cores'
        arithmetic stand-ins (`INEXACT`) may have been inexact: an inf or a
        NaN in the tiles they are given, or, as what those stand-ins then
        return, in their results. The scatter has not run yet."""
        if self.inexact and any(
            t.is_floating_point() and not bool(torch.isfinite(t).all()) for t in tensors
        ):
            raise NotSliceable(
                f"a non-finite value in the cores' {where}: their stand-ins for "
                "selects and math are exact only on finite values in their domain"
            )

    def bind(self, args, kwargs):
        sig = inspect.signature(self.kernel.fn)
        opts = {k: kwargs.pop(k) for k in list(kwargs) if k not in sig.parameters}
        b = sig.bind(*args, **kwargs)
        b.apply_defaults()
        return dict(b.arguments), opts

    def run(self, grid, *args, compute=None, mode="compute", **kwargs):
        """compute: None runs the compute kernel on the active (cpu) driver;
        else a callable (sliced, grid, tiles, results, caps, bound, opts)."""
        bound, opts = self.bind(args, dict(kwargs))
        g = grid(bound) if callable(grid) else grid
        g = tuple(g) + (1,) * (3 - len(g))
        nprog = math.prod(g)
        L, S = self.L, self.S
        info = self.census(g, nprog, bound, opts)
        caps = [c for c, _, _ in info][: self.L + self.S]
        user = list(bound.values())
        tiles = [
            torch.zeros(
                nprog * caps[i] * max(1, math.prod(info[i][1])), dtype=info[i][2]
            )
            for i in range(L)
        ]
        results = [
            torch.zeros(
                nprog * caps[L + j] * max(1, math.prod(info[L + j][1])),
                dtype=info[L + j][2],
            )
            for j in range(S)
        ]
        import time

        t0 = time.perf_counter()
        self.k["gather"][g](*tiles, *caps, *user, **opts)
        t1 = time.perf_counter()
        if compute is None:
            self.k[mode][g](*tiles, *results, *caps, *user, **opts)
        else:
            compute(self, g, tiles, results, caps, bound, opts)
        t2 = time.perf_counter()
        self.k["scatter"][g](*results, *caps, *user, **opts)
        t3 = time.perf_counter()
        self.last = dict(
            grid=g,
            info=info,
            tiles=tiles,
            results=results,
            caps=caps,
            gather_s=t1 - t0,
            compute_s=t2 - t1,
            scatter_s=t3 - t2,
        )

    def run_templates(self, grid, args, kwargs, gemm=None, gemm_programs=None):
        """gather (host) -> each GEMM chain on the NPU -> post (host): the
        epilogue and the kernel's own stores. gemm_programs(Ta, Tb, grid):
        a program a launch iteration on its own gathered tiles; gemm(A, B): the programs merged into one GEMM (the old way).
        """
        import time

        bound, opts = self.bind(args, dict(kwargs))
        g = grid(bound) if callable(grid) else grid
        g = tuple(g) + (1,) * (3 - len(g))
        nprog = math.prod(g)
        L = self.L
        if not self.chains:
            raise NotSliceable("no GEMM chain")
        t0 = time.perf_counter()
        key = (
            g,
            tuple(
                (
                    (tuple(v.shape), tuple(v.stride()), v.dtype)
                    if torch.is_tensor(v)
                    else v
                )
                for v in bound.values()
            ),
            tuple(sorted(opts.items())),
        )
        cache = self.__dict__.setdefault("_census", {})
        if key not in cache:
            cache[key] = (self.census(g, nprog, bound, opts), self.counts)
        info, self.counts = cache[key]
        caps = [c for c, _, _ in info][: self.L + self.S]
        user = list(bound.values())
        tiles = [
            torch.empty(
                nprog * caps[i] * max(1, math.prod(info[i][1])), dtype=info[i][2]
            )
            for i in range(L)
        ]
        t1 = time.perf_counter()
        self.k["gather"][g](*tiles, *caps, *user, **opts)
        t2 = time.perf_counter()
        Ds, shapes = [], []
        for c in self.chains:
            ia, ib = c["a"], c["b"]
            n = caps[ia]
            if not (
                bool((self.counts[:, ia] == n).all())
                and bool((self.counts[:, ib] == n).all())
            ):
                raise NotSliceable(
                    "GEMM chain with a K count that varies over the programs"
                )
            (BM, BK), (BK2, BN) = info[ia][1], info[ib][1]
            assert BK == BK2
            Ta = tiles[ia].view(nprog, n, BM, BK)
            Tb = tiles[ib].view(nprog, n, BK, BN)
            if gemm_programs is not None:
                Ds.append(gemm_programs(Ta, Tb, g).contiguous().view(-1))
                shapes.append((nprog, BM, BN, n * BK))
                continue
            # programs grouped by the values of their A tiles (rows) and B
            # tiles (columns): one GEMM covers every program
            ua, ra = _classes(Ta)
            ub, rb = _classes(Tb)
            if len(ua) * len(ub) > 4 * nprog:
                raise NotSliceable(
                    f"GEMM chain: {len(ua)} x {len(ub)} classes for {nprog} programs"
                )
            A = ua.permute(0, 2, 1, 3).reshape(len(ua) * BM, n * BK)
            B = ub.permute(1, 2, 0, 3).reshape(n * BK, len(ub) * BN)
            C = gemm(A, B).reshape(len(ua), BM, len(ub), BN)
            Ds.append(C[ra, :, rb, :].contiguous().view(-1))
            shapes.append((len(ua) * BM, len(ub) * BN, n * BK))
        t3 = time.perf_counter()
        self.k["post"][g](*tiles, *Ds, *caps, *user, **opts)
        t4 = time.perf_counter()
        self.last = dict(
            grid=g,
            info=info,
            gemm_shapes=shapes,
            census_s=t1 - t0,
            gather_s=t2 - t1,
            gemm_s=t3 - t2,
            post_s=t4 - t3,
        )

    def run_rstream_dev(self, grid, args, kwargs, NC=4, S=None):
        """The launch route with streams: gather (host)
        -> the superkernel launched on the user's grid, a program a launch
        iteration, the program's row loop dealt over a herd of up to NC
        cores (whole on one core when it has no such loop), its tiles in
        and results out as streams -> scatter (host). A device built once
        per specialization (FusedDevice / Device / Launch)."""
        import hashlib
        import json
        import struct
        import time
        import numpy as np
        from . import fixups
        from triton.backends.amd_triton_npu.npu_runner import (
            Device,
            sync_from,
            sync_to,
            view,
        )

        fixups.install()
        bound, opts = self.bind(args, dict(kwargs))
        g = grid(bound) if callable(grid) else grid
        g = tuple(g) + (1,) * (3 - len(g))
        nprog = math.prod(g)
        L, S_ = self.L, self.S
        if L == 0:
            raise NotSliceable("launch route: a kernel with no loads")
        t0 = time.perf_counter()
        ckey = (
            g,
            tuple(
                (
                    (tuple(v.shape), tuple(v.stride()), v.dtype)
                    if torch.is_tensor(v)
                    else v
                )
                for v in bound.values()
            ),
        )
        cache = self.__dict__.setdefault("_census", {})
        if ckey not in cache:
            cache[ckey] = (self.census(g, nprog, bound, opts), self.counts)
        info, self.counts = cache[ckey]
        for c, sh, dt in info[: L + S_]:
            if c and not dt.is_floating_point:
                raise NotSliceable(f"launch route: a {dt} tile (float tiles only)")
        up16 = lambda n: -(-max(n, 1) // 16) * 16  # noqa: E731
        ins = list(range(L)) + list(range(L + S_, L + S_ + self.M))
        # the input stream in bf16 when every input tile is bf16 or a mask
        # (exact); an f16 tile travels as f32: rounded to bf16 it loses 3
        # bits, past what cancellation (layer norm's x - mean) tolerates
        half = all(
            info[k][2] in (torch.bfloat16, torch.bool)
            for k in ins
            if self.counts[:, k].max() > 0
        )
        sdt = torch.bfloat16 if half else torch.float32
        U = up16(max(math.prod(info[k][1]) for k in ins))
        Uo = up16(max([math.prod(sh) for _, sh, _ in info[L : L + S_]] or [1]))
        inb = U * (2 if half else 4)
        if max(inb, Uo * 4) > 32768:
            raise NotSliceable(
                f"launch route: a {max(inb, Uo * 4) // 1024} KB tile exceeds what a "
                f"core's 64 KB L1 holds with the kernel's temporaries"
            )
        cnt = self.counts[:, ins + list(range(L, L + S_))]
        split = self.rsplit and bool((cnt == cnt[:, :1]).all())
        if not split and re.search(r"\.dot\(", self.source):  # (helpers inlined)
            # a whole program with a tl.dot on one core: aircc takes minutes
            # and the core's L1 does not hold it; the herd split for such
            # programs (06: BLOCK_M rows a core) is still to do
            raise NotSliceable(
                "launch route: a program with tl.dot that has no row loop to split over the herd"
            )
        if split:
            # each site once an iteration: a program's iterations, dealt to
            # the cores; K (Ko) slots in (out) an iteration
            T = max(1, int(cnt[:, 0].max()))
            NCh = max(1, min(NC, T))
            TR = -(-T // NCh)
            K, Ko = len(ins), max(S_, 1)
        else:
            NCh, TR = 1, 1
            K = max(1, int(self.counts[:, ins].sum(1).max()))
            Ko = max(1, int(self.counts[:, L : L + S_].sum(1).max())) if S_ else 1
        QS, QSo = TR * K, TR * Ko
        # a program's parameter block: its ids, the run-time zero, then the
        # kernel's run-time parameters (the scalars' values; pointers unused)
        runp = [p.name for p in self.kernel.params if not p.is_constexpr]
        NP = up16(4 + len(runp))
        consts = dict(
            _sl_S=S,
            _sl_NC=NCh,
            _sl_TR=TR,
            _sl_K=K,
            _sl_Ko=Ko,
            _sl_G0=g[0],
            _sl_G1=g[1],
            _sl_G2=g[2],
            _sl_QS=QS,
            _sl_U=U,
            _sl_QSo=QSo,
            _sl_Uo=Uo,
            _sl_DT=tl.bfloat16 if half else tl.float32,
            _sl_NP=NP,
        )
        uconst = {p.name: bound[p.name] for p in self.kernel.params if p.is_constexpr}
        fl = {
            p.name: isinstance(bound[p.name], float)
            for p in self.kernel.params
            if not p.is_constexpr
        }
        consts.update({f"_sl_F_{n}": int(f) for n, f in fl.items()})
        consts.update(
            {
                f"_sl_I_{n}": int(
                    isinstance(bound[n], (int, float))
                    and not isinstance(bound[n], bool)
                )
                for n in runp
            }
        )
        nbound = dict(bound)
        for n, f in fl.items():
            if f:
                nbound[n] = struct.unpack("<i", struct.pack("<f", bound[n]))[0]
        uints = [
            (p.name, nbound[p.name])
            for p in self.kernel.params
            if not p.is_constexpr and isinstance(nbound[p.name], int)
        ]
        spec = (
            self.source,
            self.deps_key(),
            sorted((k, str(v)) for k, v in {**consts, **uconst}.items()),
            [(k, v == 1) for k, v in uints],
            _stream_aircc_args(),
            open(S).read(),
            build_key(),
        )
        h = hashlib.sha1(repr(spec).encode()).hexdigest()[:16]
        n_in, n_out = nprog * NCh * QS * U, nprog * NCh * QSo * Uo
        devs = self.__dict__.setdefault("_rdevs", {})
        if h not in devs:
            out = os.path.join(DEVCACHE, f"r_{self.kernel.fn.__name__}_{h}")
            if not os.path.exists(os.path.join(out, "dev.xclbin")):
                from triton.backends.amd_triton_npu.config import config_context
                from triton.backends.amd_triton_npu.driver_scope import driver_scope
                from triton.backends.amd_triton_npu.superkernel_jit import read

                os.makedirs(out, exist_ok=True)
                proj = os.path.join(out, "proj")
                kw = dict(
                    consts,
                    _sl_z=0,
                    _sl_pb=0,
                    _sl_TA=torch.empty(1, dtype=sdt),
                    _sl_RA=torch.empty(1),
                    _sl_PA=torch.empty(1, dtype=torch.int32),
                )
                kw.update(nbound)
                with driver_scope("npu"), config_context(compile_only=True):
                    c = self.k["rsk"].warmup(grid=g, **kw)
                ttir = c.asm["ttsharedir"]
                ttir = ttir.decode() if isinstance(ttir, bytes) else ttir
                sk = read(
                    ttir, os.path.join(proj, "r"), c.metadata.enable_fp_fusion, g
                )[0]
                dev = compile_device(
                    "r", sk, proj, (*AIRCC_ARGS, *_stream_aircc_args())
                )
                dev.save(out)
            with open(os.path.join(out, "dev.ops.json")) as f:
                nargs = json.load(f)["nargs"]
            dev = Device(
                os.path.join(out, "dev.xclbin"), nargs, os.path.join(out, "dev.txn.h")
            )
            esz = 2 if half else 4
            tbo, rbo = dev.bo(n_in * esz, 0), dev.bo(n_out * 4, 1)
            ta = torch.from_numpy(view(tbo, np.uint16 if half else np.float32, (n_in,)))
            pbo = dev.bo(nprog * NP * 4, 2)
            devs[h] = dict(
                dev=dev,
                tbo=tbo,
                rbo=rbo,
                pbo=pbo,
                run=None,
                ta=ta.view(torch.bfloat16) if half else ta,
                ra=torch.from_numpy(view(rbo, np.float32, (n_out,))),
                pa=torch.from_numpy(view(pbo, np.int32, (nprog * NP,))).view(nprog, NP),
                pkey=None,
            )
        D = devs[h]
        pkey = tuple(nbound[n] if consts[f"_sl_I_{n}"] else 0 for n in runp)
        if D["pkey"] != pkey:
            lin = torch.arange(nprog, dtype=torch.int32)
            D["pa"].zero_()
            D["pa"][:, 0], D["pa"][:, 1], D["pa"][:, 2] = (
                lin % g[0],
                lin // g[0] % g[1],
                lin // (g[0] * g[1]),
            )
            for k, v in enumerate(pkey):
                D["pa"][:, 4 + k] = v
            sync_to(D["pbo"])
            D["pkey"] = pkey
        rt = (0, 0) + tuple(v for _, v in uints if v != 1)
        user = list(bound.values())
        t1 = time.perf_counter()
        self.k["gather1"][(nprog, 1, 1)](
            D["ta"], NCh * QS, U, 0, g[0], g[1], g[2], *user, **opts
        )
        sync_to(D["tbo"])
        t2 = time.perf_counter()
        if D["run"] is None:
            D["run"] = opened(D["dev"]).launch(
                "r", {0: D["tbo"], 1: D["rbo"], 2: D["pbo"]}, rt
            )
        else:
            D["run"].set_rt(*rt)
        self._guard([D["ta"]], "tiles")
        dispatch(D["dev"], D["run"])
        sync_from(D["rbo"])
        self._guard([D["ra"]], "results")
        t3 = time.perf_counter()
        self.k["scatter1"][(nprog, 1, 1)](
            D["ra"], NCh * QSo, Uo, 0, g[0], g[1], g[2], *user, **opts
        )
        t4 = time.perf_counter()
        self.last = dict(
            grid=g,
            route="launch",
            herd=NCh,
            iters_per_core=TR,
            split=split,
            census_s=t1 - t0,
            gather_s=t2 - t1,
            npu_s=t3 - t2,
            scatter_s=t4 - t3,
            total_s=t4 - t1,
        )

    def _build_stream_device(
        self, h, consts, nbound, n_in, n_out, nsets, sdt=torch.float32
    ):
        import json
        import numpy as np
        from triton.backends.amd_triton_npu.npu_runner import Device, view

        out = os.path.join(DEVCACHE, f"s1_{self.kernel.fn.__name__}_{h}")
        if not os.path.exists(os.path.join(out, "dev.xclbin")):
            from triton.backends.amd_triton_npu.fused_device import FusedDevice

            os.makedirs(out, exist_ok=True)
            proj = os.path.join(out, "proj")
            dev = FusedDevice("dev", proj)
            kw = dict(
                consts,
                _sl_z=0,
                _sl_pb=0,
                _sl_TA=torch.empty(1, dtype=sdt),
                _sl_RA=torch.empty(1),
            )
            kw.update(nbound)
            dev.add_air("s", _air(self.k["ssk"], (), kw, os.path.join(proj, "s")))
            with toolchain_env():
                # the superkernel's defaults: channels time-multiplexed, no
                # L1 ping-pong
                dev.compile(
                    runtime_loop_tiling_sizes=(),
                    stack_size=4096,
                    extra_args=(*AIRCC_ARGS, *_stream_aircc_args()),
                )
            dev.save(out)
        with open(os.path.join(out, "dev.ops.json")) as f:
            nargs = json.load(f)["nargs"]
        dev = Device(
            os.path.join(out, "dev.xclbin"), nargs, os.path.join(out, "dev.txn.h")
        )
        sets = []
        for _ in range(nsets):
            esz = 2 if sdt == torch.bfloat16 else 4
            tbo, rbo = dev.bo(n_in * esz, 0), dev.bo(n_out * 4, 1)
            ta = torch.from_numpy(
                view(tbo, np.uint16 if esz == 2 else np.float32, (n_in,))
            )
            sets.append(
                dict(
                    tbo=tbo,
                    rbo=rbo,
                    run=None,
                    ta=ta.view(torch.bfloat16) if esz == 2 else ta,
                    ra=torch.from_numpy(view(rbo, np.float32, (n_out,))),
                )
            )
        return dict(dev=dev, sets=sets)

    def run_launch_dev(self, grid, args, kwargs, NC=4, S=None):
        """run_launch on a device built once per specialization (FusedDevice
        / Device / Launch): the tiles gathered straight into the
        device's buffers, one kept launch."""
        import hashlib
        import json
        import time
        import numpy as np
        from triton.backends.amd_triton_npu.npu_runner import (
            Device,
            sync_from,
            sync_to,
            view,
        )

        bound, opts = self.bind(args, dict(kwargs))
        g = grid(bound) if callable(grid) else grid
        g = tuple(g) + (1,) * (3 - len(g))
        nprog = math.prod(g)
        L, S_ = self.L, self.S
        t0 = time.perf_counter()
        ckey = (
            g,
            tuple(
                (
                    (tuple(v.shape), tuple(v.stride()), v.dtype)
                    if torch.is_tensor(v)
                    else v
                )
                for v in bound.values()
            ),
        )
        cache = self.__dict__.setdefault("_lcensus", {})
        if ckey not in cache:
            cache[ckey] = (self.census(g, nprog, bound, opts), self.counts)
        info, self.counts = cache[ckey]
        for c, sh, dt in info[: L + S_]:
            if c and not dt.is_floating_point:
                raise NotSliceable(f"launch route: a {dt} tile (float tiles only)")
        caps = [max(c, 1) for c, _, _ in info[: L + S_]]
        sizes = [nprog * caps[k] * max(1, math.prod(info[k][1])) for k in range(L + S_)]
        consts = dict(_sl_NC=NC, _sl_S=S, _sl_G0=g[0], _sl_G1=g[1], _sl_G2=g[2])
        consts.update({f"_sl_C{k}": caps[k] for k in range(L + S_)})
        uconst = {p.name: bound[p.name] for p in self.kernel.params if p.is_constexpr}
        uints = [
            (p.name, bound[p.name])
            for p in self.kernel.params
            if not p.is_constexpr and isinstance(bound[p.name], int)
        ]
        spec = (
            self.source,
            self.deps_key(),
            sorted((k, str(v)) for k, v in {**consts, **uconst}.items()),
            [(k, v == 1) for k, v in uints],
            open(S).read(),
            build_key(),
        )
        h = hashlib.sha1(repr(spec).encode()).hexdigest()[:16]
        devs = self.__dict__.setdefault("_ldevs", {})
        if h not in devs:
            out = os.path.join(DEVCACHE, f"l_{self.kernel.fn.__name__}_{h}")
            if not os.path.exists(os.path.join(out, "dev.xclbin")):
                from triton.backends.amd_triton_npu.config import config_context
                from triton.backends.amd_triton_npu.driver_scope import driver_scope
                from triton.backends.amd_triton_npu.superkernel_jit import (
                    _aircc_options,
                    read,
                )

                os.makedirs(out, exist_ok=True)
                proj = os.path.join(out, "proj")
                kw = dict(consts)
                kw.update({f"_sl_T{i}": torch.empty(1) for i in range(L)})
                kw.update({f"_sl_R{j}": torch.empty(1) for j in range(S_)})
                kw.update(bound)
                with driver_scope("npu"), config_context(compile_only=True):
                    c = self.k["lsk"].warmup(grid=g, **kw)
                ttir = c.asm["ttsharedir"]
                ttir = ttir.decode() if isinstance(ttir, bytes) else ttir
                sk = read(
                    ttir, os.path.join(proj, "l"), c.metadata.enable_fp_fusion, g
                )[0]
                dev = compile_device(
                    "l", sk, proj, tuple(_aircc_options(sk.backend)["extra_args"])
                )
                dev.save(out)
            with open(os.path.join(out, "dev.ops.json")) as f:
                nargs = json.load(f)["nargs"]
            dev = Device(
                os.path.join(out, "dev.xclbin"), nargs, os.path.join(out, "dev.txn.h")
            )
            bos = [dev.bo(sizes[k] * 4, k) for k in range(L + S_)]
            mapped = [
                torch.from_numpy(view(b, np.float32, (sizes[k],)))
                for k, b in enumerate(bos)
            ]
            devs[h] = dict(dev=dev, bos=bos, mapped=mapped, run=None)
        D = devs[h]
        rt = tuple(v for _, v in uints if v != 1)
        tiles, results = D["mapped"][:L], D["mapped"][L:]
        user = list(bound.values())
        t1 = time.perf_counter()
        self.k["gather"][g](*tiles, *caps, *user, **opts)
        for b in D["bos"][:L]:
            sync_to(b)
        t2 = time.perf_counter()
        if D["run"] is None:
            D["run"] = opened(D["dev"]).launch("l", dict(enumerate(D["bos"])), rt)
        else:
            D["run"].set_rt(*rt)
        self._guard(tiles, "tiles")
        dispatch(D["dev"], D["run"])
        for b in D["bos"][L:]:
            sync_from(b)
        self._guard(results, "results")
        t3 = time.perf_counter()
        self.k["scatter"][g](*results, *caps, *user, **opts)
        t4 = time.perf_counter()
        self.last = dict(
            grid=g,
            route="launch",
            census_s=t1 - t0,
            gather_s=t2 - t1,
            npu_s=t3 - t2,
            scatter_s=t4 - t3,
            total_s=t4 - t1,
        )

    def widest(self, grid, args, kwargs):
        """The most elements of any tile of the call (from the census)."""
        bound, opts = self.bind(args, dict(kwargs))
        g = grid(bound) if callable(grid) else grid
        g = tuple(g) + (1,) * (3 - len(g))
        ckey = (
            g,
            tuple(
                (
                    (tuple(v.shape), tuple(v.stride()), v.dtype)
                    if torch.is_tensor(v)
                    else v
                )
                for v in bound.values()
            ),
        )
        cache = self.__dict__.setdefault("_wcensus", {})
        if ckey not in cache:
            # (tracked, as the wide route's census is: one census for both)
            cache[ckey] = (
                self.census(g, math.prod(g), bound, opts, track=True),
                self.counts,
                self.addrs,
                self.mask_set,
            )
        info = cache[ckey][0]
        return max([math.prod(sh) for c, sh, _ in info if c] or [0])

    def run_wide_dev(self, grid, args, kwargs, NC=8, S=None):
        """The wide route: gather (host) -> the
        superkernel launched on the user's grid, a program a launch
        iteration, its row loop dealt over a herd of up to NC cores, each
        core's tiles read from DDR and results written there by the
        schedule's block loops (rows wider than a core's L1) -> scatter
        (host). A device built once per specialization, the kernel's run-time
        scalars part of it."""
        import hashlib
        import json
        import time
        import numpy as np
        from . import fixups
        from triton.backends.amd_triton_npu.npu_runner import (
            Device,
            sync_from,
            sync_to,
            view,
        )

        fixups.install()
        bound, opts = self.bind(args, dict(kwargs))
        g = grid(bound) if callable(grid) else grid
        g = tuple(g) + (1,) * (3 - len(g))
        nprog = math.prod(g)
        L, S_ = self.L, self.S
        t0 = time.perf_counter()
        ckey = (
            g,
            tuple(
                (
                    (tuple(v.shape), tuple(v.stride()), v.dtype)
                    if torch.is_tensor(v)
                    else v
                )
                for v in bound.values()
            ),
        )
        cache = self.__dict__.setdefault("_wcensus", {})
        if ckey not in cache:
            # (tracked: the sites' addresses, for the loads reading the same
            # tiles, and the masks set throughout)
            cache[ckey] = (
                self.census(g, nprog, bound, opts, track=True),
                self.counts,
                self.addrs,
                self.mask_set,
            )
        info, self.counts, addrs, mask_set = cache[ckey]
        for c, sh, dt in info[: L + S_]:
            if c and not dt.is_floating_point:
                raise NotSliceable(f"wide route: a {dt} tile (float tiles only)")
        if re.search(r"\.dot\(", self.source):  # (helpers inlined)
            # (a tl.dot's program belongs to the GEMM or attention template,
            # not to this route's block loops)
            raise NotSliceable("wide route: a program with tl.dot")
        M = self.M
        cnt = self.counts[:, : L + S_ + M]
        if self.wsplit and bool((cnt == cnt[:, :1]).all()):
            # each site once an iteration of the row loop: the iterations
            # dealt to the cores, a site's slots the program's iterations
            T = max(1, int(cnt[:, 0].max()))
            NCh = max(1, min(NC, T))
            TR = -(-T // NCh)
            caps = [NCh * TR] * (L + S_ + M)
        else:
            NCh, TR = 1, 1
            caps = [max(c, 1) for c, _, _ in info[: L + S_ + M]]
        if TR != 1:
            raise NotSliceable(
                f"wide route: {NCh * TR} rows a program over {NCh} cores (a row a core only)"
            )
        # (sites: loads, stores, then masks, each an array of its tiles)
        sizes = [
            nprog * caps[k] * max(1, math.prod(info[k][1])) for k in range(L + S_ + M)
        ]
        for k in range(L):
            if not info[k][1]:
                sizes[k] *= 16  # (a scalar load in a slot of 16, _sl_putg)
        for k in range(L, L + S_):
            if not info[k][1]:
                sizes[k] *= 16  # (a scalar result in a slot of 16, _sl_putw)
        wt = 0
        if getattr(self, "wrows_unknown", False):
            raise NotSliceable(
                "wide route: a row loop bounded by the program's id with no site to count its trips"
            )
        if getattr(self, "wpid", False):
            # (the row loop with bounds from the program's id, at constant
            # bounds in the cores: every program must run it as often, each
            # site once an iteration)
            trips = self.counts[:, self.wtsite]
            if not bool((trips == trips[0]).all()):
                raise NotSliceable(
                    "wide route: programs run their id-bounded row loop unequally often "
                    f"(trips {sorted(set(trips.tolist()))[:4]})"
                )
            wt = int(trips[0])
        consts = dict(
            _sl_NC=NCh,
            _sl_S=S,
            _sl_TR=TR,
            _sl_WT=wt,
            _sl_G0=g[0],
            _sl_G1=g[1],
            _sl_G2=g[2],
        )
        # (a scalar load in a slot of 16, _sl_putg)
        consts.update(
            {f"_sl_U{i}": math.prod(info[i][1]) if info[i][1] else 16 for i in range(L)}
        )
        consts.update(
            {f"_sl_UM{k}": max(1, math.prod(info[L + S_ + k][1])) for k in range(M)}
        )
        consts.update({f"_sl_C{k}": caps[k] for k in range(L + S_)})
        consts.update({f"_sl_CM{k}": caps[L + S_ + k] for k in range(M)})
        # loads reading the same tiles (whole contiguous tiles at the same
        # addresses, as many in every program) share one L2 buffer, a channel
        # and an L1 buffer; a mask set throughout is no data
        cnt_all = self.counts
        alias = list(range(L))
        for j in range(L):
            for i in range(j):
                if alias[i] != i or info[i][1:] != info[j][1:]:
                    continue
                ai, aj = addrs[:, i], addrs[:, j]
                if (
                    bool((cnt_all[:, i] == cnt_all[:, j]).all())
                    and bool((ai[:, 2] == 1).all())
                    and bool((aj[:, 2] == 1).all())
                    and bool((ai[:, 0] == aj[:, 0]).all())
                    and bool(((ai[:, 1] == aj[:, 1]) | (cnt_all[:, i] < 2)).all())
                ):
                    alias[j] = i
                    break
        consts.update({f"_sl_A{j}": alias[j] for j in range(L)})
        # (the arrays the device reads or writes; set below)
        used = [True] * (L + S_ + M)
        # a program's small loads of one size (per-row statistics, in slots
        # of 16), in one array (the first's), as the results below: one
        # L2 buffer and one transfer an iteration for them all, a channel
        # into the memtile each would take (it has 6)
        lslot = lambda i: math.prod(info[i][1]) if info[i][1] else 16  # noqa: E731
        lgroups = {}
        for i in range(L):
            if (
                alias[i] == i
                and i not in alias[:i] + alias[i + 1 :]
                and lslot(i) <= 1024
                and int(cnt_all[:, i].max()) > 0
            ):
                lgroups.setdefault(lslot(i), []).append(i)
        lpacks = [g_ for g_ in lgroups.values() if len(g_) > 1]
        for i in range(L):
            pk = next((g_ for g_ in lpacks if i in g_), None)
            consts[f"_sl_KG{i}"] = pk[0] if pk else i
            consts[f"_sl_KL{i}"] = len(pk) if pk else 1
            consts[f"_sl_KR{i}"] = pk.index(i) if pk else 0
        for pk in lpacks:
            cp = max(caps[i] for i in pk)
            for i in pk:
                caps[i] = cp
                consts[f"_sl_C{i}"] = cp
                sizes[i] = nprog * cp * lslot(i) * (len(pk) if i == pk[0] else 1)
        consts.update(
            {
                f"_sl_KM{k}": int(
                    bool(mask_set[k]) and int(cnt_all[:, L + S_ + k].max()) > 0
                )
                for k in range(M)
            }
        )

        # a program's results of one size (scalars, as per-row statistics, in
        # slots of 16; small tiles, as column sums), in one array
        # (the first's), a record of all of them each execution: the cores
        # write it to L2, sent on in one transfer an iteration, which the
        # runtime folds over the launch (one each would not fold). Larger
        # tiles too (rows of thousands of elements):
        # sent direct, each its own L3 array, the shim alternates arrays
        # each iteration, which does not fold and unrolls the launch. A
        # record fits the memtile beside the loads' staging (of 128 KB).
        def slot(j):
            return math.prod(info[L + j][1]) if info[L + j][1] else 16

        groups = {}
        for j in range(S_):
            if int(cnt_all[:, L + j].max()) > 0:
                groups.setdefault(slot(j), []).append(j)
        packs = [
            g_
            for g_ in groups.values()
            if len(g_) > 1
            and len(g_) * slot(g_[0]) * max(caps[L + j] for j in g_) <= 32768
        ]
        for j in range(S_):
            pk = next((g_ for g_ in packs if j in g_), None)
            consts[f"_sl_KP{j}"] = pk[0] if pk else j
            consts[f"_sl_KN{j}"] = len(pk) if pk else 1
            consts[f"_sl_KQ{j}"] = pk.index(j) if pk else 0
            consts[f"_sl_KC{j}"] = 0 if pk else caps[L + j]
            consts[f"_sl_KS{j}"] = slot(j)
        for pk in packs:
            cp = max(caps[L + j] for j in pk)
            for j in pk:
                caps[L + j] = cp
                consts[f"_sl_C{L + j}"] = cp
                sizes[L + j] = nprog * cp * slot(j) * (len(pk) if j == pk[0] else 1)
        for i in range(L):
            used[i] = alias[i] == i and consts[f"_sl_KG{i}"] == i
        for j in range(S_):
            used[L + j] = consts[f"_sl_KP{j}"] == j
        for k in range(M):
            used[L + S_ + k] = consts[f"_sl_KM{k}"] == 0
        # the kernel's run-time scalars as constants (pointers stay: only
        # their dead address arithmetic reads them)
        for p in self.kernel.params:
            if p.is_constexpr:
                continue
            v = bound[p.name]
            sc = isinstance(v, (int, float)) and not isinstance(v, bool)
            consts[f"_sl_V_{p.name}"] = v if sc else 0
            consts[f"_sl_I_{p.name}"] = int(sc)
        uconst = {p.name: bound[p.name] for p in self.kernel.params if p.is_constexpr}
        # the run-time scalars the superkernel takes (Triton binds an int
        # equal to 1 as a constant): ints, floats as their bits
        import struct

        uints = []
        for p in self.kernel.params:
            v = bound[p.name]
            if p.is_constexpr or isinstance(v, bool):
                continue
            if isinstance(v, float):
                uints.append((p.name, struct.unpack("<i", struct.pack("<f", v))[0]))
            elif isinstance(v, int):
                uints.append((p.name, v))
        spec = (
            self.source,
            self.deps_key(),
            sorted((k, str(v)) for k, v in {**consts, **uconst}.items()),
            [(k, v == 1) for k, v in uints],
            open(S).read(),
            build_key(),
        )
        h = hashlib.sha1(repr(spec).encode()).hexdigest()[:16]
        devs = self.__dict__.setdefault("_wdevs", {})
        if h not in devs:
            out = os.path.join(DEVCACHE, f"w_{self.kernel.fn.__name__}_{h}")
            if not os.path.exists(os.path.join(out, "dev.xclbin")):
                from triton.backends.amd_triton_npu.config import config_context
                from triton.backends.amd_triton_npu.driver_scope import driver_scope
                from triton.backends.amd_triton_npu.superkernel_jit import (
                    _aircc_options,
                    read,
                )

                os.makedirs(out, exist_ok=True)
                proj = os.path.join(out, "proj")
                kw = dict(consts)
                # (arrays the device does not read -- a load reading another's
                # tiles, a packed load or result after its pack's first -- as
                # None: no argument of the device, which takes 16 at most)
                kw.update(
                    {f"_sl_T{i}": torch.empty(1) if used[i] else None for i in range(L)}
                )
                kw.update(
                    {
                        f"_sl_R{j}": torch.empty(1) if used[L + j] else None
                        for j in range(S_)
                    }
                )
                kw.update(
                    {
                        f"_sl_TM{k}": torch.empty(1) if used[L + S_ + k] else None
                        for k in range(M)
                    }
                )
                kw.update(bound)
                with driver_scope("npu"), config_context(compile_only=True):
                    c = self.k["wsk"].warmup(grid=g, **kw)
                ttir = c.asm["ttsharedir"]
                ttir = ttir.decode() if isinstance(ttir, bytes) else ttir
                sk = read(
                    ttir, os.path.join(proj, "w"), c.metadata.enable_fp_fusion, g
                )[0]
                # (sequential loops: a core's passes over its row in L2
                # share one channel; same data, so their order is free)
                dev = compile_device(
                    "w",
                    sk,
                    proj,
                    (
                        *_aircc_options(sk.backend)["extra_args"],
                        "--fuse-sequential-loops",
                    ),
                )
                dev.save(out)
            with open(os.path.join(out, "dev.ops.json")) as f:
                nargs = json.load(f)["nargs"]
            dev = Device(
                os.path.join(out, "dev.xclbin"), nargs, os.path.join(out, "dev.txn.h")
            )
            keep = [k for k in range(L + S_ + M) if used[k]]
            bos = [dev.bo(sizes[k] * 4, a) for a, k in enumerate(keep)]
            mapped = [torch.zeros(sizes[k]) for k in range(L + S_ + M)]
            for b, k in zip(bos, keep):
                mapped[k] = torch.from_numpy(view(b, np.float32, (sizes[k],)))
            devs[h] = dict(
                dev=dev,
                bos=bos,
                mapped=mapped,
                run=None,
                ins=[b for b, k in zip(bos, keep) if not L <= k < L + S_],
                outs=[b for b, k in zip(bos, keep) if L <= k < L + S_],
            )
        D = devs[h]
        rt = tuple(v for _, v in uints if v != 1)
        tiles, results, masks = (
            D["mapped"][:L],
            D["mapped"][L : L + S_],
            D["mapped"][L + S_ :],
        )
        user = list(bound.values())
        t1 = time.perf_counter()
        # (a packed load's tiles in its pack's first array)
        gtiles = [tiles[consts[f"_sl_KG{i}"]] for i in range(L)]
        self.k["gatherw"][g](
            *gtiles,
            *masks,
            *caps[: L + S_],
            *caps[L + S_ :],
            *[consts[f"_sl_KL{i}"] for i in range(L)],
            *[consts[f"_sl_KR{i}"] for i in range(L)],
            *user,
            **opts,
        )
        for b in D["ins"]:
            sync_to(b)
        t2 = time.perf_counter()
        if D["run"] is None:
            D["run"] = opened(D["dev"]).launch("w", dict(enumerate(D["bos"])), rt)
        else:
            D["run"].set_rt(*rt)
        self._guard(list(gtiles) + list(masks), "tiles")
        dispatch(D["dev"], D["run"])
        for b in D["outs"]:
            sync_from(b)
        self._guard(results, "results")
        t3 = time.perf_counter()
        results = list(results)
        for pk in packs:
            cp, sl = caps[L + pk[0]], slot(pk[0])
            rec = results[pk[0]][: nprog * cp * sl * len(pk)].view(
                nprog, cp, len(pk), sl
            )
            for q, j in enumerate(pk):
                results[j] = rec[:, :, q, :].reshape(-1).clone()
        self.k["scatterw"][g](*results, *caps[: L + S_], *user, **opts)
        t4 = time.perf_counter()
        self.last = dict(
            grid=g,
            route="wide",
            herd=NCh,
            iters_per_core=TR,
            census_s=t1 - t0,
            gather_s=t2 - t1,
            npu_s=t3 - t2,
            scatter_s=t4 - t3,
            total_s=t4 - t1,
        )

    def _direct_src(self, sites):
        """The direct superkernel for `sites` [(tensor, element offset from
        the page, Sp, Sn, count, numel)]: per core and site, one strided DMA
        between the tensor and a relay of L2 buffers in the core's column."""
        fn = self.kernel
        name = fn.fn.__name__
        L, S_ = self.L, self.S
        user = []
        for p in fn.params:
            a = p.name + (": tl.constexpr" if p.is_constexpr else "")
            if p.default is not inspect.Parameter.empty:
                a += f" = {p.default!r}"
            user.append(a)
        flags = [f"_sl_F_{p.name}" for p in fn.params if not p.is_constexpr]
        params = (
            ["_sl_S: tl.constexpr", "_sl_NC: tl.constexpr", "_sl_NW: tl.constexpr"]
            + [f"_sl_G{d}: tl.constexpr" for d in range(3)]
            + ["_sl_z", "_sl_pb"]
            + [f"_sl_o{k}" for k in range(len(sites))]
            + [f + ": tl.constexpr" for f in flags]
            + user
        )
        hargs = (
            ["_sl_NC", "_sl_NW", "_sl_G0", "_sl_G1", "_sl_G2"]
            + [str(st[5]) for st in sites]
            + ["_sl_z", "_sl_pb"]
            + flags
            + [p.name for p in fn.params]
        )
        b = ["air.backend(stack_size=4096)"]
        for i in range(L):
            b += [
                f'air.Channel("dInL{i}", size=[_sl_NC])',
                f'air.Channel("dIn{i}", size=[_sl_NC, 1])',
            ]
        for j in range(S_):
            b += [
                f'air.Channel("dOut{j}", size=[_sl_NC, 1])',
                f'air.Channel("dOutL{j}", size=[_sl_NC])',
            ]
        # (a site's offset in its tensor's pages is a run-time value: a new
        # tensor sits elsewhere in its first page)
        pat = lambda k, st: (
            f"offsets=[0, 0, _sl_o{k} + _sl_c * {st[2]}], sizes=[_sl_NW, {st[4]}, {st[5]}], "
            f"strides=[_sl_NC * {st[2]}, {st[3]}, 1]"
        )
        b += ["for _sl_c in tl.static_range(_sl_NC):"]
        b += [
            f'    air.ChannelPut("dInL{i}", {sites[i][0]}, indices=[_sl_c], {pat(i, sites[i])})'
            for i in range(L)
        ]
        b += ["for _sl_c in tl.static_range(_sl_NC):"]
        for i in range(L):
            n = sites[i][5]
            b += [
                f"    _sl_a{i} = air.alloc([{n}], tl.float32, memory_space=air.L2, memtile_col=_sl_c)",
                f"    _sl_b{i} = air.alloc([{n}], tl.float32, memory_space=air.L2, memtile_col=_sl_c)",
                f'    air.ChannelGet("dInL{i}", _sl_a{i}, indices=[_sl_c], offsets=[0], sizes=[{n}])',
                f'    air.ChannelGet("dInL{i}", _sl_b{i}, indices=[_sl_c], offsets=[0], sizes=[{n}])',
                f'    air.ChannelPut("dIn{i}", _sl_a{i}, indices=[_sl_c, 0], offsets=[0], sizes=[{n}])',
                f'    air.ChannelPut("dIn{i}", _sl_b{i}, indices=[_sl_c, 0], offsets=[0], sizes=[{n}])',
            ]
        b += [
            f"air.herd({name}__dcore, ({', '.join(hargs)},), (_sl_NC, 1), _sl_S, name=\"{name}\", at=(0, 2))"
        ]
        b += ["for _sl_c in tl.static_range(_sl_NC):"]
        for j in range(S_):
            n = sites[L + j][5]
            b += [
                f"    _sl_o{j} = air.alloc([{n}], tl.float32, memory_space=air.L2, memtile_col=_sl_c)",
                f'    air.ChannelGet("dOut{j}", _sl_o{j}, indices=[_sl_c, 0], offsets=[0], sizes=[{n}])',
                f'    air.ChannelPut("dOutL{j}", _sl_o{j}, indices=[_sl_c], offsets=[0], sizes=[{n}])',
            ]
        b += ["for _sl_c in tl.static_range(_sl_NC):"]
        b += [
            f'    air.ChannelGet("dOutL{j}", {sites[L + j][0]}, indices=[_sl_c], {pat(L + j, sites[L + j])})'
            for j in range(S_)
        ]
        return f"@triton.jit\ndef {name}__dsk({', '.join(params)}):\n" + "".join(
            f"    {x}\n" for x in b
        )

    def _build_direct_device(self, h, sites, consts, nbound):
        import json
        import importlib.util
        from triton.backends.amd_triton_npu.npu_runner import Device

        out = os.path.join(DEVCACHE, f"d_{self.kernel.fn.__name__}_{h}")
        os.makedirs(out, exist_ok=True)
        # the superkernel, a module of its own over the generated one's names
        path = os.path.join(out, "dsk.py")
        with open(path, "w") as f:
            f.write(
                "import triton\nimport triton.language as tl\nfrom triton.language.extra import air\n\n\n"
                + self._direct_src(sites)
            )
        spec = importlib.util.spec_from_file_location(f"dsk_{h}", path)
        mod = importlib.util.module_from_spec(spec)
        mod.__dict__.update(
            {
                k: v
                for k, v in self.k["dcore"].fn.__globals__.items()
                if not k.startswith("__")
            }
        )
        spec.loader.exec_module(mod)
        dsk = getattr(mod, f"{self.kernel.fn.__name__}__dsk")
        if not os.path.exists(os.path.join(out, "dev.xclbin")):
            from triton.backends.amd_triton_npu.fused_device import FusedDevice

            proj = os.path.join(out, "proj")
            dev = FusedDevice("dev", proj)
            kw = dict(consts, _sl_z=0, _sl_pb=0)
            kw.update({f"_sl_o{k}": 16 for k in range(len(sites))})
            kw.update(nbound)
            dev.add_air("d", _air(dsk, (), kw, os.path.join(proj, "d")))
            with toolchain_env():
                dev.compile(
                    runtime_loop_tiling_sizes=(),
                    stack_size=4096,
                    extra_args=(*AIRCC_ARGS, *_stream_aircc_args()),
                )
            dev.save(out)
        with open(os.path.join(out, "dev.ops.json")) as f:
            nargs = json.load(f)["nargs"]
        dev = Device(
            os.path.join(out, "dev.xclbin"), nargs, os.path.join(out, "dev.txn.h")
        )
        return dict(dev=dev, wrapped={}, runs={})

    def binary_elementwise(self):
        """Whether the kernel's compute is one binary elementwise op: two load
        sites, one store site, no loops, reductions or products -- what the
        ELEMENTWISE schedule splits over a herd."""
        if (self.L, self.S, self.M) != (2, 1, 0):
            return False
        tree = ast.parse(self.source)
        f = next(
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name.endswith("__compute")
        )
        for n in ast.walk(f):
            if isinstance(n, (ast.For, ast.While)):
                return False
            if isinstance(n, ast.Attribute) and n.attr in (
                "sum",
                "max",
                "min",
                "reduce",
                "dot",
                "cumsum",
                "argmax",
                "argmin",
                "xor_sum",
                "histogram",
            ):
                return False
        return True

    def direct_plan(self, nprog, bound):
        """The direct route's plan, from the last census: which leading
        programs [0, nF) the NPU can serve straight from the user's tensors
        -- every load and store site a whole contiguous tile, at
        A + pid Sp + n Sn in one tensor -- as, per site, (tensor argument,
        element offset of A in it, Sp, Sn in elements); None if none can."""
        L, S = self.L, self.S
        cnt, ad = self.counts, self.addrs
        names = [p.name for p in self.kernel.params]
        tens = [(n, bound[n]) for n in names if torch.is_tensor(bound[n])]
        nF = nprog
        plan = []
        for k in range(L + S):
            ok = (ad[:, k, 2] == 1) & (cnt[:, k] == cnt[:, k].max())
            bad = (~ok).nonzero()
            nF = min(nF, int(bad[0]) if len(bad) else nprog)
        if nF < 2:
            return None
        for k in range(L + S):
            d0, d1 = ad[:nF, k, 0], ad[:nF, k, 1]
            Sp = int(d0[1] - d0[0])
            if not bool((d0 == d0[0] + torch.arange(nF) * Sp).all()):
                return None
            Sn = int(d1[0] - d0[0]) if int(cnt[0, k]) > 1 else 0
            if int(cnt[0, k]) > 1 and not bool((d1 - d0 == Sn).all()):
                return None
            A = int(d0[0])
            hit = [
                (n, t)
                for n, t in tens
                if t.data_ptr() <= A < t.data_ptr() + t.numel() * t.element_size()
            ]
            if len(hit) != 1:
                return None
            n, t = hit[0]
            es = t.element_size()
            if (A - t.data_ptr()) % es or Sp % es or Sn % es:
                return None
            plan.append((n, (A - t.data_ptr()) // es, Sp // es, Sn // es))
        return nF, plan

    def census(self, g, nprog, bound, opts, track=False):
        """Per site (loads, stores, then data-free tl.where masks): the most
        executions in a program, the tile's shape and dtype."""
        L, S = self.L, self.S
        W = L + S + self.M
        cnt = torch.zeros(nprog * W, dtype=torch.int64)
        meta = torch.zeros(W * 8, dtype=torch.int64)
        row = 3 * (L + S) + self.M
        addr = torch.zeros(nprog * row, dtype=torch.int64)
        self.k["census"][g](
            cnt, meta, addr, track, *([0] * (L + S)), *bound.values(), **opts
        )
        addr = addr.view(nprog, row)
        self.addrs = addr[:, : 3 * (L + S)].reshape(nprog, L + S, 3)
        # (tracked: each mask site's tiles all set in every program)
        self.mask_set = addr[:, 3 * (L + S) :].bool().all(0).tolist()
        cnt = cnt.view(nprog, W)
        meta = meta.view(W, 8)
        info = []
        for s in range(W):
            rank = int(meta[s, 2])
            shape = tuple(int(x) for x in meta[s, 3 : 3 + rank])
            code = int(meta[s, 1])
            if int(cnt[:, s].max()) > 0 and code not in DCODE:
                raise NotSliceable(f"site {s}: unsupported dtype code {code}")
            info.append((int(cnt[:, s].max()), shape, DCODE.get(code, torch.float32)))
        self.counts = cnt
        return info
