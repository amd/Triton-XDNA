# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""float32 arithmetic of mlir-air's decode kernels (qwen36 kernels/f32_math.h)
on 32 lanes, op for op, so that results equal the C++ kernels' bit for bit:
products of float32 values as bf16 limbs (mac16), and sigmoid_native, a
sigmoid of bf16 inputs from bf16 products, float32 adds and integer
operations on the bits. The cores' MACs do not round every sum to nearest
even, so a float model of these is not exact: what matches is the same
operations in the same order (test_qwen4_hcore.py against hcore.cc).

`one` is 1.0 on 32 lanes from a run-time int (hy_superkernel.q4k.ones):
a - bf16(a) * one keeps the low limb that a - bf16(a) loses to a fold.
"""

import triton
import triton.language as tl

# bf16(log2 e) and the bf16 rounding of what it misses; 2^f's quartic's
# highest coefficient as bf16 (f32_math.h sigmoid_native)
LOG2E_HI = tl.constexpr(1.4453125)
LOG2E_LO = tl.constexpr(0.00262451171875)
C4 = tl.constexpr(0.0096435546875)


@triton.jit
def bfr(a):
    """a rounded to bf16, as float32."""
    return a.to(tl.bfloat16).to(tl.float32)


@triton.jit
def bf_floor(x):
    """x (32 lanes of float32) rounded to bf16 toward minus infinity, as
    float32, in a core that rounds to nearest: the truncation, one ulp more
    in magnitude where x is negative and was cut (its rest's sign read
    from the bf16 bits, compared as int16, as sigmoid_native's clamp)."""
    tz = (x.to(tl.int32, bitcast=True) & -65536).to(tl.float32, bitcast=True)
    r16 = (x - tz).to(tl.bfloat16).to(tl.int16, bitcast=True)
    z16 = tl.zeros([32], tl.int16)
    cut = tl.minimum(tl.maximum(z16 - r16, z16), tl.full([32], 1, tl.int16))
    return (
        (tz.to(tl.bfloat16).to(tl.int16, bitcast=True) + cut)
        .to(tl.bfloat16, bitcast=True)
        .to(tl.float32)
    )


@triton.jit
def limbs(a, one):
    """a as bf16 hi + lo, float32 values."""
    hi = bfr(a)
    return hi, bfr(a - hi * one)


@triton.jit
def mac16(acc, a, b, one):
    """acc + a b as f32_math.h mac16: the three bf16 limb products hi hi,
    hi lo, lo hi added in that order."""
    ah, al = limbs(a, one)
    bh, bl = limbs(b, one)
    acc = acc + ah * bh
    acc = acc + ah * bl
    return acc + al * bh


@triton.jit
def clamp_bf16(x, BITS: tl.constexpr):
    """x (float32 holding bf16 values, 32 lanes) clamped to +-the bf16 whose
    bits are BITS, on the bits: the magnitude min'd as an int16 (float32 and
    bf16 max / min do not lower here)."""
    b = x.to(tl.bfloat16).to(tl.int16, bitcast=True)
    mag = tl.minimum(b & tl.full([32], 0x7FFF, tl.int16), tl.full([32], BITS, tl.int16))
    return (
        ((b & tl.full([32], -0x8000, tl.int16)) | mag)
        .to(tl.bfloat16, bitcast=True)
        .to(tl.float32)
    )


@triton.jit
def sigmoid_native(x, one):
    """f32_math.h sigmoid_native of x (float32 holding bf16 values): 2^w, w =
    -x log2 e, as 2^n 2^f, then 1 / (1 + 2^w) by a bit-pattern guess and two
    Newton steps, every product of bf16 limbs."""
    x = clamp_bf16(x, 0x4220)  # [-40, 40]
    w = x * -LOG2E_HI
    w = w + x * LOG2E_LO
    m = w + 192.0
    mb = bfr(m)  # 192 + round(w)
    f = m - mb * one
    fh, fl = limbs(f, one)
    t = fh * C4 + 0.0555041
    t = fh * bfr(t) + 0.2402265
    t = fh * bfr(t) + 0.6931472
    th, tlo = limbs(t, one)
    p = fh * th + 1.0
    p = p + fh * tlo
    p = p + fl * th
    ph, pl = limbs(p, one)
    # 2^n, n = mb - 192: its bf16 bits (n + 127) << 7, an integer below 2^16
    # read off the low bits of 2^23 + it (a float -> int vector conversion
    # is scalarized here, a call a lane)
    sc = ((mb - 65.0) * 128.0 + 8388608.0).to(tl.int32, bitcast=True).to(tl.int16)
    sc = sc.to(tl.bfloat16, bitcast=True).to(tl.float32)
    d = ph * sc + 1.0
    d = d + pl * sc
    dh, dl = limbs(d, one)
    r0 = (0x7EF3 - dh.to(tl.bfloat16).to(tl.int16, bitcast=True)).to(tl.int16)
    r0 = r0.to(tl.bfloat16, bitcast=True).to(tl.float32)
    q = 1.0 - dh * r0
    q = q - dl * r0
    r = r0 + r0 * bfr(q)
    rh, rl = limbs(r, one)
    q = 1.0 - dh * rh
    q = q - dh * rl
    q = q - dl * rh
    return r + rh * bfr(q)


# exp_f32's series: 2^f = sum (f ln 2)^k / k!, Horner in f
EXP_C = tl.constexpr(
    (
        1.0,
        0.69314718055994531,
        0.24022650695910071,
        0.05550410866482158,
        0.00961812910762848,
        0.00133335581464284,
        0.00015403530393381,
        0.00001525273380405,
        0.00000132154867901,
        0.00000010178086009,
    )
)


@triton.jit
def to_fixed(t):
    """aie::to_fixed<int32>(t, 0) of float32 t: to the nearest integer, ties
    to even, in a core of either rounding mode (gdn_prep.cc's, in the reset
    mode, rounds so); a float32 -> int32 conversion here truncates. |t| <
    2^22."""
    return ((t + 12582912.0) - 12582912.0).to(tl.int32)


@triton.jit
def exp_f32(x, sc):
    """f32_math.h exp_f32 without its clamp to [-87, 87] (float32 max / min
    do not lower here, and a clamp on the bits becomes a copysign, which
    does not either: a caller whose x can leave the range clamps it, as
    clamp_bf16 for bf16 x), x log2(e) = n + f, n to the nearest integer
    (as to_fixed), 2^f by the series, 2^n added to the exponent bits. The
    float32 products are the emulated ones, as aie::mul's. sc: 64 floats of
    scratch; the series in a rolled loop (program memory), its coefficients
    and the sum there. x: 16 or 32 lanes."""
    r = tl.arange(0, x.shape[0])
    t = x * 1.44269504088896341
    # n as float32 (to_fixed's rounding, exact) and as bits only: vector
    # float <-> int conversions become a library call a lane here
    nf = (t + 12582912.0) - 12582912.0
    f = t - nf
    for k in tl.static_range(10):
        tl.store(sc + 32 + k, EXP_C[k])
    tl.store(sc + r, tl.full(x.shape, EXP_C[9], tl.float32))
    for k in range(8, -1, -1):
        tl.store(sc + r, tl.load(sc + r) * f + tl.load(sc + 32 + k))
    # n << 23 (integer vector shifts do not lower here) as the float32 bits
    # of 2^n less 1.0's, 2^n from its bf16 bits (n + 127) 128 (|n| <= 126):
    # the low half of the bits of that integer plus 2^23 (as sigmoid_native)
    e = ((nf + 127.0) * 128.0 + 8388608.0).to(tl.int32, bitcast=True).to(tl.int16)
    p2 = e.to(tl.bfloat16, bitcast=True).to(tl.float32).to(tl.int32, bitcast=True)
    bits = tl.load(sc + r).to(tl.int32, bitcast=True) + (p2 - 1065353216)
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def recip_f32(d, sc):
    """f32_math.h recip_f32: 1 / d, d >= 1, a bit-pattern guess and three
    Newton steps (a rolled loop, the guess in sc: 32 floats of scratch)."""
    r = tl.arange(0, d.shape[0])
    tl.store(
        sc + r, (0x7EF311C3 - d.to(tl.int32, bitcast=True)).to(tl.float32, bitcast=True)
    )
    for _ in range(3):
        g = tl.load(sc + r)
        tl.store(sc + r, g * (2.0 - d * g))
    return tl.load(sc + r)


@triton.jit
def sigmoid_f32(z, mone, sc):
    """f32_math.h sigmoid_f32 (sc: exp_f32's scratch). -z as its emulated
    product with -1 (mone, -1.0 from a run-time int): that product's limbs
    can round off z's last bit, a negation does not, and x * -1.0 would
    become one."""
    return recip_f32(exp_f32(z * mone, sc) + 1.0, sc)


@triton.jit(noinline=True)
def sigmoid_f32_at(p, sc, k1):
    """p[0:16] = sigmoid_f32(p[0:16]) (16 lanes, as f32_math's), out of line
    (its code once in a core's program memory, as f32_math.h's noinline
    one); sc: 64 floats of scratch; k1 the run-time 1 -1 is made from (an
    out-of-line function takes scalars and pointers)."""
    r = tl.arange(0, 16)
    mone = tl.full([16], 0 - k1, tl.int32).to(tl.bfloat16).to(tl.float32)
    tl.store(p + r, sigmoid_f32(tl.load(p + r), mone, sc))


@triton.jit(noinline=True)
def sigmoid_native_at(p, k1):
    """p[0:32] = sigmoid_native(p[0:32]) (float32 holding bf16 values), out
    of line (its code once in a core's program memory); k1 the run-time 1
    `one` is made from."""
    r = tl.arange(0, 32)
    one = tl.full([32], k1, tl.int32).to(tl.bfloat16).to(tl.float32)
    tl.store(p + r, sigmoid_native(tl.load(p + r), one))
