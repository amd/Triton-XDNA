# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The Qwen4 decode's Gated DeltaNet cores, op for op after mlir-air's qwen36
kernels as Qwen4's decode compiles them (-DDECODE_F32_ACT): gdn_decode.cc
(the recurrence column), gdn_prep.cc (the conv core, the alpha / beta
core), gate.cc (the gate core).

Rounding. Those kernels convert to bf16 in the mode the core is in: the
conv, alpha / beta and step cores never set one and run in the reset mode,
floor (their herds: rounding_mode="downward"); the gate core sets
round-to-nearest-even in its first gate_sigmoid and keeps it, so that only
its first dn_norm_rhv of a dispatch floors (its herd: to_nearest_even, and
dn_norm_rhv's `first` floors by hand, bf_floor).

The recurrence (gdn_step), with the chunk's state S [128 keys][32 values]
(float32, key-major):

  u  = beta (v - alpha S^T k)
  S' = alpha S + k u^T
  o  = S'^T q          (S' rounded to bf16 for the product)

every float32 x bf16 product as bf16 limbs (bf16_limb.hpp), in its order.
A head's inputs are one buffer kvq of three SLOT-wide slots (the conv core's
layout): k then alpha as a float32 in the next two bf16, v then beta
likewise, then q.

`one` is 1.0 on 32 lanes from a run-time int (hy_superkernel.q4k.ones).
"""

import triton
import triton.language as tl

from .f32m import (
    bf_floor,
    bfr,
    clamp_bf16,
    exp_f32,
    mac16,
    recip_f32,
    sigmoid_f32,
    sigmoid_native,
)
from .hc import red16

DK_ = tl.constexpr(128)
DV_ = tl.constexpr(128)
VC_ = tl.constexpr(32)  # a core's chunk of the value dimension
SLOT_ = tl.constexpr(128 + 32)
HD_ = tl.constexpr(128)
NV_ = tl.constexpr(32)


@triton.jit
def _f32_at(p):
    """The float32 held in the two bf16 at p (low half first)."""
    lo = tl.load(p).to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
    hi = tl.load(p + 1).to(tl.int16, bitcast=True).to(tl.int32)
    # hi * 65536, not << 16: a scalar shift lowers to a rounding SRS
    return (hi * 65536 + lo).to(tl.float32, bitcast=True)


@triton.jit
def _split2(x, mone):
    """bf16_limb::split_f32: x as l0 + l1 (bf16 values as float32). The rest
    x - l0 as its MAC (msc(x, l0, 1)): when l0 rounds into the next binade
    the MAC drops x's last bit, a float32 sub does not. mone: -1.0 as
    `one` is 1.0."""
    l0 = bfr(x)
    return l0, bfr(x + l0 * mone)


@triton.jit
def _split3(x, mone):
    """bf16_limb::split_f32_3: x as l0 + l1 + l2, the rests as _split2's."""
    l0 = bfr(x)
    r1 = x + l0 * mone
    l1 = bfr(r1)
    return l0, l1, bfr(r1 + l1 * mone)


@triton.jit
def _bcast(v, SIGN: tl.constexpr):
    """A float32 scalar v that is a bf16 (times SIGN, 1 or -1) on 32 lanes,
    as a bf16 vector's float32: a product with a broadcast float32 is not a
    bf16 one and runs as an emulated float32 multiply, not a MAC."""
    return tl.full([VC_], (v * SIGN).to(tl.bfloat16), tl.bfloat16).to(tl.float32)


@triton.jit
def _floor_bf16(x):
    """bf16 of a positive float32 scalar as the floor mode rounds it (its
    low 16 bits dropped): a scalar conversion does not round in the core's
    mode."""
    return (x.to(tl.int32, bitcast=True) & -65536).to(tl.float32, bitcast=True)


@triton.jit
def _bsplit3(x, SIGN: tl.constexpr):
    """_split3 of a positive float32 scalar x broadcast, as the floor mode
    splits it, each limb times SIGN on 32 lanes."""
    l0 = _floor_bf16(x)
    r1 = x - l0
    l1 = _floor_bf16(r1)
    l2 = _floor_bf16(r1 - l1)
    return _bcast(l0, SIGN), _bcast(l1, SIGN), _bcast(l2, SIGN)


@triton.jit
def gdn_step(s_in, s_out, kvq, out, sk0, sk1, oa, chunk, mone):
    """gdn_decode.cc gdn_step: s_in, s_out [DK][VC] float32; out [VC] bf16;
    sk0, sk1, oa 32 floats of scratch each (vectors the loops carry); mone
    -1.0 on 32 lanes from a run-time int (ones(-k1))."""
    r = tl.arange(0, VC_)
    k = kvq
    v = kvq + SLOT_
    q = kvq + 2 * SLOT_
    alpha = _f32_at(k + DK_)
    beta = _f32_at(v + DV_)
    z = tl.zeros([VC_], tl.float32)
    # S^T k: one accumulator per limb of S
    tl.store(sk0 + r, z)
    tl.store(sk1 + r, z)
    for c in range(DK_):
        kb = tl.full([VC_], tl.load(k + c), tl.bfloat16).to(tl.float32)
        l0, l1 = _split2(tl.load(s_in + c * VC_ + r), mone)
        tl.store(sk0 + r, tl.load(sk0 + r) + kb * l0)
        tl.store(sk1 + r, tl.load(sk1 + r) + kb * l1)
    sk = tl.load(sk1 + r) + tl.load(sk0 + r)
    # u = beta v - (beta alpha) S^T k
    b0, b1, b2 = _bsplit3(beta, 1)
    a0, a1, a2 = _bsplit3(beta * alpha, -1)
    vv = tl.load(v + chunk * VC_ + r).to(tl.float32)
    u = z + vv * b2
    u = u + vv * b1
    u = u + vv * b0
    s0, s1, s2 = _split3(sk, mone)
    # msc as a MAC of the negated limbs (a sub of the product rounds
    # differently)
    u = u + a2 * s0
    u = u + a1 * s1
    u = u + a0 * s2
    u = u + a1 * s0
    u = u + a0 * s1
    u = u + a0 * s0
    u0, u1 = _split2(u, mone)
    # S' = alpha S + k u^T, o = S'^T q with S' in bf16
    al0, al1, al2 = _bsplit3(alpha, 1)
    tl.store(oa + r, z)
    for c in range(DK_):
        kb = tl.full([VC_], tl.load(k + c), tl.bfloat16).to(tl.float32)
        ns = z + kb * u1
        ns = ns + kb * u0
        t0, t1, t2 = _split3(tl.load(s_in + c * VC_ + r), mone)
        ns = ns + al2 * t0
        ns = ns + al1 * t1
        ns = ns + al0 * t2
        ns = ns + al1 * t0
        ns = ns + al0 * t1
        ns = ns + al0 * t0
        tl.store(s_out + c * VC_ + r, ns)
        qc = tl.full([VC_], tl.load(q + c), tl.bfloat16).to(tl.float32)
        tl.store(oa + r, tl.load(oa + r) + qc * bfr(ns))
    tl.store(out + r, tl.load(oa + r).to(tl.bfloat16))


# ---- the conv core (gdn_prep.cc) -------------------------------------------

SCALE_ = tl.constexpr(0.08837890625)  # (bf16)(1 / sqrt(128))


@triton.jit
def conv_cache(hx, rnd, y, ho, c, mone, sc):
    """gdn_conv_cache: channels 128 c .. of the causal conv, then SiLU: hx =
    [x0, x1, x2, w0, w1, w2, w3] (bf16 [7][128], the cache), the new input
    chunk c % 4 of the round rnd; y[128 c ..] = bf16(sigmoid_f32(a) a), ho =
    [x1, x2, x3] the cache's next. mone, sc: sigmoid_f32's."""
    r = tl.arange(0, 32)
    xn = rnd + (c % 4) * HD_
    for i in range(HD_ // 32):
        o = i * 32 + r
        x1 = tl.load(hx + HD_ + o)
        x2 = tl.load(hx + 2 * HD_ + o)
        x3 = tl.load(xn + o)
        a = tl.load(hx + o).to(tl.float32) * tl.load(hx + 3 * HD_ + o).to(tl.float32)
        a = a + x1.to(tl.float32) * tl.load(hx + 4 * HD_ + o).to(tl.float32)
        a = a + x2.to(tl.float32) * tl.load(hx + 5 * HD_ + o).to(tl.float32)
        a = a + x3.to(tl.float32) * tl.load(hx + 6 * HD_ + o).to(tl.float32)
        tl.store(y + c * HD_ + o, (sigmoid_f32(a, mone, sc) * a).to(tl.bfloat16))
        tl.store(ho + o, x1)
        tl.store(ho + HD_ + o, x2)
        tl.store(ho + 2 * HD_ + o, x3)


@triton.jit
def l2norm(y, sq, c, scale):
    """gdn_l2norm: y[128 c ..] /= sqrt(sum y^2 + 1e-6) (the vector unit's
    1 / sqrt), then times bf16(1 / sqrt(128)) when scale (q). sq 32 floats
    of scratch."""
    p = y + c * HD_
    r = tl.arange(0, 32)
    # lanes 0-15 and 16-31: hcore's two 16-lane sums s0, s1
    tl.store(sq + r, tl.zeros([32], tl.float32))
    for i in range(HD_ // 32):
        v = tl.load(p + i * 32 + r).to(tl.float32)
        tl.store(sq + r, tl.load(sq + r) + v * v)
    h = tl.arange(0, 16)
    tl.store(sq + h, tl.load(sq + h) + tl.load(sq + 16 + h))
    inv = tl.math.rsqrt(red16(sq) + 1e-6)
    iv = tl.full([32], inv, tl.float32)
    # q's scaling picked by a product with scale (0 or 1, exact): a vector
    # a run-time branch sets does not lower here
    sf = tl.full([32], scale, tl.int32).to(tl.bfloat16).to(tl.float32)
    for i in range(HD_ // 32):
        o = (tl.load(p + i * 32 + r).to(tl.float32) * iv).to(tl.bfloat16).to(tl.float32)
        o2 = (o * SCALE_).to(tl.bfloat16).to(tl.float32)
        tl.store(p + i * 32 + r, (o + sf * (o2 - o)).to(tl.bfloat16))


@triton.jit
def _put_f32(p, x):
    """The float32 scalar x into the two bf16 at p, low half first."""
    b = x.to(tl.int32, bitcast=True)
    lo = b & 0xFFFF
    hi = (b - lo) // 65536
    tl.store(p, lo.to(tl.int16).to(tl.bfloat16, bitcast=True))
    tl.store(p + 1, hi.to(tl.int16).to(tl.bfloat16, bitcast=True))


@triton.jit
def pack(cv, ab, kvq, h):
    """gdn_pack: kvq = [k_{h / 2}, alpha_h | v_h, beta_h | q_{h / 2}] of value
    head h from cv = [q 2048 | k 2048 | v 4096] (bf16)."""
    r = tl.arange(0, 32)
    q = cv + (h // 2) * HD_
    k = cv + 2048 + (h // 2) * HD_
    v = cv + 4096 + h * HD_
    for i in range(HD_ // 32):
        tl.store(kvq + i * 32 + r, tl.load(k + i * 32 + r))
        tl.store(kvq + SLOT_ + i * 32 + r, tl.load(v + i * 32 + r))
        tl.store(kvq + 2 * SLOT_ + i * 32 + r, tl.load(q + i * 32 + r))
    _put_f32(kvq + HD_, tl.load(ab + h))
    _put_f32(kvq + SLOT_ + HD_, tl.load(ab + NV_ + h))


# ---- the alpha / beta core (gdn_prep.cc ab_*) -------------------------------


@triton.jit
def ab_mvm(blk, x, ab, rb, cb):
    """ab_mvm: ab[32 rb + r] += sum over the block's 256 columns of blk[col]
    [r] x[256 cb + col], blk column-major [256][32] (bf16), column by
    column as aie::accumulate's MACs."""
    r = tl.arange(0, 32)
    a = ab + rb * 32
    xs = x + cb * 256
    for col in range(256):
        xc = tl.full([32], tl.load(xs + col), tl.bfloat16).to(tl.float32)
        tl.store(
            a + r, tl.load(a + r) + xc * tl.load(blk + col * 32 + r).to(tl.float32)
        )


# FastFlowLM's softplus table (FLM_Xclbin/Qwen3_6/qwen3_6_moe_decoding/kernels/
# ab_proj.cc, mlir-air qwen36 kernels/softplus_lut.h): (slope, offset) of
# entry e, x in [e / 4 - 8, e / 4 - 7.75)
SOFTPLUS = (
    (0.00000000, 0.00000000),
    (0.00048859, 0.00421473),
    (0.00062727, 0.00525430),
    (0.00080529, 0.00654419),
    (0.00103378, 0.00814266),
    (0.00132700, 0.01012074),
    (0.00170326, 0.01256489),
    (0.00218597, 0.01557985),
    (0.00280509, 0.01929206),
    (0.00359894, 0.02385342),
    (0.00461639, 0.02944529),
    (0.00591978, 0.03628279),
    (0.00758835, 0.04461889),
    (0.00972261, 0.05474805),
    (0.01244960, 0.06700855),
    (0.01592910, 0.08178260),
    (0.02036098, 0.09949259),
    (0.02599324, 0.12059159),
    (0.03313067, 0.14554508),
    (0.04214291, 0.17480073),
    (0.05347073, 0.20874225),
    (0.06762788, 0.24762348),
    (0.08519513, 0.29148072),
    (0.10680177, 0.34002431),
    (0.13308923, 0.39251766),
    (0.16465192, 0.44766199),
    (0.20195318, 0.50351777),
    (0.24522074, 0.55750524),
    (0.29433542, 0.60652873),
    (0.34873826, 0.64725330),
    (0.40738816, 0.67652228),
    (0.46879933, 0.69184721),
    (0.53116956, 0.69185110),
    (0.59258169, 0.67653359),
    (0.65123337, 0.64727104),
    (0.70563863, 0.60655144),
    (0.75475614, 0.55753126),
    (0.79802668, 0.50354547),
    (0.83533089, 0.44768993),
    (0.86689635, 0.39254470),
    (0.89318631, 0.34004965),
    (0.91479513, 0.29150386),
    (0.93236424, 0.24764418),
    (0.94652294, 0.20876044),
    (0.95785204, 0.17481651),
    (0.96686532, 0.14555859),
    (0.97400359, 0.12060306),
    (0.97963653, 0.09950226),
    (0.98406894, 0.08179068),
    (0.98754887, 0.06701528),
    (0.99027618, 0.05475362),
    (0.99241071, 0.04462348),
    (0.99407949, 0.03628656),
    (0.99538303, 0.02944838),
    (0.99640062, 0.02385594),
    (0.99719456, 0.01929412),
    (0.99781376, 0.01558152),
    (0.99829653, 0.01256624),
    (0.99867283, 0.01012184),
    (0.99896610, 0.00814354),
    (0.99919461, 0.00654491),
    (0.99937265, 0.00525487),
    (0.99951135, 0.00421520),
    (1.00000000, 0.00000000),
)


def softplus_table():
    """The softplus table as aie::lut lays it (each group of 4 entries
    twice), float32 [256] read as bf16 halves [512]: _softplus_lut's tab."""
    import numpy as np

    t = np.zeros((16, 2, 4, 2), np.float32)
    t[:, :] = np.asarray(SOFTPLUS, np.float32).reshape(16, 1, 4, 2)
    return t.reshape(-1).view(np.uint16)


@triton.jit
def _softplus_lut(d, tab, sl, of):
    """aie::linear_approx of FastFlowLM's softplus table on d (32 bf16 as
    float32): entry e = floor(4 d) + 32 in [0, 63], offset_e + slope_e d,
    slope_e as bf16. tab: the table's float32 (slope, offset) pairs as bf16
    halves, entry e at float 16 (e // 4) + 2 (e % 4); sl, of 32 floats of
    scratch."""
    for h in range(32):
        e = tl.minimum(
            tl.maximum((tl.load(d + h) * 4.0 + 64.0).to(tl.int32) - 32, 0), 63
        )
        pos = 16 * (e // 4) + 2 * (e % 4)
        tl.store(sl + h, _f32_at(tab + 2 * pos))
        tl.store(of + h, _f32_at(tab + 2 * pos + 2))
    r = tl.arange(0, 32)
    s = tl.load(sl + r).to(tl.bfloat16).to(tl.float32)
    return tl.load(of + r) + s * tl.load(d + r)


@triton.jit
def ab_act(ab, adt, tab, t, sl, of, mone, sc):
    """ab_activate: ab[0:32] = exp(A softplus(a + dt)) (softplus from the
    table, exp_f32, each rounded to bf16 where the kernel does), ab[32:64] =
    sigmoid_f32(b); adt = [A (= -exp(A_log)) 32 | dt bias 32] (float32);
    tab the softplus table (_softplus_lut's); t (64 floats), sl, of (32)
    of scratch; mone, sc as sigmoid_f32's. Both
    exps in one loop (program memory)."""
    r = tl.arange(0, 32)
    dt = tl.load(ab + r) + tl.load(adt + NV_ + r)
    # bf16, clamped to [-87, 88] (the clamp left out: an input past 8 takes
    # the table's last entry, past -87 its first, either way)
    tl.store(t + r, dt.to(tl.bfloat16).to(tl.float32))
    g = _softplus_lut(t, tab, sl, of) * tl.load(adt + r)
    # exp_bf16's clamp to [-87, 87] (exp_f32 has none here; beta's argument
    # stays far inside)
    tl.store(t + r, clamp_bf16(g, 0x42AE))
    tl.store(t + 32 + r, tl.load(ab + NV_ + r) * mone)
    for i in range(2):
        tl.store(t + i * 32 + r, exp_f32(tl.load(t + i * 32 + r), sc))
    tl.store(ab + r, tl.load(t + r).to(tl.bfloat16).to(tl.float32))
    tl.store(ab + NV_ + r, recip_f32(tl.load(t + 32 + r) + 1.0, sc))


# ---- the gate core (gate.cc) -----------------------------------------------


@triton.jit
def z_round(z, rnd, j):
    """z[512 j ..] = the array's round rnd."""
    r = tl.arange(0, 32)
    for i in range(512 // 32):
        tl.store(z + 512 * j + i * 32 + r, tl.load(rnd + i * 32 + r))


@triton.jit
def _fmul16_floor(a, b):
    """f32_math fmul16 with its bf16 roundings toward minus infinity."""
    ah = bf_floor(a)
    al = bf_floor(a - ah)
    bh = bf_floor(b)
    bl = bf_floor(b - bh)
    acc = ah * bh
    acc = acc + ah * bl
    return acc + al * bh


@triton.jit
def dn_norm_rhv(y, o, w, sq, fs, one, first):
    """dn_norm_rhv: the DeltaNet norm of the recurrence column's output o
    [4 chunks][32 heads][32] (bf16): y[128 h ..] = bf16(o_h w / rms(o_h)) in
    head order, the product with 1 / rms as f32_math fmul16. sq 32 floats,
    fs 64 floats of scratch. With `first` (1), its roundings to bf16 are
    toward minus infinity: the C++ core's first call runs in the reset
    mode, before gate_sigmoid sets round-to-nearest-even."""
    r = tl.arange(0, 32)
    z = tl.zeros([32], tl.float32)
    for h in range(NV_):
        # gate.cc's 16-lane sum, chunk halves (c, 0), (c, 16) in turn, in
        # lanes 0-15: a chunk's upper half moved down through fs (16
        # floats are 64 bytes: an aligned read), back to bf16 for the MAC
        tl.store(sq + r, z)
        for c in range(4):
            tl.store(fs + r, tl.load(o + c * NV_ * 32 + h * 32 + r).to(tl.float32))
            for half in range(2):
                v = bfr(tl.load(fs + half * 16 + r))
                tl.store(sq + r, tl.load(sq + r) + v * v)
        inv = tl.math.rsqrt(red16(sq) * (1.0 / 128) + 1e-6)
        iv = tl.full([32], inv, tl.float32)
        for c in range(4):
            wx = tl.load(o + c * NV_ * 32 + h * 32 + r).to(tl.float32) * tl.load(
                w + c * 32 + r
            ).to(tl.float32)
            for _ in range(1 - first):
                tl.store(
                    y + h * 128 + c * 32 + r, mac16(z, wx, iv, one).to(tl.bfloat16)
                )
            for _ in range(first):
                tl.store(
                    y + h * 128 + c * 32 + r,
                    bf_floor(_fmul16_floor(wx, iv)).to(tl.bfloat16),
                )


@triton.jit
def gate_sigmoid(y, gate, o, n, one):
    """gate_sigmoid: y = bf16(bf16(sigmoid_native(gate)) o) over n (a
    multiple of 32) bf16."""
    r = tl.arange(0, 32)
    for i in range(n // 32):
        g = sigmoid_native(tl.load(gate + i * 32 + r).to(tl.float32), one).to(
            tl.bfloat16
        )
        tl.store(
            y + i * 32 + r,
            (g.to(tl.float32) * tl.load(o + i * 32 + r).to(tl.float32)).to(tl.bfloat16),
        )
