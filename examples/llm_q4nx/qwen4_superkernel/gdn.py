# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Qwen4's Gated DeltaNet decode cores as Triton functions on their L1
buffers, with the arithmetic of mlir-air's gdn_decode.cc, gdn_prep.cc and
gate.cc (the Qwen3.6 kernels the Qwen4 decode links) and their buffer
layouts, so that example's host packing (`conv_cache`, `state_chunks`,
`misc_row`, `dense_units`) carries over:

  conv core    `gdn_conv_cache`, `gdn_l2norm`, `gdn_pack`
  alpha/beta   `ab_zero`, `ab_mvm`, `ab_activate`
  step cores   `gdn_step`, one value head's 32-wide chunk of the state
  gate core    `dn_norm_rhv`, `gate_sigmoid` (Qwen4's output gate)

Written for AIE2P's vector unit. A float32 vector multiply is illegal, so
every float32 operand that meets another meets it as bf16 limbs (as
`hy_superkernel.q4k` does); there is no exp, sigmoid or tanh of useful
accuracy, so both go through `gemma4_superkernel.kernels.exp2_f32` and the
hardware reciprocal (`1.0 / x`); the long loops are run-time loops, rolled
once in the core's program, their accumulators in L1 buffers between
iterations.
"""

import triton
import triton.language as tl

from gemma4_superkernel.kernels import bf_parts, exp2_f32, mvm_blk, rbf, splat
from hy_superkernel.q4k import _limbs, _mac_limbs

# the model's Gated DeltaNet shapes (qwen4_35b_a3b_q4nx_weights: D 2048,
# NK 16 key heads, NVH 32 value heads, DK = DV = 128, QKV 8192, CONV 4)
HD = tl.constexpr(128)
DK = tl.constexpr(128)
DV = tl.constexpr(128)
VC = tl.constexpr(32)  # a step core's chunk of the value dimension
R = tl.constexpr(4)  # step cores, HD // VC
SLOT = tl.constexpr(160)  # DV + 32: a vector and its float32 scalar, padded
NV = tl.constexpr(32)  # value heads; 16 key heads
VPK = tl.constexpr(2)  # value heads per key head
DQ = tl.constexpr(2048)  # NK * HD, q's rows of the qkv projection
DKV = tl.constexpr(2048)  # ... and k's; v's are NV * HD
CB = tl.constexpr(256)  # alpha / beta block columns
RB = tl.constexpr(32)  # ... and rows
SCALE = tl.constexpr(0.08838834764831845)  # 1 / sqrt(128), q's scale
# log2(e) and its negative, each as two bf16 parts
L2EH = tl.constexpr(1.4453125)
L2EM = tl.constexpr(-0.00262451171875)
NL2EH = tl.constexpr(-1.4453125)
NL2EM = tl.constexpr(0.00262451171875)


# ---- float32 on the bf16 datapath ------------------------------------


@triton.jit
def _limbs3(a, one):
    """f32 vector a as three bf16 values (as f32) that sum to it, as
    bf16_limb::split_f32_3; one as `q4k.ones` makes it."""
    h = a.to(tl.bfloat16).to(tl.float32)
    d = a - h * one
    m = d.to(tl.bfloat16).to(tl.float32)
    return h, m, (d - m * one).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _slimbs3(s, N: tl.constexpr):
    """f32 scalar s as three bf16 limbs, each broadcast over N lanes (a
    scalar round does not fold, so no `one` is needed)."""
    h = s.to(tl.bfloat16)
    d = s - h.to(tl.float32)
    m = d.to(tl.bfloat16)
    return splat(h, N), splat(m, N), splat((d - m.to(tl.float32)).to(tl.bfloat16), N)


@triton.jit
def _mul2(a, b, one):
    """a b for two f32 vectors, the three limb products above the product's
    bf16 floor: about 17 mantissa bits, where a float32 vector multiply is
    illegal."""
    ah, al = _limbs(a, one)
    bh, bl = _limbs(b, one)
    return (ah * bl + al * bh) + ah * bh


@triton.jit
def _mask_f32(x, s, one):
    """f32 x where the bf16 0/1 vector s is one, else zero, exactly (the
    limbs of x times s, all three): a select of float32 lanes under a bf16
    compare's mask leaves an unrealized_conversion_cast that aiecc cannot
    translate, and the cores' float32 vector compares do not lower."""
    sv = s.to(tl.float32)
    h, m, lo = _limbs3(x, one)
    return (h * sv + m * sv) + lo * sv


@triton.jit
def _f32_slot(p):
    """The float32 packed into the two bf16 words at p, as mlir-air's conv
    core writes a head's alpha and beta (gdn_pack)."""
    lo = tl.load(p).to(tl.int16, bitcast=True).to(tl.int32) & 65535
    hi = tl.load(p + 1).to(tl.int16, bitcast=True).to(tl.int32)
    return ((hi << 16) | lo).to(tl.float32, bitcast=True)


@triton.jit
def _put_f32_slot(p, v):
    """The float32 v into the two bf16 words at p."""
    b = v.to(tl.int32, bitcast=True)
    tl.store(p, (b & 65535).to(tl.int16).to(tl.bfloat16, bitcast=True))
    tl.store(p + 1, (b >> 16).to(tl.int16).to(tl.bfloat16, bitcast=True))


# ---- the activations -------------------------------------------------


@triton.jit
def _exp(x, N: tl.constexpr):
    """e^x for an f32 vector of N lanes, as f32: 2^(x log2 e) through
    `exp2_f32`, x log2 e kept to f32 precision in two bf16 parts. As coarse
    as mlir-air's exp_bf16 (its exp2 is a bf16 one too)."""
    xh, xm = bf_parts(x)
    t = (xm * L2EH + xh * L2EM) + xh * L2EH
    return exp2_f32(t, N).to(tl.float32)


@triton.jit
def _sigmoid(x, N: tl.constexpr):
    """1 / (1 + e^-x) for an f32 vector of N lanes: the hardware reciprocal
    of 1 + 2^(-x log2 e). Stable at both ends, where mlir-air's (1 +
    tanh(x / 2)) / 2 cancels."""
    xh, xm = bf_parts(x)
    t = (xm * NL2EH + xh * NL2EM) + xh * NL2EH
    return 1.0 / (exp2_f32(t, N).to(tl.float32) + 1.0)


@triton.jit
def _softplus(x, N: tl.constexpr, one):
    """log(1 + e^x) for an f32 vector of N lanes: max(x, 0) + log1p(u),
    u = e^-|x| in (0, 1], so that both ends keep their relative accuracy
    (mlir-air's linear-approximation table has neither). log1p(u) = u q(u),
    q a degree-7 least-squares fit of log(1 + u) / u on [0, 1] (max error
    1.8e-6), Horner in limb products. The compares are bf16's, as the cores'
    vector compares are; x itself is the exponent's argument where x <= 0,
    which is where the exponent carries the whole value."""
    xb = x.to(tl.bfloat16)
    z = tl.zeros_like(xb)
    on = tl.full([N], 1.0, tl.bfloat16)
    m = xb > z
    pos = _mask_f32(x, tl.where(m, on, z), one)
    arg = _mask_f32(x, tl.where(m, z, on), one) + tl.where(m, z - xb, z).to(tl.float32)
    u = _exp(arg, N)
    p = -0.011817 + tl.zeros_like(u)
    p = _mul2(p, u, one) + 0.054929
    p = _mul2(p, u, one) + -0.121666
    p = _mul2(p, u, one) + 0.186317
    p = _mul2(p, u, one) + -0.247804
    p = _mul2(p, u, one) + 0.333183
    p = _mul2(p, u, one) + -0.499997
    p = _mul2(p, u, one) + 1.0
    return pos + _mul2(u, p, one)


@triton.jit
def _silu(y, one):
    """y sigmoid(y) for an f32 vector of 32 lanes, as mlir-air's conv takes
    it: the sigmoid of y rounded to bf16, times y in limb products."""
    return _mul2(y, _sigmoid(rbf(y), 32), one)


@triton.jit
def _rsqrt(ms):
    """1 / sqrt(ms) for an f32 scalar, by the bit-level guess and two Newton
    steps (gemma4_superkernel.kernels.rms_norm's). Not >> 1: mlir-aie makes
    a scalar shift a rounding SRS."""
    x2 = ms * 0.5
    i = 0x5F3759DF - ms.to(tl.int32, bitcast=True) // 2
    r = i.to(tl.float32, bitcast=True)
    r = r * (1.5 - x2 * r * r)
    return r * (1.5 - x2 * r * r)


# ---- the step cores --------------------------------------------------


@triton.jit
def gdn_step(s_in, s_out, kvq, out, chunk, acc, one):
    """mlir-air's gdn_step (gdn_decode.cc): one value head's decode step for
    one 32-wide chunk of its value dimension, with the chunk's state S
    [128 keys][32 values],

      u  = beta (v - alpha S^T k),  S' = alpha S + k u^T,  o = S'^T q

    s_in, s_out  the chunk's state (f32, key-major)
    kvq          [k, alpha | v, beta | q], three SLOT-wide bf16 slots, a
                 scalar the float32 in the two bf16 after its vector
    out          the chunk's 32 output values (bf16)
    chunk        which 32 values of v (the core's row of the column)
    acc          64 f32 of scratch: S^T k, then o
    one          a run-time 1.0 over 32 lanes (`q4k.ones`)
    """
    r = tl.arange(0, 32)
    k = kvq
    v = kvq + SLOT
    q = kvq + 2 * SLOT
    alpha = _f32_slot(k + DK)
    beta = _f32_slot(v + DV)
    # S^T k: S float32 in two limbs, k bf16-exact
    tl.store(acc + r, tl.zeros([32], tl.float32))
    for c in range(DK):
        kb = splat(tl.load(k + c), 32)
        tl.store(
            acc + r, _mac_limbs(tl.load(acc + r), tl.load(s_in + c * 32 + r), kb, one)
        )
    # u = beta v - (beta alpha) S^T k, both scalars in three limbs
    b0, b1, b2 = _slimbs3(beta, 32)
    c0, c1, c2 = _slimbs3(beta * alpha, 32)
    vv = tl.load(v + chunk * 32 + r).to(tl.float32)
    s0, s1, s2 = _limbs3(tl.load(acc + r), one)
    u = (b2 * vv + b1 * vv) + b0 * vv
    u = u - c2 * s0
    u = u - c1 * s1
    u = u - c0 * s2
    u = u - c1 * s0
    u = u - c0 * s1
    u = u - c0 * s0
    u0, u1 = _limbs(u, one)
    # S' = alpha S + k u^T, and o = S'^T q with S' rounded to bf16
    a0, a1, a2 = _slimbs3(alpha, 32)
    tl.store(acc + 32 + r, tl.zeros([32], tl.float32))
    for c in range(DK):
        kb = splat(tl.load(k + c), 32)
        t0, t1, t2 = _limbs3(tl.load(s_in + c * 32 + r), one)
        ns = u1 * kb + u0 * kb
        ns = ns + a2 * t0
        ns = ns + a1 * t1
        ns = ns + a0 * t2
        ns = ns + a1 * t0
        ns = ns + a0 * t1
        ns = ns + a0 * t0
        tl.store(s_out + c * 32 + r, ns)
        qb = splat(tl.load(q + c), 32)
        tl.store(acc + 32 + r, tl.load(acc + 32 + r) + rbf(ns) * qb)
    tl.store(out + r, tl.load(acc + 32 + r).to(tl.bfloat16))


@triton.jit
def gdn_out(s_in, kvq, out, u_p, chunk, acc, one):
    """`gdn_step`'s u and o with no S' made: S'^T q = alpha S^T q + (k . q)
    u, so a head's output needs one pass over its state (S^T k and S^T q,
    S in two limbs) and leaves the wave's critical path there; `gdn_update`
    makes S' from u later.

    u_p  the chunk's u (32 f32), for `gdn_update`
    acc  96 f32 of scratch
    """
    r = tl.arange(0, 32)
    r16 = tl.arange(0, 16)
    k = kvq
    v = kvq + SLOT
    q = kvq + 2 * SLOT
    alpha = _f32_slot(k + DK)
    beta = _f32_slot(v + DV)
    tl.store(acc + r, tl.zeros([32], tl.float32))
    tl.store(acc + 32 + r, tl.zeros([32], tl.float32))
    for c in range(DK):
        hi, lo = _limbs(tl.load(s_in + c * 32 + r), one)
        kb = splat(tl.load(k + c), 32)
        qb = splat(tl.load(q + c), 32)
        tl.store(acc + r, (tl.load(acc + r) + lo * kb) + hi * kb)
        tl.store(acc + 32 + r, (tl.load(acc + 32 + r) + lo * qb) + hi * qb)
    # u = beta v - (beta alpha) S^T k, both scalars in three limbs
    b0, b1, b2 = _slimbs3(beta, 32)
    c0, c1, c2 = _slimbs3(beta * alpha, 32)
    vv = tl.load(v + chunk * 32 + r).to(tl.float32)
    s0, s1, s2 = _limbs3(tl.load(acc + r), one)
    u = (b2 * vv + b1 * vv) + b0 * vv
    u = u - c2 * s0
    u = u - c1 * s1
    u = u - c0 * s2
    u = u - c1 * s0
    u = u - c0 * s1
    u = u - c0 * s0
    tl.store(u_p + r, u)
    # k . q, the head's (every chunk's core takes it)
    t = tl.zeros([32], tl.float32)
    for i in tl.static_range(HD // 32):
        t += tl.load(k + i * 32 + r).to(tl.float32) * tl.load(q + i * 32 + r).to(
            tl.float32
        )
    tl.store(acc + 64 + r, t)
    kq = tl.sum(tl.load(acc + 64 + r16) + tl.load(acc + 80 + r16))
    a0, a1, _a2 = _slimbs3(alpha, 32)
    g0, g1, _g2 = _slimbs3(kq, 32)
    q0, q1 = _limbs(tl.load(acc + 32 + r), one)
    u0, u1 = _limbs(u, one)
    o = (a1 * q0 + a0 * q1) + (g1 * u0 + g0 * u1)
    o = (o + a0 * q0) + g0 * u0
    tl.store(out + r, o.to(tl.bfloat16))


@triton.jit
def gdn_update(s_in, s_out, k, u_p, one):
    """`gdn_step`'s S' = alpha S + k u^T, u from `gdn_out`; k the head's [k,
    alpha] slot."""
    r = tl.arange(0, 32)
    u0, u1 = _limbs(tl.load(u_p + r), one)
    a0, a1, a2 = _slimbs3(_f32_slot(k + DK), 32)
    for c in range(DK):
        kb = splat(tl.load(k + c), 32)
        t0, t1, t2 = _limbs3(tl.load(s_in + c * 32 + r), one)
        ns = u1 * kb + u0 * kb
        ns = ns + a2 * t0
        ns = ns + a1 * t1
        ns = ns + a0 * t2
        ns = ns + a1 * t0
        ns = ns + a0 * t1
        ns = ns + a0 * t0
        tl.store(s_out + c * 32 + r, ns)


# ---- the conv core ---------------------------------------------------


@triton.jit
def gdn_conv_cache(hx, rnd, y, ho, c, one):
    """mlir-air's gdn_conv_cache (gdn_prep.cc): chunk c's causal conv4 of
    128 channels and its SiLU, y[128 c ..] = SiLU(sum_t w_t x_t). hx is the
    chunk's cache row [x0, x1, x2, w0, w1, w2, w3] (7 x 128 bf16, x0 the
    oldest), x3 chunk c % 4 of the round at rnd; ho the next cache row
    [x1, x2, x3]."""
    r = tl.arange(0, 32)
    x3 = rnd + (c % 4) * HD
    yc = y + c * HD
    for i in range(HD // 32):
        o = i * 32 + r
        x0 = tl.load(hx + o).to(tl.float32)
        x1 = tl.load(hx + HD + o).to(tl.float32)
        x2 = tl.load(hx + 2 * HD + o).to(tl.float32)
        xn = tl.load(x3 + o).to(tl.float32)
        a = x0 * tl.load(hx + 3 * HD + o).to(tl.float32)
        a = a + x1 * tl.load(hx + 4 * HD + o).to(tl.float32)
        a = a + x2 * tl.load(hx + 5 * HD + o).to(tl.float32)
        a = a + xn * tl.load(hx + 6 * HD + o).to(tl.float32)
        tl.store(yc + o, _silu(a, one).to(tl.bfloat16))
        tl.store(ho + o, tl.load(hx + HD + o))
        tl.store(ho + HD + o, tl.load(hx + 2 * HD + o))
        tl.store(ho + 2 * HD + o, tl.load(x3 + o))


@triton.jit
def gdn_l2norm(y, c, scale, sq, one):
    """mlir-air's gdn_l2norm: head c of y (128 bf16) divided by its norm,
    and times 1 / sqrt(128) when `scale` (q). sq is 32 f32 of scratch."""
    r = tl.arange(0, 32)
    h = tl.arange(0, 16)
    yc = y + c * HD
    tl.store(sq + r, tl.zeros([32], tl.float32))
    for i in range(HD // 32):
        v = tl.load(yc + i * 32 + r).to(tl.float32)
        tl.store(sq + r, tl.load(sq + r) + v * v)
    # the 32 lanes' sum, halved as aie::reduce_add halves them
    tl.store(sq + 16 + h, tl.load(sq + h) + tl.load(sq + 16 + h))
    inv = _rsqrt(tl.sum(tl.load(sq + 16 + h)) + 1e-6)
    ih, il = _limbs(tl.full([32], inv, tl.float32), one)
    sc = splat(tl.full([], SCALE, tl.bfloat16), 32)
    for i in range(HD // 32):
        o = i * 32 + r
        v = tl.load(yc + o).to(tl.float32)
        # v is bf16-exact, so two limbs of the scale are exact enough
        n = rbf(v * il + v * ih)
        for _ in range(scale):
            n = rbf(n * sc)
        tl.store(yc + o, n.to(tl.bfloat16))


@triton.jit
def gdn_pack(conv, ab, kvq, h):
    """mlir-air's gdn_pack: value head h's [k, alpha | v, beta | q] for the
    step cores, from conv = [q DQ | k DKV | v DV NV] and ab = [alpha NV |
    beta NV] (f32)."""
    r = tl.arange(0, 32)
    q = conv + (h // VPK) * HD
    k = conv + DQ + (h // VPK) * HD
    v = conv + DQ + DKV + h * HD
    for i in range(HD // 32):
        o = i * 32 + r
        tl.store(kvq + o, tl.load(k + o))
        tl.store(kvq + SLOT + o, tl.load(v + o))
        tl.store(kvq + 2 * SLOT + o, tl.load(q + o))
    _put_f32_slot(kvq + HD, tl.load(ab + h))
    _put_f32_slot(kvq + SLOT + HD, tl.load(ab + NV + h))


# ---- the alpha / beta core -------------------------------------------


@triton.jit
def ab_zero(ab):
    """mlir-air's ab_zero: the 2 NV float32 of a layer's alpha / beta."""
    r = tl.arange(0, 32)
    for i in range(2 * NV // 32):
        tl.store(ab + i * 32 + r, tl.zeros([32], tl.float32))


@triton.jit
def ab_mvm(blk, x_full, ab, rb, cb):
    """mlir-air's ab_mvm: ab[32 rb ..] += block (rb, cb) of the [2 NV, D]
    alpha / beta projection times x[256 cb ..]. The block is 32 rows by 256
    columns, column-major, as the array's weight blocks are; rows 0..NV-1
    are alpha's projection a, NV.. beta's b."""
    mvm_blk(ab + rb * RB, blk, x_full + cb * CB)


@triton.jit
def ab_activate(ab, a_dt, one):
    """mlir-air's ab_activate: ab[0:NV] = exp(A softplus(a + dt)), ab[NV:] =
    sigmoid(b); a_dt = [A (= -exp(A_log)) NV | dt bias NV] (f32)."""
    r = tl.arange(0, 32)
    for i in range(NV // 32):
        o = i * 32 + r
        d = tl.load(ab + o) + tl.load(a_dt + NV + o)
        # clamped in bf16, as mlir-air clamps it (a bf16 compare lowers)
        db = d.to(tl.bfloat16)
        db = tl.where(db < -87.0, tl.full([32], -87.0, tl.bfloat16), db)
        db = tl.where(db > 88.0, tl.full([32], 88.0, tl.bfloat16), db)
        g = _mul2(_softplus(db.to(tl.float32), 32, one), tl.load(a_dt + o), one)
        tl.store(ab + o, _exp(g, 32))
    for i in range(NV // 32):
        o = NV + i * 32 + r
        tl.store(ab + o, _sigmoid(tl.load(ab + o), 32))


# ---- the gate core ---------------------------------------------------


@triton.jit
def dn_norm_rhv(y, o, w, sq, one):
    """mlir-air's dn_norm_rhv (gate.cc): the step cores' outputs o = [R]
    [NV heads][VC values] (bf16), per-head RMSNorm times w (128 bf16), into
    head order y = [NV][128] (bf16). sq is 32 f32 of scratch."""
    r = tl.arange(0, 32)
    h16 = tl.arange(0, 16)
    for h in range(NV):
        tl.store(sq + r, tl.zeros([32], tl.float32))
        for c in range(R):
            v = tl.load(o + c * NV * VC + h * VC + r).to(tl.float32)
            tl.store(sq + r, tl.load(sq + r) + v * v)
        tl.store(sq + 16 + h16, tl.load(sq + h16) + tl.load(sq + 16 + h16))
        ms = tl.sum(tl.load(sq + 16 + h16)) * (1.0 / 128) + 1e-6
        ih, il = _limbs(tl.full([32], _rsqrt(ms), tl.float32), one)
        for c in range(R):
            wx = tl.load(o + c * NV * VC + h * VC + r).to(tl.float32) * tl.load(
                w + c * VC + r
            ).to(tl.float32)
            xh, xl = _limbs(wx, one)
            v = (xh * il + xl * ih) + xh * ih
            tl.store(y + h * HD + c * VC + r, v.to(tl.bfloat16))


@triton.jit
def gate_sigmoid(y, gate, o, N: tl.constexpr):
    """mlir-air's gate_sigmoid: y[0:N] = sigmoid(gate) o, bf16. Qwen4's
    Gated DeltaNet output gate (output_gate_type sigmoid)."""
    r = tl.arange(0, 32)
    for i in range(N // 32):
        g = tl.load(gate + i * 32 + r).to(tl.float32)
        s = rbf(_sigmoid(g, 32))
        tl.store(
            y + i * 32 + r, (s * tl.load(o + i * 32 + r).to(tl.float32)).to(tl.bfloat16)
        )
