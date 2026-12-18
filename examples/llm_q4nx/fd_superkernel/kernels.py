# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The models' own core functions: SiLU's GLU, the q/k/v bias or per-head
qk-norm and half-split RoPE, q padded with zero heads, and attention as
mlir-air's attn_qk.cc and attn_kv.cc compute it. The rest (Q4 products,
norms, GELU's GLU) are the Gemma4 superkernel's.
"""

import triton
import triton.language as tl
from fp_superkernel.gemm import _c, _silu, exp2_fit

from gemma4_superkernel.kernels import (
    add_bf,
    copy_n,
    f32_key,
    key_f32,
    kv_chunk_mm,
    rbf,
    rms_norm,
    sbf,
    splat,
)


@triton.jit
def apply_rope(y, x, cs, H: tl.constexpr):
    """y = x rotated, half-split: y[i] = x[i] cos[i] - x[i + H] sin[i],
    y[i + H] = x[i] sin[i] + x[i + H] cos[i], i < H; cos at cs, sin at
    cs + H. 32 lanes at a time, or 16 where H is not 32s (partial
    rotary's 48)."""
    L: tl.constexpr = 32 if H % 32 == 0 else 16
    k = tl.arange(0, L)
    for c in range(H // L):
        o = c * L + k
        x1 = tl.load(x + o).to(tl.float32)
        x2 = tl.load(x + H + o).to(tl.float32)
        co = tl.load(cs + o).to(tl.float32)
        si = tl.load(cs + H + o).to(tl.float32)
        tl.store(y + o, (x1 * co - x2 * si).to(tl.bfloat16))
        tl.store(y + H + o, (x1 * si + x2 * co).to(tl.bfloat16))


@triton.jit
def rotate(y, x, cs, DH: tl.constexpr, RD: tl.constexpr):
    """A head rotated on its first RD dims (all of them, or partial
    rotary's), the rest as they are."""
    apply_rope(y, x, cs, RD // 2)
    if RD < DH:
        copy_n(y + RD, x + RD, DH - RD)


@triton.jit
def rope(
    q,
    kk,
    v,
    qkv,
    w,
    sq,
    NQ: tl.constexpr,
    NKV: tl.constexpr,
    DH: tl.constexpr,
    EPS: tl.constexpr,
    QPAD: tl.constexpr,
    BIAS: tl.constexpr,
    QKNORM: tl.constexpr,
    RD: tl.constexpr,
):
    """q/k/v from the QKV projection's [q | k | v] at qkv (air-FLM's
    rope.cc): with BIAS, the q/k/v biases added first; each q head q-normed
    (with QKNORM) and rotated, each k head k-normed (likewise) and rotated,
    v as it is. q comes out QPAD heads a kv head: its own, then zero heads,
    as air-FLM pads them; a head rotated on its first RD dims. w: [cos RD/2
    | sin RD/2] then [q_norm DH | k_norm DH] or the biases [q | k | v]. The
    heads are normed in place, as rope.cc's qk_norm (rms_norm, its eps
    1e-6 written in)."""
    G: tl.constexpr = NQ // NKV  # q heads a kv head
    if BIAS:
        add_bf(qkv, w + DH, (NQ + 2 * NKV) * DH)
    if G == QPAD:
        for h in range(NQ):
            if QKNORM:
                rms_norm(qkv + h * DH, qkv + h * DH, w + DH, sq, DH, 1e-6)
            rotate(q + h * DH, qkv + h * DH, w, DH, RD)
    else:
        k = tl.arange(0, 32)
        for h in range(NKV):
            for j in range(G):
                o = (h * G + j) * DH
                if QKNORM:
                    rms_norm(qkv + o, qkv + o, w + DH, sq, DH, 1e-6)
                rotate(q + (h * QPAD + j) * DH, qkv + o, w, DH, RD)
            for c in range((QPAD - G) * DH // 32):
                tl.store(
                    q + (h * QPAD + G) * DH + c * 32 + k, tl.zeros([32], tl.bfloat16)
                )
    for h in range(NKV):
        o = NQ * DH + h * DH
        if QKNORM:
            rms_norm(qkv + o, qkv + o, w + 2 * DH, sq, DH, 1e-6)
        rotate(kk + h * DH, qkv + o, w, DH, RD)
    copy_n(v, qkv + (NQ + NKV) * DH, NKV * DH)


@triton.jit
def real_heads(o2, o, NCH: tl.constexpr, NH: tl.constexpr):
    """o2 [NCH][NH][8] = the first NH heads of o [NCH][4][8]."""
    if NH % 2 == 0:
        k = tl.arange(0, NH * 8)
        for c in range(NCH):
            tl.store(o2 + c * NH * 8 + k, tl.load(o + c * 32 + k))
    else:
        k = tl.arange(0, 8)
        for c in range(NCH):
            for h in range(NH):
                tl.store(o2 + (c * NH + h) * 8 + k, tl.load(o + c * 32 + h * 8 + k))


@triton.jit
def real_heads2(
    o2, o, NCH: tl.constexpr, NH: tl.constexpr, QG: tl.constexpr, QPAD: tl.constexpr
):
    """o2 [NCH][NH][8] = the NH real heads of o [2][NCH][4][8], whose heads
    are QPAD a kv head, the first QG of them real. A head's 8 at a time:
    o2's rows of NH 8s leave wider stores unaligned."""
    k = tl.arange(0, 8)
    for c in range(NCH):
        for r in tl.static_range(NH):
            p = (r // QG) * QPAD + r % QG  # the padded head
            tl.store(
                o2 + (c * NH + r) * 8 + k,
                tl.load(o + ((p // 4) * NCH + c) * 32 + (p % 4) * 8 + k),
            )


@triton.jit
def q40_group_b(xq, w, acc, t, g):
    """q4_group_b for Q4_0 weights, w = q scale with q signed: the nibbles
    hold q + 8, which the products take off, and no min (air-FLM's Q4_0
    _qmm_q4k_bf16). x as q4_prep leaves it at xq."""
    r = tl.arange(0, 32)
    tl.store(t + r, tl.zeros([32], tl.float32))
    for j in range(8):
        v = tl.load(w + 512 + g * 256 + j * 32 + r)
        tj = tl.load(t + r)
        c = xq + g * 32 + j * 4
        for s in tl.static_range(4):
            # column 4 j + s, q 2^(4 s): the nibble's word less 8 2^(4 s),
            # in integers (the top nibble's by flipping its sign bit), then
            # exactly as bf16
            if s == 3:
                q = ((v & -4096) ^ -32768).to(tl.bfloat16)
            else:
                q = ((v & (15 << (4 * s))) - (8 << (4 * s))).to(tl.bfloat16)
            tj += q.to(tl.float32) * splat(tl.load(c + s), 32)
        tl.store(t + r, tj)
    part = tl.load(t + r).to(tl.bfloat16).to(tl.float32)
    scale = tl.load(w + g * 32 + r).to(tl.bfloat16, bitcast=True).to(tl.float32)
    tl.store(acc + r, tl.load(acc + r) + part * scale)


@triton.jit
def q40_groups(xq, w, acc, t):
    """A Q4_0 block at w times the x q4_prep left at xq, added to acc."""
    for g in range(8):
        q40_group_b(xq, w, acc, t, g)


@triton.jit
def glu_silu(y, x, N: tl.constexpr):
    """glu.cc: y[i] = silu(gate[i]) up[i], x = [up (N) | gate (N)], SiLU as
    the fused prefill's drain (mm_aie2p.cc f32_to_bf16_silu_mn)."""
    k = tl.arange(0, 32)
    for c in range(N // 32):
        gb = tl.load(x + N + c * 32 + k)
        u = tl.load(x + c * 32 + k)
        tl.store(y + c * 32 + k, _silu(gb.to(tl.float32)) * u)


# attn_qk.cc exp_hw's log2(e) as a bf16 pair
A2E_HI = tl.constexpr(_c(1.4453125))
A2E_LO = tl.constexpr(_c(-0.002617459))
# the scores' clamp in update(), and the score a masked key gets
CLAMP_LO = tl.constexpr(-87.0)
CLAMP_HI = tl.constexpr(88.0)
# bf16's -max: the score a masked key gets, as the C++ masks it (a real score
# can lie below any smaller sentinel), and the running max's start
MASKED = tl.constexpr(-3.3895313892515355e38)


@triton.jit
def exp_hw(x):
    """attn_qk.cc exp_hw for f32 x holding bf16 values: exp2_fit of
    x log2(e) (a bf16 pair, its two exact products rounded once); bf16.
    Exactly 1 at x = 0, so a block that leaves the running max where it was
    keeps the earlier keys' weight."""
    bf = tl.bfloat16
    e = exp2_fit(tl.fma(x, A2E_LO, x * A2E_HI))
    # (compared in bf16: an f32 compare's mask does not select bf16 lanes)
    xb = x.to(bf)
    return tl.where(xb == tl.zeros_like(e), tl.full(e.shape, 1.0, bf), e)


@triton.jit
def exp_clamped(d):
    """update()'s exp of a difference d (f32) rounded to bf16 and clamped to
    [-87, 88] in bf16: selects on bf16 (a min / max is widened to f32 and its
    unordered compares do not lower; a bf16 compare's mask does not select
    f32 lanes), widened for exp_hw (its fmas lower only on a widened bf16)."""
    b = d.to(tl.bfloat16)
    b = tl.where(b != b, tl.zeros_like(b), b)  # else extf(truncf(d)) folds to d
    lo = tl.full(b.shape, CLAMP_LO, tl.bfloat16)
    hi = tl.full(b.shape, CLAMP_HI, tl.bfloat16)
    b = tl.where(b < lo, lo, b)
    b = tl.where(b > hi, hi, b)
    return exp_hw(b.to(tl.float32))


@triton.jit
def qk_block(
    qb,
    kb,
    mst,
    pc,
    acc,
    tmp,
    sb,
    mb,
    blk,
    L,
    LO,
    NCH: tl.constexpr,
    SCALE: tl.constexpr,
):
    """attn_qk.cc _attn_qk (2x4x1) + update() for one group of 4 heads on
    one 16-key block: q.k in BFP16 products summed in f32 over the head dim,
    rounded to bf16, times the bf16 scale rounded to bf16; keys outside
    [LO, L) masked. p and c to pc as qk_block writes them."""
    r4 = tl.arange(0, 4)
    r8 = tl.arange(0, 8)
    a0 = acc + r4[:, None] * 8 + r8[None, :]
    a1 = tmp + r4[:, None] * 8 + r8[None, :]
    tl.store(a0, tl.zeros([4, 8], tl.float32))
    tl.store(a1, tl.zeros([4, 8], tl.float32))
    for c in range(NCH):
        qc = tl.load(qb + c * 32 + r4[:, None] * 8 + r8[None, :])
        k0 = tl.load(kb + c * 64 + r8[:, None] * 8 + r8[None, :])
        k1 = tl.load(kb + NCH * 64 + c * 64 + r8[:, None] * 8 + r8[None, :])
        tl.store(a0, tl.dot(qc, tl.trans(k0), tl.load(a0)))
        tl.store(a1, tl.dot(qc, tl.trans(k1), tl.load(a1)))
    r32 = tl.arange(0, 32)
    tl.store(sb + r32, rbf(rbf(tl.load(acc + r32)) * SCALE))
    tl.store(sb + 32 + r32, rbf(rbf(tl.load(tmp + r32)) * SCALE))
    for _ in range(tl.where((blk * 16 < LO) | (blk * 16 + 16 > L), 1, 0)):
        for hh in range(4):
            for key in range(16):
                pos = blk * 16 + key
                at = sb + (key // 8) * 32 + hh * 8 + key % 8
                tl.store(at, tl.where((pos < L) & (pos >= LO), tl.load(at), MASKED))
    qk_softmax(mst, pc, tmp, sb, mb)


@triton.jit
def qk_softmax(mst, pc, tmp, sb, mb):
    """update(): each head's new max m over its unmasked keys and the old;
    p = exp(bf16(s - m)) (clamped), 0 at a masked key; c = exp(bf16(m_old -
    m))."""
    k = tl.arange(0, 32)
    r8 = tl.arange(0, 8)
    tl.store(tmp + k, tl.full([32], MASKED, tl.float32))
    tl.store(tmp + 32 + k, tl.zeros([32], tl.float32))
    k16 = tl.arange(0, 16)
    for c in tl.static_range(2):
        o = c * 16 + k16
        km = tl.maximum(f32_key(tl.load(sb + o)), f32_key(tl.load(sb + 32 + o)))
        tl.store(mb + o, km.to(tl.float32, bitcast=True))
    for h in range(4):
        m = tl.load(mb + h * 8).to(tl.int32, bitcast=True)
        for key in range(1, 8):
            m = tl.maximum(m, tl.load(mb + h * 8 + key).to(tl.int32, bitcast=True))
        mo = tl.load(mst + h)
        mn = key_f32(tl.maximum(m, f32_key(mo)))
        tl.store(mst + h, mn)
        tl.store(tmp + h, mo)
        tl.store(tmp + 32 + h, mn)
        row = tl.full([8], mn, tl.float32)
        tl.store(mb + h * 8 + r8, row)
        tl.store(mb + 32 + h * 8 + r8, row)
    for hp in range(2):
        s = tl.load(sb + hp * 32 + k)
        p = exp_clamped(s - tl.load(mb + hp * 32 + k))
        p = tl.where(s == MASKED, tl.zeros_like(p), p)
        tl.store(pc + hp * 32 + k, p)
    tl.store(pc + 64 + k, exp_clamped(tl.load(tmp + k) - tl.load(tmp + 32 + k)))


@triton.jit
def mul_bf_f32(cb, y):
    """aie_api's f32 multiply (mul_elem_*_accuracy_safe) of c y, for c bf16
    values at cb ([32]): c's other two parts are 0, so of the nine products
    only c times y's three parts remain, summed in that function's order
    (low, mid, high), each exact. As fmas of widened bf16s, which are the
    cores' bf16 macs (c * y is an f32 product, which the cores emulate in
    nine); c read here, as a widened bf16 (a value handed into an outlined
    region is an f32 there)."""
    c = tl.load(cb + tl.arange(0, 32)).to(tl.float32)
    yh = rbf(y)
    ym = rbf(y - yh)
    yl = rbf((y - yh) - ym)
    # c yl + c ym is exact (c times y - yh, 16 bits); the one rounding is
    # the add of c yh, an add as aie_api's (the cores' mac rounds its
    # accumulate otherwise)
    t = tl.fma(c, yl, tl.zeros_like(y))
    t = tl.fma(c, ym, t)
    return t + tl.fma(c, yh, tl.zeros_like(y))


@triton.jit
def kv_block(vb, pc, yb, l, ct, zb, NCH: tl.constexpr):
    """attn_kv.cc calculate_l + attn_fv (2x4x1) for one group of 4 heads:
    l = sum + l c (the sum a BFP16 product of p with ones, l c aie_api's f32
    multiply), y = (p.v from zero) + y c. l [4][8], a head's l in each of its
    row's 8 lanes. Every block multiplies by c, as the cores do, though
    c is 1 where a head's max did not move. The products start from zb's
    zeros, read from memory: a dot on a constant zero lowers to the cores'
    bf16 matmul, not the BFP16 one aie::mmul's are."""
    r4 = tl.arange(0, 4)
    r8 = tl.arange(0, 8)
    r32 = tl.arange(0, 32)
    # each head's c across its row, through ct (bf16, so that read back it
    # is a widened bf16, which the cores multiply by in bf16)
    for h in tl.static_range(4):
        tl.store(ct + h * 8 + r8, tl.full([8], tl.load(pc + 64 + h), tl.bfloat16))
    p0 = tl.load(pc + r4[:, None] * 8 + r8[None, :])
    p1 = tl.load(pc + 32 + r4[:, None] * 8 + r8[None, :])
    ones = tl.full([8, 8], 1.0, tl.bfloat16)
    zacc = tl.load(zb + r4[:, None] * 8 + r8[None, :])
    sm = tl.dot(p0, ones, zacc)
    sm = tl.reshape(tl.dot(p1, ones, sm), [32])
    tl.store(l + r32, sm + mul_bf_f32(ct, tl.load(l + r32)))
    for ch in range(NCH):
        v0 = tl.load(vb + ch * 64 + r8[:, None] * 8 + r8[None, :])
        v1 = tl.load(vb + NCH * 64 + ch * 64 + r8[:, None] * 8 + r8[None, :])
        z = tl.dot(p0, v0, tl.load(zb + r4[:, None] * 8 + r8[None, :]))
        z = tl.reshape(tl.dot(p1, v1, z), [32])
        # (c read at an offset that is 0 but varies with ch to MLIR: hoisted
        # out of the loop, c would reach the outlined body as an f32)
        y = mul_bf_f32(ct + (ch // NCH) * 32, tl.load(yb + ch * 32 + r32))
        tl.store(yb + ch * 32 + r32, z + y)


@triton.jit
def kv_fin(o, yb, l, ct, NCH: tl.constexpr):
    """attn_kv_fin: o = bf16(bf16(y) bf16(inv(l))), inv the cores' 1/x."""
    r32 = tl.arange(0, 32)
    rv = rbf(1.0 / tl.load(l + r32))
    for ch in range(NCH):
        v = rbf(tl.load(yb + ch * 32 + r32)) * rv
        tl.store(o + ch * 32 + r32, v.to(tl.bfloat16))


# -- Qwen2.5's 1x8x1 attention (HAS_QKV_BIAS): attn_qk.cc update_split, and
# attn_fv's accumulator seeded with the rescaled sums ---------------------------


@triton.jit
def qk_block_split(
    qb,
    kb,
    mst,
    pc,
    acc,
    tmp,
    sb,
    mb,
    lb,
    blk,
    L,
    LO,
    NCH: tl.constexpr,
    SCALE: tl.constexpr,
):
    """qk_block for update_split: each raw score as hi = bf16(s) and
    lo = bf16(s - hi) (sb, lb), unscaled, keys outside [LO, L) hi = MASKED,
    lo = 0."""
    r4 = tl.arange(0, 4)
    r8 = tl.arange(0, 8)
    a0 = acc + r4[:, None] * 8 + r8[None, :]
    a1 = tmp + r4[:, None] * 8 + r8[None, :]
    tl.store(a0, tl.zeros([4, 8], tl.float32))
    tl.store(a1, tl.zeros([4, 8], tl.float32))
    for c in range(NCH):
        qc = tl.load(qb + c * 32 + r4[:, None] * 8 + r8[None, :])
        k0 = tl.load(kb + c * 64 + r8[:, None] * 8 + r8[None, :])
        k1 = tl.load(kb + NCH * 64 + c * 64 + r8[:, None] * 8 + r8[None, :])
        tl.store(a0, tl.dot(qc, tl.trans(k0), tl.load(a0)))
        tl.store(a1, tl.dot(qc, tl.trans(k1), tl.load(a1)))
    r32 = tl.arange(0, 32)
    s = tl.load(acc + r32)
    h = rbf(s)
    tl.store(sb + r32, h)
    tl.store(lb + r32, rbf(s - h))
    s = tl.load(tmp + r32)
    h = rbf(s)
    tl.store(sb + 32 + r32, h)
    tl.store(lb + 32 + r32, rbf(s - h))
    for _ in range(tl.where((blk * 16 < LO) | (blk * 16 + 16 > L), 1, 0)):
        for hh in range(4):
            for key in range(16):
                pos = blk * 16 + key
                at = (key // 8) * 32 + hh * 8 + key % 8
                keep = (pos < L) & (pos >= LO)
                tl.store(sb + at, tl.where(keep, tl.load(sb + at), MASKED))
                tl.store(lb + at, tl.where(keep, tl.load(lb + at), 0.0))
    qk_softmax_split(mst, pc, tmp, sb, lb, mb, SCALE)


@triton.jit
def head_max(b, h):
    """The max of head h's 16 values at b ([half][head][8], f32), on
    integer keys."""
    m = f32_key(tl.load(b + h * 8))
    for key in range(1, 16):  # a loop, not unrolled: the qk core's code is tight
        m = tl.maximum(m, f32_key(tl.load(b + (key // 8) * 32 + h * 8 + key % 8)))
    return key_f32(m)


@triton.jit
def qk_softmax_split(mst, pc, tmp, sb, lb, mb, SCALE: tl.constexpr):
    """update_split for 4 heads. mst: m_hi [0:4], m_lo [16:20] (and scratch:
    the block's hi max [4:8], its d max [8:12], the scaled correction
    [12:16], raised [20:24])."""
    k = tl.arange(0, 32)
    r8 = tl.arange(0, 8)
    for h in range(4):
        vmax = head_max(sb, h)
        tl.store(mst + 4 + h, vmax)
        tl.store(mb + h * 8 + r8, tl.full([8], vmax, tl.float32))
        tl.store(mb + 32 + h * 8 + r8, tl.full([8], vmax, tl.float32))
    # d = (hi - vmax) + lo, each step bf16
    for hp in range(2):
        o = hp * 32 + k
        tl.store(tmp + o, rbf(rbf(tl.load(sb + o) - tl.load(mb + o)) + tl.load(lb + o)))
    for h in range(4):
        dmax = head_max(tmp, h)
        mh = tl.load(mst + h)
        ml = tl.load(mst + 16 + h)
        vmax = tl.load(mst + 4 + h)
        rise = sbf(sbf(vmax - mh) + sbf(dmax - ml))
        raised = rise.to(tl.int32, bitcast=True) > 0
        nh = tl.where(raised, vmax, mh)
        nl = tl.where(raised, dmax, ml)
        corr = sbf(sbf(mh - nh) + sbf(ml - nl))
        tl.store(mst + 12 + h, sbf(corr * SCALE))
        tl.store(mst + 20 + h, tl.where(raised, 1.0, 0.0))
        tl.store(mst + h, nh)
        tl.store(mst + 16 + h, nl)
        tl.store(mb + h * 8 + r8, tl.full([8], nh, tl.float32))
        tl.store(mb + 32 + h * 8 + r8, tl.full([8], nh, tl.float32))
        tl.store(tmp + h * 8 + r8, tl.full([8], nl, tl.float32))
        tl.store(tmp + 32 + h * 8 + r8, tl.full([8], nl, tl.float32))
    for hp in range(2):
        o = hp * 32 + k
        hi = tl.load(sb + o)
        x = rbf(rbf(hi - tl.load(mb + o)) + rbf(tl.load(lb + o) - tl.load(tmp + o)))
        p = exp_clamped(x * SCALE)
        p = tl.where(hi == MASKED, tl.zeros_like(p), p)
        tl.store(pc + o, p)
    # c: exp of the scaled correction where the max rose, else exactly 1
    tl.store(tmp + k, tl.zeros([32], tl.float32))
    tl.store(tmp + 32 + k, tl.zeros([32], tl.float32))
    for h in range(4):  # a loop, not unrolled: the qk core's code is tight
        tl.store(tmp + h, tl.load(mst + 12 + h))
        tl.store(tmp + 32 + h, tl.load(mst + 20 + h))
    e = exp_clamped(tl.load(tmp + k))
    up = tl.load(tmp + 32 + k)
    tl.store(pc + 64 + k, tl.where(up != 0.0, e, tl.full([32], 1.0, tl.bfloat16)))


@triton.jit
def kv_block_1x8(vb, pc, yb, l, ct, zb, NCH: tl.constexpr):
    """kv_block as attn_kv.cc's 1x8x1 attn_fv forms y: the mmul's
    accumulator seeded with y c, then p . v added in it."""
    r4 = tl.arange(0, 4)
    r8 = tl.arange(0, 8)
    r32 = tl.arange(0, 32)
    for h in tl.static_range(4):
        tl.store(ct + h * 8 + r8, tl.full([8], tl.load(pc + 64 + h), tl.bfloat16))
    p0 = tl.load(pc + r4[:, None] * 8 + r8[None, :])
    p1 = tl.load(pc + 32 + r4[:, None] * 8 + r8[None, :])
    ones = tl.full([8, 8], 1.0, tl.bfloat16)
    sm = tl.dot(p0, ones, tl.load(zb + r4[:, None] * 8 + r8[None, :]))
    sm = tl.reshape(tl.dot(p1, ones, sm), [32])
    tl.store(l + r32, sm + mul_bf_f32(ct, tl.load(l + r32)))
    for ch in range(NCH):
        a = mul_bf_f32(ct + (ch // NCH) * 32, tl.load(yb + ch * 32 + r32))
        kv_chunk_mm(vb, yb, tl.reshape(a, [4, 8]), p0, p1, ch, NCH)


@triton.jit
def shortconv(y, hn, r, s2, s1, t0, t1, t2, N: tl.constexpr):
    """LFM2's ShortConv between its projections. r: the in-projection's
    [b | c | x], N each. h = b x is the signal the convolution reads at this
    position (to hn, the state the host keeps); s2 and s1 are h of the two
    positions before, t0..t2 the taps, oldest position first:
    y = c (s2 t0 + s1 t1 + h t2). Products of bf16, summed in f32."""
    k = tl.arange(0, 32)
    for i in range(N // 32):
        o = i * 32 + k
        h = (tl.load(r + o).to(tl.float32) * tl.load(r + 2 * N + o).to(tl.float32)).to(
            tl.bfloat16
        )
        tl.store(hn + o, h)
        a = tl.load(s2 + o).to(tl.float32) * tl.load(t0 + o).to(tl.float32)
        a += tl.load(s1 + o).to(tl.float32) * tl.load(t1 + o).to(tl.float32)
        a += h.to(tl.float32) * tl.load(t2 + o).to(tl.float32)
        c = tl.load(r + N + o).to(tl.float32)
        tl.store(y + o, (a.to(tl.bfloat16).to(tl.float32) * c).to(tl.bfloat16))
