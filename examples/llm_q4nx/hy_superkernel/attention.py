# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""An attention unit's kernels (one KV head and its 8 query heads, as two
groups of 4) on the layouts of mlir-air's Hy-Memory decode: q [DH / 8][8
heads][8], a 16-key block of K [DH / 8][16 keys][8], of V [key half][DH /
8][8 keys][8], the output [DH / 8][8 heads][8]. The arithmetic is the Gemma4
superkernel's (gemma4_superkernel.kernels): bf16 scores from 4x8x8
products, online softmax with a lazy rescale, the values' sums from 8x8x8
products of all 8 heads (as mlir-air's attn_fv); between the qk and the kv
core, the block's p [key half][8 heads][8 keys] and each group's c."""

import triton
import triton.language as tl

from gemma4_superkernel.kernels import (
    bf_parts,
    exp2_f32,
    f32_key,
    key_f32,
    splat,
)

NCH = tl.constexpr(16)  # 8-column chunks of a head


@triton.jit
def qk_softmax(mst, pp, cc, tmp, sb, mb):
    """gemma4_superkernel's qk_softmax_mm, its p and c written where the kv
    core reads them: from the 4 heads' masked scores at sb, [half][head][8],
    the running max mst updated, p's key half hp at pp + 64 hp ([head][8]),
    c at cc (its first 4 lanes, the rest 0). The maxima are taken on integer
    keys and m_old - m_new as a vector: no scalar float arithmetic."""
    k = tl.arange(0, 32)
    r8 = tl.arange(0, 8)
    # m_old at tmp[h], m_new at tmp[32 + h]; the other lanes give c = 0
    tl.store(tmp + k, tl.full([32], -1.0e4, tl.float32))
    tl.store(tmp + 32 + k, tl.zeros([32], tl.float32))
    for h in range(4):
        km = f32_key(tl.load(sb + h * 8))
        for key in tl.static_range(1, 16):
            km = tl.maximum(
                km, f32_key(tl.load(sb + (key // 8) * 32 + h * 8 + key % 8))
            )
        mo = tl.load(mst + h)
        mn = key_f32(tl.maximum(km, f32_key(mo)))
        tl.store(mst + h, mn)
        # the new max where the head's scores are
        tl.store(mb + h * 8 + r8, tl.full([8], mn, tl.float32))
        tl.store(mb + 32 + h * 8 + r8, tl.full([8], mn, tl.float32))
        tl.store(tmp + h, mo)
        tl.store(tmp + 32 + h, mn)
    L2EH: tl.constexpr = 1.4453125
    L2EM: tl.constexpr = -0.00262451171875
    for hp in range(2):
        d = tl.load(sb + hp * 32 + k) - tl.load(mb + hp * 32 + k)
        dh, dm = bf_parts(d)
        t = (dm * L2EH + dh * L2EM) + dh * L2EH
        tl.store(pp + hp * 64 + k, exp2_f32(t, 32))
    d = tl.load(tmp + k) - tl.load(tmp + 32 + k)
    dh, dm = bf_parts(d)
    t = (dm * L2EH + dh * L2EM) + dh * L2EH
    tl.store(cc + k, exp2_f32(t, 32))


@triton.jit
def qk_group(q, kb, mst, s, acc, tmp, sb, mb, blk, L, G, SCALE: tl.constexpr):
    """Group G's (4 heads') scores of a 16-key block, keys from L masked,
    into s (qk_block's layout); mst the group's running max."""
    r4 = tl.arange(0, 4)
    r8 = tl.arange(0, 8)
    a0 = acc + r4[:, None] * 8 + r8[None, :]
    a1 = tmp + r4[:, None] * 8 + r8[None, :]
    tl.store(a0, tl.zeros([4, 8], tl.float32))
    tl.store(a1, tl.zeros([4, 8], tl.float32))
    for c in range(NCH):
        qc = tl.load(q + c * 64 + G * 32 + r4[:, None] * 8 + r8[None, :])
        # keys 0-7, then 8-15, of chunk c: [key][column]
        k0 = tl.load(kb + c * 128 + r8[:, None] * 8 + r8[None, :])
        k1 = tl.load(kb + c * 128 + 64 + r8[:, None] * 8 + r8[None, :])
        tl.store(a0, tl.dot(qc, tl.trans(k0), tl.load(a0)))
        tl.store(a1, tl.dot(qc, tl.trans(k1), tl.load(a1)))
    r32 = tl.arange(0, 32)
    tl.store(sb + r32, tl.load(acc + r32))
    tl.store(sb + 32 + r32, tl.load(tmp + r32))
    for hp in tl.static_range(2):
        sv = tl.load(sb + hp * 32 + r32).to(tl.bfloat16).to(tl.float32) * SCALE
        tl.store(sb + hp * 32 + r32, sv.to(tl.bfloat16).to(tl.float32))
    # the last block's keys from L masked, a scalar at a time
    for _ in range(tl.where(blk * 16 + 16 > L, 1, 0)):
        for hh in range(4):
            for key in range(16):
                at = sb + (key // 8) * 32 + hh * 8 + key % 8
                tl.store(at, tl.where(blk * 16 + key < L, tl.load(at), -1.0e4))
    qk_softmax(mst, s + G * 32, s + 128 + G * 32, tmp, sb, mb)


@triton.jit
def qk_block(q, kb, mst, s, acc, tmp, sb, mb, blk, L, SCALE: tl.constexpr):
    """Both groups' scores of a block into s: p [key half][8 heads][8 keys]
    (the kv core's 8x8 operands), then each group's c at s + 128 + 32 G."""
    qk_group(q, kb, mst, s, acc, tmp, sb, mb, blk, L, 0, SCALE)
    qk_group(q, kb, mst + 32, s, acc, tmp, sb, mb, blk, L, 1, SCALE)


@triton.jit
def kv_ones(one):
    """kv_block's scratch (f32 [192]) zeroed, once: its pad lanes stay 0."""
    r = tl.arange(0, 64)
    for i in tl.static_range(3):
        tl.store(one + i * 64 + r, tl.zeros([64], tl.float32))


@triton.jit
def kv_block(vb, s, yb, lst, ct, one):
    """A block's sums for all 8 heads, from the qk core's s (qk_block's
    layout), as mlir-air's attn_fv takes them: per 8-column chunk one 8x8x8
    product per key half, the sums yb [NCH][8 heads][8] (f32); l at lst
    [8 heads][8] (each head's in all 8 lanes); ct f32 [64]; one, the
    scratch of kv_ones. l = l c + sum(p) in f32; the sums rescaled by c if a
    head's max moved, then yb += p V."""
    r8 = tl.arange(0, 8)
    r16 = tl.arange(0, 16)
    r32 = tl.arange(0, 32)
    # each head's c across its row of 8 (through ct: a broadcast read does
    # not lower); c is bf16, so the multiplies below are bf16's
    for h in tl.static_range(8):
        tl.store(ct + h * 8 + r8, splat(tl.load(s + 128 + (h // 4) * 32 + h % 4), 8))
    # sum(p) in f32: the key halves added, each head's 8 lanes into its own
    # 16 (one [8][16], the upper 8 zero) summed as one 16-lane reduction (a
    # reduction of 8 lanes, or of rows of a 2-D vector, does not lower)
    for hp in tl.static_range(2):
        tl.store(
            one + 128 + hp * 32 + r32,
            tl.load(s + hp * 32 + r32).to(tl.float32)
            + tl.load(s + 64 + hp * 32 + r32).to(tl.float32),
        )
    for h in tl.static_range(8):
        tl.store(one + h * 16 + r8, tl.load(one + 128 + h * 8 + r8))
    moved = 0
    for h in tl.static_range(8):
        c = tl.load(s + 128 + (h // 4) * 32 + h % 4)
        lh = tl.load(lst + h * 8) * c.to(tl.float32)
        lh = lh + tl.sum(tl.load(one + h * 16 + r16), 0)
        tl.store(lst + h * 8 + r8, tl.full([8], lh, tl.float32))
        # (integer compares: scalar float ones are calls)
        moved += tl.where(c.to(tl.int16, bitcast=True) != 16256, 1, 0)
    # The sums rescaled (in two bf16 parts, exactly) only if a head's max
    # moved, as air-FLM's lazy rescale: once the max settles, c is 1 (bf16
    # 0x3F80) for every head
    for _ in range(tl.where(moved > 0, 1, 0)):
        for hp in tl.static_range(2):
            cv = tl.load(ct + hp * 32 + r32).to(tl.bfloat16).to(tl.float32)
            for ch in range(NCH):
                yh, ym = bf_parts(tl.load(yb + ch * 64 + hp * 32 + r32))
                tl.store(yb + ch * 64 + hp * 32 + r32, yh * cv + ym * cv)
    # p [8 heads][8 keys] of each key half; V [key half][NCH][8 keys][8]
    i8 = r8[:, None] * 8 + r8[None, :]
    p0 = tl.load(s + i8)
    p1 = tl.load(s + 64 + i8)
    for ch in range(NCH):
        a = tl.load(yb + ch * 64 + i8)
        a = tl.dot(p0, tl.load(vb + ch * 64 + i8), a)
        a = tl.dot(p1, tl.load(vb + NCH * 64 + ch * 64 + i8), a)
        tl.store(yb + ch * 64 + i8, a)


@triton.jit
def kv_fin(o, yb, lst, ct):
    """o [NCH][8 heads][8] (bf16) = y / l of the 8 heads' sums."""
    r8 = tl.arange(0, 8)
    r32 = tl.arange(0, 32)
    for h in tl.static_range(8):
        tl.store(ct + h * 8 + r8, tl.full([8], 1.0 / tl.load(lst + h * 8), tl.float32))
    for hp in tl.static_range(2):
        rh, rl = bf_parts(tl.load(ct + hp * 32 + r32))
        for ch in range(NCH):
            yh, ym = bf_parts(tl.load(yb + ch * 64 + hp * 32 + r32))
            v = ym * rh + yh * rl + yh * rh
            tl.store(o + ch * 64 + hp * 32 + r32, v.to(tl.bfloat16))
