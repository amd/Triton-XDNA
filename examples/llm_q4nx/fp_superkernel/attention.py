# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The prefill's attention op, on the dataflow of mlir-air's fused prefill
(`device.py` `_attention`, kernel `attn_bfp16.cc`): per group a column of NQT
cores at (col, 2), q tiles and KV records (bfp16, `host.q_bfp` /
`host.kv_rec_bfp`) relayed through the column's memtile, the output back in
the cores' 8x8 tile order.

The cores' compute is plain Triton, `attn_bfp16.cc`'s arithmetic (DH 64, 128
or 256, LK 32, eight lanes of row sums, one at 256; causal, a sliding window
as a run-time value): q, K and V read from their bfp16
buffers (`air.bfp16`), S = q K^T, the mask, the online softmax in bf16, the
row sums as P times a block of ones and o += P V as products of bfp16
values."""

import numpy as np
import triton
import triton.language as tl
from ml_dtypes import bfloat16
from triton.language.extra import air
from triton.language.extra.air import bfp16

LK, NQT = tl.constexpr(32), tl.constexpr(4)
LQ = LK
#: the head dims the cores' arithmetic is written for: eight lanes of row
#: sums up to 128, one at 256 (attn_bfp16.cc's SUM_LANES, which L1 decides)
DHS = (64, 128, 256)
LOWEST = tl.constexpr(-3.3895313892515355e38)
ML_SUMS = tl.constexpr(64)  # floats of ml before the running sums


def scale(dh):
    """attn_bfp16.cc's SCALE at head dim dh, log2(e) / sqrt(dh) in f32, as its
    bf16 cast rounds it."""
    sq = {64: 8.0, 128: 11.313708498984761, 256: 16.0}[dh]
    return float(bfloat16(np.float32(np.float32(1.4426950408889634) / np.float32(sq))))


# chosen in the cores by DH rather than passed: a float constexpr would put
# its "." in the herd function's specialized name, which the superkernel
# compiler reads as \w+
SCALE64, SCALE128 = tl.constexpr(scale(64)), tl.constexpr(scale(128))
SCALE256 = tl.constexpr(scale(256))


@triton.jit
def _attn_init(o, M, L, DH: tl.constexpr):
    """attn_bfp16.cc attn_init: o zero, the running maxima LOWEST, the sums 0."""
    LANES: tl.constexpr = 8 if DH <= 128 else 1
    r = tl.arange(0, LQ * DH)
    tl.store(o + r, tl.zeros((LQ * DH,), tl.bfloat16))
    tl.store(M + tl.arange(0, LQ), tl.full((LQ,), LOWEST, tl.bfloat16))
    tl.store(L + tl.arange(0, LQ * LANES), tl.zeros((LQ * LANES,), tl.float32))


@triton.jit
def _blk(X, s: tl.constexpr, r0, c0):
    """The 8x8 block at row r0, column c0 of X (row stride s)."""
    return tl.load(
        X + (r0 + tl.arange(0, 8))[:, None] * s + (c0 + tl.arange(0, 8))[None, :]
    )


@triton.jit
def _keep(lo, span, nk, mq):
    """attn_bfp16.cc keep_mask: the keys of key block nk that row block mq's
    queries see, by key - query: lo <= key - query <= lo + span, one
    unsigned compare. Key - query is the kernel's cmr (column - row of a
    block, int16) plus 8 (nk - mq)."""
    r8 = tl.arange(0, 8).to(tl.int16)
    cmr = r8[None, :] - r8[:, None]
    off = ((nk - mq) * 8 - lo).to(tl.int16)
    return (cmr + off).to(tl.uint16, bitcast=True) <= span


@triton.jit
def _exp2_scaled(x, m, SCALE: tl.constexpr):
    """attn_bfp16.cc exp2_scaled: 2^((x - m) SCALE), x - m in bf16."""
    return tl.exp2((x - m[:, None]).to(tl.float32) * SCALE).to(tl.bfloat16)


@triton.jit
def _attn_blk(Q, K, VT, o, M, L, qb, kb, w, DH: tl.constexpr, SCALE: tl.constexpr):
    """attn_bfp16.cc attn_blk (LK 32: four key blocks): one K block, per
    8-row block of queries S = q K^T, the causal or window mask, the online
    softmax and o += P V, block by block as the kernel's registers hold them.
    K's blocks, [DH/8][LK/8] with rows keys, are read as the 8x8 blocks of
    "rows" over [DH, LK]."""
    if (kb <= qb) & (kb >= qb - w):
        # 1: the diagonal block, keys past the query masked; 2: the oldest
        # block of the window, keys at or before query - window masked
        edge = tl.where(kb == qb, 1, tl.where(kb == qb - w, 2, 0))
        # the keys kept: key - query <= 0 on the diagonal block, > 0 on the
        # oldest, all off the edges (where the kernel skips the selects)
        lo = tl.where(edge == 2, 1, -32768)
        span = tl.where(edge == 1, 32768, tl.where(edge == 2, 32766, 65535)).to(
            tl.uint16
        )
        r8 = tl.arange(0, 8)
        ones = tl.full((8, 8), 1.0, tl.float32)
        for mq in range(LQ // 8):
            rq = mq * 8 + r8
            s0 = tl.zeros((8, 8), tl.float32)
            s1 = tl.zeros((8, 8), tl.float32)
            s2 = tl.zeros((8, 8), tl.float32)
            s3 = tl.zeros((8, 8), tl.float32)
            for kd in range(DH // 8):
                a = _blk(Q, DH, mq * 8, kd * 8)
                s0 = tl.dot(a, tl.trans(_blk(K, LK, kd * 8, 0)), s0)
                s1 = tl.dot(a, tl.trans(_blk(K, LK, kd * 8, 8)), s1)
                s2 = tl.dot(a, tl.trans(_blk(K, LK, kd * 8, 16)), s2)
                s3 = tl.dot(a, tl.trans(_blk(K, LK, kd * 8, 24)), s3)
            b0 = s0.to(tl.bfloat16)
            b1 = s1.to(tl.bfloat16)
            b2 = s2.to(tl.bfloat16)
            b3 = s3.to(tl.bfloat16)
            lowest = tl.full((8, 8), LOWEST, tl.bfloat16)
            k0 = _keep(lo, span, 0, mq)
            k1 = _keep(lo, span, 1, mq)
            k2 = _keep(lo, span, 2, mq)
            k3 = _keep(lo, span, 3, mq)
            b0 = tl.where(k0, b0, lowest)
            b1 = tl.where(k1, b1, lowest)
            b2 = tl.where(k2, b2, lowest)
            b3 = tl.where(k3, b3, lowest)
            smax = tl.maximum(
                tl.maximum(b0, b1).to(tl.bfloat16), tl.maximum(b2, b3).to(tl.bfloat16)
            ).to(tl.bfloat16)
            m_old = tl.load(M + rq)
            m_new = tl.maximum(m_old, tl.max(smax, axis=1).to(tl.bfloat16)).to(
                tl.bfloat16
            )
            c = tl.exp2((m_old - m_new).to(tl.float32) * SCALE).to(tl.bfloat16)
            tl.store(M + rq, m_new)
            p0 = _exp2_scaled(b0, m_new, SCALE)
            p1 = _exp2_scaled(b1, m_new, SCALE)
            p2 = _exp2_scaled(b2, m_new, SCALE)
            p3 = _exp2_scaled(b3, m_new, SCALE)
            z = tl.zeros((8, 8), tl.bfloat16)
            p0 = tl.where(k0, p0, z)
            p1 = tl.where(k1, p1, z)
            p2 = tl.where(k2, p2, z)
            p3 = tl.where(k3, p3, z)
            q0 = p0.to(tl.float32)
            q1 = p1.to(tl.float32)
            q2 = p2.to(tl.float32)
            q3 = p3.to(tl.float32)
            # c per row, spread across the row in bf16 (rows8)
            cp = tl.broadcast_to(c[:, None], (8, 8)).to(tl.float32)
            # l = l c + rowsum(P): P times a block of ones sums each row into
            # all eight of its lanes
            if DH <= 128:
                lp = L + rq[:, None] * 8 + r8[None, :]
                lsum = tl.load(lp) * cp
            else:
                lsum = tl.broadcast_to(tl.load(L + rq)[:, None], (8, 8)) * cp
            lsum = tl.dot(q1, ones, tl.dot(q0, ones, lsum))
            lsum = tl.dot(q3, ones, tl.dot(q2, ones, lsum))
            if DH <= 128:
                tl.store(lp, lsum)
            else:
                l4, _ = tl.split(tl.reshape(lsum, (8, 4, 2)))
                l2, _ = tl.split(tl.reshape(l4, (8, 2, 2)))
                l1, _ = tl.split(l2)
                tl.store(L + rq, l1)
            # o = o c + P V, two output column blocks at a time
            for nd in range(0, DH // 8, 2):
                op0 = o + (nd * (LQ // 8) + mq) * 64 + r8[:, None] * 8 + r8[None, :]
                op1 = op0 + (LQ // 8) * 64
                # V's blocks in the order they are stored, as the kernel's
                # stream reads them
                v0 = _blk(VT, LK, nd * 8, 0)
                v1 = _blk(VT, LK, nd * 8, 8)
                v2 = _blk(VT, LK, nd * 8, 16)
                v3 = _blk(VT, LK, nd * 8, 24)
                w0 = _blk(VT, LK, nd * 8 + 8, 0)
                w1 = _blk(VT, LK, nd * 8 + 8, 8)
                w2 = _blk(VT, LK, nd * 8 + 8, 16)
                w3 = _blk(VT, LK, nd * 8 + 8, 24)
                r0 = tl.load(op0).to(tl.float32) * cp
                r1 = tl.load(op1).to(tl.float32) * cp
                r0 = tl.dot(q0, tl.trans(v0), r0)
                r1 = tl.dot(q0, tl.trans(w0), r1)
                r0 = tl.dot(q1, tl.trans(v1), r0)
                r1 = tl.dot(q1, tl.trans(w1), r1)
                r0 = tl.dot(q2, tl.trans(v2), r0)
                r1 = tl.dot(q2, tl.trans(w2), r1)
                r0 = tl.dot(q3, tl.trans(v3), r0)
                r1 = tl.dot(q3, tl.trans(w3), r1)
                tl.store(op0, r0.to(tl.bfloat16))
                tl.store(op1, r1.to(tl.bfloat16))


@triton.jit
def _attn_fin(o, L, DH: tl.constexpr):
    """attn_bfp16.cc attn_fin: o scaled by 1/l, each row by its sum's inverse."""
    r8 = tl.arange(0, 8)
    for mq in range(LQ // 8):
        if DH <= 128:
            lr = tl.load(L + (mq * 8 + r8)[:, None] * 8 + r8[None, :])
            r = (1.0 / lr).to(tl.bfloat16)
        else:
            # one lane a row: each row's inverse once, spread across the row
            # (the kernel's load_sums spreads the sums, then inverts each lane:
            # the same values)
            rv = (1.0 / tl.load(L + mq * 8 + r8)).to(tl.bfloat16)
            r = tl.broadcast_to(rv[:, None], (8, 8))
        for nd in range(DH // 8):
            op = o + (nd * (LQ // 8) + mq) * 64 + r8[:, None] * 8 + r8[None, :]
            tl.store(
                op, (tl.load(op).to(tl.float32) * r.to(tl.float32)).to(tl.bfloat16)
            )


@triton.jit
def attn_core(nk2, qb0, kb0, nr, wb, G: tl.constexpr, DH: tl.constexpr):
    """A core of attention group G: per round (a head) its q tile, then nk2
    pairs of K blocks, then its output tile."""
    QT: tl.constexpr = LQ * DH * 9 // 8  # bytes of a core's q tile, bfp16
    KT: tl.constexpr = LK * DH * 9 // 8  # bytes of a K (or V) block, bfp16
    OT: tl.constexpr = LQ * DH  # bf16 elements of a core's output tile
    SCALE: tl.constexpr = SCALE64 if DH == 64 else SCALE128 if DH == 128 else SCALE256
    tx = air.herd_id(0)
    ty = air.herd_id(1)
    qbuf = air.alloc([QT], tl.int8, memory_space=air.L1)
    k0 = air.alloc([KT], tl.int8, memory_space=air.L1)
    k1 = air.alloc([KT], tl.int8, memory_space=air.L1)
    v0 = air.alloc([KT], tl.int8, memory_space=air.L1)
    v1 = air.alloc([KT], tl.int8, memory_space=air.L1)
    gp = air.alloc([OT], tl.bfloat16, memory_space=air.L1)
    # the running maxima (bf16) and sums (f32, eight lanes a row, or one at
    # head dim 256), as attn_bfp16.cc's ml
    LANES: tl.constexpr = 8 if DH <= 128 else 1
    MLS: tl.constexpr = ML_SUMS if DH <= 128 else 16
    MLB: tl.constexpr = (MLS + LQ * LANES) * 4  # bytes of ml
    ml = air.alloc([MLB], tl.int8, memory_space=air.L1)
    M = ml.to(tl.pointer_type(tl.bfloat16), bitcast=True)
    L = ml.to(tl.pointer_type(tl.float32), bitcast=True) + MLS
    # q [LQ, DH], K [LK, DH] (its blocks by head-dim block), V^T [DH, LK]
    Q = bfp16(qbuf, "rows", tl.float32)
    K0 = bfp16(k0, "rows", tl.float32)
    K1 = bfp16(k1, "rows", tl.float32)
    V0 = bfp16(v0, "rows", tl.float32)
    V1 = bfp16(v1, "rows", tl.float32)
    for r in range(nr):
        _attn_init(gp, M, L, DH)
        qb = qb0 + ty
        air.ChannelGet(G + "Q2L1", qbuf, indices=[ty], sizes=[QT])
        for blk in range(nk2):
            air.ChannelGet(G + "KV2L1", k0, indices=[tx, ty], sizes=[KT])
            air.ChannelGet(G + "KV2L1", v0, indices=[tx, ty], sizes=[KT])
            _attn_blk(Q, K0, V0, gp, M, L, qb, kb0 + blk * 2, wb, DH, SCALE)
            air.ChannelGet(G + "KV2L1", k1, indices=[tx, ty], sizes=[KT])
            air.ChannelGet(G + "KV2L1", v1, indices=[tx, ty], sizes=[KT])
            _attn_blk(Q, K1, V1, gp, M, L, qb, kb0 + blk * 2 + 1, wb, DH, SCALE)
        _attn_fin(gp, L, DH)
        air.ChannelPut(G + "Gp2L2", gp, indices=[ty], sizes=[OT])


@triton.jit
def _group(
    Q,
    KV,
    O,
    nk2,
    kvn,
    q0,
    k0,
    wb,
    G: tl.constexpr,
    COL: tl.constexpr,
    ROUNDS: tl.constexpr,
    KVH: tl.constexpr,
    SPAN: tl.constexpr,
    S: tl.constexpr,
    DH: tl.constexpr,
):
    QT: tl.constexpr = LQ * DH * 9 // 8
    KT: tl.constexpr = LK * DH * 9 // 8
    OT: tl.constexpr = LQ * DH
    # host: the q tiles, each KV head's records for its rounds, the output
    air.ChannelPut(G + "QIn", Q, indices=[0], offsets=[0], sizes=[ROUNDS * NQT * QT])
    air.ChannelPut(
        G + "KVIn",
        KV,
        indices=[0],
        offsets=[0, 0, 0],
        sizes=[KVH, ROUNDS // KVH, kvn],
        strides=[SPAN, 0, 1],
    )
    # memtile: q to the cores, K and V broadcast, the output gathered
    ql2 = air.alloc([NQT * QT], tl.int8, memory_space=air.L2, memtile_col=COL)
    kl2 = air.alloc([KT], tl.int8, memory_space=air.L2, memtile_col=COL)
    vl2 = air.alloc([KT], tl.int8, memory_space=air.L2, memtile_col=COL)
    air.ChannelGet(G + "QIn", ql2, indices=[0], offsets=[0], sizes=[NQT * QT])
    for i in tl.static_range(NQT):
        air.ChannelPut(G + "Q2L1", ql2, indices=[i], offsets=[i * QT], sizes=[QT])
    air.ChannelGet(G + "KVIn", kl2, indices=[0], offsets=[0], sizes=[KT])
    air.ChannelPut(G + "KV2L1", kl2, indices=[0, 0], offsets=[0], sizes=[KT])
    air.ChannelGet(G + "KVIn", vl2, indices=[0], offsets=[0], sizes=[KT])
    air.ChannelPut(G + "KV2L1", vl2, indices=[0, 0], offsets=[0], sizes=[KT])
    air.herd(
        attn_core,
        (nk2, q0, k0, ROUNDS, wb, G, DH),
        (1, NQT),
        S,
        name=G + "attn",
        at=(COL, 2),
    )
    ol2 = air.alloc([NQT * OT], tl.bfloat16, memory_space=air.L2, memtile_col=COL)
    for i in tl.static_range(NQT):
        air.ChannelGet(G + "Gp2L2", ol2, indices=[i], offsets=[i * OT], sizes=[OT])
    air.ChannelPut(G + "GpOut", ol2, indices=[0], offsets=[0], sizes=[NQT * OT])
    air.ChannelGet(G + "GpOut", O, indices=[0], offsets=[0], sizes=[ROUNDS * NQT * OT])


@triton.jit(do_not_specialize=["nk2", "kvn", "q0", "k0", "wb"])
def attn(
    Q0,
    KV0,
    O0,
    Q1,
    KV1,
    O1,
    nk2,
    kvn,
    q0,
    k0,
    wb,
    ROUNDS: tl.constexpr,
    KVH: tl.constexpr,
    MAXB: tl.constexpr,
    S: tl.constexpr,
    DH: tl.constexpr,
):
    """Attention for one chunk of 128 queries, groups a0 (column 0) and a1
    (column 7) of ROUNDS heads each, KVH KV heads a group: Q bfp16 tiles
    [ROUNDS][NQT][QT] (q_bfp), KV records [KVH][MAXB][REC] (kv_rec_bfp), O
    [ROUNDS][NQT][DH/8][LQ/8][8][8] bf16. 2 nk2 K blocks from block k0, kvn
    = 2 nk2 REC bytes of each KV head's records (both from the host); the
    chunk's first q block q0, the window wb in blocks (a run-time value, as
    mlir-air's RTP, so that ops of two windows share the cores). DH: the head
    dim, one of DHS."""
    REC: tl.constexpr = 2 * LK * DH * 9 // 8  # bytes of one K block's record
    # at head dim 256 the buffers leave the cores' stack the 2.6 KB of L1
    # attn_bfp16.cc's has (aiecc checks that the code fits in it)
    air.backend(stack_size=8192 if DH <= 128 else 2624)
    air.Channel("a0QIn", size=[1])
    air.Channel("a0Q2L1", size=[NQT])
    air.Channel("a0KVIn", size=[1])
    air.Channel("a0KV2L1", size=[1, 1], broadcast_shape=[1, NQT])
    air.Channel("a0Gp2L2", size=[NQT])
    air.Channel("a0GpOut", size=[1])
    air.Channel("a1QIn", size=[1])
    air.Channel("a1Q2L1", size=[NQT])
    air.Channel("a1KVIn", size=[1])
    air.Channel("a1KV2L1", size=[1, 1], broadcast_shape=[1, NQT])
    air.Channel("a1Gp2L2", size=[NQT])
    air.Channel("a1GpOut", size=[1])
    for wave in range(1):
        _group(
            Q0,
            KV0,
            O0,
            nk2,
            kvn,
            q0,
            k0,
            wb,
            "a0",
            0,
            ROUNDS,
            KVH,
            MAXB * REC,
            S,
            DH,
        )
        _group(
            Q1,
            KV1,
            O1,
            nk2,
            kvn,
            q0,
            k0,
            wb,
            "a1",
            7,
            ROUNDS,
            KVH,
            MAXB * REC,
            S,
            DH,
        )
