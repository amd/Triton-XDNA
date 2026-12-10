# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The prefill's attention op, on the dataflow of mlir-air's fused prefill
(`device.py` `_attention`, kernel `attn_bfp16.cc`): per group a column of NQT
cores at (col, 2), q tiles and KV records (bfp16, `host.q_bfp` /
`host.kv_rec_bfp`) relayed through the column's memtile, the output back in
the cores' 8x8 tile order.

A group's cores hold the code of one or two kinds of attention (`Kind`: head
dim and keys per block); an op runs as many rounds of each kind as it is
given, each kind with its window. Each kind is `attn_bfp16.cc` built for its head
dim and block: q, K and V read from their bfp16 buffers (`air.bfp16`), S =
q K^T, the mask, the online softmax in bf16, the row sums as P times a block
of ones and o += P V as products of bfp16 values."""

from typing import NamedTuple

import numpy as np
import triton
import triton.language as tl
from ml_dtypes import bfloat16
from triton.language.extra import air
from triton.language.extra.air import bfp16

#: cores of a group, and rows of a chunk
NQT, M = tl.constexpr(4), 128
LOWEST = tl.constexpr(-3.3895313892515355e38)
# attn_bfp16.cc's sqrt(head dim), which SCALE divides by
_ISQ = {64: 8.0, 128: 11.313708498984761, 256: 16.0, 512: 22.627416997969522}


@triton.constexpr_function
def scale(dh):
    """attn_bfp16.cc's SCALE for head dim dh, log2(e) / sqrt(dh), as its bf16
    cast rounds it."""
    return float(bfloat16(np.float32(1.4426950408889634) / np.float32(_ISQ[dh])))


#: the window, in tokens, of attention without one (device.NO_WINDOW)
NO_WINDOW = 1 << 20
#: a core's data memory, the most stack its code may want, and what the
#: core keeps besides its buffers and stack (its run-time parameters)
DM, STACK_MAX, DM_OTHER = 1 << 16, 8192, 128


class Kind(NamedTuple):
    """One kind of attention a group's cores run: head dim and keys per K
    block (= queries per q tile); with split, the scores kept as a bf16 and
    its remainder (attn_bfp16.cc's ATTN_SPLIT_SCORES, for Qwen2.5's q / k
    biases)."""

    dh: int
    lk: int
    split: bool = False

    def sum_lanes(self):
        """Floats kept of each q row's running sum (device.sum_lanes)."""
        return 8 if self.dh <= 128 else 1

    def ml_sums(self):
        """Floats of ml before the running sums: the maxima, padded to a
        64-byte boundary."""
        return (self.lk // 2 + 15) // 16 * 16

    def qt(self):
        """Bytes of a core's q tile, and of a K (or V) block, bfp16."""
        return self.lk * self.dh * 9 // 8

    def subrounds(self):
        """q tiles of one head across a column's cores."""
        return M // (NQT.value * self.lk)


def sizes(kinds):
    """(QT, OT, MLB) of cores holding `kinds`: bytes of the q tile and of a K
    or V block, bf16 elements of the output tile, bytes of ml."""
    return (
        max(k.qt() for k in kinds),
        max(k.lk * k.dh for k in kinds),
        max(4 * (k.ml_sums() + k.lk * k.sum_lanes()) for k in kinds),
    )


@triton.jit
def _attn_init(o, M, L, DH: tl.constexpr, LQ: tl.constexpr, SL: tl.constexpr):
    """attn_bfp16.cc attn_init: o zero, the running maxima LOWEST, the sums 0."""
    r = tl.arange(0, LQ * DH)
    tl.store(o + r, tl.zeros((LQ * DH,), tl.bfloat16))
    tl.store(M + tl.arange(0, LQ), tl.full((LQ,), LOWEST, tl.bfloat16))
    tl.store(L + tl.arange(0, LQ * SL), tl.zeros((LQ * SL,), tl.float32))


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
def _exp2_scaled(x, m, DH: tl.constexpr):
    """attn_bfp16.cc exp2_scaled: 2^((x - m) SCALE), x - m in bf16."""
    return tl.exp2((x - m[:, None]).to(tl.float32) * scale(DH)).to(tl.bfloat16)


@triton.jit
def _exp2_split(hi, lo, m, keep, DH: tl.constexpr):
    """attn_bfp16.cc's split exp2_scaled: 2^(((hi - m) + lo) SCALE), hi - m
    and the sum each rounded to bf16, on the keys kept. The selects on keep
    (whose other keys the caller zeroes after) keep the f32 of each rounded
    value from folding to the unrounded one."""
    d = tl.where(keep, hi - m[:, None], hi)
    t = tl.where(keep, d + lo, d)
    return tl.exp2(t.to(tl.float32) * scale(DH)).to(tl.bfloat16)


@triton.jit
def _load_sums(L, rq, SL: tl.constexpr):
    """attn_bfp16.cc load_sums: a row block's running sums, each row's in all
    eight lanes."""
    r8 = tl.arange(0, 8)
    if SL == 8:
        return tl.load(L + rq[:, None] * 8 + r8[None, :])
    else:
        return tl.broadcast_to(tl.load(L + rq)[:, None], (8, 8))


@triton.jit
def _store_sums(L, rq, v, SL: tl.constexpr):
    """attn_bfp16.cc store_sums: all eight lanes of each row, or one (the
    lanes of a row hold the same sum)."""
    r8 = tl.arange(0, 8)
    if SL == 8:
        tl.store(L + rq[:, None] * 8 + r8[None, :], v)
    else:
        a, _ = tl.split(tl.reshape(v, (8, 4, 2)))
        a, _ = tl.split(tl.reshape(a, (8, 2, 2)))
        a, _ = tl.split(tl.reshape(a, (8, 1, 2)))
        tl.store(L + rq, tl.reshape(a, (8,)))


@triton.jit
def _attn_blk(
    Q, K, VT, o, M, L, qb, kb, w,
    DH: tl.constexpr, LK: tl.constexpr, SL: tl.constexpr, SPLIT: tl.constexpr,
):  # fmt: skip
    """attn_bfp16.cc attn_blk: one K block of LK keys (two or four key blocks
    of 8), per 8-row block of queries S = q K^T, the causal or window mask,
    the online softmax and o += P V, block by block as the kernel's registers
    hold them. K's blocks, [DH/8][LK/8] with rows keys, are read as the 8x8
    blocks of "rows" over [DH, LK]."""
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
        ones = tl.full((8, 8), 1.0, tl.bfloat16)
        lowest = tl.full((8, 8), LOWEST, tl.bfloat16)
        z = tl.zeros((8, 8), tl.bfloat16)
        for mq in range(LK // 8):
            rq = mq * 8 + r8
            s0 = tl.zeros((8, 8), tl.float32)
            s1 = tl.zeros((8, 8), tl.float32)
            s2 = tl.zeros((8, 8), tl.float32)
            s3 = tl.zeros((8, 8), tl.float32)
            for kd in range(DH // 8):
                a = _blk(Q, DH, mq * 8, kd * 8)
                s0 = tl.dot(a, tl.trans(_blk(K, LK, kd * 8, 0)), s0)
                s1 = tl.dot(a, tl.trans(_blk(K, LK, kd * 8, 8)), s1)
                if LK == 32:
                    s2 = tl.dot(a, tl.trans(_blk(K, LK, kd * 8, 16)), s2)
                    s3 = tl.dot(a, tl.trans(_blk(K, LK, kd * 8, 24)), s3)
            b0 = s0.to(tl.bfloat16)
            b1 = s1.to(tl.bfloat16)
            if LK == 32:
                b2 = s2.to(tl.bfloat16)
                b3 = s3.to(tl.bfloat16)
            k0 = _keep(lo, span, 0, mq)
            k1 = _keep(lo, span, 1, mq)
            if LK == 32:
                k2 = _keep(lo, span, 2, mq)
                k3 = _keep(lo, span, 3, mq)
            b0 = tl.where(k0, b0, lowest)
            b1 = tl.where(k1, b1, lowest)
            if LK == 32:
                b2 = tl.where(k2, b2, lowest)
                b3 = tl.where(k3, b3, lowest)
                smax = tl.maximum(
                    tl.maximum(b0, b1).to(tl.bfloat16),
                    tl.maximum(b2, b3).to(tl.bfloat16),
                ).to(tl.bfloat16)
            else:
                smax = tl.maximum(b0, b1).to(tl.bfloat16)
            if SPLIT:
                # what each kept score's bf16 rounded off (the masked ones'
                # are dropped with their probabilities). From the masked
                # score: the f32 of the plain bf16 folds back to the score.
                e0 = (s0 - b0.to(tl.float32)).to(tl.bfloat16)
                e1 = (s1 - b1.to(tl.float32)).to(tl.bfloat16)
                if LK == 32:
                    e2 = (s2 - b2.to(tl.float32)).to(tl.bfloat16)
                    e3 = (s3 - b3.to(tl.float32)).to(tl.bfloat16)
            m_old = tl.load(M + rq)
            m_new = tl.maximum(m_old, tl.max(smax, axis=1).to(tl.bfloat16)).to(
                tl.bfloat16
            )
            c = tl.exp2((m_old - m_new).to(tl.float32) * scale(DH)).to(tl.bfloat16)
            tl.store(M + rq, m_new)
            if SPLIT:
                p0 = _exp2_split(b0, e0, m_new, k0, DH)
                p1 = _exp2_split(b1, e1, m_new, k1, DH)
                if LK == 32:
                    p2 = _exp2_split(b2, e2, m_new, k2, DH)
                    p3 = _exp2_split(b3, e3, m_new, k3, DH)
            else:
                p0 = _exp2_scaled(b0, m_new, DH)
                p1 = _exp2_scaled(b1, m_new, DH)
                if LK == 32:
                    p2 = _exp2_scaled(b2, m_new, DH)
                    p3 = _exp2_scaled(b3, m_new, DH)
            p0 = tl.where(k0, p0, z)
            p1 = tl.where(k1, p1, z)
            if LK == 32:
                p2 = tl.where(k2, p2, z)
                p3 = tl.where(k3, p3, z)
            q0 = p0.to(tl.float32)
            q1 = p1.to(tl.float32)
            if LK == 32:
                q2 = p2.to(tl.float32)
                q3 = p3.to(tl.float32)
            # c per row, spread across the row in bf16 (rows8)
            cp = tl.broadcast_to(c[:, None], (8, 8)).to(tl.float32)
            # l = l c + rowsum(P): P times a block of ones sums each row into
            # all eight of its lanes. P and the ones as bf16, the values they
            # hold: the block of ones lives on the core's stack, and an f32
            # one does not fit beside the head-dim-256 cores' buffers.
            lsum = _load_sums(L, rq, SL) * cp
            lsum = tl.dot(p1, ones, tl.dot(p0, ones, lsum))
            if LK == 32:
                lsum = tl.dot(p3, ones, tl.dot(p2, ones, lsum))
            _store_sums(L, rq, lsum, SL)
            # o = o c + P V, two output column blocks at a time
            for nd in range(0, DH // 8, 2):
                op0 = o + (nd * (LK // 8) + mq) * 64 + r8[:, None] * 8 + r8[None, :]
                op1 = op0 + (LK // 8) * 64
                # V's blocks in the order they are stored, as the kernel's
                # stream reads them
                v0 = _blk(VT, LK, nd * 8, 0)
                v1 = _blk(VT, LK, nd * 8, 8)
                if LK == 32:
                    v2 = _blk(VT, LK, nd * 8, 16)
                    v3 = _blk(VT, LK, nd * 8, 24)
                w0 = _blk(VT, LK, nd * 8 + 8, 0)
                w1 = _blk(VT, LK, nd * 8 + 8, 8)
                if LK == 32:
                    w2 = _blk(VT, LK, nd * 8 + 8, 16)
                    w3 = _blk(VT, LK, nd * 8 + 8, 24)
                r0 = tl.load(op0).to(tl.float32) * cp
                r1 = tl.load(op1).to(tl.float32) * cp
                r0 = tl.dot(q0, tl.trans(v0), r0)
                r1 = tl.dot(q0, tl.trans(w0), r1)
                r0 = tl.dot(q1, tl.trans(v1), r0)
                r1 = tl.dot(q1, tl.trans(w1), r1)
                if LK == 32:
                    r0 = tl.dot(q2, tl.trans(v2), r0)
                    r1 = tl.dot(q2, tl.trans(w2), r1)
                    r0 = tl.dot(q3, tl.trans(v3), r0)
                    r1 = tl.dot(q3, tl.trans(w3), r1)
                tl.store(op0, r0.to(tl.bfloat16))
                tl.store(op1, r1.to(tl.bfloat16))


@triton.jit
def _attn_fin(o, L, DH: tl.constexpr, LQ: tl.constexpr, SL: tl.constexpr):
    """attn_bfp16.cc attn_fin: o scaled by 1/l, each row by its sum's inverse."""
    r8 = tl.arange(0, 8)
    for mq in range(LQ // 8):
        r = (1.0 / _load_sums(L, mq * 8 + r8, SL)).to(tl.bfloat16)
        for nd in range(DH // 8):
            op = o + (nd * (LQ // 8) + mq) * 64 + r8[:, None] * 8 + r8[None, :]
            tl.store(
                op, (tl.load(op).to(tl.float32) * r.to(tl.float32)).to(tl.bfloat16)
            )


@triton.jit
def _maxima(ml):
    """attn_bfp16.cc's ml starts with the running maxima, bf16 [LQ]."""
    return ml.to(tl.pointer_type(tl.bfloat16), bitcast=True)


@triton.jit
def _sums(ml, KIND: tl.constexpr):
    """The running sums (f32), from ml_sums floats into ml."""
    return ml.to(tl.pointer_type(tl.float32), bitcast=True) + KIND[3]


@triton.jit
def _round_init(gp, ml, qb0, r, ty, KIND: tl.constexpr):
    """A round's output tile and ml initialised; its q block, the head's
    tile r mod SUB on core ty."""
    _attn_init(gp, _maxima(ml), _sums(ml, KIND), KIND[0], KIND[1], KIND[2])
    return qb0 + (r % KIND[4]) * NQT + ty


@triton.jit
def _kind_blk(Q, K, VT, gp, ml, qb, kb, w, KIND: tl.constexpr):
    _attn_blk(Q, K, VT, gp, _maxima(ml), _sums(ml, KIND), qb, kb, w,
              KIND[0], KIND[1], KIND[2], KIND[5])  # fmt: skip


@triton.jit
def _kind_fin(gp, ml, KIND: tl.constexpr):
    _attn_fin(gp, _sums(ml, KIND), KIND[0], KIND[1], KIND[2])


@triton.jit
def attn_core(
    nk2, qb0, kb0, nr0, wb0, nr1, wb1,
    G: tl.constexpr, QT: tl.constexpr, OT: tl.constexpr, MLB: tl.constexpr,
    KINDS: tl.constexpr,
):  # fmt: skip
    """A core of attention group G: for each kind (KINDS, `kind_params`), nr
    rounds (round r a head's q tile r mod SUB), each its q tile, then nk2
    pairs of K blocks, then its output tile."""
    tx = air.herd_id(0)
    ty = air.herd_id(1)
    qbuf = air.alloc([QT], tl.int8, memory_space=air.L1)
    k0 = air.alloc([QT], tl.int8, memory_space=air.L1)
    k1 = air.alloc([QT], tl.int8, memory_space=air.L1)
    v0 = air.alloc([QT], tl.int8, memory_space=air.L1)
    v1 = air.alloc([QT], tl.int8, memory_space=air.L1)
    gp = air.alloc([OT], tl.bfloat16, memory_space=air.L1)
    # the running maxima (bf16) and sums (f32), as attn_bfp16.cc's ml
    ml = air.alloc([MLB], tl.int8, memory_space=air.L1)
    # q [LQ, DH], K [LK, DH] (its blocks by head-dim block), V^T [DH, LK]
    Q = bfp16(qbuf, "rows", tl.float32)
    K0 = bfp16(k0, "rows", tl.float32)
    K1 = bfp16(k1, "rows", tl.float32)
    V0 = bfp16(v0, "rows", tl.float32)
    V1 = bfp16(v1, "rows", tl.float32)
    nrs = (nr0, nr1)
    wbs = (wb0, wb1)
    for i in tl.static_range(len(KINDS)):
        for r in range(nrs[i]):
            qb = _round_init(gp, ml, qb0, r, ty, KINDS[i])
            air.ChannelGet(
                G + "Q2L1",
                qbuf,
                indices=[ty],
                sizes=[KINDS[i][1] * KINDS[i][0] * 9 // 8],
            )
            for blk in range(nk2):
                air.ChannelGet(
                    G + "KV2L1",
                    k0,
                    indices=[tx, ty],
                    sizes=[KINDS[i][1] * KINDS[i][0] * 9 // 8],
                )
                air.ChannelGet(
                    G + "KV2L1",
                    v0,
                    indices=[tx, ty],
                    sizes=[KINDS[i][1] * KINDS[i][0] * 9 // 8],
                )
                _kind_blk(Q, K0, V0, gp, ml, qb, kb0 + blk * 2, wbs[i], KINDS[i])
                air.ChannelGet(
                    G + "KV2L1",
                    k1,
                    indices=[tx, ty],
                    sizes=[KINDS[i][1] * KINDS[i][0] * 9 // 8],
                )
                air.ChannelGet(
                    G + "KV2L1",
                    v1,
                    indices=[tx, ty],
                    sizes=[KINDS[i][1] * KINDS[i][0] * 9 // 8],
                )
                _kind_blk(Q, K1, V1, gp, ml, qb, kb0 + blk * 2 + 1, wbs[i], KINDS[i])
            _kind_fin(gp, ml, KINDS[i])
            air.ChannelPut(
                G + "Gp2L2", gp, indices=[ty], sizes=[KINDS[i][1] * KINDS[i][0]]
            )


@triton.jit
def _group(
    Q, KV, O, nk2, kvn, q0, k0, nr0, wb0, nr1, wb1,
    G: tl.constexpr, COL: tl.constexpr, KVH: tl.constexpr, SPAN: tl.constexpr,
    S: tl.constexpr, QT: tl.constexpr, OT: tl.constexpr, MLB: tl.constexpr,
    ROUNDS: tl.constexpr, KINDS: tl.constexpr,
):  # fmt: skip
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
    kl2 = air.alloc([QT], tl.int8, memory_space=air.L2, memtile_col=COL)
    vl2 = air.alloc([QT], tl.int8, memory_space=air.L2, memtile_col=COL)
    air.ChannelGet(G + "QIn", ql2, indices=[0], offsets=[0], sizes=[NQT * QT])
    for i in tl.static_range(NQT):
        air.ChannelPut(G + "Q2L1", ql2, indices=[i], offsets=[i * QT], sizes=[QT])
    air.ChannelGet(G + "KVIn", kl2, indices=[0], offsets=[0], sizes=[QT])
    air.ChannelPut(G + "KV2L1", kl2, indices=[0, 0], offsets=[0], sizes=[QT])
    air.ChannelGet(G + "KVIn", vl2, indices=[0], offsets=[0], sizes=[QT])
    air.ChannelPut(G + "KV2L1", vl2, indices=[0, 0], offsets=[0], sizes=[QT])
    air.herd(
        attn_core,
        (nk2, q0, k0, nr0, wb0, nr1, wb1, G, QT, OT, MLB, KINDS),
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


@triton.jit(do_not_specialize=["nk2", "kvn", "q0", "k0", "nr0", "wb0", "nr1", "wb1"])
def attn(
    Q0, KV0, O0, Q1, KV1, O1, nk2, kvn, q0, k0, nr0, wb0, nr1, wb1,
    G0: tl.constexpr, G1: tl.constexpr, S: tl.constexpr, KVH: tl.constexpr,
    SPAN: tl.constexpr, QT: tl.constexpr, OT: tl.constexpr, MLB: tl.constexpr,
    ROUNDS: tl.constexpr, KINDS: tl.constexpr, STACK: tl.constexpr,
):  # fmt: skip
    """Attention for one chunk of 128 queries, groups G0 (column 0) and G1
    (column 7) of the same heads' halves, KVH KV heads a group, ROUNDS
    rounds: nr0 of the first kind of KINDS, then nr1 of the second, each
    with its window wb0, wb1 in blocks (`constexprs`, `runtime`): Q bfp16
    tiles [ROUNDS][NQT][QT] (q_bfp), KV records [KVH][SPAN] (kv_rec_bfp), O
    [ROUNDS][NQT][DH/8][LQ/8][8][8] bf16. 2 nk2 K blocks from block k0,
    kvn = their bytes in each KV head's records (both from the host); the
    chunk's first q block q0."""
    air.backend(stack_size=STACK)
    air.Channel(G0 + "QIn", size=[1])
    air.Channel(G0 + "Q2L1", size=[NQT])
    air.Channel(G0 + "KVIn", size=[1])
    air.Channel(G0 + "KV2L1", size=[1, 1], broadcast_shape=[1, NQT])
    air.Channel(G0 + "Gp2L2", size=[NQT])
    air.Channel(G0 + "GpOut", size=[1])
    air.Channel(G1 + "QIn", size=[1])
    air.Channel(G1 + "Q2L1", size=[NQT])
    air.Channel(G1 + "KVIn", size=[1])
    air.Channel(G1 + "KV2L1", size=[1, 1], broadcast_shape=[1, NQT])
    air.Channel(G1 + "Gp2L2", size=[NQT])
    air.Channel(G1 + "GpOut", size=[1])
    for wave in range(1):
        _group(Q0, KV0, O0, nk2, kvn, q0, k0, nr0, wb0, nr1, wb1, G0, 0, KVH,
               SPAN, S, QT, OT, MLB, ROUNDS, KINDS)  # fmt: skip
        _group(Q1, KV1, O1, nk2, kvn, q0, k0, nr0, wb0, nr1, wb1, G1, 7, KVH,
               SPAN, S, QT, OT, MLB, ROUNDS, KINDS)  # fmt: skip


def kind_params(kind):
    """A kind as the cores take it: (DH, LK, sum lanes, ml_sums, subrounds,
    split)."""
    return (
        kind.dh,
        kind.lk,
        kind.sum_lanes(),
        kind.ml_sums(),
        kind.subrounds(),
        int(kind.split),
    )


def constexprs(groups, kinds, rounds, kvh, maxb, schedule):
    """`attn`'s constexprs for an op on groups (G0, G1) whose cores hold
    `kinds` (one or two `Kind`s, of one q tile and one output tile size), the
    op running `rounds[i]` rounds of kind i, each group KVH KV heads of maxb
    K blocks' records."""
    if len({(k.qt(), k.lk * k.dh) for k in kinds}) != 1:
        raise ValueError(f"{kinds}: the kinds' tiles differ in size")
    qt, ot, mlb = sizes(kinds)
    # the stack: what the buffers leave of the data memory, up to STACK_MAX
    room = DM - DM_OTHER - (5 * qt + 2 * ot + mlb)
    return dict(
        G0=groups[0], G1=groups[1], S=schedule, KVH=kvh, SPAN=maxb * 2 * qt,
        QT=qt, OT=ot, MLB=mlb, ROUNDS=sum(rounds),
        KINDS=tuple(kind_params(k) for k in kinds),
        STACK=min(STACK_MAX, room // 64 * 64),
    )  # fmt: skip


def runtime(kinds, rounds, windows=()):
    """`attn`'s (nr0, wb0, nr1, wb1) for an op running `rounds[i]` rounds of
    kind i with the window `windows[i]` in tokens (none if not given)."""
    nr = list(rounds) + [0] * (2 - len(rounds))
    win = list(windows) + [NO_WINDOW] * (len(kinds) - len(windows))
    wb = [w // k.lk for w, k in zip(win, kinds)] + [0] * (2 - len(kinds))
    return nr[0], wb[0], nr[1], wb[1]
