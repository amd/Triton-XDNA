# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""mlir-air's shared LM head (llms/shared/decode/lm_head.py) as one
superkernel: the final RMS norm and the Q8_0 vocabulary projection. Hy-Memory's
by default; another model's with its model dim D, its rounds (rounds(vocab))
and its norm's epsilon (Qwen4, which has no final norm, passes rms(x) as the
norm weight, as mlir-air's decoder does).

8 columns x 4 rows of cores. Every core takes x and the norm weight by
broadcast and normalises x (FastFlowLM's norm, as gemma4's rms_norm), then one 32-row block per
round: round r, column c, row i is row block 32 r + 4 c + i. A column's
weights arrive on its two shim channels into its memtile, each channel
feeding two of its cores one k-block each per slot; the four cores' rows of
a round meet in the memtile and go out on the column's shim.

A Q8_0 block (32 rows x 256 columns, 8704 bytes) is scales bf16 [8
groups][32 rows], then int8 [256 columns][32 rows]; a core takes it as two
transfers, the scales into a bf16 buffer and the weights into an int8 one.
Each group of 32 columns is reduced against x in float32, then added in
scaled by the group's scale, the sum as two bf16 limbs (mlir-air's
q8_mvm.cc)."""

import numpy as np
import triton
import triton.language as tl
from triton.language.extra import air

from . import geom as G
from gemma4_superkernel.kernels import rms_norm

from .q4k import _mac_limbs, ones

NCOL, NROW, RB = 8, 4, 32
BB = 8704  # a Q8_0 block's bytes
SC = 8 * RB  # its scales
QN = 256 * RB  # its weights
KB = G.D // 256  # k-blocks of a row block


def rounds(vocab):
    """Rounds of NCOL x NROW row blocks for the first `vocab` rows."""
    return -(-vocab // (NCOL * NROW * RB))


NRD = rounds(G.W.VOCAB)  # rounds
NCOL_ = tl.constexpr(NCOL)
NROW_ = tl.constexpr(NROW)
SC_ = tl.constexpr(SC)
QN_ = tl.constexpr(QN)
KB_ = tl.constexpr(KB)
NRD_ = tl.constexpr(NRD)
BB_ = tl.constexpr(BB)
D_ = G.D_
# the norm's epsilon: the model's, as mlir-air's build passes it
EPS_ = G.EPS_


@triton.jit
def q8_step(xw, sc, qw, acc, t, cb, one):
    """acc[32 rows] += block cb (scales sc, weights qw) times x[256 cb ..];
    t a buffer of 32 f32. A group's sum stays in t between steps of 2
    columns (a vector a run-time loop carries fails the cores' schedule)."""
    r = tl.arange(0, 32)
    # bounds known only at run time (cb >= 0): unrolled, the block's code
    # would not fit in the program memory
    n8 = tl.where(cb >= 0, 8, 0)
    # 0 at run time: an int16 the int8 weights go through, so that their
    # conversion is int16 to bf16 (int8 to bf16 directly is slow here)
    z16 = tl.full([32], tl.where(cb >= 0, 0, 1), tl.int16)
    for g in range(n8):
        tl.store(t + r, tl.zeros([32], tl.float32))
        for j in range(2 * n8):
            tj = tl.load(t + r)
            for s in tl.static_range(2):
                k = g * 32 + 2 * j + s
                q = (tl.load(qw + k * 32 + r).to(tl.int16) + z16).to(tl.bfloat16)
                xk = tl.full([32], tl.load(xw + cb * 256 + k), tl.bfloat16)
                tj += q.to(tl.float32) * xk.to(tl.float32)
            tl.store(t + r, tj)
        s_ = tl.load(sc + g * 32 + r).to(tl.float32)
        tl.store(acc + r, _mac_limbs(tl.load(acc + r), tl.load(t + r), s_, one))


@triton.jit
def lm_core(pos, D: tl.constexpr, NRD: tl.constexpr, EPS: tl.constexpr):
    """A core of the LM head: x normed, then its row block of every round."""
    tx = air.herd_id(0)
    ty = air.herd_id(1)
    xw = air.alloc([2 * D], tl.bfloat16, memory_space=air.L1)
    s0 = air.alloc([SC_], tl.bfloat16, memory_space=air.L1)
    q0 = air.alloc([QN_], tl.int8, memory_space=air.L1)
    s1 = air.alloc([SC_], tl.bfloat16, memory_space=air.L1)
    q1 = air.alloc([QN_], tl.int8, memory_space=air.L1)
    acc = air.alloc([32], tl.float32, memory_space=air.L1)
    y = air.alloc([32], tl.bfloat16, memory_space=air.L1)
    sq = air.alloc([64], tl.float32, memory_space=air.L1)
    t = air.alloc([32], tl.float32, memory_space=air.L1)
    r = tl.arange(0, 32)
    # 1.0 from a run-time int (pos >= 0): see q4k.ones
    one = ones((pos >= 0).to(tl.int32), 32)
    air.ChannelGet("XB", xw, indices=[tx, ty], offsets=[0], sizes=[D])
    air.ChannelGet("XB", xw, indices=[tx, ty], offsets=[D], sizes=[D])
    # in place: each chunk of x is read before it is written
    rms_norm(xw, xw, xw + D, sq, D, EPS)
    for _rd in range(NRD):
        tl.store(acc + r, tl.zeros([32], tl.float32))
        # two weight buffers, filled alternately
        for k2 in range(D // 512):
            air.ChannelGet("WC", s0, indices=[tx, ty], sizes=[SC_])
            air.ChannelGet("WC", q0, indices=[tx, ty], sizes=[QN_])
            q8_step(xw, s0, q0, acc, t, 2 * k2, one)
            air.ChannelGet("WC", s1, indices=[tx, ty], sizes=[SC_])
            air.ChannelGet("WC", q1, indices=[tx, ty], sizes=[QN_])
            q8_step(xw, s1, q1, acc, t, 2 * k2 + 1, one)
        tl.store(y + r, tl.load(acc + r).to(tl.bfloat16))
        air.ChannelPut("YC", y, indices=[tx, ty], offsets=[0], sizes=[32])


@triton.jit(do_not_specialize=["pos"])
def lm_head(
    X,
    NW,
    WL,
    Y,
    pos,
    S: tl.constexpr,
    D: tl.constexpr = D_,
    NRD: tl.constexpr = NRD_,
    EPS: tl.constexpr = EPS_,
    RM: tl.constexpr = None,
):
    """Y = the logits of the normed x (mlir-air's LM head's arguments):

    X, NW  x and the final norm's weight (bf16 [D])
    WL     the Q8_0 blocks [column][shim channel][round][k-block][core of
           the pair][block] (bytes; pack_weights)
    Y      [column][round][core][32 rows] (bf16; unpack_logits)
    pos    any int >= 0 (a run-time 1.0, see q4k.ones)
    S      the cores' schedule
    D, NRD, EPS  the model dim, rounds(vocab), the norm's epsilon (Hy's by
           default)
    RM     the cores' rounding mode (the herd's rounding_mode): mlir-air's
           lm_head.cc sets none, so its cores floor ("downward"); Hy's by
           default (none given)
    """
    KB: tl.constexpr = D // 256
    air.backend(stack_size=8192)
    air.Channel(
        "XB", size=[1, 1], broadcast_shape=[NCOL_, NROW_], channel_type="npu_dma_packet"
    )
    air.Channel("WL", size=[NCOL_, 2], channel_type="npu_dma_packet")
    air.Channel("WC", size=[NCOL_, NROW_])
    air.Channel("YC", size=[NCOL_, NROW_])
    air.Channel("YO", size=[NCOL_])
    for wave in range(1):
        air.herd(
            lm_core,
            (pos, D, NRD, EPS),
            (NCOL_, NROW_),
            S,
            name="lm",
            at=(0, 2),
            rounding_mode=RM,
        )
        for c in tl.static_range(NCOL_):
            for h in tl.static_range(2):
                for _r in range(NRD * KB):
                    slot = air.alloc(
                        [2 * BB_], tl.int8, memory_space=air.L2, memtile_col=c
                    )
                    air.ChannelGet(
                        "WL", slot, indices=[c, h], offsets=[0], sizes=[2 * BB_]
                    )
                    air.ChannelPut(
                        "WC", slot, indices=[c, 2 * h], offsets=[0], sizes=[BB_]
                    )
                    air.ChannelPut(
                        "WC", slot, indices=[c, 2 * h + 1], offsets=[BB_], sizes=[BB_]
                    )
            for _r in range(NRD):
                yb = air.alloc(
                    [NROW_ * 32], tl.bfloat16, memory_space=air.L2, memtile_col=c
                )
                for i in tl.static_range(4):
                    air.ChannelGet(
                        "YC", yb, indices=[c, i], offsets=[i * 32], sizes=[32]
                    )
                air.ChannelPut("YO", yb, indices=[c], offsets=[0], sizes=[NROW_ * 32])
        air.ChannelPut("XB", X, offsets=[0], sizes=[D])
        air.ChannelPut("XB", NW, offsets=[0], sizes=[D])
        for c in tl.static_range(NCOL_):
            for h in tl.static_range(2):
                air.ChannelPut(
                    "WL",
                    WL,
                    indices=[c, h],
                    offsets=[(c * 2 + h) * NRD * KB * 2 * BB_],
                    sizes=[NRD * KB * 2 * BB_],
                )
            air.ChannelGet(
                "YO",
                Y,
                indices=[c],
                offsets=[c * NRD * NROW_ * 32],
                sizes=[NRD * NROW_ * 32],
            )


def pack_weights(raw, vocab=G.W.VOCAB, d=G.D):
    """Q8_0 row blocks of the first `vocab` rows -> [column][channel][round]
    [k-block][core][block] (llms/shared/decode/lm_head.py's)."""
    nrd, kb = rounds(vocab), d // 256
    raw = np.asarray(raw).view(np.uint8).reshape(-1, kb, BB)[: nrd * NCOL * NROW]
    pad = np.zeros((nrd * NCOL * NROW - raw.shape[0], kb, BB), np.uint8)
    rb = np.concatenate([raw, pad]).reshape(nrd, NCOL, 2, 2, kb, BB)
    return np.ascontiguousarray(rb.transpose(1, 2, 0, 4, 3, 5))


def unpack_logits(y, vocab=G.W.VOCAB):
    """[column][round][core][32] -> logits[vocab]."""
    y = np.asarray(y).reshape(NCOL, rounds(vocab), NROW, RB)
    return y.transpose(1, 0, 2, 3).reshape(-1)[:vocab]
