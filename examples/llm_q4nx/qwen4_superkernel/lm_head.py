# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Qwen4's LM head as one superkernel: the Q8_0 vocabulary projection.

`hy_superkernel.lm_head`'s dataflow (mlir-air's shared LM head) at this
model's vocabulary, without the final norm, which Qwen4 does not have: 8
columns x 4 rows of cores take x by broadcast, then one 32-row block per
round. See that module for the weights' and the logits' layout.
"""

import numpy as np
import triton
import triton.language as tl
from triton.language.extra import air

from hy_superkernel.lm_head import BB, NCOL, NROW, QN, RB, SC, q8_step
from hy_superkernel.q4k import ones

from . import engine as E

D, VOCAB = E.W.D, E.W.VOCAB
KB = D // 256  # k-blocks of a row block
NRD = -(-VOCAB // (NCOL * NROW * RB))  # rounds
NCOL_ = tl.constexpr(NCOL)
NROW_ = tl.constexpr(NROW)
SC_ = tl.constexpr(SC)
QN_ = tl.constexpr(QN)
KB_ = tl.constexpr(KB)
NRD_ = tl.constexpr(NRD)
BB_ = tl.constexpr(BB)
D_ = tl.constexpr(D)


@triton.jit
def lm_core(pos):
    """A core of the LM head: its row block of every round."""
    tx = air.herd_id(0)
    ty = air.herd_id(1)
    xw = air.alloc([D_], tl.bfloat16, memory_space=air.L1)
    s0 = air.alloc([SC_], tl.bfloat16, memory_space=air.L1)
    q0 = air.alloc([QN_], tl.int8, memory_space=air.L1)
    s1 = air.alloc([SC_], tl.bfloat16, memory_space=air.L1)
    q1 = air.alloc([QN_], tl.int8, memory_space=air.L1)
    acc = air.alloc([32], tl.float32, memory_space=air.L1)
    y = air.alloc([32], tl.bfloat16, memory_space=air.L1)
    t = air.alloc([32], tl.float32, memory_space=air.L1)
    r = tl.arange(0, 32)
    # 1.0 from a run-time int (pos >= 0): see q4k.ones
    one = ones((pos >= 0).to(tl.int32), 32)
    air.ChannelGet("XB", xw, indices=[tx, ty], offsets=[0], sizes=[D_])
    for _rd in range(NRD_):
        tl.store(acc + r, tl.zeros([32], tl.float32))
        # two weight buffers, filled alternately
        for k2 in range(KB_ // 2):
            air.ChannelGet("WC", s0, indices=[tx, ty], sizes=[SC_])
            air.ChannelGet("WC", q0, indices=[tx, ty], sizes=[QN_])
            q8_step(xw, s0, q0, acc, t, 2 * k2, one)
            air.ChannelGet("WC", s1, indices=[tx, ty], sizes=[SC_])
            air.ChannelGet("WC", q1, indices=[tx, ty], sizes=[QN_])
            q8_step(xw, s1, q1, acc, t, 2 * k2 + 1, one)
        tl.store(y + r, tl.load(acc + r).to(tl.bfloat16))
        air.ChannelPut("YC", y, indices=[tx, ty], offsets=[0], sizes=[32])


@triton.jit(do_not_specialize=["pos"])
def lm_head(X, WL, Y, pos, S: tl.constexpr):
    """Y = the logits of x:

    X      the hidden state (bf16 [D])
    WL     the Q8_0 blocks [column][shim channel][round][k-block][core of
           the pair][block] (bytes; pack_weights)
    Y      [column][round][core][32 rows] (bf16; unpack_logits)
    pos    any int >= 0 (a run-time 1.0, see q4k.ones)
    S      the cores' schedule
    """
    air.backend(stack_size=8192)
    air.Channel(
        "XB", size=[1, 1], broadcast_shape=[NCOL_, NROW_], channel_type="npu_dma_packet"
    )
    air.Channel("WL", size=[NCOL_, 2], channel_type="npu_dma_packet")
    air.Channel("WC", size=[NCOL_, NROW_])
    air.Channel("YC", size=[NCOL_, NROW_])
    air.Channel("YO", size=[NCOL_])
    for wave in range(1):
        air.herd(lm_core, (pos,), (NCOL_, NROW_), S, name="lm", at=(0, 2))
        for c in tl.static_range(NCOL_):
            for h in tl.static_range(2):
                for _r in range(NRD_ * KB_):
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
            for _r in range(NRD_):
                yb = air.alloc(
                    [NROW_ * 32], tl.bfloat16, memory_space=air.L2, memtile_col=c
                )
                for i in tl.static_range(4):
                    air.ChannelGet(
                        "YC", yb, indices=[c, i], offsets=[i * 32], sizes=[32]
                    )
                air.ChannelPut("YO", yb, indices=[c], offsets=[0], sizes=[NROW_ * 32])
        air.ChannelPut("XB", X, offsets=[0], sizes=[D_])
        for c in tl.static_range(NCOL_):
            for h in tl.static_range(2):
                air.ChannelPut(
                    "WL",
                    WL,
                    indices=[c, h],
                    offsets=[(c * 2 + h) * NRD_ * KB_ * 2 * BB_],
                    sizes=[NRD_ * KB_ * 2 * BB_],
                )
            air.ChannelGet(
                "YO",
                Y,
                indices=[c],
                offsets=[c * NRD_ * NROW_ * 32],
                sizes=[NRD_ * NROW_ * 32],
            )


def pack_weights(raw):
    """The head's Q8_0 row blocks -> [column][channel][round][k-block][core]
    [block]."""
    raw = np.asarray(raw).view(np.uint8).reshape(-1, KB, BB)[: NRD * NCOL * NROW]
    pad = np.zeros((NRD * NCOL * NROW - raw.shape[0], KB, BB), np.uint8)
    rb = np.concatenate([raw, pad]).reshape(NRD, NCOL, 2, 2, KB, BB)
    return np.ascontiguousarray(rb.transpose(1, 2, 0, 4, 3, 5))


def unpack_logits(y):
    """[column][round][core][32] -> logits[VOCAB]."""
    y = np.asarray(y).reshape(NCOL, NRD, NROW, RB)
    return y.transpose(1, 0, 2, 3).reshape(-1)[:VOCAB]
