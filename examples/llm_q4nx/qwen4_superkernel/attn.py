# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Qwen4's attention layer for the decode wave, on `hy_superkernel`'s cores
at this model's sizes: the RoPE core, two attention units (a KV head and its
8 query heads each: a qk core, its kv core one row up), the cache through
memtile 3, and the output's sigmoid gate.

Every key is attended (the sparse-attention indexer selects all of them
below position 2051): contexts up to 2051 positions.
"""

import importlib.util
import os

import triton
import triton.language as tl
from triton.language.extra import air

from fd_superkernel.kernels import rotate
from gemma4_superkernel.kernels import copy_n
from hy_superkernel.rope import head_norm

from . import engine as E_
from .array import sigmoid_bf

W = E_.W
D, DH, NQ, NKV = W.D, W.DH, W.NQ, W.NKV
DQ, DK = NQ * DH, NKV * DH
QH = NQ // NKV  # a unit's query heads
BLK = 16 * DH  # a unit's K or V block of 16 keys
S_BLK = 256  # a block's scores, qk core to kv core
RG_KV, RG_Q, RG_Z = 2 * DK // 512, DQ // 512, DQ // 512
SCALE = DH**-0.5

# hy_superkernel's unit kernels, a head's 8-column chunks set to this model's
_spec = importlib.util.spec_from_file_location(
    "qwen4_superkernel._unit",
    os.path.join(os.path.dirname(__file__), "..", "hy_superkernel", "attention.py"),
)
U = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(U)
U.NCH = tl.constexpr(DH // 8)

D_, DH_, NQ_, NKV_, DQ_, DK_ = (tl.constexpr(v) for v in (D, DH, NQ, NKV, DQ, DK))
QH_, BLK_, S_BLK_ = tl.constexpr(QH), tl.constexpr(BLK), tl.constexpr(S_BLK)
RG_KV_, RG_Q_, RG_Z_ = tl.constexpr(RG_KV), tl.constexpr(RG_Q), tl.constexpr(RG_Z)
SCALE_ = tl.constexpr(SCALE)
EPS_ = tl.constexpr(W.EPS)
RD_ = tl.constexpr(W.ROPE_DIM)
ROPE_W_ = tl.constexpr(3 * DH)


@triton.jit
def round_in(dst, rnd):
    """A round of the array's rows (512) from rnd into dst."""
    r = tl.arange(0, 32)
    for c in range(512 // 32):
        tl.store(dst + c * 32 + r, tl.load(rnd + c * 32 + r))


@triton.jit
def rope_core(PW: tl.constexpr, ROPE: tl.constexpr):
    """q, k and v from the array's rounds (k, v, then q): each q and k head
    normed and rotated on its first ROPE_DIM dims; k, then v, to the cache, q
    to both units' qk cores, [DH / 8][head][8]. The weights: [cos | sin | 0
    .. DH | q_norm | k_norm]."""
    qkv = air.alloc([DQ_ + 2 * DK_], tl.bfloat16, memory_space=air.L1)
    rw = air.alloc([ROPE_W_], tl.bfloat16, memory_space=air.L1)
    q = air.alloc([DQ_], tl.bfloat16, memory_space=air.L1)
    k = air.alloc([DK_], tl.bfloat16, memory_space=air.L1)
    v = air.alloc([DK_], tl.bfloat16, memory_space=air.L1)
    sq = air.alloc([64], tl.float32, memory_space=air.L1)
    rnd = air.alloc([512], tl.bfloat16, memory_space=air.L1)
    for _lyr in range(PW):
        air.ChannelGet("RwIn", rw, sizes=[ROPE_W_])
        for j in range(RG_KV_):
            air.ChannelGet("OutY", rnd, indices=[0, ROPE], sizes=[512])
            round_in(qkv + (RG_Q_ + j) * 512, rnd)
        for j in range(RG_Q_):
            air.ChannelGet("OutY", rnd, indices=[0, ROPE], sizes=[512])
            round_in(qkv + j * 512, rnd)
        for h in range(NQ_):
            head_norm(qkv + h * DH_, rw + DH_, sq, DH_, EPS_)
            rotate(q + h * DH_, qkv + h * DH_, rw, DH_, RD_)
        for h in range(NKV_):
            o = (NQ_ + h) * DH_
            head_norm(qkv + o, rw + 2 * DH_, sq, DH_, EPS_)
            rotate(k + h * DH_, qkv + o, rw, DH_, RD_)
        copy_n(v, qkv + (NQ_ + NKV_) * DH_, DK_)
        air.ChannelPut("QBc", q, indices=[0], offsets=[0, 0, 0],
                       sizes=[DH_ // 8, NQ_, 8], strides=[8, DH_, 1])  # fmt: skip
        air.ChannelPut("KOut", k, offsets=[0], sizes=[DK_])
        # (one channel: the core has two outputs, and this is the second)
        air.ChannelPut("KOut", v, offsets=[0], sizes=[DK_])


@triton.jit
def qk_core(pos, CU: tl.constexpr, PW: tl.constexpr, NB: tl.constexpr):
    """Unit CU's scores, a 16-key block at a time (all NB of the cache's,
    keys past the token at pos masked), to its kv core."""
    qf = air.alloc([DQ_], tl.bfloat16, memory_space=air.L1)
    q = air.alloc([QH_ * DH_], tl.bfloat16, memory_space=air.L1)
    kb = air.alloc([BLK_], tl.bfloat16, memory_space=air.L1)
    mst = air.alloc([64], tl.float32, memory_space=air.L1)
    acc = air.alloc([32], tl.float32, memory_space=air.L1)
    tmp = air.alloc([64], tl.float32, memory_space=air.L1)
    sb = air.alloc([64], tl.float32, memory_space=air.L1)
    mb = air.alloc([64], tl.float32, memory_space=air.L1)
    sl = air.alloc([S_BLK_], tl.bfloat16, memory_space=air.L1)
    r = tl.arange(0, 64)
    for _lyr in range(PW):
        tl.store(mst + r, tl.full([64], -1.0e4, tl.float32))
        air.ChannelGet("QBc", qf, indices=[CU], sizes=[DQ_])
        # q [DH / 8][16 heads][8] -> this unit's heads, [DH / 8][8][8]
        for c in range(DH_ // 8):
            tl.store(q + c * 64 + r, tl.load(qf + c * NQ_ * 8 + CU * 64 + r))
        L = pos + 1
        for b in range(tl.where(pos >= 0, NB, 0)):
            air.ChannelGet("KCu", kb, indices=[CU], sizes=[BLK_])
            for _ in range(tl.where(b * 16 < L, 1, 0)):
                U.qk_block(q, kb, mst, sl, acc, tmp, sb, mb, b, L, SCALE_)
            air.ChannelPut("SCu", sl, indices=[CU], sizes=[S_BLK_])


@triton.jit
def kv_core(pos, CU: tl.constexpr, PW: tl.constexpr, NB: tl.constexpr):
    """Unit CU's attention output: the blocks' sums from the qk core's
    scores and the values; y / l to memtile 3."""
    vb = air.alloc([BLK_], tl.bfloat16, memory_space=air.L1)
    yb = air.alloc([QH_ * DH_], tl.float32, memory_space=air.L1)
    lst = air.alloc([64], tl.float32, memory_space=air.L1)
    ct = air.alloc([64], tl.float32, memory_space=air.L1)
    o = air.alloc([QH_ * DH_], tl.bfloat16, memory_space=air.L1)
    sl = air.alloc([S_BLK_], tl.bfloat16, memory_space=air.L1)
    one = air.alloc([192], tl.float32, memory_space=air.L1)
    U.kv_ones(one)
    for _lyr in range(PW):
        r = tl.arange(0, 64)
        for c in range(QH_ * DH_ // 64):
            tl.store(yb + c * 64 + r, tl.zeros([64], tl.float32))
        tl.store(lst + r, tl.zeros([64], tl.float32))
        L = pos + 1
        for b in range(tl.where(pos >= 0, NB, 0)):
            air.ChannelGet("VCu", vb, indices=[CU], sizes=[BLK_])
            air.ChannelGet("SCu", sl, indices=[CU], sizes=[S_BLK_])
            for _ in range(tl.where(b * 16 < L, 1, 0)):
                U.kv_block(vb, sl, yb, lst, ct, one)
        U.kv_fin(o, yb, lst, ct)
        air.ChannelPut("OCu", o, indices=[CU], offsets=[0], sizes=[QH_ * DH_])


@triton.jit
def kv_stream(NB: tl.constexpr):
    """Memtile 3: the cache's 16-key blocks, K to each unit's qk core [DH /
    8][key][8], V to its kv core [key half][DH / 8][8 keys][8]."""
    km = air.alloc([16 * DK_], tl.bfloat16, memory_space=air.L2, memtile_col=3)
    vm = air.alloc([16 * DK_], tl.bfloat16, memory_space=air.L2, memtile_col=3)
    for b in range(NB):
        air.ChannelGet("KRd", km, offsets=[0], sizes=[16 * DK_])
        air.ChannelGet("VRd", vm, offsets=[0], sizes=[16 * DK_])
        for j in tl.static_range(2):
            air.ChannelPut("KCu", km, indices=[j], offsets=[0, 0, j * DH_],
                           sizes=[DH_ // 8, 16, 8], strides=[8, DK_, 1])  # fmt: skip
            air.ChannelPut("VCu", vm, indices=[j], offsets=[0, 0, 0, j * DH_],
                           sizes=[2, DH_ // 8, 8, 8],
                           strides=[8 * DK_, 8, DK_, 1])  # fmt: skip


@triton.jit
def gate_core(PW: tl.constexpr, GATE: tl.constexpr):
    """The attention output times sigmoid(gate): the gate projection's
    rounds from the array, o from memtile 3; on to the assemble memtile."""
    o = air.alloc([DQ_], tl.bfloat16, memory_space=air.L1)
    z = air.alloc([512], tl.bfloat16, memory_space=air.L1)
    og = air.alloc([DQ_], tl.bfloat16, memory_space=air.L1)
    r = tl.arange(0, 32)
    for _lyr in range(PW):
        # the gates first, as the array has them before the units finish
        for j in range(RG_Z_):
            air.ChannelGet("OutY", z, indices=[0, GATE], sizes=[512])
            for c in range(512 // 32):
                tl.store(og + j * 512 + c * 32 + r, sigmoid_bf(tl.load(z + c * 32 + r)))
        air.ChannelGet("OIn", o, sizes=[DQ_])
        for c in range(DQ_ // 32):
            tl.store(
                og + c * 32 + r, tl.load(o + c * 32 + r) * tl.load(og + c * 32 + r)
            )
        air.ChannelPut("ToAsm", og, offsets=[0], sizes=[DQ_])
