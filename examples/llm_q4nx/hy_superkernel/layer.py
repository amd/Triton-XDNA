# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The Hy-Memory decode's layers as one superkernel, on the dataflow of
mlir-air's decode (the Qwen3.6 tile map): a wave of layers a launch, every
core looping over the wave's layers.

  columns 0, 1, 6, 7  the Q4_K GEMV array (`mvm_core`): its weights through
                the column memtiles, x broadcast down each column, a round of
                512 rows gathered through those memtiles and the assemble
                memtile (2) behind the first core's packet header, which names
                the core the round is for
  (2, 2)        RMS: the layer's norms and residual adds; x stays here
                between a wave's layers
  (2, 3)        RoPE: q / k RMSNorm and RoPE; this token's k and v to the
                DDR cache at its position, q to the attention units
  memtiles 3, 4 the cache of KV heads 0-1 and 2-3 back in 16-key blocks
  columns 3, 4  four attention units, one KV head and its 8 query heads each:
                a qk core, its kv core one row up, a block's scores between
                them in an L1 buffer they share
  column 5      the router GEMV and the layer's bias (5, 3); the router (5, 4),
                which starts the transfers of the experts it picks itself;
                GLU and the experts' weighted sum plus the shared expert
                (5, 5)
"""

import triton
import triton.language as tl
from triton.language.extra import air

from gemma4_superkernel.kernels import residual, rms_norm

from .attention import kv_block, kv_fin, kv_ones, qk_block
from .geom import (
    TURNS_,
    G_EXP_,
    MLEN_,
    MROW_,
    BLOCK_,
    I_,
    N_LG_,
    NCB_H,
    NCB_H_,
    NRB_R_,
    RG_DN,
    RG_DN_,
    RG_GU,
    RG_GU_,
    RG_SDN,
    RG_SDN_,
    RG_SGU,
    RG_SGU_,
    SLICES_,
    TURNS,
    GLU,
    NCB_O,
    NCB_X,
    RG_KV,
    RG_O,
    RG_Q,
    RMS,
    ROPE,
    BLK_,
    BW_,
    D_,
    DK_,
    DQ_,
    DH_,
    EPS_,
    GLU_,
    HPM_,
    NCB_O_,
    NCB_X_,
    NKV_,
    NQ_,
    QH_,
    QKV_,
    RG_KV_,
    RG_O_,
    RG_Q_,
    RMS_,
    ROPE_,
    ROPE_W_,
    ROUND_,
    S_BLK_,
    SCALE_,
)
from .moe import (
    E,
    glu_expert_round,
    glu_shared_round,
    moe_acc_round,
    moe_out,
    router_keys,
    router_mvm,
    router_topk,
    router_zero,
)
from .rope import hy_rope
from .q4k import ones, q4k_block, q4k_flush, q4k_prep, q4k_shift_table, q4k_zero

# the array's phases (mlir-air attn_layer.py's): rounds a core, column
# blocks, consumer. k and v with q; o; the shared expert's gate/up, down;
# then each turn's 4 experts' gate/up, down
PH_RG = tl.constexpr((RG_KV + RG_Q, RG_O, RG_SGU, RG_SDN) + (RG_GU, RG_DN) * TURNS)
PH_NCB = tl.constexpr((NCB_X, NCB_O, NCB_X, NCB_H) + (NCB_X, NCB_H) * TURNS)
PH_DEST = tl.constexpr((ROPE, RMS, GLU, RMS) + (GLU, GLU) * TURNS)
# the x each core gets (mlir-air's): x for k, v and q; the attention output
# for o; the post-attention x for the shared gate/up, kept for each turn's
# gate/up; the shared GLU output for its down, then each turn's for its own.
# An x's phases: its first, then (after the shared down and each turn's but
# the last) that turn's gate/up on the kept x.
NXPH = tl.constexpr(4 + TURNS)
XPH_PH = tl.constexpr((0, 1, 2) + tuple(3 + 2 * t for t in range(TURNS + 1)))
XPH_N = tl.constexpr((1, 1, 1) + (2,) * TURNS + (1,))
XPH_KEEP = tl.constexpr((0, 0, 1) + (0,) * (TURNS + 1))
# rounds of the egress, blocks of each core
NRD = sum(PH_RG.value)
NBLK = sum(r * n for r, n in zip(PH_RG.value, PH_NCB.value))
NRD_ = tl.constexpr(NRD)
NBLK_ = tl.constexpr(NBLK)
# the dense blocks of a core: all but the experts'
NWD_ = tl.constexpr(NBLK - TURNS * (RG_GU * NCB_X + RG_DN * NCB_H))


@triton.jit
def round_in(dst, rnd):
    """A round of the array's rows (512) from rnd into dst: a core rerun in
    one dispatch chains its transfers in its BDs, so the rounds land in one
    buffer, and this copies them into place."""
    r = tl.arange(0, 32)
    for c in range(512 // 32):
        tl.store(dst + c * 32 + r, tl.load(rnd + c * 32 + r))


@triton.jit
def mvm_core(pos, CX0: tl.constexpr, PW: tl.constexpr):
    """A core of the GEMV array, array column CX0 + its herd column: its row
    block of each round of each phase (PH_*), on that phase's x (XPH_*). A row block
    is its column blocks against x in pairs, one weight buffer filling while
    the other is read; then on to the phase's consumer, after the header
    slot. One loop over the x's and their phases, so that the block's code
    is in the program once."""
    tx = CX0 + air.herd_id(0)
    ty = air.herd_id(1)
    x = air.alloc([DQ_], tl.bfloat16, memory_space=air.L1)
    w0 = air.alloc([BW_], tl.int16, memory_space=air.L1)
    w1 = air.alloc([BW_], tl.int16, memory_space=air.L1)
    acc = air.alloc([64], tl.float32, memory_space=air.L1)
    y = air.alloc([64], tl.bfloat16, memory_space=air.L1)
    t = air.alloc([32], tl.float32, memory_space=air.L1)
    p = air.alloc([64], tl.float32, memory_space=air.L1)
    # the phase's x as q4k_prep leaves it, every column block's; past DQ,
    # the post-attention x's, which each turn's gate/up uses again
    xqa = air.alloc([DQ_ + D_], tl.bfloat16, memory_space=air.L1)
    sxa = air.alloc([(DQ_ + D_) // 32], tl.float32, memory_space=air.L1)
    tab = air.alloc([256], tl.int16, memory_space=air.L1)
    r = tl.arange(0, 32)
    q4k_shift_table(tab)
    # 1.0 from a run-time int (pos >= 0): see q4k.ones
    one = ones((pos >= 0).to(tl.int32), 32)
    q4k_zero(acc)
    for _lyr in range(PW):
        for xph in range(NXPH):
            # every x the same width, so that the buffer's transfers are one in
            # the loop (the narrower x padded)
            air.ChannelGet("XB", x, indices=[tx, ty], offsets=[0], sizes=[DQ_])
            keep = air.table(XPH_KEEP, xph)
            for sub in range(air.table(XPH_N, xph)):
                # a turn's gate/up (sub 1) on the post-attention x as its
                # q4k_prep left it, kept past DQ, with no prep of its own
                again = tl.where(sub == 1, 1, 0)
                at = tl.where(keep + again > 0, DQ_, 0)
                xq = xqa + at
                sx = sxa + at // 32
                ph = air.table(XPH_PH, xph) + sub
                ncb = air.table(PH_NCB, ph)
                dest = air.table(PH_DEST, ph)
                # the blocks in pairs, a row block's ncb of them in turn (as
                # mlir-air's array: a pair may hold the end of one and the start
                # of the next); a row block on to the consumer after its last
                for k in range(air.table(PH_RG, ph) * ncb // 2):
                    cb = (2 * k) % ncb
                    air.ChannelGet("WL1", w0, indices=[tx, ty], sizes=[BW_])
                    # x's part of a block's product (q4k_prep), in the
                    # phase's first row block, for the ones after it too:
                    # made as the blocks come, not all before the first
                    for _ in range(tl.where((2 * k < ncb) & (again == 0), 1, 0)):
                        q4k_prep(x + cb * 256, xq + cb * 256, sx + cb * 8, tab)
                    q4k_block(xq + cb * 256, w0, acc, t, p, sx + cb * 8, one)
                    for _ in range(tl.where(cb == ncb - 1, 1, 0)):
                        q4k_flush(acc, y)
                        q4k_zero(acc)
                        air.ChannelPut(
                            "OutA",
                            y,
                            indices=[tx, ty],
                            offsets=[30],
                            sizes=[34],
                            dest=dest,
                        )
                    cb = (2 * k + 1) % ncb
                    air.ChannelGet("WL1", w1, indices=[tx, ty], sizes=[BW_])
                    for _ in range(tl.where((2 * k + 1 < ncb) & (again == 0), 1, 0)):
                        q4k_prep(x + cb * 256, xq + cb * 256, sx + cb * 8, tab)
                    q4k_block(xq + cb * 256, w1, acc, t, p, sx + cb * 8, one)
                    for _ in range(tl.where(cb == ncb - 1, 1, 0)):
                        q4k_flush(acc, y)
                        q4k_zero(acc)
                        air.ChannelPut(
                            "OutA",
                            y,
                            indices=[tx, ty],
                            offsets=[30],
                            sizes=[34],
                            dest=dest,
                        )


@triton.jit
def rms_core(pos, PW: tl.constexpr):
    """Each layer's norms and residual adds: x normed for the attention; o's
    rows added to x; that normed for the MoE block (to the array and the
    router); the shared expert's down rows on to the GLU core; the MoE
    output added, the layer's output to the host. x is the host's for a
    wave's first layer, then the layer before's output, kept here."""
    xin = air.alloc([D_], tl.bfloat16, memory_space=air.L1)
    # x, then the layer's output in its place (x is not read past h); the
    # buffer a transfer reads is fixed, so not a slot picked at run time
    x = air.alloc([D_], tl.bfloat16, memory_space=air.L1)
    w1 = air.alloc([D_], tl.bfloat16, memory_space=air.L1)
    w2 = air.alloc([D_], tl.bfloat16, memory_space=air.L1)
    xn = air.alloc([D_], tl.bfloat16, memory_space=air.L1)
    xn2 = air.alloc([D_], tl.bfloat16, memory_space=air.L1)
    mix = air.alloc([D_], tl.bfloat16, memory_space=air.L1)
    sdn = air.alloc([D_], tl.bfloat16, memory_space=air.L1)
    moe = air.alloc([D_], tl.bfloat16, memory_space=air.L1)
    h = air.alloc([D_], tl.bfloat16, memory_space=air.L1)
    sq = air.alloc([64], tl.float32, memory_space=air.L1)
    rnd = air.alloc([512], tl.bfloat16, memory_space=air.L1)
    r = tl.arange(0, 32)
    # 0 at run time (pos >= 0): x + z copies x in a loop opt keeps a loop (a
    # plain copy loop it makes a call to memcpy, a byte loop on the cores)
    z = tl.full([32], tl.where(pos >= 0, 0.0, 1.0), tl.bfloat16)
    for lyr in range(PW):
        air.ChannelGet("ToRms", xin, sizes=[D_])
        air.ChannelGet("ToRms", w1, sizes=[D_])
        air.ChannelGet("ToRms", w2, sizes=[D_])
        for _ in range(tl.where(lyr == 0, 1, 0)):
            for c in range(D_ // 32):
                tl.store(x + c * 32 + r, tl.load(xin + c * 32 + r) + z)
        rms_norm(xn, x, w1, sq, D_, EPS_)
        air.ChannelPut("XN", xn, offsets=[0], sizes=[D_])
        for j in range(RG_O_):
            air.ChannelGet("OutY", rnd, indices=[0, RMS_], sizes=[512])
            round_in(mix + j * 512, rnd)
        residual(h, x, mix, D_)
        rms_norm(xn2, h, w2, sq, D_, EPS_)
        air.ChannelPut("XN", xn2, offsets=[0], sizes=[D_])
        air.ChannelPut("XS", xn2, offsets=[0], sizes=[D_])
        for j in range(RG_SDN_):
            air.ChannelGet("OutY", rnd, indices=[0, RMS_], sizes=[512])
            round_in(sdn + j * 512, rnd)
        air.ChannelPut("XS", sdn, offsets=[0], sizes=[D_])
        air.ChannelGet("ToRms", moe, sizes=[D_])
        residual(x, h, moe, D_)
        air.ChannelPut("XS", x, offsets=[0], sizes=[D_])


@triton.jit
def layers(PW: tl.constexpr, k):
    """The layer loop's trip count of a core that shares L1 buffers with the
    router (whose loop's count is known only at run time): PW, but for
    PW = 1 PW at run time (k >= 0). A constant loop of one trip is folded
    away, and the shared buffers' locks with it, which hangs the cores."""
    if PW == 1:
        return tl.where(k >= 0, 1, 0)
    else:
        return PW


@triton.jit
def glu_core(scores, turn_go, pos, PW: tl.constexpr):
    """The shared expert's GLU, to the assemble memtile; each turn's 4
    experts' GLU, to the assemble memtile (the array's down x); then their
    down rows weighted by the router's scores into a float32 sum; the sum
    plus the shared expert's down rows to the RMS core. turn_go tells the
    router that turn 0's gate/up are in, so it may start turn 1's."""
    u = air.alloc([ROUND_], tl.bfloat16, memory_space=air.L1)
    g = air.alloc([ROUND_], tl.bfloat16, memory_space=air.L1)
    hsl = air.alloc([I_], tl.bfloat16, memory_space=air.L1)
    hh = air.alloc([4 * I_], tl.bfloat16, memory_space=air.L1)
    sdn = air.alloc([D_], tl.bfloat16, memory_space=air.L1)
    acc = air.alloc([D_], tl.float32, memory_space=air.L1)
    y = air.alloc([D_], tl.bfloat16, memory_space=air.L1)
    sc = air.alloc([16], tl.float32, memory_space=air.L1)
    one = ones((pos >= 0).to(tl.int32), 32)
    r = tl.arange(0, 32)
    for _lyr in range(layers(PW, pos)):
        for j in range(RG_SGU_):
            air.ChannelGet("OutY", u, indices=[0, GLU_], sizes=[ROUND_])
            glu_shared_round(hsl, u, j)
        air.ChannelPut("ToAsm", hsl, offsets=[0], sizes=[I_])
        for c in range(D_ // 32):
            tl.store(acc + c * 32 + r, tl.zeros([32], tl.float32))
        air.TokenAcquire("scores_full")
        tl.store(sc + tl.arange(0, 16), tl.load(scores + tl.arange(0, 16)))
        air.TokenRelease("scores_empty")
        for t in tl.static_range(2):
            for s_ in range(SLICES_):
                # every round lands in u: the up slice set aside first
                air.ChannelGet("OutY", u, indices=[0, GLU_], sizes=[ROUND_])
                for c in range(ROUND_ // 32):
                    tl.store(g + c * 32 + r, tl.load(u + c * 32 + r))
                air.ChannelGet("OutY", u, indices=[0, GLU_], sizes=[ROUND_])
                glu_expert_round(hh, g, u, s_)
            air.ChannelPut("ToAsm", hh, offsets=[0], sizes=[4 * I_])
            if t == 0:
                air.TokenAcquire("turn_go_empty")
                tl.store(turn_go + tl.arange(0, 16), tl.load(sc + tl.arange(0, 16)))
                air.TokenRelease("turn_go_full")
            for rg in range(RG_DN_):
                air.ChannelGet("OutY", u, indices=[0, GLU_], sizes=[ROUND_])
                moe_acc_round(acc, u, sc, t, rg, one)
        air.ChannelGet("ToGlu", sdn, sizes=[D_])
        moe_out(y, sdn, acc, D_)
        air.ChannelPut("GluY", y, offsets=[0], sizes=[D_])


@triton.jit
def logits_core(sel, wave, PW: tl.constexpr):
    """The router GEMV, each layer of the wave: x and the layer's bias block
    (bias and flag behind the logits) from memtile 5, x times the router's
    blocks (ABW, their only transfer: one BD) into
    float32 logits; their sigmoids and selection keys, the experts picked
    (moe.router_keys, router_topk) into sel, which the router core shares:
    [the experts' indices in WE (int bits) | their weights], 16 each."""
    x = air.alloc([D_], tl.bfloat16, memory_space=air.L1)
    bias = air.alloc([BLOCK_ // 2], tl.float32, memory_space=air.L1)
    blk = air.alloc([BLOCK_], tl.bfloat16, memory_space=air.L1)
    blk1 = air.alloc([BLOCK_], tl.bfloat16, memory_space=air.L1)
    lg = air.alloc([N_LG_], tl.float32, memory_space=air.L1)
    idx = air.alloc([16], tl.int32, memory_space=air.L1)
    sc = air.alloc([16], tl.float32, memory_space=air.L1)
    loc = air.alloc([32], tl.float32, memory_space=air.L1)
    ts = air.alloc([32], tl.float32, memory_space=air.L1)
    r = tl.arange(0, 16)
    for lyr in range(layers(PW, wave)):
        air.ChannelGet("ToAB", x, sizes=[D_])
        air.ChannelGet("ToAB", bias, sizes=[BLOCK_ // 2])
        for c in range((N_LG_ - 128) // 16):
            tl.store(lg + 128 + c * 16 + r, tl.load(bias + c * 16 + r))
        router_zero(lg)
        # the blocks in pairs, one buffer filling while the other is read
        # (no L1 ping-pong from AIR here)
        for rb in range(NRB_R_):
            for c2 in range(NCB_X_ // 2):
                air.ChannelGet("ABW", blk, sizes=[BLOCK_])
                router_mvm(blk, x, lg, rb, 2 * c2)
                air.ChannelGet("ABW", blk1, sizes=[BLOCK_])
                router_mvm(blk1, x, lg, rb, 2 * c2 + 1)
        router_keys(lg, ts, tl.where(wave >= 0, 7, 0))
        # the layer's experts in WE
        router_topk(lg, idx, sc, (wave * PW + lyr) * E)
        # sel in one transfer, handed over to the router core with its
        # (empty, full) counting tokens
        tl.store(loc + r, tl.load(idx + r).to(tl.float32, bitcast=True))
        tl.store(loc + 16 + r, tl.load(sc + r))
        r32 = tl.arange(0, 32)
        air.TokenAcquire("sel_empty")
        tl.store(sel + r32, tl.load(loc + r32))
        air.TokenRelease("sel_full")


@triton.jit
def router_core(WE, WD, sel, scores, turn_go, wave, PW: tl.constexpr):
    """The weights of the array, each layer of the wave, as transfers started
    here: the layer's dense blocks; then, from the router GEMV core's picks
    (sel), each turn's 4 experts, expert i of the turn on array column i,
    its gate/up and down blocks in one; the picks' weights on to the GLU
    core. One core starts them all, so that each column's blocks come in
    order."""
    idx = air.alloc([16], tl.int32, memory_space=air.L1)
    go = air.alloc([16], tl.float32, memory_space=air.L1)
    row = air.alloc([16], tl.int32, memory_space=air.L1)
    loc = air.alloc([32], tl.float32, memory_space=air.L1)
    r = tl.arange(0, 16)
    # a trip count known only at run time: AIR's L1 ping-pong would double
    # this loop, whose transfers do not fit in program memory twice
    for lyr in range(tl.where(wave >= 0, PW, 0)):
        # the layer's dense blocks at an offset read back from L1: AIR moves
        # a transfer whose offset the host can compute to the host, which
        # would start every layer's ahead of the experts on the same channels
        tl.store(row + r, tl.full([16], (wave * PW + lyr) * 4, tl.int32))
        at = tl.load(row)
        for i in tl.static_range(4):
            for hh in tl.static_range(2):
                air.ChannelPut(
                    "WEx",
                    WD,
                    indices=[i, hh],
                    offsets=[at + i, 0, 2 * hh, 0],
                    sizes=[1, NWD_, 2, BW_],
                    strides=[NWD_ * 4 * BW_, 4 * BW_, BW_, 1],
                )
        # each shared buffer in one transfer a layer (see logits_core)
        r32 = tl.arange(0, 32)
        air.TokenAcquire("sel_full")
        tl.store(loc + r32, tl.load(sel + r32))
        air.TokenRelease("sel_empty")
        tl.store(idx + r, tl.load(loc + r).to(tl.int32, bitcast=True))
        air.TokenAcquire("scores_empty")
        tl.store(scores + r, tl.load(loc + 16 + r))
        air.TokenRelease("scores_full")
        # each turn's transfers their own (none started again before the
        # next layer); turn 1's once the GLU core has turn 0's gate/up, as
        # mlir-air's router: one read of turn_go a layer, at the layer
        # loop's level, as the GLU core's one write
        for t in tl.static_range(2):
            if t == 1:
                air.TokenAcquire("turn_go_full")
                tl.store(go + r, tl.load(turn_go + r))
                air.TokenRelease("turn_go_empty")
            for i in tl.static_range(4):
                e = tl.load(idx + 4 * t + i)
                for hh in tl.static_range(2):
                    air.ChannelPut(
                        "WEx",
                        WE,
                        indices=[i, hh],
                        offsets=[e, 0, 2 * hh, 0],
                        sizes=[1, G_EXP_, 2, BW_],
                        strides=[G_EXP_ * 4 * BW_, 4 * BW_, BW_, 1],
                    )


@triton.jit
def rope_core(PW: tl.constexpr):
    """q, k and v from the array's rounds: k and v first, into [q | k | v];
    q/k normed and rotated (rope.hy_rope); k and v to the cache, q
    to every unit's kv core, [DH / 8][head][8], the DMA laying it out."""
    qkv = air.alloc([QKV_], tl.bfloat16, memory_space=air.L1)
    rw = air.alloc([ROPE_W_], tl.bfloat16, memory_space=air.L1)
    q = air.alloc([DQ_], tl.bfloat16, memory_space=air.L1)
    k = air.alloc([DK_], tl.bfloat16, memory_space=air.L1)
    v = air.alloc([DK_], tl.bfloat16, memory_space=air.L1)
    sq = air.alloc([64], tl.float32, memory_space=air.L1)
    rnd = air.alloc([512], tl.bfloat16, memory_space=air.L1)
    for _lyr in range(PW):
        air.ChannelGet("RwIn", rw, sizes=[ROPE_W_])
        for j in range(RG_KV_):
            air.ChannelGet("OutY", rnd, indices=[0, ROPE_], sizes=[512])
            round_in(qkv + (RG_Q_ + j) * 512, rnd)
        for j in range(RG_Q_):
            air.ChannelGet("OutY", rnd, indices=[0, ROPE_], sizes=[512])
            round_in(qkv + j * 512, rnd)
        hy_rope(q, k, v, qkv, rw, sq, NQ_, NKV_, DH_, EPS_)
        # q first, as mlir-air's: the units start on it while k and v go to
        # the cache
        air.ChannelPut(
            "QBc",
            q,
            indices=[0],
            offsets=[0, 0, 0],
            sizes=[DH_ // 8, NQ_, 8],
            strides=[8, DH_, 1],
        )
        air.ChannelPut("KOut", k, offsets=[0], sizes=[DK_])
        air.ChannelPut("VOut", v, offsets=[0], sizes=[DK_])


@triton.jit
def qk_core(pos, CU: tl.constexpr, PW: tl.constexpr, NB: tl.constexpr):
    """Unit CU's scores, a 16-key block at a time (all NB of the cache's,
    keys past the token at pos masked), to its kv core by channel; its
    heads of q from the RoPE core's broadcast."""
    qf = air.alloc([DQ_], tl.bfloat16, memory_space=air.L1)
    q = air.alloc([QH_ * DH_], tl.bfloat16, memory_space=air.L1)
    kb = air.alloc([BLK_], tl.bfloat16, memory_space=air.L1)
    mst = air.alloc([64], tl.float32, memory_space=air.L1)
    acc = air.alloc([32], tl.float32, memory_space=air.L1)
    tmp = air.alloc([64], tl.float32, memory_space=air.L1)
    sb = air.alloc([64], tl.float32, memory_space=air.L1)
    mb = air.alloc([64], tl.float32, memory_space=air.L1)
    # a block's scores, sent to the kv core
    sl = air.alloc([S_BLK_], tl.bfloat16, memory_space=air.L1)
    r = tl.arange(0, 64)
    for _lyr in range(PW):
        tl.store(mst + r, tl.full([64], -1.0e4, tl.float32))
        air.ChannelGet("QBc", qf, indices=[CU], sizes=[DQ_])
        # q [DH / 8][32 heads][8] -> this unit's heads, [DH / 8][8][8]
        for c in range(DH_ // 8):
            tl.store(q + c * 64 + r, tl.load(qf + c * NQ_ * 8 + CU * 64 + r))
        L = pos + 1
        # every block of the cache (as the memtiles send them), the keys
        # from L masked; a bound known only at run time, so that the block's
        # code is in the program once. A block wholly past the token is
        # received but not computed (as mlir-air's attn_qk_blk returns on
        # it): its scores go unread
        for b in range(tl.where(pos >= 0, NB, 0)):
            air.ChannelGet("KCu", kb, indices=[CU], sizes=[BLK_])
            for _ in range(tl.where(b * 16 < L, 1, 0)):
                qk_block(q, kb, mst, sl, acc, tmp, sb, mb, b, L, SCALE_)
            # the block's scores to the kv core by DMA (a copy between the
            # cores' L1 buffers would be a scalar loop on each core)
            air.ChannelPut("SCu", sl, indices=[CU], sizes=[S_BLK_])


@triton.jit
def kv_core(pos, CU: tl.constexpr, PW: tl.constexpr, NB: tl.constexpr):
    """Unit CU's attention output: the blocks' sums from the qk core's
    scores and the values; y / l to the output memtile."""
    vb = air.alloc([BLK_], tl.bfloat16, memory_space=air.L1)
    yb = air.alloc([QH_ * DH_], tl.float32, memory_space=air.L1)
    lst = air.alloc([64], tl.float32, memory_space=air.L1)
    ct = air.alloc([64], tl.float32, memory_space=air.L1)
    o = air.alloc([QH_ * DH_], tl.bfloat16, memory_space=air.L1)
    sl = air.alloc([S_BLK_], tl.bfloat16, memory_space=air.L1)
    one = air.alloc([192], tl.float32, memory_space=air.L1)
    kv_ones(one)
    for _lyr in range(PW):
        r = tl.arange(0, 64)
        for c in range(QH_ * DH_ // 64):
            tl.store(yb + c * 64 + r, tl.zeros([64], tl.float32))
        tl.store(lst + r, tl.zeros([64], tl.float32))
        L = pos + 1
        # every block of the cache (as the memtiles send them), the keys
        # from L masked; a bound known only at run time, so that the block's
        # code is in the program once. A block wholly past the token adds
        # nothing (its keys all masked) and is not computed
        for b in range(tl.where(pos >= 0, NB, 0)):
            air.ChannelGet("VCu", vb, indices=[CU], sizes=[BLK_])
            air.ChannelGet("SCu", sl, indices=[CU], sizes=[S_BLK_])
            for _ in range(tl.where(b * 16 < L, 1, 0)):
                kv_block(vb, sl, yb, lst, ct, one)
        kv_fin(o, yb, lst, ct)
        air.ChannelPut("OCu", o, indices=[CU], offsets=[0], sizes=[QH_ * DH_])


@triton.jit
def feed(NBLK: tl.constexpr):
    """The column memtiles: NBLK blocks a core, one L2 buffer each; a
    column's shim channel h carries the blocks of its rows 2h and 2h + 1."""
    for i in tl.static_range(4):
        lw0 = air.alloc(
            [BW_], tl.int16, memory_space=air.L2, memtile_col=i + (i // 2) * 4
        )
        lw1 = air.alloc(
            [BW_], tl.int16, memory_space=air.L2, memtile_col=i + (i // 2) * 4
        )
        lw2 = air.alloc(
            [BW_], tl.int16, memory_space=air.L2, memtile_col=i + (i // 2) * 4
        )
        lw3 = air.alloc(
            [BW_], tl.int16, memory_space=air.L2, memtile_col=i + (i // 2) * 4
        )
        for b in range(NBLK):
            air.ChannelGet("WEx", lw0, indices=[i, 0], offsets=[0], sizes=[BW_])
            air.ChannelGet("WEx", lw1, indices=[i, 0], offsets=[0], sizes=[BW_])
            air.ChannelGet("WEx", lw2, indices=[i, 1], offsets=[0], sizes=[BW_])
            air.ChannelGet("WEx", lw3, indices=[i, 1], offsets=[0], sizes=[BW_])
            air.ChannelPut("WL1", lw0, indices=[i, 0], offsets=[0], sizes=[BW_])
            air.ChannelPut("WL1", lw1, indices=[i, 1], offsets=[0], sizes=[BW_])
            air.ChannelPut("WL1", lw2, indices=[i, 2], offsets=[0], sizes=[BW_])
            air.ChannelPut("WL1", lw3, indices=[i, 3], offsets=[0], sizes=[BW_])


@triton.jit
def gather(NRD: tl.constexpr):
    """NRD rounds through the column memtiles and the assemble memtile (2)
    to the egress; only the first piece of a gather carries its header."""
    for rd in range(NRD):
        for i in tl.static_range(4):
            g = air.alloc(
                [2 + 128],
                tl.bfloat16,
                memory_space=air.L2,
                memtile_col=i + (i // 2) * 4,
            )
            air.ChannelGet("OutA", g, indices=[i, 0], offsets=[0], sizes=[34])
            for r in tl.static_range(1, 4):
                air.ChannelGet(
                    "OutA", g, indices=[i, r], offsets=[2 + r * 32], sizes=[32]
                )
            air.ChannelPut("ToMain", g, indices=[i], offsets=[0], sizes=[130])
        m = air.alloc([2 + 512], tl.bfloat16, memory_space=air.L2, memtile_col=2)
        air.ChannelGet("ToMain", m, indices=[0], offsets=[0], sizes=[130])
        for i in tl.static_range(1, 4):
            air.ChannelGet("ToMain", m, indices=[i], offsets=[2 + i * 128], sizes=[128])
        air.ChannelPut("OutY", m, indices=[0, 0], offsets=[0], sizes=[514])


@triton.jit
def kv_stream(NB: tl.constexpr):
    """Memtiles 3 and 4: the cache's 16-key blocks of their two KV heads, K
    to each unit's qk core [DH / 8][key][8], V to its kv core [key half][DH /
    8][8 keys][8]."""
    for c in tl.static_range(2):
        km = air.alloc([16 * HPM_], tl.bfloat16, memory_space=air.L2, memtile_col=3 + c)
        vm = air.alloc([16 * HPM_], tl.bfloat16, memory_space=air.L2, memtile_col=3 + c)
        for b in range(NB):
            air.ChannelGet("KRd", km, indices=[c], offsets=[0], sizes=[16 * HPM_])
            air.ChannelGet("VRd", vm, indices=[c], offsets=[0], sizes=[16 * HPM_])
            for j in tl.static_range(2):
                air.ChannelPut(
                    "KCu",
                    km,
                    indices=[2 * c + j],
                    offsets=[0, 0, j * DH_],
                    sizes=[DH_ // 8, 16, 8],
                    strides=[8, HPM_, 1],
                )
                air.ChannelPut(
                    "VCu",
                    vm,
                    indices=[2 * c + j],
                    offsets=[0, 0, 0, j * DH_],
                    sizes=[2, DH_ // 8, 8, 8],
                    strides=[8 * HPM_, 8, HPM_, 1],
                )


@triton.jit(do_not_specialize=["pos"])
def decode(
    WE,
    X,
    WD,
    M,
    RW,
    KV,
    pos,
    NW: tl.constexpr,
    PW: tl.constexpr,
    KVROWS: tl.constexpr,
    S: tl.constexpr,
    SM: tl.constexpr,
):
    """NW * PW decode layers, NW waves of PW, at the token's position pos
    (mlir-air's Hy-Memory decode's arguments, int16 words where its are Q4_K
    bytes, the blocks packed by q4k.pack_block); layer l's at [l]:

    WE       the experts' blocks [layer * E + expert][G_EXP][4][block]: gate
             and up interleaved [row group][column block], then down
    X        [NW + 1][PW][D]: the first layer's x at [0][PW - 1]; layer
             w * PW + j's output at [w + 1][j]
    WD       the dense blocks [layer][column][group][4][block]: k and v, q,
             o, the shared expert's gate/up and down
    M        [layer][MROW] (bf16): see geom.MROW
    RW       [layer][3 DH]: RoPE's weights at pos, [cos | sin | q_norm |
             k_norm]
    KV       the cache [layer][K, V][KVROWS][KV head][DH]: this token's k and
             v go in at row pos, the earlier rows' are there
    S, SM    the cores' and the attention cores' schedules
    """
    air.backend(
        use_lock_race_condition_fix_v2=True,
        merge_contiguous_feeds=False,
        stack_size=8192,
        opt_args=["-disable-loop-idiom-memcpy"],
        # the router core starts its expert transfers: AIR counts them
        unroll_feed_loops=False,
    )
    air.Channel("MIn")
    air.Channel("ToRms")
    air.Channel("XN")
    air.Channel("XS")
    air.Channel("ToAB")
    air.Channel("ABW")
    air.Channel("Out")
    air.Channel("ToGlu")
    air.Channel("GluY")
    air.Channel("ToAsm", channel_type="npu_dma_packet")
    air.Channel("RwIn")
    air.Channel("QBc", size=[1], broadcast_shape=[4])
    air.Channel("KOut", channel_type="npu_dma_packet")
    air.Channel("VOut", channel_type="npu_dma_packet")
    air.Channel("KRd", size=[2])
    air.Channel("VRd", size=[2])
    air.Channel("KCu", size=[4])
    air.Channel("VCu", size=[4])
    air.Channel("OCu", size=[4])
    air.Channel("SCu", size=[4])
    air.Channel("WEx", size=[4, 2])
    air.Channel("WL1", size=[4, 4])
    air.Channel("XB", size=[4, 1], broadcast_shape=[4, 4])
    air.Channel("OutA", size=[4, 4], channel_type="npu_dma_packet")
    air.Channel("ToMain", size=[4], channel_type="npu_dma_packet")
    air.Channel(
        "OutY",
        size=[1, 1],
        broadcast_shape=[1, 3],
        channel_type="npu_dma_packet",
        tile_dma_channel=1,
    )
    NB: tl.constexpr = KVROWS // 16
    for wave in range(NW):
        # memtile 5: the RMS core's inputs and the MoE output; its normed x
        # to the router GEMV, the shared expert's down rows to the GLU core,
        # the layer's output to the host
        m5 = air.alloc([D_], tl.bfloat16, memory_space=air.L2, memtile_col=5)
        n15 = air.alloc([D_], tl.bfloat16, memory_space=air.L2, memtile_col=5)
        n25 = air.alloc([D_], tl.bfloat16, memory_space=air.L2, memtile_col=5)
        moe5 = air.alloc([D_], tl.bfloat16, memory_space=air.L2, memtile_col=5)
        x25 = air.alloc([D_], tl.bfloat16, memory_space=air.L2, memtile_col=5)
        sd5 = air.alloc([D_], tl.bfloat16, memory_space=air.L2, memtile_col=5)
        y5 = air.alloc([D_], tl.bfloat16, memory_space=air.L2, memtile_col=5)
        bb5 = air.alloc([BLOCK_ // 2], tl.float32, memory_space=air.L2, memtile_col=5)
        for _lyr in range(PW):
            air.ChannelGet("MIn", m5, offsets=[0], sizes=[D_])
            air.ChannelPut("ToRms", m5, offsets=[0], sizes=[D_])
            air.ChannelGet("MIn", n15, offsets=[0], sizes=[D_])
            air.ChannelPut("ToRms", n15, offsets=[0], sizes=[D_])
            air.ChannelGet("MIn", n25, offsets=[0], sizes=[D_])
            air.ChannelPut("ToRms", n25, offsets=[0], sizes=[D_])
            air.ChannelGet("XS", x25, offsets=[0], sizes=[D_])
            air.ChannelGet("XS", sd5, offsets=[0], sizes=[D_])
            air.ChannelGet("XS", y5, offsets=[0], sizes=[D_])
            air.ChannelGet("GluY", moe5, offsets=[0], sizes=[D_])
            air.ChannelPut("ToRms", moe5, offsets=[0], sizes=[D_])
            air.ChannelGet("MIn", bb5, offsets=[0], sizes=[BLOCK_ // 2])
            air.ChannelPut("ToAB", x25, offsets=[0], sizes=[D_])
            air.ChannelPut("ToAB", bb5, offsets=[0], sizes=[BLOCK_ // 2])
            air.ChannelPut("ToGlu", sd5, offsets=[0], sizes=[D_])
            air.ChannelPut("Out", y5, offsets=[0], sizes=[D_])
        # the units' outputs, in head order, on to the assemble memtile
        om = air.alloc([DQ_], tl.bfloat16, memory_space=air.L2, memtile_col=3)
        for _lyr in range(PW):
            for u in tl.static_range(4):
                air.ChannelGet(
                    "OCu",
                    om,
                    indices=[u],
                    offsets=[0, 0, u * QH_ * DH_],
                    sizes=[DH_ // 8, QH_, 8],
                    strides=[8, DH_, 1],
                )
            air.ChannelPut("ToAsm", om, offsets=[0], sizes=[DQ_])
        # the assemble memtile: the normed x (k, v, q), the attention output
        # (o), the post-attention normed x (the shared expert and each
        # turn's gate/up), the shared expert's GLU output and each turn's
        # (its column's expert's), each x down every column, DQ wide (see
        # mvm_core)
        xa = air.alloc([DQ_], tl.bfloat16, memory_space=air.L2, memtile_col=2)
        x2 = air.alloc([DQ_], tl.bfloat16, memory_space=air.L2, memtile_col=2)
        gyl = air.alloc([DQ_], tl.bfloat16, memory_space=air.L2, memtile_col=2)
        hs = air.alloc([DQ_], tl.bfloat16, memory_space=air.L2, memtile_col=2)
        hx0 = air.alloc([3 * I_ + DQ_], tl.bfloat16, memory_space=air.L2, memtile_col=2)
        hx1 = air.alloc([3 * I_ + DQ_], tl.bfloat16, memory_space=air.L2, memtile_col=2)
        for _lyr in range(PW):
            air.ChannelGet("XN", xa, offsets=[0], sizes=[D_])
            air.ChannelGet("XN", x2, offsets=[0], sizes=[D_])
            air.ChannelGet("ToAsm", gyl, offsets=[0], sizes=[DQ_])
            air.ChannelGet("ToAsm", hs, offsets=[0], sizes=[I_])
            air.ChannelGet("ToAsm", hx0, offsets=[0], sizes=[4 * I_])
            air.ChannelGet("ToAsm", hx1, offsets=[0], sizes=[4 * I_])
            for i in tl.static_range(4):
                air.ChannelPut("XB", xa, indices=[i, 0], offsets=[0], sizes=[DQ_])
                air.ChannelPut("XB", gyl, indices=[i, 0], offsets=[0], sizes=[DQ_])
                air.ChannelPut("XB", x2, indices=[i, 0], offsets=[0], sizes=[DQ_])
                air.ChannelPut("XB", hs, indices=[i, 0], offsets=[0], sizes=[DQ_])
                air.ChannelPut("XB", hx0, indices=[i, 0], offsets=[i * I_], sizes=[DQ_])
                air.ChannelPut("XB", hx1, indices=[i, 0], offsets=[i * I_], sizes=[DQ_])
        kv_stream(PW * NB)
        feed(PW * NBLK_)
        air.herd(mvm_core, (pos, 0, PW), (2, 4), S, name="mvm0", at=(0, 2))
        air.herd(mvm_core, (pos, 2, PW), (2, 4), S, name="mvm2", at=(6, 2))
        # after the array: segment code before a herd is what it waits for
        gather(PW * NRD_)
        air.herd(rms_core, (pos, PW), 1, S, name="rms", at=(2, 2))
        air.herd(rope_core, (PW,), 1, S, name="rope", at=(2, 3))
        # the attention units: unit c's qk core (q from the broadcast), its
        # kv core one row up (a block's scores by channel SCu)
        air.herd(qk_core, (pos, 0, PW, NB), 1, SM, name="qk0", at=(3, 2))
        air.herd(kv_core, (pos, 0, PW, NB), 1, SM, name="kv0", at=(3, 3))
        air.herd(qk_core, (pos, 1, PW, NB), 1, SM, name="qk1", at=(3, 4))
        air.herd(kv_core, (pos, 1, PW, NB), 1, SM, name="kv1", at=(3, 5))
        air.herd(qk_core, (pos, 2, PW, NB), 1, SM, name="qk2", at=(4, 2))
        air.herd(kv_core, (pos, 2, PW, NB), 1, SM, name="kv2", at=(4, 3))
        air.herd(qk_core, (pos, 3, PW, NB), 1, SM, name="qk3", at=(4, 4))
        air.herd(kv_core, (pos, 3, PW, NB), 1, SM, name="kv3", at=(4, 5))
        # column 5: the router GEMV and the router share the picks, the
        # router and the GLU core the scores and the turn's go
        sel = air.alloc([32], tl.float32, memory_space=air.L1)
        scores = air.alloc([16], tl.float32, memory_space=air.L1)
        turn_go = air.alloc([16], tl.float32, memory_space=air.L1)
        # each handed over with an (empty, full) pair of counting tokens:
        # the writer takes empty and gives full, the reader the reverse
        air.CountingToken("sel_empty", sel, init=1)
        air.CountingToken("sel_full", sel)
        air.CountingToken("scores_empty", scores, init=1)
        air.CountingToken("scores_full", scores)
        air.CountingToken("turn_go_empty", turn_go, init=1)
        air.CountingToken("turn_go_full", turn_go)
        air.herd(logits_core, (sel, wave, PW), 1, S, name="logits", at=(5, 3))
        air.herd(
            router_core,
            (WE, WD, sel, scores, turn_go, wave, PW),
            1,
            S,
            name="router",
            at=(5, 4),
        )
        air.herd(glu_core, (scores, turn_go, pos, PW), 1, S, name="glu", at=(5, 5))
        # host, each layer: the RMS core's inputs (the x slot of M but for
        # the wave's first layer), RoPE's weights, the router's weights (the
        # router core starts the array's); this token's k and v into the
        # cache, then each memtile's KV heads of the cache back; the layer's
        # output
        for j in tl.static_range(PW):
            lyr = wave * PW + j
            # the RMS core's x (the host's, or M's x slot), norms and the
            # bias block, M's in one transfer (memtile 5 takes them apart)
            if j == 0:
                air.ChannelPut(
                    "MIn", X, offsets=[(wave * PW + PW - 1) * D_], sizes=[D_]
                )
                air.ChannelPut(
                    "MIn", M, offsets=[lyr * MROW_ + D_], sizes=[2 * D_ + BLOCK_]
                )
            else:
                air.ChannelPut("MIn", M, offsets=[lyr * MROW_], sizes=[3 * D_ + BLOCK_])
            air.ChannelPut(
                "ABW",
                M,
                offsets=[lyr * MROW_ + 3 * D_ + BLOCK_],
                sizes=[MLEN_ - BLOCK_],
            )
            air.ChannelPut("RwIn", RW, offsets=[lyr * ROPE_W_], sizes=[ROPE_W_])
            air.ChannelGet("Out", X, offsets=[((wave + 1) * PW + j) * D_], sizes=[D_])
            kv0 = lyr * 2 * KVROWS
            # [layer's k or v][row][DK]: pos only in its own dimension, so
            # that a full ELF takes it from one scratchpad parameter
            air.ChannelGet(
                "KOut",
                KV,
                offsets=[lyr * 2, pos, 0],
                sizes=[1, 1, DK_],
                strides=[KVROWS * DK_, DK_, 1],
            )
            air.ChannelGet(
                "VOut",
                KV,
                offsets=[lyr * 2 + 1, pos, 0],
                sizes=[1, 1, DK_],
                strides=[KVROWS * DK_, DK_, 1],
            )
            for c in tl.static_range(2):
                air.ChannelPut(
                    "KRd",
                    KV,
                    indices=[c],
                    offsets=[kv0, c * HPM_],
                    sizes=[KVROWS, HPM_],
                    strides=[DK_, 1],
                )
                air.ChannelPut(
                    "VRd",
                    KV,
                    indices=[c],
                    offsets=[kv0 + KVROWS, c * HPM_],
                    sizes=[KVROWS, HPM_],
                    strides=[DK_, 1],
                )
