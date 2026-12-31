# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The Qwen4 decode's Gated DeltaNet layer on mlir-air's schedule
(qwen4_35b_a3b_q4nx_decode.py build_module), its cores and memtiles as
Triton superkernel pieces:

  memtile 5     the HC core's records (the input streams, each layer's
                mixers'); each layer's output streams back to the host
  HC (2, 2)     each mixer (hc_attn, then with MOE hc_ffn and the shared
                gate's logit), then the sublayer's output rounds combined
                into the streams (with MOE after the second mixer the shared
                expert's down rounds, then the routed experts')
  memtile 2     assembles per mixer xn twice, the SiLU, x for the array, for
                the alpha / beta (and router) core and (MOE) the shared
                gate's logit; the gated output for the o projection; (MOE)
                the shared expert's and each turn's GLU outputs
  GEMV array    array.py, the phases a `program`
  ab (5, 3)     alpha / beta, into an L1 buffer it shares with the conv core
                (MOE: the second mixer's x, which it drops)
  conv (5, 2)   the causal conv and L2 norms, each value head's inputs on to
                the recurrence column
  memtile 4     the state, head by head, out to the column and back
  step (4, 2..5) the recurrence, a 32-value chunk each, outputs relayed down
                the column through shared L1
  memtile 3     the DeltaNet norm weight and the column's output to the gate
  gate (2, 4)   the DeltaNet norm and the sigmoid gate, back to memtile 2
  router (5, 4) (MOE) every weight unit of the array, as transfers it starts:
                the layer's dense units (row lbase + j of WD), the router
                logits from the array, the top 8, each turn's 4 experts
                (row ebase + 256 j + e of WE); the scores to the GLU core
  GLU (5, 5)    (MOE) the shared expert's GLU and gate, each turn's experts'
                GLU with their scores, to memtile 2
  qkv (2, 3)    (an attention layer) its k, v, q rounds out to the host
  idx (2, 5)    its indexer projections out to the host
  issuer (3, 2), receiver (3, 3)  read the host's answer (CMD, then OB)
                and pass the attention's output on to memtile 3

The array's consumers (OutY's broadcast index): CONV, GATE, HCC, GLU,
ROUTER, ROPE (the qkv core), IDX. Channels: `channels(MOE, ATT)`."""

import triton
import triton.language as tl
from triton.language.extra import air

from hy_superkernel.q4k import ones

from . import gdn, moe
from .array import DQ_, UNIT_
from .hc import (
    PCH_,
    hc_combine,
    hc_combine_experts,
    hc_down_acc,
    hc_inject,
    hc_load,
    hc_mix,
    hc_norm,
    hc_sgate,
    ple_step,
)

D_, HC_, REC_, R_, HD_, NV_, SLOT_, QKV_, NCH_ = (
    tl.constexpr(v) for v in (2048, 4, 2560, 4, 128, 32, 160, 8192, 64)
)
I_, E_, TURNS_, NCOL_ = (tl.constexpr(v) for v in (512, 256, 2, 4))
# a mixer's records: norms, mix rounds' norms, the shared gate's weight, inject
N_MIX_ = tl.constexpr(4 + 4 + 1 + 16)
N_PLE_ = tl.constexpr(4 + 4 * PCH_)  # the n-gram block's records: the gates, the chunks
MPR_ = tl.constexpr(4)  # mix rounds a record
G_DENSE_ = tl.constexpr(704)  # a layer's dense units a core (decode.G_DENSE)
# an attention layer reads N_SKIP_ dense units fewer (a GDN layer's q k v rows
# past the attention's k v q and indexer's): its own laid out last
N_SKIP_ = tl.constexpr(32)
DK_ = tl.constexpr(512)  # the attention's k (v) width
RG_KV_, RG_Q_ = tl.constexpr(2), tl.constexpr(8)  # its k v and q rounds
G_EXP_ = tl.constexpr(96)  # an expert's units a core (decode.G_EXP)
MISC_LEN_ = tl.constexpr(
    139392
)  # the misc row: DeltaNet norm, [A, dt], alpha / beta weights
AB_N_ = tl.constexpr(MISC_LEN_ - 128)
CONV, GATE, HCC, GLU, ROUTER, ROPE, IDX = (tl.constexpr(v) for v in range(7))
PM_ = tl.constexpr(64)  # the issuer / receiver's read loops' bound (64^3 reads)
RG_SGU_, RG_GU_, RG_DN_ = tl.constexpr(2), tl.constexpr(8), tl.constexpr(16)


@triton.jit
def channels(MOE: tl.constexpr, ATT: tl.constexpr):
    """The layer's channels; OutY's consumers CONV .. HCC, with MOE GLU and
    ROUTER too, with ATT (an attention layer in the wave) ROPE and IDX."""
    air.Channel("MIn")
    air.Channel("ToHc")
    air.Channel("XN")
    air.Channel("XS")
    air.Channel("ToAB")
    air.Channel("ABW")
    air.Channel("Out")
    if MOE:
        air.Channel("ToGlu")
    air.Channel("ToAsm", channel_type="npu_dma_packet")
    air.Channel("CWIn")
    air.Channel("CWOut")
    air.Channel("KVQ", size=[1], broadcast_shape=[4])
    air.Channel("SIn", size=[4])
    air.Channel("SOut", size=[4])
    air.Channel("SL3")
    air.Channel("SL3Out")
    air.Channel("SL3B")
    air.Channel("SL3OutB")
    air.Channel("MDn")
    air.Channel("OIn")
    air.Channel("OG", channel_type="npu_dma_packet")
    air.Channel("WEx", size=[4, 2])
    air.Channel("WL1", size=[4, 4])
    air.Channel("XB", size=[1, 1], broadcast_shape=[4, 4])
    air.Channel("OutA", size=[4, 4], channel_type="npu_dma_packet")
    air.Channel("ToMain", size=[4], channel_type="npu_dma_packet")
    if ATT:
        air.Channel("AttOut")
        air.Channel("RawOut")
        air.Channel("Poll")
        air.Channel("OBIn")
    air.Channel(
        "OutY",
        size=[1, 1],
        broadcast_shape=[1, 3 + 2 * MOE + 2 * ATT],
        channel_type="npu_dma_packet",
    )


@triton.jit
def _rt(k1, n: tl.constexpr):
    """n as a loop bound known only at run time (k1 the host's 1): Peano
    unrolls a short constant loop, its body's code n times over."""
    return tl.where(k1 > 0, n, 0)


@triton.jit
def hc_core(k1, NL: tl.constexpr, MOE: tl.constexpr, PLE: tl.constexpr = 0):
    """The mixers and the combines, every layer; the streams stay here, each
    layer's go back through memtile 5. With PLE, the n-gram block (its
    N_PLE records from memtile 5, hc.ple_step) before layer 1's mixers, as
    the decode's: layer PLE_J = 1 of a wave."""
    res = air.alloc([HC_ * D_ + 32], tl.float32, memory_space=air.L1)
    rec = air.alloc([REC_], tl.float32, memory_space=air.L1)
    u = air.alloc([512], tl.bfloat16, memory_space=air.L1)
    ob = air.alloc([DQ_], tl.bfloat16, memory_space=air.L1)
    st = air.alloc([32], tl.float32, memory_space=air.L1)
    lo = air.alloc([256], tl.float32, memory_space=air.L1)
    sq = air.alloc([32], tl.float32, memory_space=air.L1)
    sc = air.alloc([64], tl.float32, memory_space=air.L1)
    fs = air.alloc([64], tl.float32, memory_space=air.L1)
    one = ones(k1, 32)
    for s in range(HC_):
        air.ChannelGet("ToHc", rec, sizes=[REC_])
        hc_load(res, rec, s)
    for _lyr in range(NL):
        if PLE:
            # (_lyr (2 - _lyr) trips: one at layer 1, else none, as the
            # decode's loops)
            for _a in range(_lyr):
                for _b in range(2 - _lyr):
                    for i in range(N_PLE_):
                        air.ChannelGet("ToHc", rec, sizes=[REC_])
                        ple_step(res, rec, st, sq, sc, i, one, k1)
        # one copy of the mixer's code (program memory): with MOE the second
        # mixer is the loop's second trip, the routed experts' rounds a loop
        # of m times their count
        for m in range(_rt(k1, 1 + MOE)):
            for pp in range(_rt(k1, HC_ // 2)):
                for q in range(_rt(k1, 2)):
                    air.ChannelGet("ToHc", rec, sizes=[REC_])
                    hc_norm(ob, res, rec, st, sq, pp * 2 + q, one, k1)
                air.ChannelPut("XN", ob, sizes=[DQ_])
            for s in range(_rt(k1, HC_ // 2)):
                air.ChannelGet("OutY", u, indices=[0, HCC], sizes=[512])
                hc_down_acc(ob, u, lo, s, sq, one, k1)
            air.ChannelPut("XN", ob, sizes=[DQ_])
            for r4 in range(_rt(k1, 4)):
                air.ChannelGet("ToHc", rec, sizes=[REC_])
                for q in range(_rt(k1, MPR_)):
                    air.ChannelGet("OutY", u, indices=[0, HCC], sizes=[512])
                    hc_mix(ob, u, res, rec, st, sq, r4 * MPR_ + q, one, MPR_)
            # x to the array, and to the alpha / beta (router) core
            air.ChannelPut("XN", ob, sizes=[DQ_])
            air.ChannelPut("XN", ob, sizes=[DQ_])
            # the shared gate's weight record (its logit to the GLU core)
            air.ChannelGet("ToHc", rec, sizes=[REC_])
            if MOE:
                hc_sgate(ob, rec, sq, fs, one)
                air.ChannelPut("XN", ob, sizes=[DQ_])
            for j in range(HC_ * HC_):
                air.ChannelGet("ToHc", rec, sizes=[REC_])
                hc_inject(res, rec, st, sq, sc, j, one, k1)
            # the o projection's rounds (the shared expert's down: as many)
            for r in range(_rt(k1, 4)):
                air.ChannelGet("OutY", u, indices=[0, HCC], sizes=[512])
                hc_combine(res, u, st, r, 512, one)
            for rg in range(m * TURNS_ * RG_DN_):
                air.ChannelGet("OutY", u, indices=[0, HCC], sizes=[512])
                hc_combine_experts(res, u, st, rg, one)
        air.ChannelPut("XS", res, sizes=[HC_ * D_])


@triton.jit
def ab_core(ab_sh, k1, NL: tl.constexpr, NG: tl.constexpr, MOE: tl.constexpr):
    """Alpha / beta of each layer: x from memtile 2, the softplus table, A
    and dt, the 16 weight blocks from the host; the result into ab_sh. With
    MOE the second mixer's x comes too (the router GEMV's, which runs on the
    array): taken and dropped. Layers NG.. are attention layers (their
    weights zero, their result not passed on)."""
    x = air.alloc([D_], tl.bfloat16, memory_space=air.L1)
    tab = air.alloc([512], tl.bfloat16, memory_space=air.L1)
    blk = air.alloc([8192], tl.bfloat16, memory_space=air.L1)
    adt = air.alloc([2 * NV_], tl.float32, memory_space=air.L1)
    ab = air.alloc([2 * NV_], tl.float32, memory_space=air.L1)
    t = air.alloc([64], tl.float32, memory_space=air.L1)
    sl = air.alloc([32], tl.float32, memory_space=air.L1)
    of = air.alloc([32], tl.float32, memory_space=air.L1)
    sc = air.alloc([64], tl.float32, memory_space=air.L1)
    r = tl.arange(0, 32)
    for lyr in range(NL):
        air.ChannelGet("ToAB", x, sizes=[D_])
        # the table in a block of its own: a core's DMA channel fills one
        # buffer
        air.ChannelGet("ABW", blk, sizes=[8192])
        for c in range(512 // 32):
            tl.store(tab + c * 32 + r, tl.load(blk + c * 32 + r))
        air.ChannelGet("ABW", blk, sizes=[8192])
        for i in range(2 * NV_):
            tl.store(adt + i, gdn._f32_at(blk + 2 * i))
        tl.store(ab + r, tl.zeros([32], tl.float32))
        tl.store(ab + 32 + r, tl.zeros([32], tl.float32))
        for rb in range(2):
            for cb in range(8):
                air.ChannelGet("ABW", blk, sizes=[8192])
                gdn.ab_mvm(blk, x, ab, rb, cb)
        gdn.ab_act(ab, adt, tab, t, sl, of, ones(0 - k1, 32), sc)
        # one access of the shared buffer a GDN layer, handed over to the
        # conv core with its (empty, full) counting tokens
        r64 = tl.arange(0, 64)
        if lyr < NG:
            air.TokenAcquire("ab_empty")
            tl.store(ab_sh + r64, tl.load(ab + r64))
            air.TokenRelease("ab_full")
        if MOE:
            air.ChannelGet("ToAB", x, sizes=[D_])


@triton.jit
def conv_core(ab_sh, k1, NL: tl.constexpr):
    """Each layer's q k v rounds through the conv (the cache from the host
    and back), q and k L2-normed; each value head's inputs, with alpha /
    beta from ab_sh, to the recurrence column."""
    u = air.alloc([512], tl.bfloat16, memory_space=air.L1)
    hx = air.alloc([7 * HD_], tl.bfloat16, memory_space=air.L1)
    ho = air.alloc([3 * HD_], tl.bfloat16, memory_space=air.L1)
    cv = air.alloc([QKV_], tl.bfloat16, memory_space=air.L1)
    ab = air.alloc([2 * NV_], tl.float32, memory_space=air.L1)
    kvq = air.alloc([3 * SLOT_], tl.bfloat16, memory_space=air.L1)
    sq = air.alloc([32], tl.float32, memory_space=air.L1)
    sc = air.alloc([64], tl.float32, memory_space=air.L1)
    mone = ones(0 - k1, 32)
    for _lyr in range(NL):
        for rd in range(QKV_ // 512):
            air.ChannelGet("OutY", u, indices=[0, CONV], sizes=[512])
            for kk in range(4):
                c = rd * 4 + kk
                air.ChannelGet("CWIn", hx, sizes=[7 * HD_])
                gdn.conv_cache(hx, u, cv, ho, c, mone, sc)
                air.ChannelPut("CWOut", ho, sizes=[3 * HD_])
                # q (rounds 0-3, scaled) and k (4-7) L2-normed
                for _ in range(tl.where(rd < 8, 1, 0)):
                    gdn.l2norm(cv, sq, c, tl.where(rd < 4, 1, 0))
        r64 = tl.arange(0, 64)
        air.TokenAcquire("ab_full")
        tl.store(ab + r64, tl.load(ab_sh + r64))
        air.TokenRelease("ab_empty")
        for hh in range(NV_):
            gdn.pack(cv, ab, kvq, hh)
            air.ChannelPut("KVQ", kvq, indices=[0], sizes=[3 * SLOT_])


@triton.jit
def _copy(dst, src, N: tl.constexpr):
    r = tl.arange(0, 32)
    for c in range(N // 32):
        tl.store(dst + c * 32 + r, tl.load(src + c * 32 + r))


@triton.jit
def step_first(relay_in, k1, NL: tl.constexpr):
    """Recurrence core 0: its heads, then its outputs and the three relayed
    from above, all four chunks, on to memtile 3."""
    kvq = air.alloc([3 * SLOT_], tl.bfloat16, memory_space=air.L1)
    si = air.alloc([HD_ * 32], tl.float32, memory_space=air.L1)
    so = air.alloc([HD_ * 32], tl.float32, memory_space=air.L1)
    o = air.alloc([NV_ * 32], tl.bfloat16, memory_space=air.L1)
    og2 = air.alloc([R_ * NV_ * 32], tl.bfloat16, memory_space=air.L1)
    sk0 = air.alloc([32], tl.float32, memory_space=air.L1)
    sk1 = air.alloc([32], tl.float32, memory_space=air.L1)
    oa = air.alloc([32], tl.float32, memory_space=air.L1)
    mone = ones(0 - k1, 32)
    n: tl.constexpr = NV_ * 32
    for _lyr in range(NL):
        for hh in range(NV_):
            air.ChannelGet("KVQ", kvq, indices=[0], sizes=[3 * SLOT_])
            air.ChannelGet("SIn", si, indices=[0], sizes=[HD_ * 32])
            gdn.gdn_step(si, so, kvq, o + hh * 32, sk0, sk1, oa, 0, mone)
            air.ChannelPut("SOut", so, indices=[0], sizes=[HD_ * 32])
        _copy(og2, o, n)
        air.TokenAcquire("relay0_full")
        _copy(og2 + n, relay_in, (R_ - 1) * n)
        air.TokenRelease("relay0_empty")
        air.ChannelPut("OG", og2, sizes=[R_ * n])


@triton.jit
def step_mid(
    relay_in,
    relay_out,
    k1,
    RI: tl.constexpr,
    NL: tl.constexpr,
    IN: tl.constexpr,
    OUT: tl.constexpr,
):
    """Recurrence core RI (1, 2): its heads, then its outputs and the ones
    relayed from above on to the core below. IN and OUT name the relays'
    counting tokens (IN + "_full", ...)."""
    kvq = air.alloc([3 * SLOT_], tl.bfloat16, memory_space=air.L1)
    si = air.alloc([HD_ * 32], tl.float32, memory_space=air.L1)
    so = air.alloc([HD_ * 32], tl.float32, memory_space=air.L1)
    o = air.alloc([NV_ * 32], tl.bfloat16, memory_space=air.L1)
    og2 = air.alloc([(R_ - RI) * NV_ * 32], tl.bfloat16, memory_space=air.L1)
    sk0 = air.alloc([32], tl.float32, memory_space=air.L1)
    sk1 = air.alloc([32], tl.float32, memory_space=air.L1)
    oa = air.alloc([32], tl.float32, memory_space=air.L1)
    mone = ones(0 - k1, 32)
    n: tl.constexpr = NV_ * 32
    for _lyr in range(NL):
        for hh in range(NV_):
            air.ChannelGet("KVQ", kvq, indices=[RI], sizes=[3 * SLOT_])
            air.ChannelGet("SIn", si, indices=[RI], sizes=[HD_ * 32])
            gdn.gdn_step(si, so, kvq, o + hh * 32, sk0, sk1, oa, RI, mone)
            air.ChannelPut("SOut", so, indices=[RI], sizes=[HD_ * 32])
        _copy(og2, o, n)
        air.TokenAcquire(IN + "_full")
        _copy(og2 + n, relay_in, (R_ - RI - 1) * n)
        air.TokenRelease(IN + "_empty")
        air.TokenAcquire(OUT + "_empty")
        _copy(relay_out, og2, (R_ - RI) * n)
        air.TokenRelease(OUT + "_full")


@triton.jit
def step_last(relay_out, k1, NL: tl.constexpr):
    """Recurrence core 3: its heads, then its outputs to the core below."""
    kvq = air.alloc([3 * SLOT_], tl.bfloat16, memory_space=air.L1)
    si = air.alloc([HD_ * 32], tl.float32, memory_space=air.L1)
    so = air.alloc([HD_ * 32], tl.float32, memory_space=air.L1)
    o = air.alloc([NV_ * 32], tl.bfloat16, memory_space=air.L1)
    sk0 = air.alloc([32], tl.float32, memory_space=air.L1)
    sk1 = air.alloc([32], tl.float32, memory_space=air.L1)
    oa = air.alloc([32], tl.float32, memory_space=air.L1)
    mone = ones(0 - k1, 32)
    for _lyr in range(NL):
        for hh in range(NV_):
            air.ChannelGet("KVQ", kvq, indices=[R_ - 1], sizes=[3 * SLOT_])
            air.ChannelGet("SIn", si, indices=[R_ - 1], sizes=[HD_ * 32])
            gdn.gdn_step(si, so, kvq, o + hh * 32, sk0, sk1, oa, R_ - 1, mone)
            air.ChannelPut("SOut", so, indices=[R_ - 1], sizes=[HD_ * 32])
        air.TokenAcquire("relay2_empty")
        _copy(relay_out, o, NV_ * 32)
        air.TokenRelease("relay2_full")


@triton.jit
def gate_core(k1, fresh, lb, NL: tl.constexpr, NG: tl.constexpr):
    """z from the array; the DeltaNet norm and the sigmoid gate on the
    column's output (layers NG..: the attention's output, its gate alone),
    back to memtile 2. The C++ core's first DeltaNet norm since it was
    loaded floors (its sigmoid then sets round to nearest, which stays: the
    mode is the core's, across launches and dispatches): fresh (1 when the
    dispatch is the first since the ELF was loaded) and lb (the wave's first
    layer, 0 in the first wave) say which call that is here."""
    u = air.alloc([512], tl.bfloat16, memory_space=air.L1)
    z = air.alloc([DQ_], tl.bfloat16, memory_space=air.L1)
    wn = air.alloc([HD_], tl.bfloat16, memory_space=air.L1)
    o = air.alloc([DQ_], tl.bfloat16, memory_space=air.L1)
    on = air.alloc([DQ_], tl.bfloat16, memory_space=air.L1)
    sq = air.alloc([32], tl.float32, memory_space=air.L1)
    fs = air.alloc([64], tl.float32, memory_space=air.L1)
    one = ones(k1, 32)
    for lyr in range(NL):
        for jj in range(8):
            air.ChannelGet("OutY", u, indices=[0, GATE], sizes=[512])
            gdn.z_round(z, u, jj)
        air.ChannelGet("OIn", wn, sizes=[HD_])
        air.ChannelGet("OIn", o, sizes=[DQ_])
        # (0/1 loops, not an if: a scalar address under an scf.if makes
        # triton-shared's pointer analysis give up on the function)
        for _ in range(tl.where(lyr < NG, 1, 0)):
            gdn.dn_norm_rhv(
                on,
                o,
                wn,
                sq,
                fs,
                one,
                ((fresh > 0) & (lb == 0) & (lyr == 0)).to(tl.int32),
            )
        for _ in range(tl.where(lyr < NG, 0, 1)):
            _copy(on, o, DQ_)
        gdn.gate_sigmoid(on, z, on, DQ_, one)
        air.ChannelPut("ToAsm", on, sizes=[DQ_])


@triton.jit
def router_core(
    WD, WE, scores, turn_go, ebase, lbase, k1, NL: tl.constexpr, NG: tl.constexpr
):
    """Every weight unit of the array, as transfers started here (shared/moe
    decode.py router_core): each layer's dense units (WD row
    lbase + j, read back from L1: AIR moves a transfer whose offset the host
    can compute to the host, ahead of the experts on the same channels);
    the router logits from the array, the top 8 (moe.router_topk: experts
    at ebase + 256 j); each turn's 4 experts, expert i of the turn on array
    column i, all its units in one transfer; turn 1's once the GLU core has
    turn 0's gate/up (turn_go). The scores to the GLU core (scores). An
    attention layer (NG..) takes N_SKIP_ dense units fewer.
    (mlir-air's turn_loop runs the turns as a run-time loop: see below.)"""
    u = air.alloc([512], tl.bfloat16, memory_space=air.L1)
    lg = air.alloc([E_], tl.float32, memory_space=air.L1)
    idx = air.alloc([16], tl.int32, memory_space=air.L1)
    sc = air.alloc([16], tl.float32, memory_space=air.L1)
    ex = air.alloc([E_], tl.int32, memory_space=air.L1)
    keys = air.alloc([E_], tl.int32, memory_space=air.L1)
    t = air.alloc([32], tl.float32, memory_space=air.L1)
    r = tl.arange(0, 16)
    for j in range(NL):
        # router.cc router_slot: idx[8] = lbase + j
        tl.store(idx + 8, lbase + j)
        row = tl.load(idx + 8) * 4
        # every layer's first G_DENSE - 32 units, then a GDN layer's last 32
        # (an attention layer's, which it does not read, are laid out last:
        # weights.pack_dense)
        for i in tl.static_range(4):
            for hh in tl.static_range(2):
                air.ChannelPut(
                    "WEx",
                    WD,
                    indices=[i, hh],
                    offsets=[row + i, 0, 2 * hh, 0],
                    sizes=[1, G_DENSE_ - N_SKIP_, 2, UNIT_],
                    strides=[G_DENSE_ * 4 * UNIT_, 4 * UNIT_, UNIT_, 1],
                )
        if j < NG:
            for i in tl.static_range(4):
                for hh in tl.static_range(2):
                    air.ChannelPut(
                        "WEx",
                        WD,
                        indices=[i, hh],
                        offsets=[row + i, G_DENSE_ - N_SKIP_, 2 * hh, 0],
                        sizes=[1, N_SKIP_, 2, UNIT_],
                        strides=[G_DENSE_ * 4 * UNIT_, 4 * UNIT_, UNIT_, 1],
                    )
        air.ChannelGet("OutY", u, indices=[0, ROUTER], sizes=[512])
        moe.router_logits_round(u, lg)
        moe.router_topk(lg, idx, sc, ebase + E_ * j, ex, t, keys, k1.to(tl.float32))
        air.TokenAcquire("scores_empty")
        tl.store(scores + r, tl.load(sc + r))
        air.TokenRelease("scores_full")
        # each turn's transfers their own ops (one put op started again in a
        # run-time loop gets its next address before its previous start has
        # gone: both turns would fetch turn 1's experts); turn 1's once the
        # GLU core has turn 0's gate/up, one read of turn_go a layer
        for tn in tl.static_range(TURNS_):
            # turn 1 waits on turn_go, taking its "full" token; its experts'
            # rows read it (the scores there are positive, so this adds 0)
            after = 0
            if tn > 0:
                air.TokenAcquire("turn_go_full")
                after = tl.where(tl.load(turn_go).to(tl.int32, bitcast=True) < 0, 1, 0)
                air.TokenRelease("turn_go_empty")
            for i in tl.static_range(4):
                e = tl.load(idx + 4 * tn + i) + after
                for hh in tl.static_range(2):
                    air.ChannelPut(
                        "WEx",
                        WE,
                        indices=[i, hh],
                        offsets=[e, 0, 2 * hh, 0],
                        sizes=[1, G_EXP_, 2, UNIT_],
                        strides=[G_EXP_ * 4 * UNIT_, 4 * UNIT_, UNIT_, 1],
                    )


@triton.jit
def glu_core(scores, turn_go, k1, NL: tl.constexpr):
    """The shared expert's GLU (two rounds), times sigmoid of the shared
    gate's logit (the second mixer's, from memtile 2), to memtile 2; each
    turn's 4 experts' GLU with their scores, to memtile 2 (the array's down
    x); turn_go tells the router turn 0's gate/up are in."""
    u = air.alloc([512], tl.bfloat16, memory_space=air.L1)
    g = air.alloc([512], tl.bfloat16, memory_space=air.L1)
    hs = air.alloc([I_], tl.bfloat16, memory_space=air.L1)
    hx = air.alloc([NCOL_ * I_], tl.bfloat16, memory_space=air.L1)
    gsc = air.alloc([16], tl.bfloat16, memory_space=air.L1)
    sg = air.alloc([32], tl.bfloat16, memory_space=air.L1)
    sc = air.alloc([16], tl.float32, memory_space=air.L1)
    one = ones(k1, 32)
    r = tl.arange(0, 32)
    for _lyr in range(NL):
        for jj in range(RG_SGU_):
            air.ChannelGet("OutY", u, indices=[0, GLU], sizes=[512])
            moe.glu_shared_round(hs, u, jj, one)
        # the first mixer's logit, unused, then the second's
        air.ChannelGet("ToGlu", gsc, sizes=[16])
        air.ChannelGet("ToGlu", gsc, sizes=[16])
        moe.shared_gate_apply(gsc, hs, sg, I_, one)
        air.ChannelPut("ToAsm", hs, sizes=[I_])
        air.TokenAcquire("scores_full")
        tl.store(sc + tl.arange(0, 16), tl.load(scores + tl.arange(0, 16)))
        air.TokenRelease("scores_empty")
        for t in tl.static_range(TURNS_):
            for s_ in range(RG_GU_ // 2):
                # every round lands in u: the up slice set aside first
                air.ChannelGet("OutY", u, indices=[0, GLU], sizes=[512])
                for c in range(512 // 32):
                    tl.store(g + c * 32 + r, tl.load(u + c * 32 + r))
                air.ChannelGet("OutY", u, indices=[0, GLU], sizes=[512])
                moe.glu_expert_round_sc(hx, g, u, s_, sc, t, one)
            air.ChannelPut("ToAsm", hx, sizes=[NCOL_ * I_])
            if t + 1 < TURNS_:
                air.TokenAcquire("turn_go_empty")
                tl.store(turn_go + tl.arange(0, 16), tl.load(sc + tl.arange(0, 16)))
                air.TokenRelease("turn_go_full")


@triton.jit
def memtiles(
    NL: tl.constexpr, NG: tl.constexpr, MOE: tl.constexpr, PLE: tl.constexpr = 0
):
    """Memtiles 5, 3, 4 and the assemble memtile (2), NL layers (NG of them
    GDN layers, whose states memtile 4 takes); with PLE memtile 5 sends the
    HC core layer 1's n-gram records first."""
    # memtile 5: the input streams, each layer's mixers' records; the
    # layers' output streams
    rec5 = air.alloc([REC_], tl.float32, memory_space=air.L2, memtile_col=5)
    res5 = air.alloc([HC_ * D_], tl.float32, memory_space=air.L2, memtile_col=5)
    for _r in range(HC_):
        air.ChannelGet("MIn", rec5, offsets=[0], sizes=[REC_])
        air.ChannelPut("ToHc", rec5, offsets=[0], sizes=[REC_])
    for _j in range(NL):
        if PLE:
            for _a in range(_j):
                for _b in range(2 - _j):
                    # (a name of its own: a loop variable reused after the
                    # loop is carried out of it, from a poison value)
                    for _p in range(N_PLE_):
                        air.ChannelGet("MIn", rec5, offsets=[0], sizes=[REC_])
                        air.ChannelPut("ToHc", rec5, offsets=[0], sizes=[REC_])
        for _r in range((1 + MOE) * N_MIX_):
            air.ChannelGet("MIn", rec5, offsets=[0], sizes=[REC_])
            air.ChannelPut("ToHc", rec5, offsets=[0], sizes=[REC_])
        air.ChannelGet("XS", res5, offsets=[0], sizes=[HC_ * D_])
        air.ChannelPut("Out", res5, offsets=[0], sizes=[HC_ * D_])
    # memtile 3: the norm weight and the column's output to the gate
    dnw3 = air.alloc([HD_], tl.bfloat16, memory_space=air.L2, memtile_col=3)
    og3 = air.alloc([DQ_], tl.bfloat16, memory_space=air.L2, memtile_col=3)
    for _j in range(NL):
        air.ChannelGet("MDn", dnw3, offsets=[0], sizes=[HD_])
        air.ChannelGet("OG", og3, offsets=[0], sizes=[DQ_])
        air.ChannelPut("OIn", dnw3, offsets=[0], sizes=[HD_])
        air.ChannelPut("OIn", og3, offsets=[0], sizes=[DQ_])
    # memtile 4: the state, a head at a time, even heads on one host pair,
    # odd on the other; its buffers allocated in the loop, as mlir-air's
    # state_memtile (each iteration's own)
    for _j in range(NG):
        for _h in range(NV_ // 2):
            sb = air.alloc(
                [R_ * HD_ * 32], tl.float32, memory_space=air.L2, memtile_col=4
            )
            air.ChannelGet("SL3", sb, offsets=[0], sizes=[R_ * HD_ * 32])
            for c in tl.static_range(4):
                air.ChannelPut(
                    "SIn", sb, indices=[c], offsets=[c * HD_ * 32], sizes=[HD_ * 32]
                )
            ob = air.alloc(
                [R_ * HD_ * 32], tl.float32, memory_space=air.L2, memtile_col=4
            )
            for c in tl.static_range(4):
                air.ChannelGet(
                    "SOut", ob, indices=[c], offsets=[c * HD_ * 32], sizes=[HD_ * 32]
                )
            air.ChannelPut("SL3Out", ob, offsets=[0], sizes=[R_ * HD_ * 32])
            sb = air.alloc(
                [R_ * HD_ * 32], tl.float32, memory_space=air.L2, memtile_col=4
            )
            air.ChannelGet("SL3B", sb, offsets=[0], sizes=[R_ * HD_ * 32])
            for c in tl.static_range(4):
                air.ChannelPut(
                    "SIn", sb, indices=[c], offsets=[c * HD_ * 32], sizes=[HD_ * 32]
                )
            ob = air.alloc(
                [R_ * HD_ * 32], tl.float32, memory_space=air.L2, memtile_col=4
            )
            for c in tl.static_range(4):
                air.ChannelGet(
                    "SOut", ob, indices=[c], offsets=[c * HD_ * 32], sizes=[HD_ * 32]
                )
            air.ChannelPut("SL3OutB", ob, offsets=[0], sizes=[R_ * HD_ * 32])
    # memtile 2: a layer's fills, then its broadcasts (every x DQ wide: the
    # GLU outputs too, so that the cores' x buffer takes one size)
    xnb = air.alloc([DQ_], tl.bfloat16, memory_space=air.L2, memtile_col=2)
    sb = air.alloc([DQ_], tl.bfloat16, memory_space=air.L2, memtile_col=2)
    xb = air.alloc([DQ_], tl.bfloat16, memory_space=air.L2, memtile_col=2)
    xab = air.alloc([DQ_], tl.bfloat16, memory_space=air.L2, memtile_col=2)
    obg = air.alloc([DQ_], tl.bfloat16, memory_space=air.L2, memtile_col=2)
    if MOE:
        gsb = air.alloc([DQ_], tl.bfloat16, memory_space=air.L2, memtile_col=2)
        hsl = air.alloc([DQ_], tl.bfloat16, memory_space=air.L2, memtile_col=2)
        hh = air.alloc([DQ_], tl.bfloat16, memory_space=air.L2, memtile_col=2)
    for _j in range(NL):
        for m in tl.static_range(1 + MOE):
            air.ChannelGet("XN", xnb, offsets=[0], sizes=[DQ_])
            air.ChannelGet("XN", xnb, offsets=[0], sizes=[DQ_])
            air.ChannelGet("XN", sb, offsets=[0], sizes=[DQ_])
            air.ChannelGet("XN", xb, offsets=[0], sizes=[DQ_])
            air.ChannelGet("XN", xab, offsets=[0], sizes=[DQ_])
            if MOE:
                air.ChannelGet("XN", gsb, offsets=[0], sizes=[DQ_])
            if m == 0:
                air.ChannelGet("ToAsm", obg, offsets=[0], sizes=[DQ_])
        if MOE:
            air.ChannelGet("ToAsm", hsl, offsets=[0], sizes=[I_])
            for _t in tl.static_range(TURNS_):
                air.ChannelGet("ToAsm", hh, offsets=[0], sizes=[NCOL_ * I_])
        for m in tl.static_range(1 + MOE):
            air.ChannelPut("XB", xnb, indices=[0, 0], offsets=[0], sizes=[DQ_])
            air.ChannelPut("XB", xnb, indices=[0, 0], offsets=[0], sizes=[DQ_])
            air.ChannelPut("XB", sb, indices=[0, 0], offsets=[0], sizes=[DQ_])
            air.ChannelPut("XB", xb, indices=[0, 0], offsets=[0], sizes=[DQ_])
            if m == 0:
                air.ChannelPut("XB", obg, indices=[0, 0], offsets=[0], sizes=[DQ_])
        if MOE:
            air.ChannelPut("XB", hsl, indices=[0, 0], offsets=[0], sizes=[DQ_])
            for _t in tl.static_range(TURNS_):
                air.ChannelPut("XB", hh, indices=[0, 0], offsets=[0], sizes=[DQ_])
        for m in tl.static_range(1 + MOE):
            air.ChannelPut("ToAB", xab, offsets=[0], sizes=[D_])
            if MOE:
                air.ChannelPut("ToGlu", gsb, offsets=[0], sizes=[16])


@triton.jit
def qkv_core():
    """The attention layer's k, v, q rounds from the array (k and v first),
    into [q | k | v], out to the host (AttOut), which norms and ropes them,
    keeps the KV cache and attends."""
    u = air.alloc([512], tl.bfloat16, memory_space=air.L1)
    qkv = air.alloc([DQ_ + 2 * DK_], tl.bfloat16, memory_space=air.L1)
    for jj in range(RG_KV_):
        air.ChannelGet("OutY", u, indices=[0, ROPE], sizes=[512])
        _copy(qkv + (RG_Q_ + jj) * 512, u, 512)
    for jj in range(RG_Q_):
        air.ChannelGet("OutY", u, indices=[0, ROPE], sizes=[512])
        _copy(qkv + jj * 512, u, 512)
    air.ChannelPut("AttOut", qkv, sizes=[DQ_ + 2 * DK_])


@triton.jit
def idx_core():
    """The attention layer's indexer projections from the array, the query
    heads' round and the raw key's, out to the host (RawOut)."""
    u = air.alloc([512], tl.bfloat16, memory_space=air.L1)
    ix = air.alloc([1024], tl.bfloat16, memory_space=air.L1)
    air.ChannelGet("OutY", u, indices=[0, IDX], sizes=[512])
    _copy(ix, u, 512)
    air.ChannelGet("OutY", u, indices=[0, IDX], sizes=[512])
    _copy(ix + 512, u, 512)
    air.ChannelPut("RawOut", ix, sizes=[1024])


@triton.jit
def issuer(CMD, OB, seen, lbase):
    """The host's answer to the attention layer: CMD row 0 (word 0 the
    sequence number, lbase + 1 for the wave) read again and again (a
    transfer started here) while the word read is short of it, each read
    taken by the receiver, which hands it back in `seen`; then OB row 0, the
    attention's output, to the receiver. The reads bounded by three nested
    loops of PM_ (a branch each, as mlir-air's polled: no while loop). The
    rows' index read from L1: a transfer whose offset the host can compute
    becomes the host's."""
    cmd = air.alloc([16], tl.int32, memory_space=air.L1)
    zero = air.alloc([16], tl.int32, memory_space=air.L1)
    r = tl.arange(0, 16)
    tl.store(zero + r, tl.zeros([16], tl.int32))
    tl.store(cmd + r, tl.zeros([16], tl.int32))
    for _a in range(PM_):
        if tl.load(cmd) < lbase + 1:
            for _b in range(PM_):
                if tl.load(cmd) < lbase + 1:
                    for _c in range(PM_):
                        if tl.load(cmd) < lbase + 1:
                            air.ChannelPut(
                                "Poll",
                                CMD,
                                offsets=[tl.load(zero), 0],
                                sizes=[1, 16],
                                strides=[16, 1],
                            )
                            air.TokenAcquire("seen_full")
                            tl.store(cmd + r, tl.load(seen + r))
                            air.TokenRelease("seen_empty")
    air.ChannelPut(
        "OBIn", OB, offsets=[tl.load(zero), 0], sizes=[1, DQ_], strides=[DQ_, 1]
    )


@triton.jit
def receiver(seen, lbase):
    """The issuer's reads of CMD, each into `seen`, while short of lbase +
    1; then the attention's output, on to memtile 3 as the column's output
    (OG) for the gate core."""
    cmd = air.alloc([16], tl.int32, memory_space=air.L1)
    o = air.alloc([DQ_], tl.bfloat16, memory_space=air.L1)
    r = tl.arange(0, 16)
    tl.store(cmd + r, tl.zeros([16], tl.int32))
    for _a in range(PM_):
        if tl.load(cmd) < lbase + 1:
            for _b in range(PM_):
                if tl.load(cmd) < lbase + 1:
                    for _c in range(PM_):
                        if tl.load(cmd) < lbase + 1:
                            air.ChannelGet("Poll", cmd, sizes=[16])
                            air.TokenAcquire("seen_empty")
                            tl.store(seen + r, tl.load(cmd + r))
                            air.TokenRelease("seen_full")
    air.ChannelGet("OBIn", o, sizes=[DQ_])
    air.ChannelPut("OG", o, sizes=[DQ_])
