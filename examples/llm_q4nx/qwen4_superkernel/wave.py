# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Qwen4's decode wave: NW waves of the layers `configure` names (Gated
DeltaNet or attention), a token's whole pass through them in one dispatch, as
mlir-air's `qwen4_35b_a3b_q4nx_decode.py` lays it out on the 32 cores:

  columns 0, 1, 6, 7   the GEMV array (`array.mvm_core`): every projection
  (2, 2)  the HC core: the residual streams, each mixer, each combine
  (2, 3)  RoPE (attention layers)        (2, 4)  the output gate
  (3, 2..5)  two attention units: a qk core, its kv core one row up
  (4, 2..5)  the DeltaNet recurrence, a quarter of the value dimension each
  (5, 2)  the conv core: alpha / beta, the causal conv, q k v per head
  (5, 4)  the router: top-8, the weights' transfers      (5, 5)  the GLU

and memtiles 2 (the array's x's), 3 (the KV cache), 4 (the DeltaNet state),
5 (the HC core's records, the recurrence's outputs).

Unlike mlir-air's: alpha and beta's logits are a phase of the array and
their activation is on the conv core (no alpha / beta core); the norm weight
of the DeltaNet output rides the conv cache's first record and the step
cores' outputs to the gate core. Every key is attended (contexts up to 2051
positions); the n-gram block is not here (the host's, between dispatches).
"""

import triton
import triton.language as tl
from triton.language.extra import air

from hy_superkernel.layer import feed, gather
from hy_superkernel.q4k import WORDS, _limbs, ones

from . import engine as E_  # puts mlir-air's model directory on the path

import hc_host as H  # noqa: E402

from . import array as A  # noqa: E402
from . import attn as T  # noqa: E402
from . import gdn as G
from . import hcore as K
from . import moe as M

W = E_.W
D, HC, XW, REC = W.D, W.HC, A.XW, H.REC
HD, NK, NV, QKV = W.DK, W.NK, W.NVH, W.QKV
NCH, SLOT, R, VC = QKV // HD, HD + 32, 4, 32
N = NV * HD  # a sublayer's output values ahead of its out projection
NE, I = W.N_EXPERTS, W.I_EXP
RG_HU, RG_QKV, RG_Z, RG_O = HC * D // 512, QKV // 512, N // 512, D // 512
RG_SGU, RG_SDN, RG_GU, RG_DN = 2, 4, 8, 16
OGW = 32 + NV * VC  # a step core's transfer: its norm weights, its outputs
GI = R * OGW  # the gate core's input
CREC = 7 * HD  # a conv cache record
CROW = (NCH + 1) * CREC  # a layer's: [A | dt | norm weight], then the chunks
SROW = NV * R * HD * VC  # a layer's state
HCROW = 2 * H.N_MIX * REC  # a layer's HC records
G_EXP = RG_GU * 8 + RG_DN * 2  # an expert's blocks a core
# a layer's dense blocks a core: mixer, sublayer (an attention layer's is
# shorter, its row's tail unused), mixer, router and shared expert
N_MIXB = 2 * 16 + RG_HU * 2
SUB_G = 16 + (RG_QKV + RG_Z) * 16 + RG_O * 32
SUB_A = (T.RG_KV + T.RG_Q + RG_Z) * 16 + RG_O * 32
N_MOEB = 16 + RG_SGU * 16 + RG_SDN * 4
NWD = N_MIXB + SUB_G + N_MIXB + N_MOEB
NWA = NWD - (SUB_G - SUB_A)

D_, HC_, XW_, REC_, BW_ = (tl.constexpr(v) for v in (D, HC, XW, REC, WORDS))
HD_, NK_, NV_, NCH_, SLOT_, R_ = (tl.constexpr(v) for v in (HD, NK, NV, NCH, SLOT, R))
N_, NE_, I_, HCD_ = (tl.constexpr(v) for v in (N, NE, I, HC * D))
RG_QKV_, RG_Z_, RG_O_ = (tl.constexpr(v) for v in (RG_QKV, RG_Z, RG_O))
RG_GU_, RG_DN_ = tl.constexpr(RG_GU), tl.constexpr(RG_DN)
OGW_, GI_, CREC_, CROW_, SROW_ = (tl.constexpr(v) for v in (OGW, GI, CREC, CROW, SROW))
HCROW_, G_EXP_, NWD_ = (tl.constexpr(v) for v in (HCROW, G_EXP, NWD))
NWA_ = tl.constexpr(NWA)
ST_ = tl.constexpr(HD * VC)  # a state chunk
RANK_ = tl.constexpr(W.HC_RANK)
NMXR_, MPR_, NINJ_ = (tl.constexpr(v) for v in (H.N_MXR, H.MIX_PER_REC, H.N_INJ))
PCH_, NPLE_ = tl.constexpr(K.PCH), tl.constexpr(K.N_PLE)
DQ_, DK_, DH_, QH_ = (tl.constexpr(v) for v in (T.DQ, T.DK, W.DH, T.QH))
ROPE_W_ = tl.constexpr(3 * W.DH)
# the array's consumers; behind them the conv core (DeltaNet layers) and the
# RoPE core (attention layers), where the wave has them (`configure`)
HCC, GATE, ROUTER, GLU = range(4)
HCC_, GATE_, ROUTER_, GLU_ = (tl.constexpr(v) for v in (HCC, GATE, ROUTER, GLU))


def configure(kinds, kvrows=64, reps=1, ple=0):
    """A wave's layers, `reps` times `kinds` (0 a Gated DeltaNet layer, 1 an
    attention one, the attention one last), and the KV cache's rows: the
    constants the superkernel's functions read, set before the first build.
    With ple, the n-gram block is ahead of the wave's layer `ple` (the model's
    layer 1). Returns the wave's layers, and how many are of each kind."""
    global KIND_L, PW_, PU_, NGU_, NG_, NA_, NDEST_, NRD_, NBLK_, NB_, NBA_, KVROWS_, NREC_
    global PLE_, NSEG_, SEG0_
    global CONV_, ROPE_
    kinds = tuple(kinds)
    ng, na = kinds.count(0), kinds.count(1)
    assert kinds == (0,) * ng + (1,) * na and na <= 1
    CONV = 4
    ROPE = 4 + (ng > 0)
    CONV_, ROPE_ = tl.constexpr(CONV), tl.constexpr(ROPE)
    q8, bf, q4 = A.Q8, A.BF, A.Q4K
    mix = [(1, 16, q8, HCC, 1), (1, 16, q8, HCC, 1), (RG_HU, 2, q8, HCC, 0, 1)]
    sub = (
        [
            (1, 16, bf, CONV),
            (RG_QKV, 16, q8, CONV, 0, 0, 0),
            (RG_Z, 16, q8, GATE, 0, 0, 0),
        ],
        [
            (T.RG_KV, 16, q8, ROPE),
            (T.RG_Q, 16, q8, ROPE, 0, 0, 0),
            (RG_Z, 16, q8, GATE, 0, 0, 0),
        ],
    )
    moe = [
        (1, 16, bf, ROUTER),
        (RG_SGU, 16, q8, GLU, 0, 0, 0, 1),
        (RG_SDN, 4, q8, HCC),
    ] + 2 * [(RG_GU, 8, q4, GLU, 0, 0, 0, 0, 1, 1), (RG_DN, 2, q4, HCC)]
    # (two x's the array takes and does not use: the assemble memtile's
    # program is the same for a layer's two halves)
    prog = [
        mix + s_ + [(RG_O, 32, q8, HCC), (0, 2, q8, HCC), (0, 2, q8, HCC)] + mix + moe
        for s_ in sub
    ]
    # (only the programs the wave has: a table's entries are code)
    use = sorted(set(kinds))
    nrd, nblk = A.set_layers([prog[k] for k in use], [use.index(k) for k in kinds])
    assert nblk == len(kinds) * (NWD + 2 * G_EXP) - na * (SUB_G - SUB_A)
    KIND_L, PU_, NGU_ = tl.constexpr(kinds), tl.constexpr(len(kinds)), tl.constexpr(ng)
    pw, ng, na = len(kinds) * reps, ng * reps, na * reps
    PW_, NG_, NA_ = (tl.constexpr(v) for v in (pw, ng, na))
    NDEST_ = tl.constexpr(4 + (ng > 0) + (na > 0))
    NRD_, NBLK_ = tl.constexpr(nrd * reps), tl.constexpr(nblk * reps)
    NB_, KVROWS_ = tl.constexpr(kvrows // 16), tl.constexpr(kvrows)
    NBA_ = tl.constexpr(na * kvrows // 16)
    # the HC core's segments: its layers up to the n-gram block, and the rest
    assert 0 <= ple < pw
    nseg = 1 + (ple > 0)
    PLE_, NSEG_, SEG0_ = (tl.constexpr(v) for v in (ple, nseg, ple or pw))
    NREC_ = tl.constexpr(nseg * HC + pw * 2 * H.N_MIX + (ple > 0) * (K.N_PLE + 2 * HC))
    return pw, ng, na


@triton.jit
def hc_core(pos, PW: tl.constexpr):
    """The residual streams of a wave: per layer, each of its two mixers (xn
    two streams a buffer to the array's down projection, the SiLU to its up
    projection, the mixed x; the second's shared-gate logit) and the combine
    of the sublayer's output, the routed experts' rounds behind the second.
    The layers are one segment, or two around the n-gram block: a segment's
    streams come in as records and go out when its layers are done."""
    k1 = (pos >= 0).to(tl.int32)
    n7 = tl.where(pos >= 0, 7, 0)
    res = air.alloc([HCD_], tl.float32, memory_space=air.L1)
    rec = air.alloc([REC_], tl.float32, memory_space=air.L1)
    u = air.alloc([512], tl.bfloat16, memory_space=air.L1)
    ob = air.alloc([XW_], tl.bfloat16, memory_space=air.L1)
    lo = air.alloc([RANK_], tl.float32, memory_space=air.L1)
    st = air.alloc([32], tl.float32, memory_space=air.L1)
    sq = air.alloc([64], tl.float32, memory_space=air.L1)
    ts = air.alloc([32], tl.float32, memory_space=air.L1)
    K.hc_st_zero(st)
    for seg in range(K._rolled(NSEG_, k1)):
        for s in range(HC_):
            air.ChannelGet("ToHc", rec, sizes=[REC_])
            K.hc_load(res, rec, s, k1)
        for _j in range(tl.where(seg == 0, SEG0_, PW - SEG0_) * k1):
            for m in range(K._rolled(2, k1)):
                for pp in range(HC_ // 2):
                    for q in range(2):
                        air.ChannelGet("ToHc", rec, sizes=[REC_])
                        K.hc_norm(ob, res, rec, st, sq, pp * 2 + q, k1)
                    air.ChannelPut("XN", ob, offsets=[0], sizes=[XW_])
                for s in range(HC_ // 2):
                    air.ChannelGet("OutY", u, indices=[0, HCC_], sizes=[512])
                    K.hc_down_acc(ob, u, lo, s, k1)
                air.ChannelPut("XN", ob, offsets=[0], sizes=[XW_])
                for r4 in range(NMXR_):
                    air.ChannelGet("ToHc", rec, sizes=[REC_])
                    for q in range(MPR_):
                        air.ChannelGet("OutY", u, indices=[0, HCC_], sizes=[512])
                        K.hc_mix(ob, u, res, rec, st, sq, r4 * MPR_ + q, k1)
                air.ChannelPut("XN", ob, offsets=[0], sizes=[XW_])
                air.ChannelGet("ToHc", rec, sizes=[REC_])
                K.hc_sgate(ob, rec, sq, k1)
                air.ChannelPut("XN", ob, offsets=[0], sizes=[XW_])  # the logit
                for j in range(NINJ_):
                    air.ChannelGet("ToHc", rec, sizes=[REC_])
                    K.hc_inject(res, rec, st, sq, ts, j, k1, n7)
                for r in range(RG_O_):
                    air.ChannelGet("OutY", u, indices=[0, HCC_], sizes=[512])
                    K.hc_combine(res, u, st, r, k1, 512)
                for rg in range(m * 2 * RG_DN_):
                    air.ChannelGet("OutY", u, indices=[0, HCC_], sizes=[512])
                    K.hc_combine_experts(res, u, st, rg, k1)
        if PLE_ > 0:
            # a stream, in a record of the host's, and in the first segment
            # the n-gram block's records of it behind it (the records' way
            # to its core is through here), a record four pieces through a
            # buffer of the put's own: one the core gets into is not put
            fw = air.alloc([REC_ // 4], tl.float32, memory_space=air.L1)
            r32 = tl.arange(0, 32)
            zf = tl.full([32], tl.where(pos >= 0, 0.0, 1.0), tl.float32)
            for s in range(K._rolled(HC_, k1)):
                for i in range(tl.where(seg == 0, 2 + PCH_, 1)):
                    air.ChannelGet("ToHc", rec, sizes=[REC_])
                    for q in range(K._rolled(4, k1)):
                        for c in range(tl.where(i == 0, 0, REC_ // 128)):
                            v = tl.load(rec + q * (REC_ // 4) + c * 32 + r32)
                            tl.store(fw + c * 32 + r32, v + zf)
                        # (the stream's record: its D words, the rest as left)
                        ns = tl.minimum(REC_ // 128, D_ // 32 - q * (REC_ // 128))
                        for c in range(tl.where(i == 0, ns, 0)):
                            v = tl.load(res + s * D_ + q * (REC_ // 4) + c * 32 + r32)
                            tl.store(fw + c * 32 + r32, v + zf)
                        air.ChannelPut("ResOut", fw, offsets=[0], sizes=[REC_ // 4])
        else:
            air.ChannelPut("Out", res, offsets=[0], sizes=[HCD_])


@triton.jit
def ple_core(pos):
    """The n-gram block, on the streams between the HC core's two segments
    (`hcore.ple_step`, a stream at a time: its gate's record, then its
    chunks'); the second segment's pass through. Each stream goes on to the
    host with the core's `st` behind it (the stream's gate at [2 HC]): the
    host puts the first segment's back as the second's records."""
    k1 = (pos >= 0).to(tl.int32)
    n7 = tl.where(pos >= 0, 7, 0)
    rs = air.alloc([D_], tl.float32, memory_space=air.L1)
    ro = air.alloc([D_ + 32], tl.float32, memory_space=air.L1)
    rec = air.alloc([REC_], tl.float32, memory_space=air.L1)
    pb = air.alloc([REC_ // 4], tl.float32, memory_space=air.L1)
    st = air.alloc([32], tl.float32, memory_space=air.L1)
    sq = air.alloc([64], tl.float32, memory_space=air.L1)
    ts = air.alloc([32], tl.float32, memory_space=air.L1)
    K.hc_st_zero(st)
    r = tl.arange(0, 32)
    zf = tl.full([32], tl.where(pos >= 0, 0.0, 1.0), tl.float32)
    for seg in range(K._rolled(2, k1)):
        for s in range(K._rolled(HC_, k1)):
            for i in range(tl.where(seg == 0, 2 + PCH_, 1)):
                for q in range(K._rolled(4, k1)):
                    air.ChannelGet("ResOut", pb, sizes=[REC_ // 4])
                    for c in range(K._rolled(REC_ // 128, k1)):
                        v = tl.load(pb + c * 32 + r)
                        tl.store(rec + q * (REC_ // 4) + c * 32 + r, v + zf)
                for c in range(tl.where(i == 0, D_ // 32, 0)):
                    tl.store(rs + c * 32 + r, tl.load(rec + c * 32 + r) + zf)
                for _ in range(tl.where(i > 0, 1, 0)):
                    K.ple_step(
                        rs, rec, st, sq, ts, tl.where(i == 1, 0, HC_ + i - 2), k1, n7
                    )
            # (a run-time zero added: a plain copy loop becomes memcpy)
            for c in range(K._rolled(D_ // 32, k1)):
                tl.store(ro + c * 32 + r, tl.load(rs + c * 32 + r) + zf)
            tl.store(ro + D_ + r, tl.load(st + r) + zf)
            air.ChannelPut("POut", ro, offsets=[0], sizes=[D_ + 32])


@triton.jit
def conv_core(pos):
    """Per DeltaNet layer: alpha and beta from the array's logits, the qkv
    rounds through the causal conv, each value head's packed k, v, q (and
    the output's norm weight behind them) to the step cores."""
    hx = air.alloc([CREC_], tl.bfloat16, memory_space=air.L1)
    ho = air.alloc([3 * HD_], tl.bfloat16, memory_space=air.L1)
    rnd = air.alloc([512], tl.bfloat16, memory_space=air.L1)
    cv = air.alloc([NCH_ * HD_], tl.bfloat16, memory_space=air.L1)
    ab = air.alloc([2 * NV_], tl.float32, memory_space=air.L1)
    adt = air.alloc([2 * NV_], tl.float32, memory_space=air.L1)
    kvq = air.alloc([4 * SLOT_], tl.bfloat16, memory_space=air.L1)
    nw = air.alloc([HD_], tl.bfloat16, memory_space=air.L1)
    sq = air.alloc([32], tl.float32, memory_space=air.L1)
    one = ones((pos >= 0).to(tl.int32), 32)
    r = tl.arange(0, 32)
    r16 = tl.arange(0, 16)
    for _j in range(tl.where(pos >= 0, NG_, 0)):
        air.ChannelGet("cIn", hx, sizes=[CREC_])
        for i in range(2 * NV_):
            tl.store(adt + i, G._f32_slot(hx + 2 * i))
        # (not straight into kvq: a buffer a put sends is the core's only in
        # the loop body that holds the put)
        for c in range(HD_ // 32):
            tl.store(nw + c * 32 + r, tl.load(hx + 4 * NV_ + c * 32 + r))
        air.ChannelGet("OutY", rnd, indices=[0, CONV_], sizes=[512])
        for b in range(2 * NV_ // 16):
            tl.store(ab + b * 16 + r16, tl.load(rnd + b * 32 + r16).to(tl.float32)
                     + tl.load(rnd + b * 32 + 16 + r16).to(tl.float32))  # fmt: skip
        G.ab_activate(ab, adt, one)
        for rd in range(RG_QKV_):
            air.ChannelGet("OutY", rnd, indices=[0, CONV_], sizes=[512])
            for kk in range(4):
                air.ChannelGet("cIn", hx, sizes=[CREC_])
                G.gdn_conv_cache(hx, rnd, cv, ho, rd * 4 + kk, one)
                air.ChannelPut("cOut", ho, offsets=[0], sizes=[3 * HD_])
        for c in range(NK_):
            G.gdn_l2norm(cv, c, 1, sq, one)
        for c in range(NK_):
            G.gdn_l2norm(cv, NK_ + c, 0, sq, one)
        for h in range(NV_):
            G.gdn_pack(cv, ab, kvq, h)
            for c in range(HD_ // 32):
                tl.store(kvq + 3 * SLOT_ + c * 32 + r, tl.load(nw + c * 32 + r))
            air.ChannelPut("Kvq", kvq, indices=[0, 0], offsets=[0], sizes=[4 * SLOT_])


@triton.jit
def step_core(pos):
    """A quarter (its row's) of every value head's recurrence, per DeltaNet
    layer, in two passes over the state: the heads' outputs (behind its
    quarter of the norm weight, to the gate), then the heads' new states,
    while the array is on with the layer."""
    ty = air.herd_id(1)
    s_in = air.alloc([ST_], tl.float32, memory_space=air.L1)
    s_out = air.alloc([ST_], tl.float32, memory_space=air.L1)
    kvq = air.alloc([4 * SLOT_], tl.bfloat16, memory_space=air.L1)
    ks = air.alloc([NV_ * SLOT_], tl.bfloat16, memory_space=air.L1)
    us = air.alloc([NV_ * 32], tl.float32, memory_space=air.L1)
    acc = air.alloc([96], tl.float32, memory_space=air.L1)
    ob = air.alloc([32], tl.bfloat16, memory_space=air.L1)
    oa = air.alloc([OGW_], tl.bfloat16, memory_space=air.L1)
    one = ones((pos >= 0).to(tl.int32), 32)
    r = tl.arange(0, 32)
    for _j in range(tl.where(pos >= 0, NG_, 0)):
        for h in range(NV_):
            air.ChannelGet("Kvq", kvq, indices=[0, ty], sizes=[4 * SLOT_])
            air.ChannelGet("sIn", s_in, indices=[ty], sizes=[ST_])
            G.gdn_out(s_in, kvq, ob, us + h * 32, ty, acc, one)
            tl.store(oa + 32 + h * 32 + r, tl.load(ob + r))
            for c in range(SLOT_ // 32):
                tl.store(ks + h * SLOT_ + c * 32 + r, tl.load(kvq + c * 32 + r))
            tl.store(oa + r, tl.load(kvq + 3 * SLOT_ + ty * 32 + r))
        air.ChannelPut("OG", oa, indices=[ty], offsets=[0], sizes=[OGW_])
        for h in range(NV_):
            air.ChannelGet("sIn", s_in, indices=[ty], sizes=[ST_])
            G.gdn_update(s_in, s_out, ks + h * SLOT_, us + h * 32, one)
            air.ChannelPut("sOut", s_out, indices=[ty], sizes=[ST_])


@triton.jit
def dn_norm(y, gi, sq, one):
    """`gdn.dn_norm_rhv` on the gate core's input as the step cores send it,
    [R][32 norm weights | NV heads x VC values]."""
    r = tl.arange(0, 32)
    h16 = tl.arange(0, 16)
    for h in range(NV_):
        tl.store(sq + r, tl.zeros([32], tl.float32))
        for c in range(R_):
            v = tl.load(gi + c * OGW_ + 32 + h * 32 + r).to(tl.float32)
            tl.store(sq + r, tl.load(sq + r) + v * v)
        tl.store(sq + 16 + h16, tl.load(sq + h16) + tl.load(sq + 16 + h16))
        ms = tl.sum(tl.load(sq + 16 + h16)) * (1.0 / 128) + 1e-6
        ih, il = _limbs(tl.full([32], G._rsqrt(ms), tl.float32), one)
        for c in range(R_):
            wx = tl.load(gi + c * OGW_ + 32 + h * 32 + r).to(tl.float32) * tl.load(
                gi + c * OGW_ + r
            ).to(tl.float32)
            xh, xl = _limbs(wx, one)
            v = (xh * il + xl * ih) + xh * ih
            tl.store(y + h * HD_ + c * 32 + r, v.to(tl.bfloat16))


@triton.jit
def gate_core(pos, PW: tl.constexpr):
    """Per layer: z from the array, then the sublayer's output from the step
    cores (the DeltaNet norm first) or the attention units, times
    sigmoid(z); on to the assemble memtile, the out projection's x."""
    z = air.alloc([N_], tl.bfloat16, memory_space=air.L1)
    gi = air.alloc([GI_], tl.bfloat16, memory_space=air.L1)
    on = air.alloc([N_], tl.bfloat16, memory_space=air.L1)
    y = air.alloc([XW_], tl.bfloat16, memory_space=air.L1)
    rnd = air.alloc([512], tl.bfloat16, memory_space=air.L1)
    sq = air.alloc([32], tl.float32, memory_space=air.L1)
    one = ones((pos >= 0).to(tl.int32), 32)
    r = tl.arange(0, 32)
    for j in range(tl.where(pos >= 0, PW, 0)):
        for jj in range(RG_Z_):
            air.ChannelGet("OutY", rnd, indices=[0, GATE_], sizes=[512])
            for c in range(512 // 32):
                tl.store(z + jj * 512 + c * 32 + r, tl.load(rnd + c * 32 + r))
        air.ChannelGet("OIn", gi, sizes=[GI_])
        for _ in range(tl.where(air.table(KIND_L, j % PU_) == 0, 1, 0)):
            dn_norm(on, gi, sq, one)
        for _ in range(tl.where(air.table(KIND_L, j % PU_) == 1, 1, 0)):
            for c in range(N_ // 32):
                tl.store(on + c * 32 + r, tl.load(gi + c * 32 + r))
        G.gate_sigmoid(y, z, on, N_)
        # (three: the assemble memtile's three buffers of a layer's half)
        for _ in tl.static_range(3):
            air.ChannelPut("ToAsm", y, offsets=[0], sizes=[XW_])


@triton.jit
def router_core(WE, WD, ST, scores, turn_go, wave, PW: tl.constexpr):
    """The transfers a layer needs, started here: its dense blocks (an
    attention layer's are fewer) and, a DeltaNet layer's, its state twice
    (the step cores' two passes; a host channel queues four transfers, so
    the host cannot start a dispatch's all at once); then, from the logits
    the array computes on the dense blocks, the layer's picks, each turn's 4
    experts, expert i of the turn on array column i."""
    idx = air.alloc([16], tl.int32, memory_space=air.L1)
    go = air.alloc([16], tl.float32, memory_space=air.L1)
    row = air.alloc([16], tl.int32, memory_space=air.L1)
    rnd = air.alloc([512], tl.bfloat16, memory_space=air.L1)
    lg = air.alloc([NE_], tl.float32, memory_space=air.L1)
    key = air.alloc([NE_], tl.int32, memory_space=air.L1)
    zs = air.alloc([32], tl.float32, memory_space=air.L1)
    sc = air.alloc([16], tl.float32, memory_space=air.L1)
    ts = air.alloc([32], tl.float32, memory_space=air.L1)
    r = tl.arange(0, 16)
    for lyr in range(tl.where(wave >= 0, PW, 0)):
        tl.store(row + r, tl.full([16], (wave * PW + lyr) * 4, tl.int32))
        at = tl.load(row)
        gdn = tl.where(air.table(KIND_L, lyr % PU_) == 0, 1, 0)
        for _ in range(gdn):
            for i in tl.static_range(4):
                for hh in tl.static_range(2):
                    air.ChannelPut("WEx", WD, indices=[i, hh], offsets=[at + i, 0, 2 * hh, 0],
                                   sizes=[1, NWD_, 2, BW_],
                                   strides=[NWD_ * 4 * BW_, 4 * BW_, BW_, 1])  # fmt: skip
            # (the DeltaNet layers of a unit are its first)
            g = ((at // 4) // PU_) * NGU_ + (at // 4) % PU_
            for _ps in tl.static_range(2):
                for hh in tl.static_range(2):
                    air.ChannelPut("sL3", ST, indices=[hh], offsets=[hh * NG_ + g, 0],
                                   sizes=[1, SROW_ // 2], strides=[SROW_ // 2, 1])  # fmt: skip
        for _ in range(1 - gdn):
            for i in tl.static_range(4):
                for hh in tl.static_range(2):
                    air.ChannelPut("WEx", WD, indices=[i, hh], offsets=[at + i, 0, 2 * hh, 0],
                                   sizes=[1, NWA_, 2, BW_],
                                   strides=[NWD_ * 4 * BW_, 4 * BW_, BW_, 1])  # fmt: skip
        air.ChannelGet("OutY", rnd, indices=[0, ROUTER_], sizes=[512])
        for b in range(NE_ // 16):
            tl.store(lg + b * 16 + r, tl.load(rnd + b * 32 + r).to(tl.float32)
                     + tl.load(rnd + b * 32 + 16 + r).to(tl.float32))  # fmt: skip
        M.router_top8(lg, key, zs, idx, sc, ts, tl.where(wave >= 0, 7, 0),
                      (wave * PW + lyr) * NE_)  # fmt: skip
        air.TokenAcquire("scores_empty")
        tl.store(scores + r, tl.load(sc + r))
        air.TokenRelease("scores_full")
        for t in tl.static_range(2):
            if t == 1:
                air.TokenAcquire("turn_go_full")
                tl.store(go + r, tl.load(turn_go + r))
                air.TokenRelease("turn_go_empty")
            for i in tl.static_range(4):
                e = tl.load(idx + 4 * t + i)
                for hh in tl.static_range(2):
                    air.ChannelPut("WEx", WE, indices=[i, hh], offsets=[e, 0, 2 * hh, 0],
                                   sizes=[1, G_EXP_, 2, BW_],
                                   strides=[G_EXP_ * 4 * BW_, 4 * BW_, BW_, 1])  # fmt: skip


@triton.jit
def glu_core(scores, turn_go, pos, PW: tl.constexpr):
    """The shared expert's GLU, gated; each turn's 4 experts' GLU, weighted:
    to the assemble memtile, the array's down projections' x."""
    u = air.alloc([512], tl.bfloat16, memory_space=air.L1)
    g = air.alloc([512], tl.bfloat16, memory_space=air.L1)
    hs = air.alloc([XW_], tl.bfloat16, memory_space=air.L1)
    hh = air.alloc([XW_], tl.bfloat16, memory_space=air.L1)
    gsc = air.alloc([16], tl.bfloat16, memory_space=air.L1)
    sc = air.alloc([16], tl.float32, memory_space=air.L1)
    ts = air.alloc([32], tl.float32, memory_space=air.L1)
    r = tl.arange(0, 32)
    for _lyr in range(tl.where(pos >= 0, PW, 0)):
        air.ChannelGet("ToGlu", gsc, sizes=[16])  # the first mixer's, unused
        air.ChannelGet("OutY", u, indices=[0, GLU_], sizes=[512])
        for c in range(512 // 32):
            tl.store(g + c * 32 + r, tl.load(u + c * 32 + r))
        air.ChannelGet("OutY", u, indices=[0, GLU_], sizes=[512])
        air.ChannelGet("ToGlu", gsc, sizes=[16])
        M.glu_shared(hs, g, u, gsc, ts, tl.where(pos >= 0, 7, 0))
        air.ChannelPut("ToAsm", hs, offsets=[0], sizes=[XW_])
        air.TokenAcquire("scores_full")
        tl.store(sc + tl.arange(0, 16), tl.load(scores + tl.arange(0, 16)))
        air.TokenRelease("scores_empty")
        for t in tl.static_range(2):
            for s_ in range(RG_GU_ // 2):
                air.ChannelGet("OutY", u, indices=[0, GLU_], sizes=[512])
                for c in range(512 // 32):
                    tl.store(g + c * 32 + r, tl.load(u + c * 32 + r))
                air.ChannelGet("OutY", u, indices=[0, GLU_], sizes=[512])
                M.glu_expert_round(hh, g, u, s_, sc, t)
            air.ChannelPut("ToAsm", hh, offsets=[0], sizes=[XW_])
            if t == 0:
                air.TokenAcquire("turn_go_empty")
                tl.store(turn_go + tl.arange(0, 16), tl.load(sc + tl.arange(0, 16)))
                air.TokenRelease("turn_go_full")


@triton.jit(do_not_specialize=["pos"])
def decode(WE, WD, X, HCR, C, ST, RW, KV, PLR, pos, NW: tl.constexpr, CFG: tl.constexpr,
           S: tl.constexpr, SM: tl.constexpr):  # fmt: skip
    """NW waves of the layers `configure` set (CFG names the configuration:
    a build's identity), at the token's position pos; layer l's at [l]:

    WE   the experts' blocks [layer * E + expert][G_EXP][4][block]
    WD   the dense units [layer][column][NWD][4][unit]
    X    the streams as HC core records [segments + 1][HC][REC]: the input
         at [0], the output at the last; with the n-gram block [1] is the
         streams behind it, each stream's gate at [D + 2 HC]
    HCR  the mixers' records [layer][2 N_MIX][REC]
    C    the DeltaNet layers' conv caches [layer][1 + NCH][7 HD]: [A | dt |
         norm weight], then per chunk the last three inputs and the four
         taps; the inputs are updated in place
    ST   their states [chunk pair][layer][NV][2][HD x VC] (`wave_pack.states`),
         updated in place
    RW   the attention layers' RoPE weights at pos [layer][3 DH]
    KV   their caches [layer][K, V][KVROWS][DK]: this token's k and v go in
         at row pos
    PLR  the n-gram block's records [N_PLE + HC][REC], a stream's blank record,
         its gate, its chunks (`wave_pack.ple_records`)

    NW is 1: a dispatch's layers are the cores' loop (`configure`'s reps).
    """
    air.backend(use_lock_race_condition_fix_v2=True, merge_contiguous_feeds=False,
                stack_size=8192, opt_args=["-disable-loop-idiom-memcpy"],
                unroll_feed_loops=False)  # fmt: skip
    air.Channel("MIn")
    air.Channel("ToHc")
    air.Channel("XN")
    if PLE_ > 0:
        air.Channel("ResOut", channel_type="npu_dma_packet")
        air.Channel("POut")
    else:
        air.Channel("Out")
    air.Channel("ToGlu")
    air.Channel("ToAsm", channel_type="npu_dma_packet")
    air.Channel("OIn", channel_type="npu_dma_packet")
    if NG_ > 0:
        air.Channel("cIn")
        air.Channel("cOut")
        air.Channel("Kvq", size=[1, 1], broadcast_shape=[1, 4])
        air.Channel("sL3", size=[2])
        air.Channel("sL3o", size=[2])
        air.Channel("sIn", size=[4])
        air.Channel("sOut", size=[4])
        air.Channel("OG", size=[4])
    if NA_ > 0:
        air.Channel("RwIn")
        air.Channel("QBc", size=[1], broadcast_shape=[2])
        air.Channel("KOut")
        air.Channel("KRd")
        air.Channel("VRd")
        air.Channel("KCu", size=[2])
        air.Channel("VCu", size=[2])
        air.Channel("OCu", size=[2])
        air.Channel("SCu", size=[2])
    air.Channel("WEx", size=[4, 2])
    air.Channel("WL1", size=[4, 4])
    air.Channel("XB", size=[4, 1], broadcast_shape=[4, 4])
    air.Channel("OutA", size=[4, 4], channel_type="npu_dma_packet")
    air.Channel("ToMain", size=[4], channel_type="npu_dma_packet")
    air.Channel("OutY", size=[1, 1], broadcast_shape=[1, NDEST_],
                channel_type="npu_dma_packet", tile_dma_channel=1)  # fmt: skip
    for wave in range(NW):
        # memtile 5: the HC core's records (the wave's streams, then each
        # layer's mixers'); the step cores' outputs on to the gate core
        rec5 = air.alloc([REC_], tl.float32, memory_space=air.L2, memtile_col=5)
        for _r in range(NREC_):
            air.ChannelGet("MIn", rec5, offsets=[0], sizes=[REC_])
            air.ChannelPut("ToHc", rec5, offsets=[0], sizes=[REC_])
        if NG_ > 0:
            for _l in range(NG_):
                gb = air.alloc([GI_], tl.bfloat16, memory_space=air.L2, memtile_col=5)
                for q in tl.static_range(4):
                    air.ChannelGet(
                        "OG", gb, indices=[q], offsets=[q * OGW_], sizes=[OGW_]
                    )
                air.ChannelPut("OIn", gb, offsets=[0], sizes=[GI_])
            # memtile 4: the state, a head's four chunks to the step cores
            # (a layer's twice: for its outputs, then for its new state) and
            # back; two host channels each way, two chunks each
            for _h in range(2 * NG_ * NV_):
                sb0 = air.alloc(
                    [2 * ST_], tl.float32, memory_space=air.L2, memtile_col=4
                )
                sb1 = air.alloc(
                    [2 * ST_], tl.float32, memory_space=air.L2, memtile_col=4
                )
                air.ChannelGet("sL3", sb0, indices=[0], offsets=[0], sizes=[2 * ST_])
                air.ChannelGet("sL3", sb1, indices=[1], offsets=[0], sizes=[2 * ST_])
                for q in tl.static_range(2):
                    air.ChannelPut(
                        "sIn", sb0, indices=[q], offsets=[q * ST_], sizes=[ST_]
                    )
                    air.ChannelPut(
                        "sIn", sb1, indices=[2 + q], offsets=[q * ST_], sizes=[ST_]
                    )
            for _h in range(NG_ * NV_):
                so0 = air.alloc(
                    [2 * ST_], tl.float32, memory_space=air.L2, memtile_col=4
                )
                so1 = air.alloc(
                    [2 * ST_], tl.float32, memory_space=air.L2, memtile_col=4
                )
                for q in tl.static_range(2):
                    air.ChannelGet(
                        "sOut", so0, indices=[q], offsets=[q * ST_], sizes=[ST_]
                    )
                    air.ChannelGet(
                        "sOut", so1, indices=[2 + q], offsets=[q * ST_], sizes=[ST_]
                    )
                air.ChannelPut("sL3o", so0, indices=[0], offsets=[0], sizes=[2 * ST_])
                air.ChannelPut("sL3o", so1, indices=[1], offsets=[0], sizes=[2 * ST_])
        if NA_ > 0:
            # memtile 3: the cache to the units; their outputs, in head
            # order, on to the gate core
            om = air.alloc([GI_], tl.bfloat16, memory_space=air.L2, memtile_col=3)
            for _lyr in range(NA_):
                for c in tl.static_range(2):
                    air.ChannelGet("OCu", om, indices=[c], offsets=[0, 0, c * QH_ * DH_],
                                   sizes=[DH_ // 8, QH_, 8], strides=[8, DH_, 1])  # fmt: skip
                air.ChannelPut("OIn", om, offsets=[0], sizes=[GI_])
            T.kv_stream(NBA_)
        # the assemble memtile, per half of a layer (a mixer and what
        # follows it): the mixer's xn (two buffers of two streams), its SiLU,
        # its x, its shared-gate logit; then three x's, the first mixer's
        # sublayer output gated (and two the array takes and does not use),
        # the second's shared expert's and each turn's GLU outputs. Each x
        # down every column, XW wide; one program for both halves (a memtile
        # has 48 buffer descriptors and 64 locks)
        xn0 = air.alloc([XW_], tl.bfloat16, memory_space=air.L2, memtile_col=2)
        xn1 = air.alloc([XW_], tl.bfloat16, memory_space=air.L2, memtile_col=2)
        sb = air.alloc([XW_], tl.bfloat16, memory_space=air.L2, memtile_col=2)
        xb = air.alloc([XW_], tl.bfloat16, memory_space=air.L2, memtile_col=2)
        gsb = air.alloc([XW_], tl.bfloat16, memory_space=air.L2, memtile_col=2)
        pb = air.alloc([XW_], tl.bfloat16, memory_space=air.L2, memtile_col=2)
        qb = air.alloc([3 * I_ + XW_], tl.bfloat16, memory_space=air.L2, memtile_col=2)
        rb = air.alloc([3 * I_ + XW_], tl.bfloat16, memory_space=air.L2, memtile_col=2)
        for _half in range(2 * PW_):
            air.ChannelGet("XN", xn0, offsets=[0], sizes=[XW_])
            air.ChannelGet("XN", xn1, offsets=[0], sizes=[XW_])
            air.ChannelGet("XN", sb, offsets=[0], sizes=[XW_])
            air.ChannelGet("XN", xb, offsets=[0], sizes=[XW_])
            air.ChannelGet("XN", gsb, offsets=[0], sizes=[XW_])
            air.ChannelGet("ToAsm", pb, offsets=[0], sizes=[XW_])
            air.ChannelGet("ToAsm", qb, offsets=[0], sizes=[XW_])
            air.ChannelGet("ToAsm", rb, offsets=[0], sizes=[XW_])
            for i in tl.static_range(4):
                air.ChannelPut("XB", xn0, indices=[i, 0], offsets=[0], sizes=[XW_])
                air.ChannelPut("XB", xn1, indices=[i, 0], offsets=[0], sizes=[XW_])
                air.ChannelPut("XB", sb, indices=[i, 0], offsets=[0], sizes=[XW_])
                air.ChannelPut("XB", xb, indices=[i, 0], offsets=[0], sizes=[XW_])
                air.ChannelPut("XB", pb, indices=[i, 0], offsets=[0], sizes=[XW_])
                air.ChannelPut("XB", qb, indices=[i, 0], offsets=[i * I_], sizes=[XW_])
                air.ChannelPut("XB", rb, indices=[i, 0], offsets=[i * I_], sizes=[XW_])
            air.ChannelPut("ToGlu", gsb, offsets=[0], sizes=[16])
        feed(NBLK_)
        air.herd(A.mvm_core, (pos, 0, PW_), (2, 4), S, name="mvm0", at=(0, 2))
        air.herd(A.mvm_core, (pos, 2, PW_), (2, 4), S, name="mvm2", at=(6, 2))
        gather(NRD_)
        air.herd(hc_core, (pos, PW_), 1, S, name="hc", at=(2, 2))
        if PLE_ > 0:
            air.herd(ple_core, (pos,), 1, S, name="ple", at=(2, 5))
        air.herd(gate_core, (pos, PW_), 1, S, name="gate", at=(2, 4))
        if NG_ > 0:
            air.herd(step_core, (pos,), (1, 4), S, name="step", at=(4, 2))
            air.herd(conv_core, (pos,), 1, S, name="conv", at=(5, 2))
        if NA_ > 0:
            air.herd(T.rope_core, (NA_, ROPE_), 1, S, name="rope", at=(2, 3))
            air.herd(T.qk_core, (pos, 0, NA_, NB_), 1, SM, name="qk0", at=(3, 2))
            air.herd(T.kv_core, (pos, 0, NA_, NB_), 1, SM, name="kv0", at=(3, 3))
            air.herd(T.qk_core, (pos, 1, NA_, NB_), 1, SM, name="qk1", at=(3, 4))
            air.herd(T.kv_core, (pos, 1, NA_, NB_), 1, SM, name="kv1", at=(3, 5))
        scores = air.alloc([16], tl.float32, memory_space=air.L1)
        turn_go = air.alloc([16], tl.float32, memory_space=air.L1)
        # the router writes scores and the GLU core reads them, the GLU core
        # writes turn_go and the router reads it: each handed over with an
        # (empty, full) pair of counting tokens
        air.CountingToken("scores_empty", scores, init=1)
        air.CountingToken("scores_full", scores)
        air.CountingToken("turn_go_empty", turn_go, init=1)
        air.CountingToken("turn_go_full", turn_go)
        air.herd(router_core, (WE, WD, ST, scores, turn_go, wave, PW_), 1, S,
                 name="router", at=(5, 4))  # fmt: skip
        air.herd(glu_core, (scores, turn_go, pos, PW_), 1, S, name="glu", at=(5, 5))
        # host: the wave's streams in and out, its layers' records, its
        # DeltaNet layers' caches and states, its attention layer's cache
        air.ChannelPut("MIn", X, offsets=[0], sizes=[HC_ * REC_])
        air.ChannelPut("MIn", HCR, offsets=[0], sizes=[SEG0_ * HCROW_])
        if PLE_ == 0:
            air.ChannelGet("Out", X, offsets=[1, 0, 0], sizes=[1, HC_, D_],
                           strides=[HC_ * REC_, REC_, 1])  # fmt: skip
        if NG_ > 0:
            air.ChannelPut("cIn", C, offsets=[wave * NG_ * CROW_], sizes=[NG_ * CROW_])
            air.ChannelGet("cOut", C, offsets=[wave * NG_, 1, 0],
                           sizes=[NG_, NCH_, 3 * HD_], strides=[CROW_, CREC_, 1])  # fmt: skip
            # (the state's way in is the router's; one wave a dispatch)
            for h in tl.static_range(2):
                air.ChannelGet("sL3o", ST, indices=[h], offsets=[h * NG_ * (SROW_ // 2)],
                               sizes=[NG_ * (SROW_ // 2)])  # fmt: skip
        if PLE_ > 0:
            # the n-gram block's records; the first segment's streams out,
            # and (once they are) in again as the second's, behind them its
            # layers' records; the second's out
            air.ChannelPut("MIn", PLR, offsets=[0], sizes=[(NPLE_ + HC_) * REC_])
            air.ChannelGet("POut", X, offsets=[1, 0, 0], sizes=[1, HC_, D_ + 32],
                           strides=[HC_ * REC_, REC_, 1])  # fmt: skip
            air.ChannelPut("MIn", X, offsets=[HC_ * REC_], sizes=[HC_ * REC_])
            air.ChannelPut("MIn", HCR, offsets=[SEG0_ * HCROW_],
                           sizes=[(PW_ - SEG0_) * HCROW_])  # fmt: skip
            # (the records the second segment's streams leave in)
            air.ChannelPut("MIn", PLR, offsets=[0], sizes=[HC_ * REC_])
            air.ChannelGet("POut", X, offsets=[2, 0, 0], sizes=[1, HC_, D_ + 32],
                           strides=[HC_ * REC_, REC_, 1])  # fmt: skip
        if NA_ > 0:
            air.ChannelPut(
                "RwIn", RW, offsets=[wave * NA_ * ROPE_W_], sizes=[NA_ * ROPE_W_]
            )
            # (a layer's cache is read once its row at pos is in: the puts
            # wait for the gets ahead of them, so a layer at a time)
            for a in tl.static_range(NA_):
                for kv in tl.static_range(2):  # K, V
                    air.ChannelGet("KOut", KV,
                                   offsets=[(wave * NA_ + a) * 2 + kv, pos, 0], sizes=[1, 1, DK_],
                                   strides=[KVROWS_ * DK_, DK_, 1])  # fmt: skip
                for kv in tl.static_range(2):
                    air.ChannelPut("VRd" if kv else "KRd", KV,
                                   offsets=[((wave * NA_ + a) * 2 + kv) * KVROWS_ * DK_],
                                   sizes=[KVROWS_ * DK_])  # fmt: skip
