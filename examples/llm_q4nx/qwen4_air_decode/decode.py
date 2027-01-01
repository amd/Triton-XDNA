# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The Qwen4 decode's layers as one Triton superkernel on the schedule of
mlir-air's decode (qwen4_35b_a3b_q4nx_decode.py build_module(waves)): NW waves
of 3 Gated DeltaNet layers and an attention layer, the cores and memtiles of
`layer` (the n-gram block on each wave's layer 1), the GEMV array on a GDN
layer's program and the attention layer's; the attention itself on the host
while the dispatch runs (`answer`, with `qwen4_host.attend`).

  decode_sk   the superkernel (its arguments as mlir-air's decode's)
  answer      the host's side of an attention layer during the dispatch
"""

import torch
import triton
import triton.language as tl
from triton.language.extra import air

from . import gdn
from . import layer as L
from .array import BF16, Q4K, Q8, RT, feed, gather, mvm_core, programs
from .layer import AB_N_, D_, DK_, DQ_, HC_, HD_, MISC_LEN_, N_MIX_, NCH_, NV_, R_, REC_

PW, NG = 4, 3  # layers a wave, its GDN layers
NT = 16  # the host attention's threads (mlir-air's hc_host.HOST_THREADS): its key runs
SENT = 0xFFFF  # the host's mark in the outputs it waits for (bf16 NaN)
D, HC, REC, HD, NV, NCH, DQ, DK = 2048, 4, 2560, 128, 32, 64, 4096, 512
PW_, NG_ = tl.constexpr(PW), tl.constexpr(NG)
# rounds: a GDN layer's 119, the attention layer's 6 q k v rounds fewer, 2
# indexer rounds more; units: an attention layer's 32 fewer
NRD_ = tl.constexpr(NG * 119 + 115)
NBLK_ = tl.constexpr(PW * (704 + 2 * 96) - 32)
CONV, GATE, HCC, GLU, ROUTER, ROPE, IDX = (
    L.CONV,
    L.GATE,
    L.HCC,
    L.GLU,
    L.ROUTER,
    L.ROPE,
    L.IDX,
)
HD2 = (8, 8, Q8, HCC, 2048, 0, 0)  # a mixer's down: a stream a column
HU = (16, 1, Q8, HCC, 0, 0, 1)  # its up, the sigmoid applied
GU = (32, 8, Q4K, GLU, 0, 0, 0)  # a turn's gate/up, on the x of rt
DN = (16, 2, Q4K, HCC, 0, 2048, 0)  # its down, each column's expert's input
MOE = [
    HD2,
    HD2,
    HU,
    (8, 8, RT, ROUTER, 0, 0, 0),
    (16, 8, Q8, GLU, 0, 0, 0),
    (8, 2, Q8, HCC, 0, 0, 0),
    GU,
    DN,
    GU,
    DN,
]
TAIL = [(64, 8, Q8, GATE, 0, 0, 0), (64, 16, Q8, HCC, 0, 0, 0)] + MOE
GROUPS = [(0, 1, 0, 0, 0), (1, 1, 0, 0, 0), (2, 1, 0, 0, 0), (3, 3, 0, 0, 0), (6, 1, 0, 0, 0), (7, 1, 0, 0, 0),
          (8, 1, 0, 0, 0), (9, 1, 0, 0, 0), (10, 2, 8, 0, 0), (12, 2, 0, 0, 0), (14, 2, 2, 512, 2048),
          (16, 1, 2, 512, 2048)]  # fmt: skip
ARRAY = programs(
    [
        # a GDN layer: q k v in two phases on one x (the second the rows an
        # attention layer's k v q do not have)
        (
            [HD2, HD2, HU, (80, 8, Q8, CONV, 0, 0, 0), (48, 8, Q8, CONV, 0, 0, 0)]
            + TAIL,
            GROUPS,
        ),
        # the attention layer: k v q, then the indexer's (bf16) on its x
        (
            [HD2, HD2, HU, (80, 8, Q8, ROPE, 0, 0, 0), (32, 8, BF16, IDX, 0, 0, 0)]
            + TAIL,
            GROUPS,
        ),
    ],
    (0,) * NG + (1,),
)


@triton.jit(do_not_specialize=["k1", "fresh"])
def decode_sk(
    WE,
    X,
    WD,
    M,
    HCR,
    CWI,
    SI,
    ATT,
    CWO,
    SO,
    IXO,
    CMD,
    OB,
    TAB,
    PLR,
    k1,
    fresh,
    NW: tl.constexpr,
    PLE: tl.constexpr,
    S: tl.constexpr,
):
    """NW waves of PW layers (NL = NW PW): WE [NL E][G_EXP][4][UNIT] (int8,
    Q4_K blocks packed); X [NW + 1][PW][HC][REC] (float32: X[w][PW - 1] wave
    w's input streams; X[w + 1][j] its layer j's output); WD [NL][4][G_DENSE]
    [4][UNIT] (int8, packed); M [NL][MISC] (bf16); HCR [NL][2 N_MIX][REC];
    CWI, CWO [NW NG][NCH][7 HD] (bf16); SI, SO [NW NG][NV / 2][2][R][HD 32]
    (float32); ATT [NW][DQ + 2 DK], IXO [NW][2][512] (bf16: each attention
    layer's q k v, its indexer's projections, out to the host); CMD [2][16]
    (int32), OB [2][DQ] (bf16): the host's answer; TAB the softplus table;
    PLR [NW][PW][N_PLE][REC] the n-gram block's records (with PLE: layer 1's
    of each wave, zero but in wave 0's). Wave w's first expert row and layer
    are w PW E and w PW, as the decode's rtps ebase and lbase. fresh: 1 when
    the dispatch is the first since the ELF was loaded (layer.gate_core)."""
    # the wave loop left a loop of launches, as the decode's repeat: unrolled
    # into one runtime sequence, a wave awaits the core-started transfers
    # of the wave before, which the sequence cannot see started
    air.backend(
        stack_size=8192,
        opt_args=["-disable-loop-idiom-memcpy"],
        unroll_feed_loops=False,
    )
    L.channels(1, 1)
    for wave in range(NW):
        eb, lb = wave * PW_ * L.E_, wave * PW_
        L.memtiles(PW_, NG_, 1, PLE)
        feed(NBLK_)
        air.herd(mvm_core, (k1, 0, PW_, ARRAY), (2, 4), S, name="mvm0", at=(0, 2))
        air.herd(mvm_core, (k1, 2, PW_, ARRAY), (2, 4), S, name="mvm2", at=(6, 2))
        # after the array: segment code before a herd is what it waits for
        gather(NRD_)
        air.herd(L.hc_core, (k1, PW_, 1, PLE), 1, S, name="hc", at=(2, 2))
        ab_sh = air.alloc([2 * NV_], tl.float32, memory_space=air.L1)
        # each L1 buffer two cores share is handed over with an (empty,
        # full) pair of counting tokens: the writer takes empty and gives
        # full, the reader the reverse
        air.CountingToken("ab_empty", ab_sh, init=1)
        air.CountingToken("ab_full", ab_sh)
        air.herd(
            L.ab_core,
            (ab_sh, k1, PW_, NG_, 1),
            1,
            S,
            name="ab",
            at=(5, 3),
            rounding_mode="downward",
        )
        air.herd(
            L.conv_core,
            (ab_sh, k1, NG_),
            1,
            S,
            name="conv",
            at=(5, 2),
            rounding_mode="downward",
        )
        air.herd(
            L.gate_core,
            (k1, fresh, lb, PW_, NG_),
            1,
            S,
            name="gate",
            at=(2, 4),
            rounding_mode="to_nearest_even",
        )
        air.herd(L.qkv_core, (), 1, S, name="qkv", at=(2, 3))
        air.herd(L.idx_core, (), 1, S, name="idx", at=(2, 5))
        scores = air.alloc([16], tl.float32, memory_space=air.L1)
        turn_go = air.alloc([16], tl.float32, memory_space=air.L1)
        air.CountingToken("scores_empty", scores, init=1)
        air.CountingToken("scores_full", scores)
        air.CountingToken("turn_go_empty", turn_go, init=1)
        air.CountingToken("turn_go_full", turn_go)
        # router.cc sets no rounding mode: its core rounds as reset, down
        air.herd(L.router_core, (WD, WE, scores, turn_go, eb, lb, k1, PW_, NG_), 1, S, name="router", at=(5, 4),
                 rounding_mode="downward")  # fmt: skip
        air.herd(
            L.glu_core,
            (scores, turn_go, k1, PW_),
            1,
            S,
            name="glu",
            at=(5, 5),
            rounding_mode="to_nearest_even",
        )
        relay0 = air.alloc([3 * NV_ * 32], tl.bfloat16, memory_space=air.L1)
        relay1 = air.alloc([2 * NV_ * 32], tl.bfloat16, memory_space=air.L1)
        relay2 = air.alloc([NV_ * 32], tl.bfloat16, memory_space=air.L1)
        # relay i: step core i + 1 writes it, step core i reads it
        air.CountingToken("relay0_empty", relay0, init=1)
        air.CountingToken("relay0_full", relay0)
        air.CountingToken("relay1_empty", relay1, init=1)
        air.CountingToken("relay1_full", relay1)
        air.CountingToken("relay2_empty", relay2, init=1)
        air.CountingToken("relay2_full", relay2)
        air.herd(
            L.step_first,
            (relay0, k1, NG_),
            1,
            S,
            name="step0",
            at=(4, 2),
            rounding_mode="downward",
        )
        air.herd(
            L.step_mid,
            (relay1, relay0, k1, 1, NG_, "relay1", "relay0"),
            1,
            S,
            name="step1",
            at=(4, 3),
            rounding_mode="downward",
        )
        air.herd(
            L.step_mid,
            (relay2, relay1, k1, 2, NG_, "relay2", "relay1"),
            1,
            S,
            name="step2",
            at=(4, 4),
            rounding_mode="downward",
        )
        air.herd(
            L.step_last,
            (relay2, k1, NG_),
            1,
            S,
            name="step3",
            at=(4, 5),
            rounding_mode="downward",
        )
        seen = air.alloc([16], tl.int32, memory_space=air.L1)
        # the receiver writes seen, the issuer reads it
        air.CountingToken("seen_empty", seen, init=1)
        air.CountingToken("seen_full", seen)
        air.herd(L.issuer, (CMD, OB, seen, lb), 1, S, name="issuer", at=(3, 2))
        air.herd(L.receiver, (seen, lb), 1, S, name="receiver", at=(3, 3))
        # the host side: the conv caches out, the streams in and the layers'
        # out, the states; each layer's inputs in the cores' order, the
        # attention layer's projections out
        g0 = wave * NG_  # the wave's first GDN layer
        air.ChannelGet(
            "CWOut",
            CWO,
            offsets=[g0 * NCH_, 0],
            sizes=[NG_ * NCH_, 3 * HD_],
            strides=[7 * HD_, 1],
        )
        air.ChannelPut(
            "MIn", X, offsets=[(wave * PW_ + PW_ - 1) * HC_ * REC_], sizes=[HC_ * REC_]
        )
        air.ChannelGet(
            "Out",
            X,
            offsets=[(wave + 1) * PW_, 0, 0],
            sizes=[PW_, HC_, D_],
            strides=[HC_ * REC_, REC_, 1],
        )
        s0 = g0 * NV_ // 2
        air.ChannelPut(
            "SL3",
            SI,
            offsets=[s0, 0],
            sizes=[NG_ * NV_ // 2, R_ * HD_ * 32],
            strides=[2 * R_ * HD_ * 32, 1],
        )
        air.ChannelPut(
            "SL3B",
            SI,
            offsets=[s0, R_ * HD_ * 32],
            sizes=[NG_ * NV_ // 2, R_ * HD_ * 32],
            strides=[2 * R_ * HD_ * 32, 1],
        )
        air.ChannelGet(
            "SL3Out",
            SO,
            offsets=[s0, 0],
            sizes=[NG_ * NV_ // 2, R_ * HD_ * 32],
            strides=[2 * R_ * HD_ * 32, 1],
        )
        air.ChannelGet(
            "SL3OutB",
            SO,
            offsets=[s0, R_ * HD_ * 32],
            sizes=[NG_ * NV_ // 2, R_ * HD_ * 32],
            strides=[2 * R_ * HD_ * 32, 1],
        )
        for j in tl.static_range(PW_):
            lyr = wave * PW_ + j
            if j < NG_:
                air.ChannelPut(
                    "CWIn",
                    CWI,
                    offsets=[(g0 + j) * NCH_ * 7 * HD_],
                    sizes=[NCH_ * 7 * HD_],
                )
            if PLE and j == 1:
                air.ChannelPut(
                    "MIn", PLR, offsets=[lyr * L.N_PLE_ * REC_], sizes=[L.N_PLE_ * REC_]
                )
            air.ChannelPut(
                "MIn", HCR, offsets=[lyr * 2 * N_MIX_ * REC_], sizes=[2 * N_MIX_ * REC_]
            )
            air.ChannelPut("ABW", TAB, offsets=[0], sizes=[8192])
            air.ChannelPut("ABW", M, offsets=[lyr * MISC_LEN_ + 128], sizes=[AB_N_])
            air.ChannelPut("MDn", M, offsets=[lyr * MISC_LEN_], sizes=[HD_])
            if j >= NG_:
                air.ChannelGet(
                    "AttOut",
                    ATT,
                    offsets=[wave * (DQ_ + 2 * DK_)],
                    sizes=[DQ_ + 2 * DK_],
                )
                air.ChannelGet("RawOut", IXO, offsets=[wave * 1024], sizes=[1024])


# The longest the host may take, from the attention layer's projections seen
# to CMD sent, with the answer still taken: the issuer and receiver poll CMD a
# bounded number of times (PM_^3 reads, as mlir-air's POLL_MAX ** POLL_DEPTH)
# and past that go on with the attention output they hold (the previous one).
# Measured: an answer 50 ms late is taken, 100 ms late is not.
ANSWER_SAFE = 0.050

# The longest context whose attention the polling thread runs alone (see
# answer): measured in the decode, the workers' wake-up outweighs their share
# below it.
ONE_THREAD_L = 512


def answer(attend, B, att, ixo, ob, cmd, L, seq, timeout=5.0):
    """The host's side of the attention layer while the dispatch runs, as
    attn_host.c attend_layer: wait for the NPU's q k v and indexer
    projections (their first and last words lose the sentinel; each look a
    sync from the device), attend (qwen4_host.attend), then OB, then CMD's
    sequence number. Returns the seconds from the projections seen to CMD
    sent (at most ANSWER_SAFE for the answer to be taken)."""
    import time

    from triton.backends.amd_triton_npu.driver_scope import driver_scope
    from triton.backends.amd_triton_npu.npu_runner import sync_from, sync_to

    a16, x16 = att.view(torch.int16), ixo.view(torch.int16)
    t0 = time.perf_counter()
    while True:
        sync_from(B[7])
        sync_from(B[10])
        if all(int(v) != SENT - 65536 for v in (a16[0], a16[-1], x16[512], x16[-1])):
            break
        if time.perf_counter() - t0 > timeout:
            raise RuntimeError("the attention layer's q, k, v never came")
    t1 = time.perf_counter()
    with driver_scope("cpu"):
        # a short context's attention on the polling thread alone: that
        # thread is hot, the OpenMP workers asleep since the last layer, and
        # waking them costs more than they save (ONE_THREAD_L)
        nth = torch.get_num_threads()
        torch.set_num_threads(1 if L <= ONE_THREAD_L else nth)
        # the output straight into OB's first row
        attend(a16, x16, L, out=ob.view(torch.int16)[:DQ])
        torch.set_num_threads(nth)
    sync_to(B[12])
    cmd[0] = seq
    sync_to(B[11])
    return time.perf_counter() - t1
