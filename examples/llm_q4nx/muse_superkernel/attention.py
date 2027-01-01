# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""mlir-air's bfp16 flash attention (its flash_attn_bfp16, Muse Glimmer's prefill attention) as a Triton superkernel
at head dim 128, following that design at the mlir-air commit utils/mlir-air-hash.txt pins.

Two segment instances u (air.segment), each a 4 x 4 herd: column x takes q block lx * 4 + x of q pass lx, row
(cascade stage) s takes key blocks 4 c + 3 - s; instance u computes the q heads of kv heads g * 2 + u, one per step.
Stages merge their partial (O, max, sum) north to south over the cascade; stage 0 finishes the softmax division,
packs O and sends it out. The cores' kernels are mlir-air's generated assembly (air.generators.fa: the 64 x 64
bfp16 GEMMs, the softmax sweeps, rescale, merge, pack, zero fill, masks and cascade copies), called through
tl.extra.air.extern; the per-row arithmetic between them (the merge factors) is Triton. The transfers and calls
below are those of flash_attn_bfp16's bodies, in their order.

A kernel is built per variant (seq, window, q0, q1, rows): the keys [0, seq), the queries [q0, q1), a sliding
window or none, the operands laid out for `rows` rows. A continuation's halves whose keys a memtile holds take a
run-time build instead (`flash_attn_rt`, ("rt", q passes, window, key cap, rows)): one per number of q passes and
cap, its first q pass a scalar. A prompt runs in blocks (`blocks`), each in one or two
halves (`half_rows`), a half taking the causal or windowed kernel of its rows (`runs`); `variants` lists every
kernel a prompt up to the longest takes.
"""

import os
from pathlib import Path

import numpy as np
import triton
import triton.language as tl
from ml_dtypes import bfloat16
from triton.language.extra import air

from air.generators.assemble import assemble_fa

from . import model as M
from .gemm import GENERATORS, peano_env, sources_key, toolchain_key

NQ = tl.constexpr(4)  # q blocks of a q pass: the herd's columns
NS = tl.constexpr(4)  # cascade stages: the herd's rows
H = tl.constexpr(2)  # segment instances
BW = tl.constexpr(64 * 72)  # bytes of one packed 64 x 64 bfp16 operand
LOWEST = float(np.frombuffer(np.uint16(0xFF7F).tobytes(), bfloat16)[0])
NO_MAX = -(2.0**120)


def _fa_objects(out):
    """air.generators.assemble.assemble_fa in `out`: fa_bfp16.o, fa_qk128.o, fa_maskw.o (and the GLU epilogues)."""
    with peano_env():
        assemble_fa(out)


def gen_fa_bfp16(out):
    """fa_bfp16.o: the 64 x 64 x 64 GEMMs and the softmax / rescale / merge / pack / zero / cascade sweeps."""
    _fa_objects(out)
    return os.path.join(out, "fa_bfp16.o")


def gen_fa_qk128(out):
    """fa_qk128.o: S = Q K^T over head dim 128."""
    _fa_objects(out)
    return os.path.join(out, "fa_qk128.o")


def gen_fa_maskw(out):
    """fa_maskw.o: the sliding window's edge block mask."""
    _fa_objects(out)
    return os.path.join(out, "fa_maskw.o")


def _gen_key():
    """What the generated objects depend on besides the generator functions: the generators' sources and the
    Peano that assembles them."""
    fa = GENERATORS / "fa"
    return (
        sources_key([*sorted(fa.glob("*.py")), GENERATORS / "assemble.py"]),
        toolchain_key(),
    )


_KEY = _gen_key()
FA_O = air.objects("fa_bfp16", gen_fa_bfp16, key=_KEY)
QK128_O = air.objects("fa_qk128", gen_fa_qk128, key=_KEY)
MASKW_O = air.objects("fa_maskw", gen_fa_maskw, key=_KEY)

_bf = tl.bfloat16
_T = (64, 64)  # a 64 x 64 bf16 tile


def _x(name, objs, params):
    return tl.constexpr(air.extern(name, objs, params, no_lock_acquires=True))


QK128 = _x(
    "fa2_qk128_z",
    QK128_O,
    [air.buffer(9216, tl.int8), air.buffer(9216, tl.int8), air.buffer(_T, _bf)],
)
PV = _x(
    "fa2_gemm_impl",
    FA_O,
    [air.buffer(4608, tl.int8), air.buffer(4608, tl.int8), air.buffer(_T, _bf)],
)
SMAX = _x(
    "fa2_smax_asm",
    FA_O,
    [
        air.buffer(_T, _bf),
        air.buffer(512, _bf),
        air.buffer(64, _bf),
        air.buffer(64, _bf),
        air.buffer(544, _bf),
        air.buffer(192, _bf),
    ],
)
SMP = _x(
    "fa2_smp_asm",
    FA_O,
    [
        air.buffer(_T, _bf),
        air.buffer(4608, tl.int8),
        air.buffer(544, _bf),
        air.buffer(64, tl.float32),
        air.buffer(192, _bf),
        air.buffer(64, _bf),
    ],
)
RESC = _x(
    "fa2_resc_asm",
    FA_O,
    [
        air.buffer(_T, _bf),
        air.buffer(_T, _bf),
        air.buffer(64, _bf),
        air.buffer(512, _bf),
        air.buffer(544, _bf),
    ],
)
MERGE = _x(
    "fa2_merge_asm",
    FA_O,
    [
        air.buffer(_T, _bf),
        air.buffer(_T, _bf),
        air.buffer(64, _bf),
        air.buffer(512, _bf),
        air.buffer(_T, _bf),
        air.buffer(64, _bf),
    ],
)
ZERO = _x("fa2_zero8k_asm", FA_O, [air.buffer(_T, _bf)])
CPUT = _x("fa2_cput_asm", FA_O, [air.buffer(_T, _bf)])
CGET = _x("fa2_cget_asm", FA_O, [air.buffer(_T, _bf)])
INIT = _x("fa2_init_asm", FA_O, [air.buffer(192, _bf)])
MASK = _x("fa2_mask_asm", FA_O, [air.buffer(_T, _bf)])
MASKW = _x("fa2_maskw_asm", MASKW_O, [air.buffer(_T, _bf)])
PK = _x("fa2_pk_asm", FA_O, [air.buffer(_T, _bf), air.buffer(4608, tl.int8)])


@triton.jit
def _exp_d(a, b, LOWEST_: tl.constexpr):
    # exp2(a - b), the difference in bf16 and floored at LOWEST
    return tl.math.exp2(
        tl.maximum(a - b, LOWEST_, propagate_nan=tl.PropagateNan.ALL).to(tl.float32)
    ).to(tl.bfloat16)


@triton.jit(noinline=True)
def _merge_factors(up_c, sp_c, up, sp, up_s, rc, rl, st):
    """flash_attn_bfp16._merge_factors: max and sum of two partial softmaxes (the north neighbour's up_c, sp_c and
    this core's up, sp): up = max, rc / rl = the neighbour's / this core's rescale factor, sp_c = sp_c * rc + sp *
    rl (each product added in f32)."""
    r = tl.arange(0, 64)
    tl.store(up_s + r, tl.load(up + r))
    tl.store(
        up + r,
        tl.maximum(
            tl.load(up_c + r), tl.load(up + r), propagate_nan=tl.PropagateNan.ALL
        ),
    )
    tl.store(rc + r, _exp_d(tl.load(up_c + r), tl.load(up + r), -3.3895313892515355e38))
    tl.store(rl + r, _exp_d(tl.load(up_s + r), tl.load(up + r), -3.3895313892515355e38))
    tl.store(
        st + r,
        (tl.load(sp_c + r).to(tl.float32) * tl.load(rc + r).to(tl.float32)).to(
            tl.bfloat16
        ),
    )
    tl.store(
        st + r,
        (
            tl.load(sp + r).to(tl.float32) * tl.load(rl + r).to(tl.float32)
            + tl.load(st + r).to(tl.float32)
        ).to(tl.bfloat16),
    )
    tl.store(sp_c + r, tl.load(st + r))


@triton.jit(noinline=True)
def merge_factors_final(up_c, sp_c, up, sp, up_s, rc, rl, st, inv):
    """merge_factors, then both factors divided by the sum: the merged O is final."""
    r = tl.arange(0, 64)
    tl.store(up_s + r, tl.load(up + r))
    tl.store(
        up + r,
        tl.maximum(
            tl.load(up_c + r), tl.load(up + r), propagate_nan=tl.PropagateNan.ALL
        ),
    )
    tl.store(rc + r, _exp_d(tl.load(up_c + r), tl.load(up + r), -3.3895313892515355e38))
    tl.store(rl + r, _exp_d(tl.load(up_s + r), tl.load(up + r), -3.3895313892515355e38))
    tl.store(
        st + r,
        (tl.load(sp_c + r).to(tl.float32) * tl.load(rc + r).to(tl.float32)).to(
            tl.bfloat16
        ),
    )
    tl.store(
        st + r,
        (
            tl.load(sp + r).to(tl.float32) * tl.load(rl + r).to(tl.float32)
            + tl.load(st + r).to(tl.float32)
        ).to(tl.bfloat16),
    )
    tl.store(sp_c + r, tl.load(st + r))
    tl.store(inv + r, (1.0 / tl.load(sp_c + r).to(tl.float32)).to(tl.bfloat16))
    tl.store(rc + r, tl.load(rc + r) * tl.load(inv + r))
    tl.store(rl + r, tl.load(rl + r) * tl.load(inv + r))


@triton.jit
def _get_kv(buf, seg_x, tx, ty, SIZE: tl.constexpr):
    """The K|V block of the core's stage (KV2L1_<stage>)."""
    if ty == 0:
        air.ChannelGet("KV2L1_0", buf, indices=[seg_x, ty, tx], sizes=[SIZE])
    if ty == 1:
        air.ChannelGet("KV2L1_1", buf, indices=[seg_x, ty, tx], sizes=[SIZE])
    if ty == 2:
        air.ChannelGet("KV2L1_2", buf, indices=[seg_x, ty, tx], sizes=[SIZE])
    if ty == 3:
        air.ChannelGet("KV2L1_3", buf, indices=[seg_x, ty, tx], sizes=[SIZE])


@triton.jit
def _qk_sm(
    qs,
    kb,
    g_t,
    q_block,
    kv_block,
    up,
    r_tmp,
    rep,
    cst,
    mt,
    ka,
    rsb,
    sp,
    WB: tl.constexpr,
):
    """S = Q K^T; the online softmax: up = max(up, row max), r = exp2(old up - up), P = exp2(S - up) as the PV
    GEMM's A in ka, sp = sp * r + row sum of P."""
    air.call(QK128, qs, kb, g_t)
    if q_block == kv_block:
        air.call(MASK, g_t)
    if WB:
        if kv_block + WB == q_block:
            air.call(MASKW, g_t)
    air.call(SMAX, g_t, mt, up, r_tmp, rep, cst)
    air.call(SMP, g_t, ka, rep, rsb, cst, sp)


@triton.jit
def _pv(gp0, gp1, r_tmp, mt, rep, ka, vb0, vb1):
    """O = O * r + P V, by halves; resc skips O * 1 when no row max moved."""
    air.call(RESC, gp0, gp0, r_tmp, mt, rep)
    air.call(PV, ka, vb0, gp0)
    air.call(RESC, gp1, gp1, r_tmp, mt, rep)
    air.call(PV, ka, vb1, gp1)


@triton.jit
def _chunk(
    chunk,
    lx,
    seg_x,
    tx,
    ty,
    qs,
    kb,
    vb0,
    vb1,
    g_t,
    gp0,
    gp1,
    up,
    sp,
    ka,
    rep,
    mt,
    rsb,
    cst,
    WB: tl.constexpr,
):
    """flash_attn_bfp16's chunk_body at head dim 128 (NJ 1): K, S = Q K^T and the online softmax where the block is
    in the q block's view, V^T, then O = O * r + P V by halves."""
    q_block = lx * 4 + tx
    kv_block = chunk * 4 + 3 - ty
    _get_kv(kb, seg_x, tx, ty, 9216)  # K
    r_tmp = air.alloc([64], tl.bfloat16, memory_space=air.L1)
    # the block is in the q block's view: not after its diagonal, not before its window (nested branches, as
    # flash_attn_bfp16's _when)
    if q_block >= kv_block:
        if WB:
            if kv_block + WB >= q_block:
                _qk_sm(
                    qs,
                    kb,
                    g_t,
                    q_block,
                    kv_block,
                    up,
                    r_tmp,
                    rep,
                    cst,
                    mt,
                    ka,
                    rsb,
                    sp,
                    WB,
                )
        else:
            _qk_sm(
                qs, kb, g_t, q_block, kv_block, up, r_tmp, rep, cst, mt, ka, rsb, sp, WB
            )
    _get_kv(vb0, seg_x, tx, ty, 4608)  # V^T
    _get_kv(vb1, seg_x, tx, ty, 4608)
    if q_block >= kv_block:
        if WB:
            if kv_block + WB >= q_block:
                _pv(gp0, gp1, r_tmp, mt, rep, ka, vb0, vb1)
        else:
            _pv(gp0, gp1, r_tmp, mt, rep, ka, vb0, vb1)


@triton.jit
def _pair(
    c2,
    lx,
    seg_x,
    tx,
    ty,
    qs,
    kb,
    vb0,
    vb1,
    g_t,
    gp0,
    gp1,
    up,
    sp,
    ka,
    rep,
    mt,
    rsb,
    cst,
    WB: tl.constexpr,
):
    _chunk(
        c2 * 2,
        lx,
        seg_x,
        tx,
        ty,
        qs,
        kb,
        vb0,
        vb1,
        g_t,
        gp0,
        gp1,
        up,
        sp,
        ka,
        rep,
        mt,
        rsb,
        cst,
        WB,
    )
    _chunk(
        c2 * 2 + 1,
        lx,
        seg_x,
        tx,
        ty,
        qs,
        kb,
        vb0,
        vb1,
        g_t,
        gp0,
        gp1,
        up,
        sp,
        ka,
        rep,
        mt,
        rsb,
        cst,
        WB,
    )


@triton.constexpr_function
def _chan(name, sfx):
    """Channel `name` of a run-time build's instance (sfx "_0" / "_1"), or the one channel of that name."""
    return f"{name}{sfx}"


@triton.jit
def _qpass(
    lx,
    seg_x,
    tx,
    ty,
    qs,
    kb,
    vb0,
    vb1,
    g_t,
    gp0,
    gp1,
    up,
    sp,
    ka,
    rep,
    mt,
    rsb,
    cst,
    mga,
    up_c,
    sp_c,
    up_s,
    rc,
    rl,
    st,
    inv,
    r,
    CPS: tl.constexpr,
    WB: tl.constexpr,
    FILL: tl.constexpr,
    STREAM: tl.constexpr,
    CL: tl.constexpr,
    CH: tl.constexpr,
    RT: tl.constexpr,
    CUP: tl.constexpr,
    CSP: tl.constexpr,
    G2L: tl.constexpr,
):
    """A core's q pass lx: its chunks, then the cascade's merge (CUP, CSP, G2L: the instance's cascade and output
    channels)."""
    air.call(ZERO, gp0)
    air.call(ZERO, gp1)
    tl.store(sp + r, tl.full([64], 0.0, tl.bfloat16))
    tl.store(up + r, tl.full([64], FILL, tl.bfloat16))
    air.ChannelGet("Q2L1", qs, indices=[seg_x, ty, tx], sizes=[9216])
    if STREAM:
        # every pair of [CL, CH); _chunk skips the blocks out of the q block's view
        for c2 in range(CL // 2, CH // 2):
            _pair(
                c2,
                lx,
                seg_x,
                tx,
                ty,
                qs,
                kb,
                vb0,
                vb1,
                g_t,
                gp0,
                gp1,
                up,
                sp,
                ka,
                rep,
                mt,
                rsb,
                cst,
                WB,
            )
    elif RT:
        # a run-time build's pass: the pairs up to its diagonal; with a window, those the memtile relays
        for c2 in range(lx // 2 + 1):
            if WB:
                if c2 * 2 + 1 + WB // 4 >= lx:
                    _pair(
                        c2,
                        lx,
                        seg_x,
                        tx,
                        ty,
                        qs,
                        kb,
                        vb0,
                        vb1,
                        g_t,
                        gp0,
                        gp1,
                        up,
                        sp,
                        ka,
                        rep,
                        mt,
                        rsb,
                        cst,
                        WB,
                    )
            else:
                _pair(
                    c2,
                    lx,
                    seg_x,
                    tx,
                    ty,
                    qs,
                    kb,
                    vb0,
                    vb1,
                    g_t,
                    gp0,
                    gp1,
                    up,
                    sp,
                    ka,
                    rep,
                    mt,
                    rsb,
                    cst,
                    WB,
                )
    else:
        for c2 in range(CPS // 2):
            # the pairs the memtile relays in this pass (c_lo, nch): nested branches
            if c2 * 2 <= lx:
                if WB:
                    if c2 * 2 + 1 + WB // 4 >= lx:
                        _pair(
                            c2,
                            lx,
                            seg_x,
                            tx,
                            ty,
                            qs,
                            kb,
                            vb0,
                            vb1,
                            g_t,
                            gp0,
                            gp1,
                            up,
                            sp,
                            ka,
                            rep,
                            mt,
                            rsb,
                            cst,
                            WB,
                        )
                else:
                    _pair(
                        c2,
                        lx,
                        seg_x,
                        tx,
                        ty,
                        qs,
                        kb,
                        vb0,
                        vb1,
                        g_t,
                        gp0,
                        gp1,
                        up,
                        sp,
                        ka,
                        rep,
                        mt,
                        rsb,
                        cst,
                        WB,
                    )
    # the cascade: the north stage sends (max, sum, O halves); the others merge, stage 0 finishing
    if ty == 3:
        air.ChannelPut(CUP, up, indices=[tx, ty - 1], sizes=[64])
        air.ChannelPut(CSP, sp, indices=[tx, ty - 1], sizes=[64])
        air.call(CPUT, gp0)
        air.call(CPUT, gp1)
    else:
        air.ChannelGet(CUP, up_c, indices=[tx, ty], sizes=[64])
        air.ChannelGet(CSP, sp_c, indices=[tx, ty], sizes=[64])
        if ty == 0:
            merge_factors_final(up_c, sp_c, up, sp, up_s, rc, rl, st, inv)
        else:
            _merge_factors(up_c, sp_c, up, sp, up_s, rc, rl, st)
            air.ChannelPut(CUP, up, indices=[tx, ty - 1], sizes=[64])
            air.ChannelPut(CSP, sp_c, indices=[tx, ty - 1], sizes=[64])
        air.call(CGET, g_t)
        air.call(MERGE, g_t, g_t, rc, mga, gp0, rl)
        if ty == 0:
            air.call(PK, g_t, ka)  # the packed O half
            air.ChannelPut(G2L, ka, indices=[tx, 0], sizes=[4608])
        else:
            air.call(CPUT, g_t)
        air.call(CGET, g_t)
        air.call(MERGE, g_t, g_t, rc, mga, gp1, rl)
        if ty == 0:
            air.call(PK, g_t, ka)
            air.ChannelPut(G2L, ka, indices=[tx, 0], sizes=[4608])
        else:
            air.call(CPUT, g_t)


@triton.jit
def core(
    seg_x,
    qs,
    kb,
    vb0,
    vb1,
    NG: tl.constexpr,
    LX0: tl.constexpr,
    LX1: tl.constexpr,
    CPS: tl.constexpr,
    WB: tl.constexpr,
    FILL: tl.constexpr,
    STREAM: tl.constexpr,
    CL: tl.constexpr,
    CH: tl.constexpr,
    lx0=0,
    RT: tl.constexpr = 0,
    NLX: tl.constexpr = 0,
    SFX: tl.constexpr = "",
):
    """A core of the herd (column tx: a q block, row ty: a cascade stage). A run-time build's (RT) passes are NLX
    from lx0, its cascade and output channels those of its instance (SFX)."""
    tx = air.herd_id(0)
    ty = air.herd_id(1)
    g_t = air.alloc(
        [64, 64], tl.bfloat16, memory_space=air.L1
    )  # S, P's scratch, the merged O
    gp0 = air.alloc(
        [64, 64], tl.bfloat16, memory_space=air.L1
    )  # O, as its 64-column halves
    gp1 = air.alloc([64, 64], tl.bfloat16, memory_space=air.L1)
    up = air.alloc([64], tl.bfloat16, memory_space=air.L1)  # running max
    sp = air.alloc([64], tl.bfloat16, memory_space=air.L1)  # running sum
    ka = air.alloc(
        [4608], tl.int8, memory_space=air.L1
    )  # K as B, then P as A, then the packed O
    rep = air.alloc(
        [544], tl.bfloat16, memory_space=air.L1
    )  # per-row values over 8 lanes
    mt = air.alloc(
        [512], tl.bfloat16, memory_space=air.L1
    )  # tile maxima; the rescale's scratch
    rsb = air.alloc([64], tl.float32, memory_space=air.L1)  # row sums of P
    cst = air.alloc(
        [192], tl.bfloat16, memory_space=air.L1
    )  # the row-sum vmac's ones rows; r copy
    mga = air.alloc([512], tl.bfloat16, memory_space=air.L1)  # the merge's scratch
    up_c = air.alloc([64], tl.bfloat16, memory_space=air.L1)
    sp_c = air.alloc([64], tl.bfloat16, memory_space=air.L1)
    up_s = air.alloc([64], tl.bfloat16, memory_space=air.L1)
    rc = air.alloc([64], tl.bfloat16, memory_space=air.L1)
    rl = air.alloc([64], tl.bfloat16, memory_space=air.L1)
    st = air.alloc([64], tl.bfloat16, memory_space=air.L1)
    inv = air.alloc([64], tl.bfloat16, memory_space=air.L1)
    air.call(INIT, cst)
    r = tl.arange(0, 64)
    for _g in range(NG):
        if RT:
            for lxi in range(NLX):
                _qpass(
                    lx0 + lxi,
                    seg_x,
                    tx,
                    ty,
                    qs,
                    kb,
                    vb0,
                    vb1,
                    g_t,
                    gp0,
                    gp1,
                    up,
                    sp,
                    ka,
                    rep,
                    mt,
                    rsb,
                    cst,
                    mga,
                    up_c,
                    sp_c,
                    up_s,
                    rc,
                    rl,
                    st,
                    inv,
                    r,
                    CPS,
                    WB,
                    FILL,
                    STREAM,
                    CL,
                    CH,
                    RT,
                    _chan("cascade_up", SFX),
                    _chan("cascade_sp", SFX),
                    _chan("Gp2L2", SFX),
                )
        else:
            for lx in range(LX0, LX1):
                _qpass(
                    lx,
                    seg_x,
                    tx,
                    ty,
                    qs,
                    kb,
                    vb0,
                    vb1,
                    g_t,
                    gp0,
                    gp1,
                    up,
                    sp,
                    ka,
                    rep,
                    mt,
                    rsb,
                    cst,
                    mga,
                    up_c,
                    sp_c,
                    up_s,
                    rc,
                    rl,
                    st,
                    inv,
                    r,
                    CPS,
                    WB,
                    FILL,
                    STREAM,
                    CL,
                    CH,
                    RT,
                    _chan("cascade_up", SFX),
                    _chan("cascade_sp", SFX),
                    _chan("Gp2L2", SFX),
                )


@triton.constexpr_function
def _view(shape, starts, sizes, perm):
    st = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        st[i] = st[i + 1] * shape[i + 1]
    return (
        tuple(starts[p] for p in perm),
        tuple(sizes[p] for p in perm),
        tuple(st[p] for p in perm),
    )


@triton.constexpr_function
def v_off(shape, starts, sizes, perm):
    """air.api's view: tensor `shape` (row major) sliced at `starts` / `sizes` and transposed by `perm`; its
    transfer's offsets (v_size, v_stride: its sizes and strides)."""
    return _view(shape, starts, sizes, perm)[0]


@triton.constexpr_function
def v_size(shape, starts, sizes, perm):
    return _view(shape, starts, sizes, perm)[1]


@triton.constexpr_function
def v_stride(shape, starts, sizes, perm):
    return _view(shape, starts, sizes, perm)[2]


@triton.constexpr_function
def rep_off(n, shape, starts, sizes, perm):
    """v_off's view under a leading axis of n repeats (air.api's broadcast_to: stride 0); rep_size, rep_stride
    likewise."""
    return (0,) + _view(shape, starts, sizes, perm)[0]


@triton.constexpr_function
def rep_size(n, shape, starts, sizes, perm):
    return (n,) + _view(shape, starts, sizes, perm)[1]


@triton.constexpr_function
def rep_stride(n, shape, starts, sizes, perm):
    return (0,) + _view(shape, starts, sizes, perm)[2]


@triton.constexpr_function
def c_lo(lx, WB):
    """The first chunk relayed in q pass lx: with a window, the pair holding the pass's first block in it."""
    return max(0, (lx - WB // 4) // 2 * 2) if WB else 0


@triton.constexpr_function
def nch(lx):
    """Chunks relayed in q pass lx (causal): whole pairs."""
    return (lx // 2 + 1) * 2


@triton.jit
def _relay(
    s: tl.constexpr, kb, seg_x, LX0: tl.constexpr, LX1: tl.constexpr, WB: tl.constexpr
):
    for lx in tl.static_range(LX0, LX1):
        air.ChannelPut(
            _kv2l1(s),
            kb,
            indices=[seg_x, 0, 0],
            offsets=[2 * c_lo(lx, WB) * 9216],
            sizes=[2 * (nch(lx) - c_lo(lx, WB)) * 9216],
            strides=[1],
        )


@triton.constexpr_function
def _kv2l1(s):
    return f"KV2L1_{s}"


@triton.constexpr_function
def _kvin(s):
    return f"KVIn_{s}"


@triton.constexpr_function
def _qin(x):
    return f"QIn_{x}"


@triton.constexpr_function
def _gpout(x):
    return f"GpOut_{x}"


@triton.jit
def _q_feed(
    qp,
    u,
    x,
    g,
    lx0,
    G: tl.constexpr,
    GQA: tl.constexpr,
    NLXA: tl.constexpr,
    LX0: tl.constexpr,
    NLX: tl.constexpr,
    RT: tl.constexpr,
):
    """Step g's q blocks of instance u's q head for column x: NLX q passes from LX0 (a run-time build's from
    lx0)."""
    QW: tl.constexpr = 9216
    o: tl.constexpr = v_off(
        (2, G, GQA, NLXA, 4, QW),
        (u, g % G, g // G, LX0, x, 0),
        (1, 1, 1, NLX, 1, QW),
        (2, 1, 0, 3, 4, 5),
    )
    air.ChannelPut(
        _qin(x),
        qp,
        indices=[u],
        offsets=[o[0], o[1], o[2], lx0 if RT else o[3], o[4], o[5]],
        sizes=v_size(
            (2, G, GQA, NLXA, 4, QW),
            (u, g % G, g // G, LX0, x, 0),
            (1, 1, 1, NLX, 1, QW),
            (2, 1, 0, 3, 4, 5),
        ),
        strides=v_stride(
            (2, G, GQA, NLXA, 4, QW),
            (u, g % G, g // G, LX0, x, 0),
            (1, 1, 1, NLX, 1, QW),
            (2, 1, 0, 3, 4, 5),
        ),
    )


@triton.jit
def _pa_drain(
    pa,
    u,
    x,
    lx0,
    G: tl.constexpr,
    GQA: tl.constexpr,
    NLXA: tl.constexpr,
    LX0: tl.constexpr,
    NLX: tl.constexpr,
    RT: tl.constexpr,
):
    """Instance u's output blocks of column x into pa: NLX q passes from LX0 (a run-time build's from lx0)."""
    o: tl.constexpr = v_off(
        (NLXA, 4, 2, G, GQA, 2 * 4608),
        (LX0, x, u, 0, 0, 0),
        (NLX, 1, 1, G, GQA, 2 * 4608),
        (4, 3, 0, 1, 2, 5),
    )
    air.ChannelGet(
        _gpout(x),
        pa,
        indices=[u],
        offsets=[o[0], o[1], lx0 if RT else o[2], o[3], o[4], o[5]],
        sizes=v_size(
            (NLXA, 4, 2, G, GQA, 2 * 4608),
            (LX0, x, u, 0, 0, 0),
            (NLX, 1, 1, G, GQA, 2 * 4608),
            (4, 3, 0, 1, 2, 5),
        ),
        strides=v_stride(
            (NLXA, 4, 2, G, GQA, 2 * 4608),
            (LX0, x, u, 0, 0, 0),
            (NLX, 1, 1, G, GQA, 2 * 4608),
            (4, 3, 0, 1, 2, 5),
        ),
    )


@triton.jit
def _instance(
    seg_x,
    lx0,
    kc,
    cl,
    nr,
    NG: tl.constexpr,
    CPS: tl.constexpr,
    LX0: tl.constexpr,
    LX1: tl.constexpr,
    NBUF: tl.constexpr,
    WB: tl.constexpr,
    FILL: tl.constexpr,
    STREAM: tl.constexpr,
    CL: tl.constexpr,
    CH: tl.constexpr,
    KW: tl.constexpr,
    NWIN: tl.constexpr,
    PING: tl.constexpr,
    S: tl.constexpr,
    RT: tl.constexpr,
    NLX: tl.constexpr,
    SFX: tl.constexpr,
    HERD: tl.constexpr,
):
    """A segment instance's code: its memtile buffers, the K|V loads and relays, the q blocks, its herd and the
    output blocks. A run-time build's relays take the passes' key blocks from the scalars (their bounds computed
    here, before the loops), its loads the KC blocks up to the last pass's diagonal."""
    QW: tl.constexpr = 9216
    NB: tl.constexpr = 2 * CPS
    NP: tl.constexpr = NLX if RT else LX1 - LX0
    # a stage's K|V blocks, or under STREAM a window of them (two buffers when they alternate)
    NL2: tl.constexpr = (1 + PING) if STREAM else NBUF
    kv_l2 = ()
    for s in tl.static_range(4):
        for b in tl.static_range(NL2):
            kv_l2 = kv_l2 + (
                air.alloc(
                    [2 * KW * QW if STREAM else NB * QW],
                    tl.int8,
                    memory_space=air.L2,
                ),
            )
    q_l2 = ()
    for x in tl.static_range(4):
        q_l2 = q_l2 + (air.alloc([QW], tl.int8, memory_space=air.L2),)
    gp_l2 = ()
    for x in tl.static_range(4):
        gp_l2 = gp_l2 + (air.alloc([2, 4608], tl.int8, memory_space=air.L2),)
    qs = air.alloc([QW], tl.int8, memory_space=air.L1, per_core=True)
    kb = air.alloc([QW], tl.int8, memory_space=air.L1, per_core=True)
    vb0 = air.alloc([BW], tl.int8, memory_space=air.L1, per_core=True)
    vb1 = air.alloc([BW], tl.int8, memory_space=air.L1, per_core=True)
    if RT:
        # pass i's relayed blocks [c_lo, nch) and a step's loaded blocks, in bytes (blocks times K and V^T)
        lo = ()
        n = ()
        for i in tl.static_range(NLX):
            if WB:
                lo = lo + (cl[i] * (2 * QW),)
                n = n + (nr[i] * (2 * QW),)
            else:
                lo = lo + (0,)
                n = n + ((((lx0 + i) // 2 + 1) * 2) * (2 * QW),)
        load = kc * (2 * QW)
    # K|V: a kv-head step's blocks of stage s loaded once, relayed per q pass
    for s in tl.static_range(4):
        if STREAM:
            # per step and q pass the same windows of blocks [CL, CH), each loaded and relayed whole
            for _i in range(NG * (LX1 - LX0) * NWIN // NL2):
                for b in tl.static_range(NL2):
                    air.ChannelGet(
                        _kvin(s),
                        kv_l2[s * NL2 + b],
                        indices=[seg_x],
                        offsets=[0],
                        sizes=[2 * KW * QW],
                    )
                    air.ChannelPut(
                        _kv2l1(s),
                        kv_l2[s * NL2 + b],
                        indices=[seg_x, 0, 0],
                        offsets=[0],
                        sizes=[2 * KW * QW],
                    )
        elif RT:
            for _g in range(NG // NBUF):
                for b in tl.static_range(NBUF):
                    air.ChannelGet(
                        _kvin(s),
                        kv_l2[s * NBUF + b],
                        indices=[seg_x],
                        offsets=[0],
                        sizes=[load],
                    )
                    for i in tl.static_range(NLX):
                        air.ChannelPut(
                            _kv2l1(s),
                            kv_l2[s * NBUF + b],
                            indices=[seg_x, 0, 0],
                            offsets=[lo[i]],
                            sizes=[n[i]],
                            strides=[1],
                        )
        elif NBUF == 1:
            for _g in range(NG):
                air.ChannelGet(
                    _kvin(s),
                    kv_l2[s],
                    indices=[seg_x],
                    offsets=[0],
                    sizes=[NB * QW],
                )
                _relay(s, kv_l2[s], seg_x, LX0, LX1, WB)
        else:
            for _g2 in range(NG // 2):
                for b in tl.static_range(2):
                    air.ChannelGet(
                        _kvin(s),
                        kv_l2[s * 2 + b],
                        indices=[seg_x],
                        offsets=[0],
                        sizes=[NB * QW],
                    )
                    _relay(s, kv_l2[s * 2 + b], seg_x, LX0, LX1, WB)
    for x in tl.static_range(4):
        for _ in range(NG * NP):
            air.ChannelGet(_qin(x), q_l2[x], indices=[seg_x], offsets=[0], sizes=[QW])
            air.ChannelPut(
                "Q2L1", q_l2[x], indices=[seg_x, 0, x], offsets=[0], sizes=[QW]
            )
    air.herd(
        core,
        (
            seg_x,
            qs,
            kb,
            vb0,
            vb1,
            NG,
            LX0,
            LX1,
            CPS,
            WB,
            FILL,
            STREAM,
            CL,
            CH,
            lx0,
            RT,
            NLX,
            SFX,
        ),
        (4, 4),
        S,
        name=HERD,
    )
    for x in tl.static_range(4):
        for _ in range(NG * NP):
            for j in tl.static_range(2):
                air.ChannelGet(
                    _chan("Gp2L2", SFX),
                    gp_l2[x],
                    indices=[x, 0],
                    offsets=[j, 0],
                    sizes=[1, 4608],
                    strides=[4608, 1],
                )
            air.ChannelPut(
                _gpout(x),
                gp_l2[x],
                indices=[seg_x],
                offsets=[0, 0],
                sizes=[2, 4608],
                strides=[4608, 1],
            )


@triton.jit
def _attn(
    qp,
    kvp,
    pa,
    lx0,
    kc,
    cl,
    nr,
    G: tl.constexpr,
    GQA: tl.constexpr,
    NLXA: tl.constexpr,
    CPSA: tl.constexpr,
    CPS: tl.constexpr,
    LX0: tl.constexpr,
    LX1: tl.constexpr,
    NBUF: tl.constexpr,
    WB: tl.constexpr,
    FILL: tl.constexpr,
    STREAM: tl.constexpr,
    SPLIT: tl.constexpr,
    CL: tl.constexpr,
    CH: tl.constexpr,
    KW: tl.constexpr,
    NWIN: tl.constexpr,
    PING: tl.constexpr,
    S: tl.constexpr,
    RT: tl.constexpr,
    NLX: tl.constexpr,
):
    """flash_attn_bfp16.bodies at head dim 128, causal: qp [heads in q_order][q block][9216], kvp [kv head][block]
    [K | V^T][9216] (bfp16 bytes), pa [q block][head (q_order)][2 x 4608]. With RT, its run-time mode: NLX q passes
    from lx0 over the keys up to their last row (kc, cl, nr: `runtime_args`'), the two instances two herds of one
    segment, the transfers a step at a time."""
    # rt_attn.build's XRTBackend: no L2 ping-pong (the memtile buffers are the design's), the feeds as written
    air.backend(
        omit_pingpong="L2",
        unroll_feed_loops=False,
        merge_contiguous_feeds=False,
        stack_size=2048,
    )
    QW: tl.constexpr = 9216
    NG: tl.constexpr = G * GQA
    NP: tl.constexpr = NLX if RT else LX1 - LX0
    if not RT:
        air.segment([2, 1])
    for s in tl.static_range(4):
        air.Channel(_kv2l1(s), size=[2, 1, 1], broadcast_shape=[2, 1, 4])
    for s in tl.static_range(4):
        air.Channel(_kvin(s), size=[2])
    air.Channel("Q2L1", size=[2, 1, 4], broadcast_shape=[2, 4, 4])
    for x in tl.static_range(4):
        air.Channel(_qin(x), size=[2])
    if RT:
        for u in tl.static_range(2):
            air.Channel(
                _chan("cascade_up", _sfx(u)), size=[4, 3], channel_type="npu_cascade"
            )
            air.Channel(
                _chan("cascade_sp", _sfx(u)), size=[4, 3], channel_type="npu_cascade"
            )
            air.Channel(_chan("Gp2L2", _sfx(u)), size=[4, 1])
    else:
        air.Channel("cascade_up", size=[4, 3], channel_type="npu_cascade")
        air.Channel("cascade_sp", size=[4, 3], channel_type="npu_cascade")
        air.Channel("Gp2L2", size=[4, 1])
    for x in tl.static_range(4):
        air.Channel(_gpout(x), size=[2])
    for wave in range(1):
        if SPLIT + STREAM + RT:
            # the host's feeds a step (j * G + g) at a time across the channels: per step, instance u's q head of
            # column x, and its kv head's K|V blocks of stage s ([CL, CH) once per q pass under STREAM; a run-time
            # build's the KC blocks up to its last pass's diagonal)
            for g in tl.static_range(NG):
                for u in tl.static_range(2):
                    for x in tl.static_range(4):
                        _q_feed(qp, u, x, g, lx0, G, GQA, NLXA, LX0, NP, RT)
                    for s in tl.static_range(4):
                        if STREAM:
                            air.ChannelPut(
                                _kvin(s),
                                kvp,
                                indices=[u],
                                offsets=rep_off(
                                    LX1 - LX0,
                                    (G, 2, CPSA, 4, 2, QW),
                                    (g % G, u, CL, 3 - s, 0, 0),
                                    (1, 1, CH - CL, 1, 2, QW),
                                    (0, 1, 2, 3, 4, 5),
                                ),
                                sizes=rep_size(
                                    LX1 - LX0,
                                    (G, 2, CPSA, 4, 2, QW),
                                    (g % G, u, CL, 3 - s, 0, 0),
                                    (1, 1, CH - CL, 1, 2, QW),
                                    (0, 1, 2, 3, 4, 5),
                                ),
                                strides=rep_stride(
                                    LX1 - LX0,
                                    (G, 2, CPSA, 4, 2, QW),
                                    (g % G, u, CL, 3 - s, 0, 0),
                                    (1, 1, CH - CL, 1, 2, QW),
                                    (0, 1, 2, 3, 4, 5),
                                ),
                            )
                        elif RT:
                            # kv head (g % G) * 2 + u's blocks [0, KC) of stage s, K | V^T: the run-time size the
                            # outermost non-unit axis
                            air.ChannelPut(
                                _kvin(s),
                                kvp,
                                indices=[u],
                                offsets=[(g % G) * 2 + u, 0, 3 - s, 0],
                                sizes=[1, kc, 1, 2 * QW],
                                strides=[CPSA * 4 * 2 * QW, 4 * 2 * QW, 2 * QW, 1],
                            )
                        else:
                            air.ChannelPut(
                                _kvin(s),
                                kvp,
                                indices=[u],
                                offsets=v_off(
                                    (G, 2, CPSA, 4, 2, QW),
                                    (g % G, u, 0, 3 - s, 0, 0),
                                    (1, 1, CPS, 1, 2, QW),
                                    (0, 1, 2, 3, 4, 5),
                                ),
                                sizes=v_size(
                                    (G, 2, CPSA, 4, 2, QW),
                                    (g % G, u, 0, 3 - s, 0, 0),
                                    (1, 1, CPS, 1, 2, QW),
                                    (0, 1, 2, 3, 4, 5),
                                ),
                                strides=v_stride(
                                    (G, 2, CPSA, 4, 2, QW),
                                    (g % G, u, 0, 3 - s, 0, 0),
                                    (1, 1, CPS, 1, 2, QW),
                                    (0, 1, 2, 3, 4, 5),
                                ),
                            )
        else:
            # the host's feeds (the launch, before the segment)
            for u in tl.static_range(2):
                for x in tl.static_range(4):
                    air.ChannelPut(
                        _qin(x),
                        qp,
                        indices=[u],
                        offsets=v_off(
                            (2, G, GQA, NLXA, 4, QW),
                            (u, 0, 0, LX0, x, 0),
                            (1, G, GQA, LX1 - LX0, 1, QW),
                            (2, 1, 0, 3, 4, 5),
                        ),
                        sizes=v_size(
                            (2, G, GQA, NLXA, 4, QW),
                            (u, 0, 0, LX0, x, 0),
                            (1, G, GQA, LX1 - LX0, 1, QW),
                            (2, 1, 0, 3, 4, 5),
                        ),
                        strides=v_stride(
                            (2, G, GQA, NLXA, 4, QW),
                            (u, 0, 0, LX0, x, 0),
                            (1, G, GQA, LX1 - LX0, 1, QW),
                            (2, 1, 0, 3, 4, 5),
                        ),
                    )
                for s in tl.static_range(4):
                    for _j in tl.static_range(GQA):
                        air.ChannelPut(
                            _kvin(s),
                            kvp,
                            indices=[u],
                            offsets=v_off(
                                (G, 2, CPSA, 4, 2, QW),
                                (0, u, 0, 3 - s, 0, 0),
                                (G, 1, CPS, 1, 2, QW),
                                (0, 1, 2, 3, 4, 5),
                            ),
                            sizes=v_size(
                                (G, 2, CPSA, 4, 2, QW),
                                (0, u, 0, 3 - s, 0, 0),
                                (G, 1, CPS, 1, 2, QW),
                                (0, 1, 2, 3, 4, 5),
                            ),
                            strides=v_stride(
                                (G, 2, CPSA, 4, 2, QW),
                                (0, u, 0, 3 - s, 0, 0),
                                (G, 1, CPS, 1, 2, QW),
                                (0, 1, 2, 3, 4, 5),
                            ),
                        )
        if RT:
            # the two instances: two herds of one segment, one after the other in its code
            for u in tl.static_range(2):
                _instance(
                    u,
                    lx0,
                    kc,
                    cl,
                    nr,
                    NG,
                    CPS,
                    LX0,
                    LX1,
                    NBUF,
                    WB,
                    FILL,
                    STREAM,
                    CL,
                    CH,
                    KW,
                    NWIN,
                    PING,
                    S,
                    RT,
                    NLX,
                    _sfx(u),
                    _herd(u),
                )
        else:
            _instance(
                air.segment_id(0),
                lx0,
                kc,
                cl,
                nr,
                NG,
                CPS,
                LX0,
                LX1,
                NBUF,
                WB,
                FILL,
                STREAM,
                CL,
                CH,
                KW,
                NWIN,
                PING,
                S,
                RT,
                NLX,
                "",
                "herd_0",
            )
        # the host's drains (the launch, after the segment)
        for u in tl.static_range(2):
            for x in tl.static_range(4):
                _pa_drain(pa, u, x, lx0, G, GQA, NLXA, LX0, NP, RT)


@triton.constexpr_function
def _sfx(u):
    return f"_{u}"


@triton.constexpr_function
def _herd(u):
    return f"herd_{u}"


@triton.jit
def flash_attn(
    qp,
    kvp,
    pa,
    G: tl.constexpr,
    GQA: tl.constexpr,
    NLXA: tl.constexpr,
    CPSA: tl.constexpr,
    CPS: tl.constexpr,
    LX0: tl.constexpr,
    LX1: tl.constexpr,
    NBUF: tl.constexpr,
    WB: tl.constexpr,
    FILL: tl.constexpr,
    STREAM: tl.constexpr,
    SPLIT: tl.constexpr,
    CL: tl.constexpr,
    CH: tl.constexpr,
    KW: tl.constexpr,
    NWIN: tl.constexpr,
    PING: tl.constexpr,
    S: tl.constexpr,
):
    """A fixed build: q passes [LX0, LX1) over the keys up to the last one's row (`_attn`)."""
    _attn(
        qp,
        kvp,
        pa,
        0,
        0,
        (0,),
        (0,),
        G,
        GQA,
        NLXA,
        CPSA,
        CPS,
        LX0,
        LX1,
        NBUF,
        WB,
        FILL,
        STREAM,
        SPLIT,
        CL,
        CH,
        KW,
        NWIN,
        PING,
        S,
        0,
        0,
    )


@triton.jit(
    do_not_specialize=[
        "lx0",
        "kc",
        *[f"cl{i}" for i in range(8)],
        *[f"nr{i}" for i in range(8)],
    ]
)
def flash_attn_rt(
    qp,
    kvp,
    pa,
    lx0,
    kc,
    cl0,
    cl1,
    cl2,
    cl3,
    cl4,
    cl5,
    cl6,
    cl7,
    nr0,
    nr1,
    nr2,
    nr3,
    nr4,
    nr5,
    nr6,
    nr7,
    G: tl.constexpr,
    GQA: tl.constexpr,
    NLXA: tl.constexpr,
    CPSA: tl.constexpr,
    CPS: tl.constexpr,
    NBUF: tl.constexpr,
    WB: tl.constexpr,
    FILL: tl.constexpr,
    NLX: tl.constexpr,
    S: tl.constexpr,
):
    """A run-time build: NLX q passes from the scalar lx0, keys up to CPS * 256 (`_attn` with RT); the scalars
    are `runtime_args`' (cl / nr: the first NLX, with a window)."""
    _attn(
        qp,
        kvp,
        pa,
        lx0,
        kc,
        (cl0, cl1, cl2, cl3, cl4, cl5, cl6, cl7),
        (nr0, nr1, nr2, nr3, nr4, nr5, nr6, nr7),
        G,
        GQA,
        NLXA,
        CPSA,
        CPS,
        0,
        0,
        NBUF,
        WB,
        FILL,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        S,
        1,
        NLX,
    )


def config(seq, n_heads, n_kv, hd, window, q0, q1, rows):
    """flash_attn_bfp16.bodies' numbers at head dim 128 (causal) for one variant: `flash_attn`'s constexprs."""
    assert hd == 128 and n_kv % 2 == 0
    lq = lk = seq
    lkp, lqp = 64, 256
    gqa, G = n_heads // n_kv, n_kv // 2
    QW = 2 * BW.value
    q1 = lq if q1 is None else q1
    LX0, LX1 = q0 // lqp, q1 // lqp
    rows = lq if rows is None else rows
    NLXA, CPSA = rows // lqp, rows // lkp // 4
    NBUF = (
        2
        if 2 * 2 * (lk // lkp // 4) * QW <= 7 * 64 * 1024 and 2 * (LX1 - LX0 + 1) <= 24
        else 1
    )
    WB = window // lkp if window else 0
    CPS = lk // lkp // 4
    # Past what a memtile buffer holds, each q pass streams the stage's K|V blocks [CL, CH) from DDR again, in
    # windows of KW blocks through two memtile buffers (one when no even number of windows divides the span)
    STREAM = 2 * CPS * QW > 7 * 64 * 1024
    CL = CH = KW = NWIN = PING = 0
    if STREAM:
        CL = max(0, (LX0 - WB // 4) // 2 * 2) if WB else 0
        CH = ((LX1 - 1) // 2 + 1) * 2
        kw_max = (7 * 64 * 1024) // (2 * 2 * QW)
        fits = [w for w in range(1, kw_max + 1) if (CH - CL) % w == 0]
        even = [w for w in fits if (CH - CL) // w % 2 == 0]
        KW = max(even or fits)
        NWIN, PING = (CH - CL) // KW, int(bool(even))
    # Past 7/8 of a shim buffer descriptor's stride range (2^20 words) a q head's blocks go in a transfer of
    # their own, the transfers a step at a time across the channels
    nbl = rows // lkp
    strides = [nbl * QW] if gqa > 1 else []
    strides += [gqa * nbl * QW, 2 * nbl * 2 * QW] if G > 1 else []
    SPLIT = int(max(strides, default=0) > 7 * 2**19)
    return dict(
        G=G,
        GQA=gqa,
        NLXA=NLXA,
        CPSA=CPSA,
        CPS=CPS,
        LX0=LX0,
        LX1=LX1,
        NBUF=NBUF,
        WB=WB,
        FILL=NO_MAX if WB else LOWEST,
        STREAM=int(STREAM),
        SPLIT=SPLIT,
        CL=CL,
        CH=CH,
        KW=KW,
        NWIN=NWIN,
        PING=PING,
    )


SCHEDULE = str(Path(__file__).with_name("core_vector.mlir"))


def config_rt(nlx, window, cap, rows):
    """`flash_attn_rt`'s constexprs for a run-time build of nlx q passes over keys up to cap (a number of keys
    whose K | V blocks a stage's memtile holds), on operands laid out for `rows` rows.
    """
    kw = config(cap, M.NQ, M.NKV, M.DH, window, 0, cap, rows)
    assert not kw[
        "STREAM"
    ], f"a run-time build holds its keys in the memtiles, not {cap}"
    QW = 2 * BW.value
    nbuf = 2 if 2 * 2 * kw["CPS"] * QW <= 7 * 64 * 1024 and 2 * (nlx + 1) <= 24 else 1
    keep = ("G", "GQA", "NLXA", "CPSA", "CPS", "WB", "FILL")
    return dict({k: kw[k] for k in keep}, NBUF=nbuf, NLX=nlx)


def runtime_args(lx0, nlx, window):
    """A run-time build's scalars for q passes [lx0, lx0 + nlx), as `flash_attn_rt` takes them: lx0, kc (the key
    blocks a stage loads: the last pass's pairs up to its diagonal), then with a window each pass's first relayed
    block (c_lo) and its blocks from there to its diagonal, eight each (the passes past nlx zero).
    """
    kc = nch(lx0 + nlx - 1)
    wb = window // 64 if window else 0
    clo = [c_lo(lx0 + i, wb) if window else 0 for i in range(nlx)]
    nr = [nch(lx0 + i) - c if window else 0 for i, c in enumerate(clo)]
    pad = [0] * (8 - nlx)
    return [lx0, kc] + clo + pad + nr + pad


def call(v):
    """The kernel of variant v, its scalar arguments and its constexprs: a fixed one (seq, window, q0, q1, rows)
    takes no scalars; a run-time build ("rt", nlx, window, cap, rows) placeholders (its ops' calls give theirs).
    """
    if v[0] == "rt":
        _, nlx, window, cap, rows = v
        return flash_attn_rt, [0] * 18, config_rt(nlx, window, cap, rows)
    return flash_attn, [], config(v[0], M.NQ, M.NKV, M.DH, *v[1:])


def superkernel(v, proj):
    """The superkernel of variant v (`call`) read into a Superkernel in `proj`."""
    import torch
    from triton.backends.amd_triton_npu.config import config_context
    from triton.backends.amd_triton_npu.driver_scope import driver_scope
    from triton.backends.amd_triton_npu.superkernel_jit import read

    r = v[4] or v[0]
    QW, NBLK = 2 * BW.value, r // 64
    qp = torch.empty(M.NQ * NBLK * QW, dtype=torch.int8)
    kvp = torch.empty(M.NKV * NBLK * 2 * QW, dtype=torch.int8)
    pa = torch.empty(r * M.NQ * M.DH * 9 // 8, dtype=torch.int8)
    kernel, scalars, kw = call(v)
    with config_context(bf16_emulation=False):
        with driver_scope("npu"), config_context(compile_only=True):
            # (no contraction: air.api multiplies and adds apart)
            ck = kernel.warmup(
                qp,
                kvp,
                pa,
                *scalars,
                grid=(1,),
                S=SCHEDULE,
                enable_fp_fusion=False,
                **kw,
            )
        ttir = ck.asm["ttsharedir"]
        ttir = ttir.decode() if isinstance(ttir, bytes) else ttir
        # (the buffers' sizes: a run-time build's K | V loads have a run-time size)
        numels = [qp.numel(), kvp.numel(), pa.numel()]
        return read(ttir, str(proj), ck.metadata.enable_fp_fusion, numels)[0]


def build(out_dir, *v):
    """Variant v (`call`) from the Triton superkernel: out_dir / <name>.elf and <name>.kernel (its kernel's name),
    configured by control packets; a run-time build's scratchpad layout and parameter rules stay in its work
    directory (work_<name>: params.txt, air_project/host)."""
    import shutil

    from triton.backends.amd_triton_npu.superkernel_jit import _aircc_options

    out = Path(out_dir).resolve()
    nm = name(*v)
    work = out / f"work_{nm}"
    shutil.rmtree(work, ignore_errors=True)
    sk = superkernel(v, work)
    opts = _aircc_options(sk.backend)
    elf, _ = sk.compile(
        runtime_loop_tiling_sizes=(2, 2),
        extra_args=(*opts["extra_args"], "--ctrl-pkt-configure"),
        stack_size=opts.get("stack_size", 2048),
        feed_args=opts["feed_args"],
        output_format="elf",
    )
    shutil.copy(elf, out / f"{nm}.elf")
    (out / f"{nm}.kernel").write_text(f"main:{sk.name}")
    return out / f"{nm}.elf"


# ---- which kernel a prompt's rows take ----

STEP = 512  # the kernel's sequence step
PA_QMAP = 0  # pa's rows are mapped as the O GEMM's A (m2 * 16 + m1 * 8), not as Q's
GMS = (1024, 2048)  # a half's rows: the GEMMs' row counts
MAX_LEN = 32768  # the longest prompt
# prompts up to this many rows run as one half: below it two halves' fixed costs outweigh their overlap
ONE_HALF = 1024


def padded(n):
    return -(-n // STEP) * STEP


def half_rows(n):
    """A block of n rows' half size: the smallest of GMS that holds it, up to ONE_HALF rows; past that, the
    smallest that holds it in two."""
    if n <= ONE_HALF:
        return next(m for m in GMS if m >= n)
    return next(m for m in GMS if 2 * m >= n)


def blocks(n, start=0):
    """The blocks [(r0, r1)] of rows [start, n) of a prompt: two halves of the largest half size each. `start`, a
    multiple of STEP, continues a prompt whose earlier rows' keys are already in the attention's operands.
    """
    blk = 2 * GMS[-1]
    return [(r0, min(r0 + blk, n)) for r0 in range(start, n, blk)]


# the bytes of a stage's memtile K | V buffers (flash_attn_bfp16's)
MT_BYTES = 7 * 64 * 1024


def caps():
    """(two-buffer cap, held cap): the most keys (whole STEPs) whose K | V blocks a stage's memtile holds in two
    buffers, and in one; past the second the kernel streams them, and a continuation takes a fixed kernel.
    """
    qw = 2 * BW.value

    def fit(nbuf):
        return min(padded(MAX_LEN), MT_BYTES // (nbuf * 2 * qw) * 256 // STEP * STEP)

    return fit(2), fit(1)


def kernel(s, e, windowed, rt=False):
    """The kernel of a half [s, e) (rows, whole STEPs): the fixed one (seq e, window, q0 s, q1 e, rows); with rt
    (a continuation's half), where its keys are held, the run-time build ("rt", q passes, window, key cap, rows)
    of the smallest cap that holds them. A sliding layer's half whose keys reach past the window takes the
    windowed kernel, the causal one otherwise. A prompt from its first row keeps the fixed kernels, which run a
    little faster than a run-time build of the same rows."""
    rows = padded(MAX_LEN)
    w = M.WINDOW if windowed and e > M.WINDOW else None
    two, held = caps()
    cap = two if e <= two else held if e <= held else None
    if cap is None or not rt:
        return (e, w, s, e, rows)
    return ("rt", (e - s) // 256, w, cap, rows)


def runs(r0, r1, gm, rt=False):
    """The halves of block [r0, r1) in halves of gm rows: [(s, e, [causal kernel, windowed kernel])]. A half's
    queries are its rows, its keys every row up to its end; the operands are laid out for the longest prompt.
    With rt, a continuation's block: `kernel`'s run-time builds where they hold the keys.
    """
    ends = [r0 + gm, padded(r1)] if r1 - r0 > gm else [padded(r1)]
    starts = [r0] + ends[:-1]
    return [
        (s, e, [kernel(s, e, False, rt), kernel(s, e, True, rt)])
        for s, e in zip(starts, ends)
    ]


def variants():
    """Every kernel a prompt of up to MAX_LEN rows takes, from its start or continued from any multiple of
    STEP."""
    out = []
    for start, n in (
        (s, n)
        for s in range(0, padded(MAX_LEN), STEP)
        for n in range(s + STEP, padded(MAX_LEN) + 1, STEP)
    ):
        for r0, r1 in blocks(n, start):
            for _, _, ks in runs(r0, r1, half_rows(r1 - r0), start > 0):
                for v in ks:
                    if v not in out:
                        out.append(v)
    return out


def name(seq, window, q0, q1, rows):
    if seq == "rt":  # ("rt", nlx, window, cap, rows)
        nlx, window, cap, rows = window, q0, q1, rows
        return f"fa_rt{nlx}" + (f"_w{window}" if window else "") + f"_c{cap}_a{rows}"
    return (
        f"fa_s{seq}"
        + (f"_w{window}" if window else "")
        + (f"_r{q0}-{q1}" if (q0, q1) != (0, seq) else "")
        + (f"_a{rows}" if rows != seq else "")
    )
