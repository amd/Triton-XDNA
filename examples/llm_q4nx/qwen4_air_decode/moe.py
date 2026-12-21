# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The Qwen4 decode's MoE kernels with the arithmetic of mlir-air's C++
ones, so that their results equal those bit for bit:

  GLU core     qwen4 kernels/glu4.cc and qwen36 kernels/moe_glu.cc, ffn.cc as
               the decode builds them (-DDECODE_ROUND_NEAREST
               -DDECODE_F32_ACT: SiLU as x sigmoid_native(x), every result
               rounded to nearest even)
  router core  shared/moe kernels/router.cc as the decode builds it
               (-DROUTER_CORE_ONLY): the logits from the GEMV array's hi / lo
               pairs, the top 8 and their softmax

`one` is 1.0 on 32 lanes from a run-time int (hy_superkernel.q4k.ones)."""

import triton
import triton.language as tl

from .f32m import bfr, sigmoid_native

SL = tl.constexpr(128)  # a column's rows of a GEMV array round
I_EXP = tl.constexpr(512)  # an expert's intermediate width
N_EXP = tl.constexpr(256)
TOP_K = tl.constexpr(8)
LOG2E = tl.constexpr(1.44269504088896341)


@triton.jit
def _act(g, one):
    """bf16(g sigmoid(g)) (as float32) of float32 g holding bf16 values:
    moe_glu.cc's act, sigmoid_native's result rounded to bf16 first."""
    return bfr(g * bfr(sigmoid_native(g, one)))


@triton.jit
def _glu_n(y, g, up, one):
    """moe_glu.cc glu_n: y[0:128] = bf16(act(g) up)."""
    r = tl.arange(0, 32)
    for c in range(SL // 32):
        a = _act(tl.load(g + c * 32 + r).to(tl.float32), one)
        tl.store(
            y + c * 32 + r,
            (a * tl.load(up + c * 32 + r).to(tl.float32)).to(tl.bfloat16),
        )


@triton.jit
def glu_shared_round(hs, rnd, j, one):
    """moe_glu.cc glu_shared_round: round j = [up 2j, gate 2j, up 2j+1, gate
    2j+1], 128 rows each; hs[256 j ..] = SiLU(gate) up for both slices."""
    for t in range(2):
        _glu_n(hs + 2 * SL * j + SL * t, rnd + 2 * SL * t + SL, rnd + 2 * SL * t, one)


@triton.jit
def shared_gate_apply(g, s, sg, n: tl.constexpr, one):
    """ffn.cc shared_gate_apply: s[0:n] = bf16(s sigmoid(g[0])), the sigmoid
    rounded to bf16; sg (32 bf16) scratch: the sigmoid goes through L1, so
    that its product with s is one of two loaded vectors."""
    r = tl.arange(0, 32)
    gv = tl.full([32], tl.load(g), tl.bfloat16).to(tl.float32)
    tl.store(sg + r, sigmoid_native(gv, one).to(tl.bfloat16))
    sv = tl.load(sg + r).to(tl.float32)
    for c in range(n // 32):
        tl.store(
            s + c * 32 + r,
            (tl.load(s + c * 32 + r).to(tl.float32) * sv).to(tl.bfloat16),
        )


@triton.jit
def glu_expert_round_sc(h, u, g, s, score, t, one):
    """glu4.cc glu_expert_round_sc: the turn t's experts' slice s, e the
    column: h[e][128 s ..] = bf16((act(g[e]) u[e]) score[4 t + e]), the
    product act u exact in float32, its product with the score aie::mul's
    float32 one."""
    r = tl.arange(0, 32)
    for e in range(4):
        sc = tl.full([32], tl.load(score + 4 * t + e), tl.float32)
        for c in range(SL // 32):
            a = _act(tl.load(g + e * SL + c * 32 + r).to(tl.float32), one)
            hu = a * tl.load(u + e * SL + c * 32 + r).to(tl.float32)
            tl.store(h + e * I_EXP + s * SL + c * 32 + r, (hu * sc).to(tl.bfloat16))


@triton.jit
def router_logits_round(u, lg):
    """router.cc router_logits_round: lg[k] = u[2 k] + u[2 k + 1], the GEMV
    array's bf16 hi / lo pairs (mvm.cc bf16_step16)."""
    for k in range(N_EXP):
        tl.store(
            lg + k,
            tl.load(u + 2 * k).to(tl.float32) + tl.load(u + 2 * k + 1).to(tl.float32),
        )


@triton.jit
def _key(x):
    """An int32 ordered as the float32 x (scalar): the cores' scalar float
    compares are calls (and fail the schedule), integer ones instructions."""
    b = x.to(tl.int32, bitcast=True)
    return tl.where(b < 0, b ^ 2147483647, b)


@triton.jit
def router_topk(lg, idx, sc, base, ex, t, keys, one):
    """router.cc router_topk: idx[0:8] = the experts of the 8 largest logits,
    largest first, offset by base; sc[0:8] their softmax. FastFlowLM's
    selection, swaps and all: step i takes the first position >= i holding
    the largest logit there and swaps it with position i (a swap can move
    a lower expert behind an equal logit). lg is reordered in place. ex
    (256 int32): the experts at the positions; t (32 f32) scratch for
    exp2; keys (256 int32): lg's keys (_key), swapped alike; one 1.0 known
    at run time: 1 / sum is one / sum, a division (router.cc's __divsf3),
    not the reciprocal estimate mlir-aie makes of 1.0 / x."""
    for j in range(N_EXP):
        tl.store(ex + j, j)
        tl.store(keys + j, _key(tl.load(lg + j)))
    for i in range(TOP_K):
        best = i
        bk = tl.load(keys + i)
        for j in range(i + 1, N_EXP):
            kj = tl.load(keys + j)
            take = kj > bk
            best = tl.where(take, j, best)
            bk = tl.where(take, kj, bk)
        # the swap, unconditional (best == i swaps a position with itself)
        ki, li, ei = tl.load(keys + i), tl.load(lg + i), tl.load(ex + i)
        tl.store(keys + i, tl.load(keys + best))
        tl.store(lg + i, tl.load(lg + best))
        tl.store(ex + i, tl.load(ex + best))
        tl.store(keys + best, ki)
        tl.store(lg + best, li)
        tl.store(ex + best, ei)
    # 2^((l_i - l_0) log2 e) as bf16 on the native exp2; 2^-127 flushes to
    # zero in the lanes past the top 8
    r = tl.arange(0, 32)
    tl.store(t + r, tl.full([32], -127.0, tl.float32))
    l0 = tl.load(lg)
    for i in range(TOP_K):
        tl.store(t + i, (tl.load(lg + i) - l0) * LOG2E)
    tl.store(t + r, tl.math.exp2(tl.load(t + r)).to(tl.bfloat16).to(tl.float32))
    total = 0.0
    for i in range(TOP_K):
        total += tl.load(t + i)
    inv = one / total
    for i in range(TOP_K):
        tl.store(idx + i, tl.load(ex + i) + base)
        tl.store(sc + i, tl.load(t + i) * inv)
