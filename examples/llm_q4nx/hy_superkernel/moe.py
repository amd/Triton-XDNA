# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The MoE block's kernels, as mlir-air's Hy-Memory decode has them
(router_hy.cc, moe_glu.cc), for the router and GLU cores:

  router  float32 logits z of the 128 experts (the router GEMV); s =
          sigmoid(z) (through tanh, on the vector unit) and the keys of s +
          bias (bias float32, per expert, picks only) on the GEMV's core; the 8 experts of the largest keys,
          weights s / (sum s + 1e-20) * 2.826, on the router's. A dense layer
          (a flag after the bias) picks its 8 chunks, weight 1.
  GLU     the shared expert's and the routed experts' SiLU(gate) * up; the
          experts' down rows weighted into a float32 sum, the score in two
          bf16 limbs; the sum plus the shared expert's down rows.

The router's sigmoid and selection run on the core's scalar unit in
float32: the bias decides between experts whose scores are close."""

import triton
import triton.language as tl

from fp_superkernel.gemm import _silu
from gemma4_superkernel.kernels import f32_key, mvm_blk

E = tl.constexpr(128)  # experts
TOP_K = tl.constexpr(8)
SCALE = tl.constexpr(2.826)
SL = tl.constexpr(128)  # a column's rows of a round
I_EXP = tl.constexpr(768)  # an expert's intermediate width


@triton.jit
def router_mvm(blk, x, lg, rb, cb):
    """lg[32 rb ..] += a router block (bf16, 256 columns x 32 rows,
    column-major) times x[256 cb ..]."""
    mvm_blk(lg + rb * 32, blk, x + cb * 256)


@triton.jit
def router_zero(lg):
    r = tl.arange(0, 32)
    for i in range(E // 32):
        tl.store(lg + i * 32 + r, tl.zeros([32], tl.float32))


@triton.jit
def _sigmoid(z, ts, n7):
    """sigmoid(z) = (1 + tanh(z / 2)) / 2, 32 lanes of f32, in float
    multiplies and adds only (the cores' 32-lane compares, integer ops and
    f32 negation do not lower here): tanh(z / 256) by its series to x^9,
    then doubled n7 (7) times, tanh(2 x) = 2 t / (1 + t^2), 1 / (1 + t^2)
    in [1 / 2, 1] from the line through its ends by four Newton steps. t
    kept in ts (32 f32) between the doublings, a loop known only at run
    time: its code is in the program once."""
    r = tl.arange(0, 32)
    x = z * 0.00390625
    x2 = x * x
    p = x2 * (62.0 / 2835.0) + (-17.0 / 315.0)
    p = p * x2 + (2.0 / 15.0)
    p = p * x2 + (-1.0 / 3.0)
    tl.store(ts + r, x * (p * x2 + 1.0))
    for _ in range(n7):
        t = tl.load(ts + r)
        y = t * t + 1.0
        q = y * -0.5 + 1.5
        for _ in tl.static_range(4):
            q = q * ((y * q) * -1.0 + 2.0)
        tl.store(ts + r, (t * q) * 2.0)
    return tl.load(ts + r) * 0.5 + 0.5


@triton.jit
def router_keys(lg, ts, n7):
    """lg: [z (128) | bias (128) | flag (16)] f32 -> [s | the selection keys
    of s + bias, as ints | flag]: s = sigmoid(z), 32 experts at a time (the
    cores' scalar float ops are calls); ts (32 f32) and n7 (7, known only
    at run time) as _sigmoid's. The keys compare as integers."""
    r = tl.arange(0, 32)
    for c in range(E // 32):
        s = _sigmoid(tl.load(lg + c * 32 + r), ts, n7)
        tl.store(lg + c * 32 + r, s)
        tl.store(lg + E + c * 32 + r, s + tl.load(lg + E + c * 32 + r))
    for j in range(E):
        k = f32_key(tl.load(lg + E + j))
        tl.store(lg + E + j, k.to(tl.float32, bitcast=True))


@triton.jit
def router_topk(lg, idx, sc, base):
    """idx[0:8] = the experts picked, largest s + bias first (on a tie the
    lower expert), offset by base; sc[0:8] = their weights. lg as
    router_keys leaves it; its keys overwritten. A dense layer (the flag set)
    picks 0-7, weight 1."""
    # the flag's bits: a float compare as a loop's bound fails the schedule
    flag = tl.load(lg + 2 * E).to(tl.int32, bitcast=True)
    for _ in range(tl.where(flag != 0, 1, 0)):
        for i in range(TOP_K):
            tl.store(idx + i, base + i)
            tl.store(sc + i, 1.0)
    for _ in range(tl.where(flag != 0, 0, 1)):
        total = 0.0
        for i in range(TOP_K):
            best = 0
            bk = tl.load(lg + E).to(tl.int32, bitcast=True)
            for j in range(1, E):
                kj = tl.load(lg + E + j).to(tl.int32, bitcast=True)
                take = kj > bk
                best = tl.where(take, j, best)
                bk = tl.where(take, kj, bk)
            tl.store(idx + i, best)
            # removed: the smallest key
            tl.store(
                lg + E + best,
                tl.full([], -2147483647, tl.int32).to(tl.float32, bitcast=True),
            )
            total += tl.load(lg + best)
        k = SCALE / (total + 1e-20)
        for i in range(TOP_K):
            pick = tl.load(idx + i)
            tl.store(sc + i, tl.load(lg + pick) * k)
            tl.store(idx + i, base + pick)


@triton.jit
def glu_shared_round(hs, rnd, j):
    """Shared gate/up round j = [up 2j, gate 2j, up 2j+1, gate 2j+1], 128
    rows each: hs[256 j ..] = SiLU(gate) * up for both slices."""
    r = tl.arange(0, 32)
    for t in tl.static_range(2):
        for c in range(SL // 32):
            g = tl.load(rnd + 2 * SL * t + SL + c * 32 + r)
            u = tl.load(rnd + 2 * SL * t + c * 32 + r)
            tl.store(hs + 2 * SL * j + SL * t + c * 32 + r, _silu(g.to(tl.float32)) * u)


@triton.jit
def glu_expert_round(h, up, gate, s):
    """Experts' slice s: h[e][128 s ..] = SiLU(gate[e]) * up[e], e the
    column (the turn's expert of rank e)."""
    r = tl.arange(0, 32)
    for e in tl.static_range(4):
        for c in range(SL // 32):
            g = tl.load(gate + e * SL + c * 32 + r)
            u = tl.load(up + e * SL + c * 32 + r)
            tl.store(h + e * I_EXP + s * SL + c * 32 + r, _silu(g.to(tl.float32)) * u)


@triton.jit
def moe_acc_round(acc, rnd, sc, t, rg, one):
    """Down row group rg of the turn t's 4 experts: acc[128 rg ..] +=
    sc[4 t + e] * rnd[128 e ..], the score as two bf16 limbs (its low
    limb's product first); one as q4k.ones makes it (32 lanes)."""
    r = tl.arange(0, 32)
    for e in tl.static_range(4):
        s = tl.load(sc + 4 * t + e)
        hi = s.to(tl.bfloat16)
        lo = (s - hi.to(tl.float32)).to(tl.bfloat16)
        hv = tl.full([32], hi, tl.bfloat16).to(tl.float32)
        lv = tl.full([32], lo, tl.bfloat16).to(tl.float32)
        for c in range(SL // 32):
            a = acc + SL * rg + c * 32 + r
            x = tl.load(rnd + SL * e + c * 32 + r).to(tl.float32)
            tl.store(a, (tl.load(a) + x * lv) + x * hv)


@triton.jit
def moe_out(y, s, acc, D: tl.constexpr):
    """y = s + bf16(acc): the shared expert's down rows plus the routed sum."""
    r = tl.arange(0, 32)
    for c in range(D // 32):
        tl.store(
            y + c * 32 + r,
            tl.load(s + c * 32 + r) + tl.load(acc + c * 32 + r).to(tl.bfloat16),
        )
