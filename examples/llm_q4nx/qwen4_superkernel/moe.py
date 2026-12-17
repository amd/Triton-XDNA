# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Qwen4's MoE block for the decode's router and GLU cores, on
`hy_superkernel.moe`'s kernels:

  router  float32 logits of the 256 experts; the 8 largest, their weights
          the softmax over those 8 (the softmax over all, renormalized)
  GLU     the shared expert's SiLU(gate) * up times the block's gate
          sigmoid(x . wsg); the routed experts' SiLU(gate) * up times each
          expert's routing weight, ahead of the down projection (it is
          linear), as mlir-air's glu4.cc
"""

import triton
import triton.language as tl

from fp_superkernel.gemm import _silu
from gemma4_superkernel.kernels import f32_key, mvm_blk
from hy_superkernel.moe import _sigmoid

from . import engine as E_

W = E_.W
E = tl.constexpr(W.N_EXPERTS)
TOP_K = tl.constexpr(W.TOP_K)
SL = tl.constexpr(128)  # a column's rows of a round
I_EXP = tl.constexpr(W.I_EXP)
I_SH = tl.constexpr(W.I_SHARED)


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
def router_top8(lg, key, zs, idx, sc, ts, n7, base):
    """idx[0:8] = the experts of the 8 largest logits lg (f32 [E]), largest
    first (on a tie the lower expert), offset by base; sc[0:8] = their
    weights (16 lanes written), exp(z - z max) over its sum. key (int32 [E]),
    zs and ts (32 f32) scratch; n7 7, known only at run time."""
    r32 = tl.arange(0, 32)
    for j in range(E):
        tl.store(key + j, f32_key(tl.load(lg + j)))
    tl.store(zs + r32, tl.zeros([32], tl.float32))
    for i in range(TOP_K):
        best = 0
        bk = tl.load(key)
        for j in range(1, E):
            kj = tl.load(key + j)
            take = kj > bk
            best = tl.where(take, j, best)
            bk = tl.where(take, kj, bk)
        tl.store(idx + i, base + best)
        tl.store(zs + i, tl.load(lg + best))
        tl.store(key + best, tl.full([], -2147483647, tl.int32))
    # In 16-lane float32 vector multiplies and adds only (the cores' scalar
    # float ops are calls, each a routine in the program). exp(z), z <= 0, as
    # exp(z / 256)'s series to z^4 squared 8 times; the vectors a run-time
    # loop reads kept in ts.
    r = tl.arange(0, 16)
    z = (tl.load(zs + r) - tl.full([16], tl.load(zs), tl.float32)) * 0.00390625
    p = z * (1.0 / 24.0) + (1.0 / 6.0)
    p = p * z + 0.5
    p = p * z + 1.0
    tl.store(ts + r, p * z + 1.0)
    for _ in range(n7 + 1):
        v = tl.load(ts + r)
        tl.store(ts + r, v * v)
    tl.store(ts + 8 + tl.arange(0, 8), tl.zeros([8], tl.float32))
    # 1 / sum, the sum in [1, 8]: Newton from 0.2
    tl.store(ts + 16 + r, tl.full([16], tl.sum(tl.load(ts + r), 0), tl.float32))
    tl.store(zs + r, tl.full([16], 0.2, tl.float32))
    for _ in range(n7):
        q = tl.load(zs + r)
        tl.store(zs + r, q * ((tl.load(ts + 16 + r) * q) * -1.0 + 2.0))
    tl.store(sc + r, tl.load(ts + r) * tl.load(zs + r))


@triton.jit
def glu_shared(hs, g, u, gsc, ts, n7):
    """hs = SiLU(g) * u * sigmoid(gsc[0]): the shared expert's gate and up
    rows (bf16 [I_SH]) and the block's gate logit (bf16)."""
    r = tl.arange(0, 32)
    lg = tl.full([32], tl.load(gsc), tl.bfloat16).to(tl.float32)
    sg = _sigmoid(lg, ts, n7).to(tl.bfloat16).to(tl.float32)
    for c in range(I_SH // 32):
        h = _silu(tl.load(g + c * 32 + r).to(tl.float32)) * tl.load(u + c * 32 + r)
        tl.store(
            hs + c * 32 + r, (h.to(tl.bfloat16).to(tl.float32) * sg).to(tl.bfloat16)
        )


@triton.jit
def glu_expert_round(h, up, gate, s, sc, t):
    """The turn t's experts' slice s: h[e][128 s ..] = SiLU(gate[e]) * up[e]
    * sc[4 t + e], e the column; the weight as two bf16 limbs."""
    r = tl.arange(0, 32)
    for e in tl.static_range(4):
        w = tl.load(sc + 4 * t + e)
        hi = w.to(tl.bfloat16)
        lo = (w - hi.to(tl.float32)).to(tl.bfloat16)
        hv = tl.full([32], hi, tl.bfloat16).to(tl.float32)
        lv = tl.full([32], lo, tl.bfloat16).to(tl.float32)
        for c in range(SL // 32):
            g = tl.load(gate + e * SL + c * 32 + r)
            x = (_silu(g.to(tl.float32)) * tl.load(up + e * SL + c * 32 + r)).to(
                tl.bfloat16
            )
            x = x.to(tl.float32)
            tl.store(
                h + e * I_EXP + s * SL + c * 32 + r, (x * lv + x * hv).to(tl.bfloat16)
            )
