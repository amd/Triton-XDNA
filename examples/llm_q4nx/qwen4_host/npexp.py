# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""numpy's float32 exp on AVX-512 / AVX2-FMA hosts (numpy _core/src/umath/
loops_exponent_log.dispatch.c.src simd_exp_FLOAT) as a Triton CPU function,
bit for bit: x = k ln2 + r (Cody-Waite, fma steps), e^r as a 5th / 2nd degree
rational polynomial, scaled by 2^k. mlir-air's prefill takes its mixer's
SiLU through it (prefill.py mix: v / HC, then v / (1 + np.exp(-v)))."""

import torch
import triton
import triton.language as tl

# the float32 constants (exact: written as the floats C rounds the literals to)
MAGIC = tl.constexpr(12582912.0)
C1 = tl.constexpr(-0.693145751953125)
C2 = tl.constexpr(-1.428606765330187e-06)
P0 = tl.constexpr(1.0)
P1 = tl.constexpr(0.7257664799690247)
P2 = tl.constexpr(0.24736154079437256)
P3 = tl.constexpr(0.051145121455192566)
P4 = tl.constexpr(0.006757896859198809)
P5 = tl.constexpr(0.000508276280015707)
Q0 = tl.constexpr(1.0)
Q1 = tl.constexpr(-0.27423354983329773)
Q2 = tl.constexpr(0.021595094352960587)
LOG2E = tl.constexpr(1.4426950216293335)
XMAX = tl.constexpr(88.72283935546875)
XMIN = tl.constexpr(-103.97208404541016)


@triton.jit
def _pow2(k):
    """2^k for an integral float32 k in [-126, 127]."""
    return ((k.to(tl.int32) + 127) << 23).to(tl.float32, bitcast=True)


@triton.jit
def np_expf(x):
    nan = x != x
    big = x >= XMAX
    small = x <= XMIN
    x = tl.where(nan | big | small, 0.0, x)
    k = x * LOG2E
    k = (k + MAGIC) - MAGIC
    x = tl.fma(k, C1, x)
    x = tl.fma(k, C2, x)
    x = tl.fma(k, 0.0, x)
    num = tl.fma(tl.full(x.shape, P5, tl.float32), x, P4)
    num = tl.fma(num, x, P3)
    num = tl.fma(num, x, P2)
    num = tl.fma(num, x, P1)
    num = tl.fma(num, x, P0)
    den = tl.fma(tl.full(x.shape, Q2, tl.float32), x, Q1)
    den = tl.fma(den, x, Q0)
    p = tl.div_rn(num, den)
    # scalef(p, k): two exact-range steps, the second the only rounding
    h = tl.where(k < -64.0, -64.0, tl.where(k > 64.0, 64.0, 0.0))
    y = (p * _pow2(k - h)) * _pow2(h)
    y = tl.where(nan, float("nan"), y)
    y = tl.where(big, float("inf"), y)
    return tl.where(small, 0.0, y)


@triton.jit
def _np_exp(x, y, n, B: tl.constexpr):
    o = tl.program_id(0) * B + tl.arange(0, B)
    m = o < n
    tl.store(y + o, np_expf(tl.load(x + o, mask=m)), mask=m)


def np_exp(x):
    """np.exp of a float32 tensor."""
    y = torch.empty_like(x)
    n = x.numel()
    _np_exp[(triton.cdiv(n, 1024),)](x, y, n, 1024, enable_fp_fusion=False)
    return y


@triton.jit
def _mix_silu(v, n, HC: tl.constexpr, B: tl.constexpr):
    o = tl.program_id(0) * B + tl.arange(0, B)
    m = o < n
    x = tl.load(v + o, mask=m) / HC
    tl.store(
        v + o,
        x * tl.div_rn(tl.full(x.shape, 1.0, tl.float32), 1.0 + np_expf(0.0 - x)),
        mask=m,
    )


def mix_silu(v, hc):
    """In place, as mlir-air's prefill.py mix: v /= hc; v *= 1 / (1 + np.exp(-v))."""
    n = v.numel()
    _mix_silu[(triton.cdiv(n, 1024),)](v, n, hc, 1024, enable_fp_fusion=False)
    return v
