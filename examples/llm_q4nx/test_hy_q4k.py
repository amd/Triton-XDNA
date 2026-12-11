#!/usr/bin/env python3
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Standalone check of the Hy-Memory decode's Q4_K GEMV (`hy_superkernel.q4k`)
on one core: a superkernel streams Q4_K blocks, packed by `q4k.pack_block`,
through a core that runs them against x. The rows must equal, bit for bit, a
numpy model of mlir-air's q4k_step / q4k_flush (q4k_mvm.cc) with
round-to-nearest, as the decode compiles it; and agree with the dequantized
weights times x in float64.

Not an example: `scripts/run_tests.py` runs every *.py directly under an
example directory, and `llm_q4nx` is excluded from the sweep as a library.
"""

import os
import sys

import numpy as np
import torch
import triton
import triton.language as tl
from ml_dtypes import bfloat16
from triton.language.extra import air

EX = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, EX)
from hy_superkernel.q4k import (  # noqa: E402
    ones,
    pack_block,
    q4k_block,
    q4k_flush,
    q4k_prep,
    q4k_shift_table,
    q4k_zero,
)

NRB, NCB = 2, 8  # row blocks, column blocks
D = NCB * 256
BB = 4736


@triton.jit
def mvm(NRB: tl.constexpr, NCB: tl.constexpr, D: tl.constexpr, Y, k1):
    x = air.alloc([D], tl.bfloat16, memory_space=air.L1)
    w = air.alloc([2368], tl.int16, memory_space=air.L1)
    acc = air.alloc([64], tl.float32, memory_space=air.L1)
    y = air.alloc([64], tl.bfloat16, memory_space=air.L1)
    t = air.alloc([32], tl.float32, memory_space=air.L1)
    p = air.alloc([64], tl.float32, memory_space=air.L1)
    xq = air.alloc([256], tl.bfloat16, memory_space=air.L1)
    sx = air.alloc([8], tl.float32, memory_space=air.L1)
    tab = air.alloc([256], tl.int16, memory_space=air.L1)
    q4k_shift_table(tab)
    air.ChannelGet("xIn", x, sizes=[D])
    r = tl.arange(0, 32)
    for rb in range(NRB):
        q4k_zero(acc)
        for cb in range(NCB):
            air.ChannelGet("wIn", w, sizes=[2368])
            q4k_prep(x + cb * 256, xq, sx, tab)
            q4k_block(xq, w, acc, t, p, sx, ones(k1, 32))
        q4k_flush(acc, y)
        tl.store(Y + rb * 32 + r, tl.load(y + 32 + r))


@triton.jit(do_not_specialize=["k1"])
def q4k_sk(
    X, W, Y, k1, NRB: tl.constexpr, NCB: tl.constexpr, D: tl.constexpr, S: tl.constexpr
):
    air.backend(stack_size=8192)
    air.Channel("xIn")
    air.Channel("wIn")
    for wave in range(1):
        air.ChannelPut("xIn", X, offsets=[0], sizes=[D])
        for b in range(NRB * NCB):
            air.ChannelPut("wIn", W, offsets=[b * 2368], sizes=[2368])
        air.herd(mvm, (NRB, NCB, D, Y, k1), 1, S, name="mvm", at=(0, 2))


def bf(a):
    return np.asarray(a, np.float32).astype(bfloat16).astype(np.float32)


def blocks(rng, n):
    b = rng.integers(0, 256, (n, BB), dtype=np.uint8)
    S = rng.uniform(1e-4, 2e-3, (n, 32)).astype(bfloat16)
    M = -rng.uniform(1e-4, 2e-3, (n, 32)).astype(bfloat16)
    b[:, 4608:4672] = S.view(np.uint8).reshape(n, 64)
    b[:, 4672:] = M.view(np.uint8).reshape(n, 64)
    return b


def model(x, blks, rnd):
    """q4k_step / q4k_flush in numpy float32, sequential as the C++ is;
    `rnd` the cores' rounding of float32 to bf16."""
    f32 = np.float32
    cvt = (
        (lambda a: bf(a))
        if rnd == "nearest"
        else (lambda a: (np.asarray(a, f32).view(np.uint32) & 0xFFFF0000).view(f32))
    )
    out = []
    for rb in range(NRB):
        cs = np.zeros(32, f32)
        cm = np.zeros(32, f32)
        for cb in range(NCB):
            w = blks[rb * NCB + cb]
            xb = x[cb * 256 : (cb + 1) * 256]
            sc = w[:256].reshape(8, 32).astype(f32)
            mn = w[256:512].reshape(8, 32).astype(f32)
            qb = w[512:4608].reshape(256, 16)
            q = np.empty((256, 32), f32)
            q[:, 0::2] = qb & 15
            q[:, 1::2] = qb >> 4
            S = w[4608:4672].view(bfloat16).astype(f32)
            M = w[4672:4736].view(bfloat16).astype(f32)
            acs = np.zeros(32, f32)
            acm = np.zeros(32, f32)
            for g in range(8):
                sx = f32(np.sum(xb[g * 32 : (g + 1) * 32], dtype=np.float64))
                sxh = cvt(sx)
                sxl = cvt(f32(sx - sxh))
                t = np.zeros(32, f32)
                for c in range(32):
                    t = f32(t + q[g * 32 + c] * xb[g * 32 + c])
                hi = cvt(t)
                lo = cvt(f32(t - hi))
                acs = f32(acs + lo * sc[g])
                acs = f32(acs + hi * sc[g])
                acm = f32(acm + mn[g] * sxl)
                acm = f32(acm + mn[g] * sxh)
            for a, ps, c in ((acs, S, "s"), (acm, M, "m")):
                hi = cvt(a)
                lo = cvt(f32(a - hi))
                if c == "s":
                    cs = f32(f32(cs + lo * ps) + hi * ps)
                else:
                    cm = f32(f32(cm + lo * ps) + hi * ps)
        out.append(cvt(f32(cs + cm)))
    return np.concatenate(out)


def deq(x, blks):
    """The dequantized rows times x, in float64."""
    out = []
    for rb in range(NRB):
        y = np.zeros(32)
        for cb in range(NCB):
            w = blks[rb * NCB + cb]
            sc = w[:256].reshape(8, 32).astype(np.float64)
            mn = w[256:512].reshape(8, 32).astype(np.float64)
            qb = w[512:4608].reshape(256, 16)
            q = np.empty((256, 32))
            q[:, 0::2] = qb & 15
            q[:, 1::2] = qb >> 4
            S = w[4608:4672].view(bfloat16).astype(np.float64)
            M = w[4672:4736].view(bfloat16).astype(np.float64)
            wf = S * np.repeat(sc, 32, 0) * q + M * np.repeat(
                mn, 32, 0
            )  # [256 cols][32 rows]
            y += x[cb * 256 : (cb + 1) * 256].astype(np.float64) @ wf
        out.append(y)
    return np.concatenate(out)


def main():
    from triton.backends.amd_triton_npu.config import config_context
    from triton.backends.amd_triton_npu.driver_scope import driver_scope

    rng = np.random.default_rng(1)
    x = bf(rng.standard_normal(D))
    blks = blocks(rng, NRB * NCB)
    S = os.path.join(EX, "gemma4_superkernel", "proj_aie2p.mlir")
    xt = torch.from_numpy(x.astype(bfloat16).view(np.uint16)).view(torch.bfloat16)
    wt = torch.from_numpy(pack_block(blks).reshape(-1).view(np.int16).copy())
    yt = torch.zeros(NRB * 32, dtype=torch.bfloat16)
    with config_context(bf16_emulation=False), driver_scope("npu"):
        q4k_sk[(1,)](xt, wt, yt, 1, NRB=NRB, NCB=NCB, D=D, S=S)
    got = yt.view(torch.uint16).numpy().view(bfloat16).astype(np.float32)
    ref = deq(x, blks)
    m = model(x, blks, "nearest")
    differ = int((got != m).sum())
    print(f"vs the C++ model: {differ} of {got.size} rows differ")
    rel = np.linalg.norm(got - ref) / np.linalg.norm(ref)
    print(f"vs the dequantized weights: relative L2 {rel:.3e}")
    ok = differ == 0 and rel < 1e-2
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
