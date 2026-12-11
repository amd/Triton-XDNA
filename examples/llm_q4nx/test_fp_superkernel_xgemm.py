#!/usr/bin/env python3
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""`fp_superkernel.gemm.xgemm`, the GEMM on a run of expert blocks (a MoE
prefill's), against `gemm` block by block on the NPU, bit for bit: random
int4 packets of eight experts and random bfp16 A tiles, at a MoE gate|up
shape (K 2048, N 1536) and a down shape (K 768, N 2048), runs of 1, 5 and
32 blocks that repeat experts, A and C taken from blocks past the first.
No weights.

    python test_fp_superkernel_xgemm.py
"""

import sys

import numpy as np
import torch
from ml_dtypes import bfloat16

import airsrc

airsrc.register_air_examples()
from air_examples.llms.shared.fused_prefill import device as D  # noqa: E402
from air_examples.llms.shared.fused_prefill import packing as P  # noqa: E402
from fp_superkernel import build as B  # noqa: E402
from fp_superkernel import gemm as G  # noqa: E402

fails = []


def case(k, n, nb, a0, c0, rng, act=0, ACT="silu"):
    npd = P.n_pad(n)
    rt = B.gemm_rt(k, npd, act, 1, 0)
    kw = B.gemm_constexprs(k, npd, 1, 0, ACT)
    R, KS = kw["R"], kw["KS"]
    es_ = R * 6 * KS * 5120
    ablk = 4 * KS * 4608
    # random packets; the scales and mins finite bf16 (the nibbles any)
    w = rng.integers(0, 256, (8, R * 6, KS, 5120), dtype=np.uint8)
    cst = (rng.standard_normal((8, R * 6, KS, 512)) * 1e-2).astype(bfloat16)
    w[..., 4096:] = cst.view(np.uint8)
    a = np.zeros((a0 + nb, ablk), np.uint8)
    a[:] = rng.integers(0, 256, a.shape, dtype=np.uint8)
    # bfp16 tiles: keep each 8-value block's shared exponent sane
    a.reshape(a0 + nb, -1, 9)[..., 0] = rng.integers(120, 130, (a0 + nb, ablk // 9))
    experts = [int(v) for v in rng.integers(0, 8, nb)]
    es = experts + [0] * (G.XMAX - nb)
    At = torch.from_numpy(a.reshape(-1).view(np.int8).copy())
    Wt = torch.from_numpy(w.reshape(-1).view(np.int8).copy())
    C = torch.zeros((c0 + nb) * 128 * npd, dtype=torch.bfloat16)
    G.xgemm[(1,)](At, Wt, C, nb * rt[0], *rt[1:], a0, c0, *es, R=R, KS=KS,
                  S=kw["S"], NB=nb, ES=es_, ACT=ACT)  # fmt: skip
    got = C.view(torch.uint16).numpy().reshape(c0 + nb, 128 * npd)
    bad = int(np.count_nonzero(got[:c0]))
    for b in range(nb):
        cb = torch.zeros(128 * npd, dtype=torch.bfloat16)
        At1 = torch.from_numpy(a[a0 + b].view(np.int8).copy())
        Wt1 = torch.from_numpy(w[experts[b]].reshape(-1).view(np.int8).copy())
        G.gemm[(1,)](At1, Wt1, cb, *rt, **kw)
        bad += int(np.count_nonzero(cb.view(torch.uint16).numpy() != got[c0 + b]))
    name = f"xgemm K {k} N {n}, {nb} blocks from A {a0} / C {c0}" + (
        f", {ACT} drain" if act else ""
    )
    print(f"  {'ok  ' if bad == 0 else 'FAIL'} {name}: {bad} values differ")
    if bad:
        fails.append(name)


def main():
    from triton.backends.amd_triton_npu.config import config_context
    from triton.backends.amd_triton_npu.driver_scope import driver_scope

    rng = np.random.default_rng(0)
    assert D.TK == 128
    with config_context(bf16_emulation=False), driver_scope("npu"):
        case(2048, 1536, 1, 0, 0, rng)
        case(2048, 1536, 5, 2, 3, rng)
        case(768, 2048, 5, 1, 0, rng)
        case(2048, 1536, 32, 0, 1, rng)
        # the activated drain, as gemm's for the same ACT
        case(2048, 1536, 3, 0, 0, rng, act=1, ACT="silu")
        case(2048, 1536, 3, 0, 0, rng, act=1, ACT="gelu")
    if fails:
        print(f"{len(fails)} check(s) failed")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
