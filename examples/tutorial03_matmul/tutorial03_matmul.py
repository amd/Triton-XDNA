# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Triton's tutorial 03 matmul kernel, unmodified (upstream/matmul_03.py), on
the NPU through the normal compiler path: no transform script.

Covers aligned shapes, M/N boundary tiles, a K tail (K not a multiple of
BLOCK_SIZE_K), f16 and bf16, the leaky_relu epilogue and the tutorial's
autotune configs. Each result is checked against the exact product with a
bound for the NPU's arithmetic: operands read as bfp16 (8 values along K
sharing an exponent), f16 converted to bf16, f32 accumulation, an f16 result.
"""

import os
import sys

import torch
import triton

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.append(os.path.dirname(HERE))
import benchmark  # noqa: E402
from upstream.matmul_03 import matmul_kernel  # noqa: E402

CONFIGS = {
    "64x64x64": dict(BLOCK_SIZE_M=64, BLOCK_SIZE_N=64, BLOCK_SIZE_K=64, GROUP_SIZE_M=6),
    "128x128x64": dict(
        BLOCK_SIZE_M=128, BLOCK_SIZE_N=128, BLOCK_SIZE_K=64, GROUP_SIZE_M=4
    ),
}

# (M, N, K, dtype, activation, config)
CASES = [
    (512, 512, 512, torch.float16, "", "64x64x64"),
    (300, 200, 128, torch.bfloat16, "", "128x128x64"),
    (256, 256, 100, torch.bfloat16, "", "64x64x64"),
    (300, 256, 100, torch.float16, "", "64x64x64"),
    (512, 512, 512, torch.float16, "leaky_relu", "64x64x64"),
    (512, 512, 512, torch.float16, "", "autotune"),
]


def err_bound(x, dim):
    """Per-element error of `x` read as bfp16 along `dim`, after bf16."""
    xa = x.abs()
    n = xa.shape[dim]
    pad = [0, 0] * xa.dim()
    pad[2 * (xa.dim() - 1 - dim) + 1] = -n % 8
    blocks = torch.nn.functional.pad(xa, pad).unflatten(dim, (-1, 8))
    top = blocks.amax(dim + 1, keepdim=True).expand(*blocks.shape)
    return top.flatten(dim, dim + 1).narrow(dim, 0, n) * 2.0**-7 + xa * 2.0**-9


def run(M, N, K, dtype, activation, config):
    g = torch.Generator().manual_seed(0)
    a = (torch.rand((M, K), generator=g) - 0.5).to(dtype)
    b = (torch.rand((K, N), generator=g) - 0.5).to(dtype)
    c = torch.full((M, N), float("nan"), dtype=torch.float16)
    grid = lambda META: (  # noqa: E731
        triton.cdiv(M, META["BLOCK_SIZE_M"]) * triton.cdiv(N, META["BLOCK_SIZE_N"]),
    )
    args = (a, b, c, M, N, K, *a.stride(), *b.stride(), *c.stride())
    if config == "autotune":
        matmul_kernel[grid](*args, ACTIVATION=activation)
    else:
        matmul_kernel.fn[grid](
            *args, **CONFIGS[config], ACTIVATION=activation, num_warps=8, num_stages=2
        )

    ad, bd = a.double(), b.double()
    ea, eb = err_bound(ad, 1), err_bound(bd, 0)
    ref = ad @ bd
    tol = ad.abs() @ eb + ea @ bd.abs() + ea @ eb + (ad.abs() @ bd.abs()) * K * 2.0**-24
    if activation:
        neg = ref < 0
        tol = torch.where(ref.abs() <= tol, tol, torch.where(neg, 0.01 * tol, tol))
        ref = torch.where(neg, 0.01 * ref, ref)
    tol = tol + ref.abs() * 2.0**-11 + 2.0**-25
    bad = int(((c.double() - ref).abs() > tol).sum()) + int(c.isnan().sum())
    return bad


def main():
    benchmark.select_npu_backend()
    failed = 0
    for M, N, K, dtype, activation, config in CASES:
        name = f"{M}x{N}x{K} {str(dtype)[6:]} {config} {activation or '-'}"
        bad = run(M, N, K, dtype, activation, config)
        print(f"{'ok  ' if bad == 0 else 'FAIL'} {name}: {bad} outside the bound")
        failed += bad != 0
    if failed:
        print(f"{failed} case(s) failed")
        return 1
    print("PASS!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
