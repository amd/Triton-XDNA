# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 1_Square_matrix_multiplication (NPU). C = A @ B.

Full-K output-tile matmul on the NPU; the transform tiles K into L2 chunks and
maps the M/N sub-tiles onto the herd.
"""

import sys
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.backends.amd_triton_npu.config import set_config

sys.path.append(str(Path(__file__).resolve().parent.parent))
from npu_util import CachedKernel

_TRANSFORM = str(Path(__file__).resolve().parent / "_matmul_bf16.mlir")
BM = 256
BN = 256


@triton.jit
def _mm(
    A,
    B,
    C,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    sam: tl.constexpr,
    sak: tl.constexpr,
    sbk: tl.constexpr,
    sbn: tl.constexpr,
    scm: tl.constexpr,
    scn: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a = tl.load(A + offs_m[:, None] * sam + offs_k[None, :] * sak)
    b = tl.load(B + offs_k[:, None] * sbk + offs_n[None, :] * sbn)
    c = tl.dot(a, b)
    tl.store(C + offs_m[:, None] * scm + offs_n[None, :] * scn, c)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()
        set_config(transform_tiling_script=_TRANSFORM)
        self._ck = CachedKernel()

    def forward(self, A, B):
        M, K = A.shape
        K2, N = B.shape
        a = A.to(torch.bfloat16).contiguous()
        b = B.to(torch.bfloat16).contiguous()
        c = torch.empty((M, N), dtype=torch.float32)
        grid = (M // BM, N // BN)
        self._ck(
            _mm,
            grid,
            a,
            b,
            c,
            M,
            N,
            K,
            a.stride(0),
            a.stride(1),
            b.stride(0),
            b.stride(1),
            c.stride(0),
            c.stride(1),
            BLOCK_SIZE_M=BM,
            BLOCK_SIZE_N=BN,
            BLOCK_SIZE_K=K,
        )
        return c
