# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 6_Matmul_with_large_K_dimension (NPU).

K is chunked into KCHUNK-wide matmuls on the NPU and the partial products are
summed on the NPU with an f32 vector add.
"""

import sys
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.backends.amd_triton_npu.config import set_config

sys.path.append(str(Path(__file__).resolve().parent.parent))
from matmul_util import MatmulNPU, MM_TRANSFORM, _mm, BM, BN
from npu_util import (
    CachedKernel,
    chunked_apply,
    run_overlapped,
    EW_BLOCK,
    block_offsets,
)

KCHUNK = 16384
BINARY_F32 = str(Path(__file__).resolve().parent / "_binary_f32.mlir")


@triton.jit
def _add_f32(A, B, Y, BLOCK_SIZE: tl.constexpr):
    o = tl.program_id(0) * BLOCK_SIZE + block_offsets(BLOCK_SIZE)
    tl.store(Y + o, tl.load(A + o) + tl.load(B + o))


class ModelNew(MatmulNPU):
    def __init__(self):
        super().__init__()
        self._addck = CachedKernel()

    def forward(self, A, B):
        M, K = A.shape
        N = B.shape[1]
        nc = K // KCHUNK
        parts = torch.empty((nc, M, N), dtype=torch.float32)
        grid = (M // BM, N // BN)
        set_config(transform_tiling_script=MM_TRANSFORM)

        # 1. one partial product per K chunk
        def job(i):
            a = A[:, i * KCHUNK : (i + 1) * KCHUNK].to(torch.bfloat16).contiguous()
            b = B[i * KCHUNK : (i + 1) * KCHUNK].to(torch.bfloat16)
            c = parts[i]
            return lambda: self._ck(
                _mm,
                grid,
                a,
                b,
                c,
                M,
                N,
                KCHUNK,
                a.stride(0),
                a.stride(1),
                b.stride(0),
                b.stride(1),
                c.stride(0),
                c.stride(1),
                BLOCK_SIZE_M=BM,
                BLOCK_SIZE_N=BN,
                BLOCK_SIZE_K=KCHUNK,
            )

        run_overlapped(job(i) for i in range(nc))

        # 2. pairwise f32 sum of the partials
        set_config(transform_tiling_script=BINARY_F32)
        while parts.shape[0] > 1:
            h = parts.shape[0] // 2
            out = torch.empty(h * M * N, dtype=torch.float32)
            chunked_apply(
                self._addck,
                _add_f32,
                out,
                [parts[:h].reshape(-1), parts[h:].reshape(-1)],
                EW_BLOCK,
                h * M * N,
            )
            parts = out.view(h, M, N)
        return parts[0]
