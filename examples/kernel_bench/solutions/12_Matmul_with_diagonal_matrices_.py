# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 12_Matmul_with_diagonal_matrices (NPU).

diag(A) @ B == A[:, None] * B. Materialize A broadcast to (N, M), then a binary
elementwise multiply on the NPU.
"""

import sys
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.backends.amd_triton_npu.config import set_config

sys.path.append(str(Path(__file__).resolve().parent.parent))
from npu_util import (
    CachedKernel,
    chunked_apply,
    BINARY_BF16,
    EW_BLOCK,
    EW_CHUNK,
    block_offsets,
)


@triton.jit
def _mul(X, Y, Z, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + block_offsets(BLOCK_SIZE)
    x = tl.load(X + offs)
    y = tl.load(Y + offs)
    tl.store(Z + offs, x * y)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()
        set_config(transform_tiling_script=BINARY_BF16)
        self._ck = CachedKernel()

    def forward(self, A, B):
        N, M = B.shape
        a = A[:, None].expand(N, M).to(torch.bfloat16).contiguous().view(-1)
        b = B.to(torch.bfloat16).contiguous().view(-1)
        z = torch.empty_like(b)
        chunked_apply(self._ck, _mul, z, [a, b], EW_BLOCK, EW_CHUNK)
        return z.view(N, M)
