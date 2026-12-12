# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 5_Matrix_scalar_multiplication (NPU). C = A * s."""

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
    UNARY_BF16,
    EW_BLOCK,
    EW_CHUNK,
    block_offsets,
)


@triton.jit
def _k(X, Y, s: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    # s must be a constexpr: a runtime scalar broadcast hangs in the vectorized bf16 path.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + block_offsets(BLOCK_SIZE)
    x = tl.load(X + offs).to(tl.float32)
    tl.store(Y + offs, (x * s).to(tl.bfloat16))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()
        set_config(transform_tiling_script=UNARY_BF16)
        self._ck = CachedKernel()

    def forward(self, A, s):
        xf = A.contiguous().view(-1)
        y = torch.empty(xf.numel(), dtype=torch.bfloat16)
        chunked_apply(
            self._ck,
            _k,
            y,
            [xf],
            EW_BLOCK,
            EW_CHUNK,
            in_dtype=torch.bfloat16,
            s=float(s),
        )
        return y.view_as(A)
