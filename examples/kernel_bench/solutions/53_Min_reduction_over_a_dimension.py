# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 53_Min_reduction_over_a_dimension (NPU).

min over dim=1 on the NPU, as -max(-a, -b): bf16 minnumf is not legal on
AIE2P while maxnumf is. Exact in bf16.
"""

import sys
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.backends.amd_triton_npu.config import set_config

sys.path.append(str(Path(__file__).resolve().parent.parent))
from npu_util import (
    block_offsets,
    CachedKernel,
    tree_reduce_dim1,
    rows_reduce_dim1,
    BINARY_BF16,
    REDUCE_ROWS,
)


@triton.jit
def _min2(A, B, Y, BLOCK_SIZE: tl.constexpr):
    o = tl.program_id(0) * BLOCK_SIZE + block_offsets(BLOCK_SIZE)
    a = tl.load(A + o)
    b = tl.load(B + o)
    tl.store(Y + o, tl.where(a < b, a, b))


@triton.jit
def _minrows(X, Y, BLOCK_SIZE: tl.constexpr, R: tl.constexpr):
    # min as -max(-x): a bf16 min reduction is not legal on AIE2P.
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE // R)
    x = tl.load(
        X
        + pid * BLOCK_SIZE
        + tl.arange(0, R)[:, None] * (BLOCK_SIZE // R)
        + cols[None, :]
    )
    tl.store(Y + pid * (BLOCK_SIZE // R) + cols, 0.0 - tl.max(0.0 - x, axis=0))


class ModelNew(torch.nn.Module):
    def __init__(self, dim=1):
        super().__init__()
        self.dim = dim
        self._ck = CachedKernel()

    def forward(self, x):
        assert self.dim == 1
        set_config(transform_tiling_script=REDUCE_ROWS)
        y = rows_reduce_dim1(self._ck, _minrows, x)
        if y is not None:
            return y
        set_config(transform_tiling_script=BINARY_BF16)
        return tree_reduce_dim1(self._ck, _min2, x)
