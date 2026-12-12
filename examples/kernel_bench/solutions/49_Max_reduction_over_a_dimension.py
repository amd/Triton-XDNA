# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 49_Max_reduction_over_a_dimension (NPU).
max over dim=1, reduced R rows at a time on the NPU, or by a pairwise bf16 max
tree. bf16 max picks an existing element, so neither accumulates error.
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
def _max2(A, B, Y, BLOCK_SIZE: tl.constexpr):
    o = tl.program_id(0) * BLOCK_SIZE + block_offsets(BLOCK_SIZE)
    tl.store(Y + o, tl.maximum(tl.load(A + o), tl.load(B + o)))


@triton.jit
def _maxrows(X, Y, BLOCK_SIZE: tl.constexpr, R: tl.constexpr):
    # R rows per block; the trailing add gives the transform a last elementwise op
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE // R)
    x = tl.load(
        X
        + pid * BLOCK_SIZE
        + tl.arange(0, R)[:, None] * (BLOCK_SIZE // R)
        + cols[None, :]
    )
    tl.store(Y + pid * (BLOCK_SIZE // R) + cols, tl.max(x, axis=0) + 0.0)


class ModelNew(torch.nn.Module):
    def __init__(self, dim=1):
        super().__init__()
        self.dim = dim
        self._ck = CachedKernel()

    def forward(self, x):
        assert self.dim == 1
        set_config(transform_tiling_script=REDUCE_ROWS)
        y = rows_reduce_dim1(self._ck, _maxrows, x)
        if y is not None:
            return y
        set_config(transform_tiling_script=BINARY_BF16)
        return tree_reduce_dim1(self._ck, _max2, x)
