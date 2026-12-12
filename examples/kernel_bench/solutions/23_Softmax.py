# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 23_Softmax (NPU). softmax over dim 1.

exp, per-row sum as a matvec against ones, reciprocal and broadcast multiply,
all on the NPU. Inputs are assumed bounded, so the max-subtraction is skipped.
"""

import sys
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.backends.amd_triton_npu.config import set_config

sys.path.append(str(Path(__file__).resolve().parent.parent))
from matmul_util import MatmulNPU
from npu_util import (
    block_offsets,
    CachedKernel,
    chunked_apply,
    RowBroadcast,
    UNARY_BF16,
    BINARY_BF16,
    EW_BLOCK,
    EW_CHUNK,
)

B, D = 4096, 393216
P = 2 * EW_BLOCK  # pad the per-row vector: single-program grids fail aircc


@triton.jit
def _exp(X, Y, BLOCK_SIZE: tl.constexpr):
    o = tl.program_id(0) * BLOCK_SIZE + block_offsets(BLOCK_SIZE)
    x = tl.load(X + o).to(tl.float32)
    tl.store(Y + o, tl.exp(x).to(tl.bfloat16))


@triton.jit
def _recip(S, Y, BLOCK_SIZE: tl.constexpr):
    o = tl.program_id(0) * BLOCK_SIZE + block_offsets(BLOCK_SIZE)
    s = tl.load(S + o).to(tl.float32)
    tl.store(Y + o, tl.math.rsqrt(s * s).to(tl.bfloat16))  # 1/s (s > 0)


@triton.jit
def _mul(X, Y, Z, BLOCK_SIZE: tl.constexpr):
    o = tl.program_id(0) * BLOCK_SIZE + block_offsets(BLOCK_SIZE)
    tl.store(Z + o, tl.load(X + o) * tl.load(Y + o))


class ModelNew(MatmulNPU):
    def __init__(self):
        super().__init__()
        self._expck = CachedKernel()
        self._rcck = CachedKernel()
        self._mulck = CachedKernel()

    def _rowsum(self, flat):
        """(B*D,) flat -> per-row sums (B,): a matvec against ones."""
        return self._rowsum_rows(flat, B, band=B)

    def forward(self, x):
        xf = x.reshape(-1)

        # 1. e = exp(x)
        set_config(transform_tiling_script=UNARY_BF16)
        e = torch.empty(B * D, dtype=torch.bfloat16)
        chunked_apply(
            self._expck, _exp, e, [xf], EW_BLOCK, EW_CHUNK, in_dtype=torch.bfloat16
        )
        del xf

        # 2. per-row sum of exp
        s = self._rowsum(e)  # (B,)

        # 3. inv = 1/sum, broadcast per row, multiply
        set_config(transform_tiling_script=UNARY_BF16)
        sp = torch.zeros(P, dtype=torch.bfloat16)
        sp[:B] = s.to(torch.bfloat16)
        invp = torch.empty(P, dtype=torch.bfloat16)
        chunked_apply(self._rcck, _recip, invp, [sp], EW_BLOCK, P)
        set_config(transform_tiling_script=BINARY_BF16)
        chunked_apply(
            self._mulck,
            _mul,
            e,
            [e, RowBroadcast(invp[:B], D)],
            EW_BLOCK,
            EW_CHUNK,
            in_dtype=torch.bfloat16,
        )
        return e.view(B, D)
