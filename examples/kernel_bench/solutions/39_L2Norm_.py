# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 39_L2Norm (NPU).
y = x / ||x||_2 over dim=1. Square and per-row sum in one NPU pass plus a matvec
against ones, rsqrt on the NPU, then broadcast per row and multiplied on the NPU.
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
    PadRows,
    UNARY_BF16,
    BINARY_BF16,
    EW_BLOCK,
    EW_CHUNK,
)

B, D = 32768, 65535
DP = 65536  # padded reduce dim (pow2, zeros don't change the sum)


@triton.jit
def _sq(X, Y, BLOCK_SIZE: tl.constexpr, R: tl.constexpr):
    # R rows per block; the trailing add gives the transform a last elementwise op
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE // R)
    x = tl.load(
        X
        + pid * BLOCK_SIZE
        + tl.arange(0, R)[:, None] * (BLOCK_SIZE // R)
        + cols[None, :]
    )
    tl.store(
        Y + pid * (BLOCK_SIZE // R) + cols, tl.sum((x * x).to(tl.float32), axis=0) + 0.0
    )


@triton.jit
def _rsqrt(X, Y, BLOCK_SIZE: tl.constexpr):
    o = tl.program_id(0) * BLOCK_SIZE + block_offsets(BLOCK_SIZE)
    x = tl.load(X + o).to(tl.float32)
    tl.store(Y + o, tl.math.rsqrt(x).to(tl.bfloat16))


@triton.jit
def _mul(X, Y, Z, BLOCK_SIZE: tl.constexpr):
    o = tl.program_id(0) * BLOCK_SIZE + block_offsets(BLOCK_SIZE)
    tl.store(Z + o, tl.load(X + o) * tl.load(Y + o))


class ModelNew(MatmulNPU):
    def __init__(self):
        super().__init__()
        self._sqck = CachedKernel()
        self._rsck = CachedKernel()
        self._mulck = CachedKernel()

    def forward(self, x):
        xpf = PadRows(x, DP)  # padded and cast as each stage streams it

        # 1+2. per-row sum of squares: the kernel squares and sums 64 elements
        # at a time, then a matvec against ones adds up each row's partials.
        part = self._sum_rows(self._sqck, _sq, [xpf], B * DP)
        s = self._matvec(
            part.view(B, DP // 64), torch.ones(DP // 64), band=B, kchunk=DP // 64
        )
        # 3. inv = rsqrt(s), broadcast per row, multiply
        set_config(transform_tiling_script=UNARY_BF16)
        inv = torch.empty(B, dtype=torch.bfloat16)
        chunked_apply(
            self._rsck, _rsqrt, inv, [s.to(torch.bfloat16)], EW_BLOCK, B
        )  # B=32768 -> grid 2
        set_config(transform_tiling_script=BINARY_BF16)
        y = torch.empty(B * DP, dtype=torch.bfloat16)
        chunked_apply(
            self._mulck,
            _mul,
            y,
            [xpf, RowBroadcast(inv, DP)],
            EW_BLOCK,
            EW_CHUNK,
            in_dtype=torch.bfloat16,
        )
        return y.view(B, DP)[:, :D]
