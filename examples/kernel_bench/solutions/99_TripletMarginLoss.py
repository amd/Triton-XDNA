# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 99_TripletMarginLoss (NPU).

mean(relu(||a-p||_2 - ||a-n||_2 + margin)). Squared differences, ones-matmul row
sums, sqrt as s*rsqrt(s) (tl.sqrt on f32 crashes the backend), the relu and the
global sum all run on the NPU; only the final divide by B is on the host.
"""

import sys
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.backends.amd_triton_npu.config import set_config

sys.path.append(str(Path(__file__).resolve().parent.parent))
from matmul_util import MatmulNPU, MM_TRANSFORM
from npu_util import (
    block_offsets,
    CachedKernel,
    chunked_apply,
    scratch,
    UNARY_BF16,
    BINARY_BF16,
    EW_BLOCK,
    EW_CHUNK,
)

B, D = 32768, 8192
SMALL_CHUNK = B
SMALL_BLOCK = EW_BLOCK


@triton.jit
def _sub(A, Bp, Z, BLOCK_SIZE: tl.constexpr):
    o = tl.program_id(0) * BLOCK_SIZE + block_offsets(BLOCK_SIZE)
    tl.store(Z + o, tl.load(A + o) - tl.load(Bp + o))


@triton.jit
def _sqrt(X, Y, BLOCK_SIZE: tl.constexpr):
    o = tl.program_id(0) * BLOCK_SIZE + block_offsets(BLOCK_SIZE)
    x = tl.load(X + o).to(tl.float32)
    tl.store(Y + o, (x * tl.math.rsqrt(x)).to(tl.bfloat16))


@triton.jit
def _relu_shift(X, Y, MARGIN: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    o = tl.program_id(0) * BLOCK_SIZE + block_offsets(BLOCK_SIZE)
    x = tl.load(X + o).to(tl.float32) + MARGIN
    tl.store(Y + o, tl.maximum(x, 0.0).to(tl.bfloat16))


@triton.jit
def _sqdiff(A, B, Z, BLOCK_SIZE: tl.constexpr):
    o = tl.program_id(0) * BLOCK_SIZE + block_offsets(BLOCK_SIZE)
    d = tl.load(A + o) - tl.load(B + o)
    tl.store(Z + o, d * d)


class ModelNew(MatmulNPU):
    def __init__(self, margin=1.0):
        super().__init__()
        self.margin = float(margin)
        self._subck = CachedKernel()
        self._sqdck = CachedKernel()
        self._sqrtck = CachedKernel()
        self._combck = CachedKernel()
        self._reluck = CachedKernel()

    def _row_dist(self, a, b):
        """||a - b||_2 per row as (B,) distances, all on NPU."""
        set_config(transform_tiling_script=BINARY_BF16)
        t = scratch(self, "sq", B * D, torch.bfloat16)
        chunked_apply(
            self._sqdck,
            _sqdiff,
            t,
            [a.reshape(-1), b.reshape(-1)],
            EW_BLOCK,
            EW_CHUNK,
            in_dtype=torch.bfloat16,
        )
        s = self._matvec(
            t.view(B, D), torch.ones(D), band=4096, kchunk=D
        )  # (B,) row sums, f32
        set_config(transform_tiling_script=UNARY_BF16)
        d = torch.empty(B, dtype=torch.bfloat16)
        chunked_apply(
            self._sqrtck, _sqrt, d, [s.to(torch.bfloat16)], SMALL_BLOCK, SMALL_CHUNK
        )
        return d

    def forward(self, anchor, positive, negative):
        d_p = self._row_dist(anchor, positive)
        d_n = self._row_dist(anchor, negative)
        # relu(d_p - d_n + margin), then mean
        set_config(transform_tiling_script=BINARY_BF16)
        e = torch.empty_like(d_p)
        chunked_apply(self._combck, _sub, e, [d_p, d_n], SMALL_BLOCK, SMALL_CHUNK)
        set_config(transform_tiling_script=UNARY_BF16)
        f = torch.empty_like(e)
        chunked_apply(
            self._reluck,
            _relu_shift,
            f,
            [e],
            SMALL_BLOCK,
            SMALL_CHUNK,
            MARGIN=self.margin,
        )
        set_config(transform_tiling_script=MM_TRANSFORM)
        return (self._global_sum(f.view(-1, SMALL_BLOCK)) / B).reshape(())
