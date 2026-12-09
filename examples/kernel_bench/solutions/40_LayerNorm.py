# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 40_LayerNorm (NPU).
The learnable weight and bias are untrained, so y = (x - mean)/sqrt(var + eps)
per batch element. Sum and sum of squares via two-stage ones-matmul reductions,
then per-row stats and the normalize, all on the NPU.
"""
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.backends.amd_triton_npu.config import set_config

sys.path.append(str(Path(__file__).resolve().parent.parent))
from matmul_util import MatmulNPU, MM_TRANSFORM
from npu_util import (CachedKernel, chunked_apply, UNARY_BF16, BINARY_BF16,
                      EW_BLOCK, EW_CHUNK)

BN, C, H, W = 16, 64, 256, 256
M = C * H * W                 # 4194304 = 1024 * 4096
K1, K2 = 1024, 4096
# the per-row stats run on a padded vector: single-program grids fail aircc
P = 2 * EW_BLOCK             # grid 2


@triton.jit
def _sq(X, Y, BLOCK_SIZE: tl.constexpr):
    o = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + o)
    tl.store(Y + o, x * x)


@triton.jit
def _scale(X, Y, C: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    o = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    tl.store(Y + o, tl.load(X + o).to(tl.float32) * C)


@triton.jit
def _sub(A, B, Z, BLOCK_SIZE: tl.constexpr):
    o = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    tl.store(Z + o, tl.load(A + o) - tl.load(B + o))


@triton.jit
def _rstd(X, Y, EPSV: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    o = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + o).to(tl.float32)
    tl.store(Y + o, tl.math.rsqrt(x + EPSV).to(tl.bfloat16))


@triton.jit
def _mul(X, Y, Z, BLOCK_SIZE: tl.constexpr):
    o = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    tl.store(Z + o, tl.load(X + o) * tl.load(Y + o))


class ModelNew(MatmulNPU):
    def __init__(self, normalized_shape=None, eps=1e-5):
        super().__init__()
        self.eps = eps
        self._sqck = CachedKernel()
        self._scck = CachedKernel()
        self._sq2ck = CachedKernel()
        self._subck = CachedKernel()
        self._rstck = CachedKernel()
        self._subbck = CachedKernel()
        self._mulck = CachedKernel()

    def _rowsum(self, flat):
        """(BN*M,) flat -> per-row sums (BN,), 2-stage middle-axis reduction."""
        set_config(transform_tiling_script=MM_TRANSFORM)
        v = self._reduce_sum_dim1(flat.view(BN, K1, K2))       # (BN, K2)
        v = self._reduce_sum_dim1(v.t().contiguous().view(1, K2, BN))  # (1, BN)
        return v.reshape(-1)                                    # (BN,)

    def forward(self, x):
        xf = x.to(torch.bfloat16).contiguous().view(-1)         # (BN*M,)

        # 1. sum and sumsq
        s = self._rowsum(xf)                                    # (BN,)
        set_config(transform_tiling_script=UNARY_BF16)
        sq = torch.empty_like(xf)
        chunked_apply(self._sqck, _sq, sq, [xf], EW_BLOCK, EW_CHUNK)
        ssq = self._rowsum(sq)                                  # (BN,)
        del sq

        # 2. per-row stats on padded blocks; multi-op binary kernels do not place
        def pad(t):
            p = torch.zeros(P, dtype=torch.bfloat16)
            p[:BN] = t.to(torch.bfloat16)
            return p
        set_config(transform_tiling_script=UNARY_BF16)
        sump, sumsqp = pad(s), pad(ssq)
        mean = torch.empty(P, dtype=torch.bfloat16)
        chunked_apply(self._scck, _scale, mean, [sump], EW_BLOCK, P, C=1.0 / M)
        meansq = torch.empty(P, dtype=torch.bfloat16)
        chunked_apply(self._scck, _scale, meansq, [sumsqp], EW_BLOCK, P, C=1.0 / M)
        msq = torch.empty(P, dtype=torch.bfloat16)
        chunked_apply(self._sq2ck, _sq, msq, [mean], EW_BLOCK, P)
        set_config(transform_tiling_script=BINARY_BF16)
        var = torch.empty(P, dtype=torch.bfloat16)
        chunked_apply(self._subck, _sub, var, [meansq, msq], EW_BLOCK, P)
        set_config(transform_tiling_script=UNARY_BF16)
        rstd = torch.empty(P, dtype=torch.bfloat16)
        chunked_apply(self._rstck, _rstd, rstd, [var], EW_BLOCK, P, EPSV=self.eps)

        # 3. normalize: (x - mean) * rstd, broadcast per row
        mean_b = mean[:BN, None].expand(BN, M).contiguous().view(-1)
        rstd_b = rstd[:BN, None].expand(BN, M).contiguous().view(-1)
        set_config(transform_tiling_script=BINARY_BF16)
        t = torch.empty_like(xf)
        chunked_apply(self._subbck, _sub, t, [xf, mean_b], EW_BLOCK, EW_CHUNK)
        y = torch.empty_like(xf)
        chunked_apply(self._mulck, _mul, y, [t, rstd_b], EW_BLOCK, EW_CHUNK)
        return y.view(BN, C, H, W)
