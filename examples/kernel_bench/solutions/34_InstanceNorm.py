# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 34_InstanceNorm (NPU).
Normalizes over (H,W) per (batch, channel) group: y = (x - mean)/sqrt(var + eps).
Per-group sums via ones-matmul reductions on the NPU, two-pass variance, rsqrt
with a Newton step, broadcast normalize. The centered x - mean stays in f32 and
the normalize runs in f32: rounding it to bf16 between the two passes was a
second rounding that torch's bf16 InstanceNorm does not make.
"""

import sys
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.backends.amd_triton_npu.config import set_config

sys.path.append(str(Path(__file__).resolve().parent.parent))
from matmul_util import MatmulNPU, _rows_sum, _rows_sumsq
from conv_util import BINARY_F32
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

BN, C, H, W = 112, 64, 512, 512
G = BN * C  # 7168 groups
M = H * W  # 262144
EPS = 1e-5
P = 2 * EW_BLOCK  # grid 2; single-program grids do not build


@triton.jit
def _scale(X, Y, C: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    o = tl.program_id(0) * BLOCK_SIZE + block_offsets(BLOCK_SIZE)
    tl.store(Y + o, tl.load(X + o).to(tl.float32) * C)


@triton.jit
def _sub(A, B, Z, BLOCK_SIZE: tl.constexpr):
    o = tl.program_id(0) * BLOCK_SIZE + block_offsets(BLOCK_SIZE)
    tl.store(Z + o, tl.load(A + o) - tl.load(B + o))


@triton.jit
def _rstd(X, Y, EPSV: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    o = tl.program_id(0) * BLOCK_SIZE + block_offsets(BLOCK_SIZE)
    x = tl.load(X + o).to(tl.float32) + EPSV
    r = tl.math.rsqrt(x)
    r = r * (1.5 - 0.5 * x * r * r)  # one Newton step (aie rsqrt is ~1% approx)
    tl.store(Y + o, r.to(tl.bfloat16))


@triton.jit
def _mul(X, Y, Z, BLOCK_SIZE: tl.constexpr):
    o = tl.program_id(0) * BLOCK_SIZE + block_offsets(BLOCK_SIZE)
    tl.store(Z + o, tl.load(X + o) * tl.load(Y + o))


class ModelNew(MatmulNPU):
    def __init__(self, num_features=None):
        super().__init__()
        self._scck = CachedKernel()
        self._rstck = CachedKernel()
        self._subbck = CachedKernel()
        self._mulck = CachedKernel()

    def _rowsum(self, flat, kernel=_rows_sum):
        """(G*M,) flat -> per-group sums (G,)."""
        return self._rowsum_rows(flat, G, kernel)

    def _stat(self, vec, kernel, ck, **ce):
        """run a single-op stat kernel over a (G,)-vector padded to P."""
        p = torch.zeros(P, dtype=torch.bfloat16)
        p[:G] = vec.to(torch.bfloat16)
        out = torch.empty(P, dtype=torch.bfloat16)
        chunked_apply(ck, kernel, out, [p], EW_BLOCK, P, **ce)
        return out

    def forward(self, x):
        xf = x.reshape(-1)  # cast as each stage streams it

        # 1. mean = sum / M
        s = self._rowsum(xf)
        set_config(transform_tiling_script=UNARY_BF16)
        mean = self._stat(s, _scale, self._scck, C=1.0 / M)

        # 2. center: t = x - mean (broadcast per group), in f32
        set_config(transform_tiling_script=BINARY_F32)
        t = torch.empty(G * M, dtype=torch.float32)
        chunked_apply(
            self._subbck,
            _sub,
            t,
            [xf, RowBroadcast(mean[:G].float(), M)],
            EW_BLOCK,
            EW_CHUNK,
            in_dtype=torch.float32,
        )

        # 3. var = mean(t^2) -> rstd
        ssq = self._rowsum(t, _rows_sumsq)
        set_config(transform_tiling_script=UNARY_BF16)
        var = self._stat(ssq, _scale, self._scck, C=1.0 / M)  # (P,)
        rstd = torch.empty(P, dtype=torch.bfloat16)
        chunked_apply(self._rstck, _rstd, rstd, [var], EW_BLOCK, P, EPSV=EPS)

        # 4. normalize: y = t * rstd (broadcast per group), in place, in f32
        set_config(transform_tiling_script=BINARY_F32)
        chunked_apply(
            self._mulck,
            _mul,
            t,
            [t, RowBroadcast(rstd[:G].float(), M)],
            EW_BLOCK,
            EW_CHUNK,
            in_dtype=torch.float32,
        )
        return t.view(BN, C, H, W)
