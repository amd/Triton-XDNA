# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 97_ScaledDotProductAttention (NPU).

Per head: S = (Q @ K^T) * 1/sqrt(E), P = softmax(S) row-wise with no max
subtraction, O = P @ V. Both matmuls run on the NPU one launch per head, and so
does the softmax (exp, matvec row sum, reciprocal, broadcast multiply).
"""

import sys
import math
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.backends.amd_triton_npu.config import set_config

sys.path.append(str(Path(__file__).resolve().parent.parent))
from matmul_util import MatmulNPU, MM_TRANSFORM, _mm, BM, BN
from npu_util import (
    block_offsets,
    CachedKernel,
    chunked_apply,
    run_overlapped,
    RowBroadcast,
    UNARY_BF16,
    BINARY_BF16,
    EW_BLOCK,
    EW_CHUNK,
)


@triton.jit
def _exp(X, Y, BLOCK_SIZE: tl.constexpr):
    o = tl.program_id(0) * BLOCK_SIZE + block_offsets(BLOCK_SIZE)
    x = tl.load(X + o).to(tl.float32)
    tl.store(Y + o, tl.exp(x).to(tl.bfloat16))


@triton.jit
def _scale(X, Y, SC: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    o = tl.program_id(0) * BLOCK_SIZE + block_offsets(BLOCK_SIZE)
    tl.store(Y + o, (tl.load(X + o).to(tl.float32) * SC).to(tl.bfloat16))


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
        self._scck = CachedKernel()
        self._rcck = CachedKernel()
        self._mulck = CachedKernel()

    def _softmax_rows(self, S):
        """Row-wise softmax of a (R, C) matrix on the NPU, all rows at once."""
        R, C = S.shape
        set_config(transform_tiling_script=UNARY_BF16)
        e = torch.empty(R * C, dtype=torch.bfloat16)
        chunked_apply(
            self._expck,
            _exp,
            e,
            [S.reshape(-1)],
            EW_BLOCK,
            EW_CHUNK,
            in_dtype=torch.bfloat16,
        )
        # per-row sum: a matvec against ones
        s = self._matvec(e.view(R, C), torch.ones(C), band=(1 << 25) // C, kchunk=C)
        # inv = 1/sum, broadcast per row
        set_config(transform_tiling_script=UNARY_BF16)
        inv = torch.empty(R, dtype=torch.bfloat16)
        chunked_apply(self._rcck, _recip, inv, [s.to(torch.bfloat16)], EW_BLOCK, R)
        set_config(transform_tiling_script=BINARY_BF16)
        chunked_apply(
            self._mulck,
            _mul,
            e,
            [e, RowBroadcast(inv, C)],
            EW_BLOCK,
            EW_CHUNK,
            in_dtype=torch.bfloat16,
        )
        return e.view(R, C)

    def _matmul_each(self, A, Bt, out):
        """out[i] = A[i] @ Bt[i] for every i, one overlapped launch each."""
        set_config(transform_tiling_script=MM_TRANSFORM)
        n, M, K = A.shape
        N = out.shape[2]
        grid = (M // BM, N // BN)

        def job(i):
            a, c = A[i], out[i]
            b = Bt(i).to(torch.bfloat16).contiguous()
            return lambda: self._ck(
                _mm,
                grid,
                a,
                b,
                c,
                M,
                N,
                K,
                a.stride(0),
                a.stride(1),
                b.stride(0),
                b.stride(1),
                c.stride(0),
                c.stride(1),
                BLOCK_SIZE_M=BM,
                BLOCK_SIZE_N=BN,
                BLOCK_SIZE_K=K,
            )

        run_overlapped(job(i) for i in range(n))

    def forward(self, Q, K, V):
        B, H, S, E = Q.shape
        scale = 1.0 / math.sqrt(E)
        Kf = K.reshape(B * H, S, E)
        Vf = V.reshape(B * H, S, E)
        # fold the 1/sqrt(E) scale into Q once
        set_config(transform_tiling_script=UNARY_BF16)
        qsc = torch.empty(Q.numel(), dtype=torch.bfloat16)
        chunked_apply(
            self._scck,
            _scale,
            qsc,
            [Q.reshape(-1)],
            EW_BLOCK,
            EW_CHUNK,
            in_dtype=torch.bfloat16,
            SC=float(scale),
        )

        # S = Q_scaled @ K^T per head. K^T is materialized contiguously because
        # the AIE dma_bd rejects the 2-byte inner stride of a bf16 transpose.
        scores = torch.empty((B * H, S, S), dtype=torch.float32)
        self._matmul_each(qsc.view(B * H, S, E), lambda i: Kf[i].t(), scores)

        # softmax over the rows of every head at once
        P = self._softmax_rows(scores.view(B * H * S, S)).view(B * H, S, S)
        del scores

        # O = P @ V per head
        out = torch.empty((B * H, S, E), dtype=torch.float32)
        self._matmul_each(P, lambda i: Vf[i], out)
        return out.reshape(B, H, S, E)
