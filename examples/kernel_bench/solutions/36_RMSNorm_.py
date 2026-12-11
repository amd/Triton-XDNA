# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 36_RMSNorm (NPU).
x / sqrt(mean(x^2, dim=1) + eps). Sum of squares over the feature dim on the
NPU (squared as it is summed), rsqrt of the mean on the NPU, then a broadcast
multiply on the NPU.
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
    Fill,
    chunked_apply,
    REDUCE_ROWS,
    UNARY_BF16,
    BINARY_BF16,
    EW_BLOCK,
    EW_CHUNK,
    EW_STREAM_BLOCK,
)

K = 64
EPS = 1e-5


@triton.jit
def _sumsq(X, Y, BLOCK_SIZE: tl.constexpr, R: tl.constexpr):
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
def _rms_inv(S, Y, KVAL: tl.constexpr, EPS: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    o = tl.program_id(0) * BLOCK_SIZE + block_offsets(BLOCK_SIZE)
    s = tl.load(S + o).to(tl.float32)
    # s * (1/KVAL), not s / KVAL: KVAL is constexpr so the reciprocal folds
    tl.store(Y + o, tl.math.rsqrt(s * (1.0 / KVAL) + EPS).to(tl.bfloat16))


@triton.jit
def _mul(A, B, Y, BLOCK_SIZE: tl.constexpr):
    o = tl.program_id(0) * BLOCK_SIZE + block_offsets(BLOCK_SIZE)
    tl.store(Y + o, tl.load(A + o) * tl.load(B + o))


class ModelNew(torch.nn.Module):
    def __init__(self, num_features=64, eps=1e-5):
        assert num_features == K and eps == EPS
        super().__init__()
        self._addck = CachedKernel()
        self._rck = CachedKernel()
        self._mulck = CachedKernel()

    def forward(self, x):
        B, Kf, D1, D2 = x.shape
        H = D1 * D2
        n = x.numel()
        assert n % EW_CHUNK == 0 and EW_CHUNK % (Kf * H) == 0, x.shape

        # 1+2. sum of squares over the feature dim: a block holds the Kf
        # features of Wd positions, gathered as each launch is filled.
        Wd = EW_STREAM_BLOCK // Kf
        assert H % Wd == 0, x.shape
        xv = x.view(B, Kf, H // Wd, Wd)
        per = Kf * H
        feats = Fill(
            lambda buf, sl: buf.view(-1, H // Wd, Kf, Wd).copy_(
                xv[sl.start // per : sl.stop // per].permute(0, 2, 1, 3)
            )
        )
        ssum = torch.empty(B * H, dtype=torch.float32)
        set_config(transform_tiling_script=REDUCE_ROWS)
        chunked_apply(
            self._addck,
            _sumsq,
            ssum,
            [feats],
            EW_STREAM_BLOCK,
            EW_CHUNK,
            in_dtype=torch.bfloat16,
            out_div=Kf,
            R=Kf,
        )
        ssum = ssum.to(torch.bfloat16)

        # 3. inv = rsqrt(mean + eps)
        set_config(transform_tiling_script=UNARY_BF16)
        sflat = ssum.reshape(-1)
        m = sflat.numel()
        mpad = -(-m // EW_CHUNK) * EW_CHUNK
        sfp = torch.nn.functional.pad(sflat, (0, mpad - m)) if mpad != m else sflat
        invp = torch.empty(mpad, dtype=torch.bfloat16)
        chunked_apply(
            self._rck,
            _rms_inv,
            invp,
            [sfp],
            EW_BLOCK,
            EW_CHUNK,
            KVAL=float(K),
            EPS=float(EPS),
        )
        inv = invp[:m].view(B, 1, H)

        # 4. multiply, inv repeated over the features as each launch is filled
        per = Kf * H
        inv_b = Fill(
            lambda buf, sl: buf.view(-1, Kf, H).copy_(
                inv[sl.start // per : sl.stop // per]
            )
        )
        set_config(transform_tiling_script=BINARY_BF16)
        y = torch.empty(n, dtype=torch.bfloat16)
        chunked_apply(
            self._mulck,
            _mul,
            y,
            [x.reshape(-1), inv_b],
            EW_BLOCK,
            EW_CHUNK,
            in_dtype=torch.bfloat16,
        )
        return y.view(B, Kf, D1, D2)
