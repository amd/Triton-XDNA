# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 37_FrobeniusNorm (NPU).
y = x / sqrt(sum(x^2)). Square-and-sum plus staged ones-matmul reductions on the
NPU, the final scalar sqrt and reciprocal on the host, then a broadcast multiply
by 1/norm on the NPU.
"""

import math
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
    Repeat,
    BINARY_BF16,
    EW_BLOCK,
    EW_CHUNK,
)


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
def _mul(X, Y, Z, BLOCK_SIZE: tl.constexpr):
    o = tl.program_id(0) * BLOCK_SIZE + block_offsets(BLOCK_SIZE)
    tl.store(Z + o, tl.load(X + o) * tl.load(Y + o))


class ModelNew(MatmulNPU):
    def __init__(self):
        super().__init__()
        self._sqck = CachedKernel()
        self._mulck = CachedKernel()

    def forward(self, x):
        xf = x.reshape(-1)  # cast as each stage streams it
        n = xf.numel()

        # 1+2. sum of squares, staged explicitly: the numel's factor 7 breaks
        # _global_sum's power-of-2 staging.
        assert n == 112 * (1 << 24), f"unexpected numel {n}"
        part = self._sum_rows(self._sqck, _sq, [xf], n)  # 112 * 2**18
        v = self._reduce_sum_dim1(part.view(112, 4096, 64))  # (112, 64)
        v = self._reduce_sum_dim1(v.reshape(1, 112 * 64, 1))  # (1, 1)
        norm = math.sqrt(float(v.reshape(())))

        # 3. multiply by 1/norm as a second operand: runtime scalars hang the
        # AIE vector path, so one chunk is built and repeated into every launch.
        set_config(transform_tiling_script=BINARY_BF16)
        inv = torch.full((EW_CHUNK,), 1.0 / norm, dtype=torch.bfloat16)
        y = torch.empty(n, dtype=torch.bfloat16)
        chunked_apply(
            self._mulck,
            _mul,
            y,
            [xf, Repeat(inv)],
            EW_BLOCK,
            EW_CHUNK,
            in_dtype=torch.bfloat16,
        )
        return y.view_as(x)
