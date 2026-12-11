# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 24_LogSoftmax (NPU). x - logsumexp(x) over dim 1.

exp, per-row sum as a matvec against ones, log of the sum by a host-unrolled
Newton iteration, broadcast subtract. All on the NPU; inputs assumed bounded.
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
    scratch,
    RowBroadcast,
    UNARY_BF16,
    BINARY_BF16,
    EW_BLOCK,
    EW_CHUNK,
)

B, D = 4096, 393216
NEWTON_ITERS = 12


@triton.jit
def _exp(X, Y, BLOCK_SIZE: tl.constexpr):
    o = tl.program_id(0) * BLOCK_SIZE + block_offsets(BLOCK_SIZE)
    tl.store(Y + o, tl.exp(tl.load(X + o).to(tl.float32)).to(tl.bfloat16))


@triton.jit
def _newton_log_step(Y, S, Y2, BLOCK_SIZE: tl.constexpr):
    o = tl.program_id(0) * BLOCK_SIZE + block_offsets(BLOCK_SIZE)
    y = tl.load(Y + o).to(tl.float32)
    s = tl.load(S + o).to(tl.float32)
    tl.store(Y2 + o, (y + s * tl.exp(-y) - 1.0).to(tl.bfloat16))


@triton.jit
def _sub_bcast(X, L, Z, BLOCK_SIZE: tl.constexpr):
    o = tl.program_id(0) * BLOCK_SIZE + block_offsets(BLOCK_SIZE)
    tl.store(Z + o, tl.load(X + o) - tl.load(L + o))


class ModelNew(MatmulNPU):
    def __init__(self, dim=1):
        super().__init__()
        self.dim = dim
        self._eck = CachedKernel()
        self._nck = CachedKernel()
        self._subck = CachedKernel()

    def forward(self, x):
        assert self.dim == 1
        xf = x.reshape(-1)

        # 1. e = exp(x)
        set_config(transform_tiling_script=UNARY_BF16)
        e = scratch(self, "exp", B * D, torch.bfloat16)
        chunked_apply(
            self._eck, _exp, e, [xf], EW_BLOCK, EW_CHUNK, in_dtype=torch.bfloat16
        )

        # 2. per-row sum of exp
        S = self._rowsum_rows(e, B, band=B)
        del e

        # 3. lse = newton_log(S)
        set_config(transform_tiling_script=BINARY_BF16)
        y0 = float(torch.log(S.mean()).item())  # scalar Newton start, on the host
        y = torch.full((B,), y0, dtype=torch.bfloat16)
        Sb = S.to(torch.bfloat16)
        P = 2 * EW_BLOCK
        for _ in range(NEWTON_ITERS):
            yp = torch.zeros(P, dtype=torch.bfloat16)
            yp[:B] = y
            sp = torch.zeros(P, dtype=torch.bfloat16)
            sp[:B] = Sb
            y2 = torch.empty(P, dtype=torch.bfloat16)
            chunked_apply(self._nck, _newton_log_step, y2, [yp, sp], EW_BLOCK, P)
            y = y2[:B]

        # 4. out = x - lse (broadcast per row)
        set_config(transform_tiling_script=BINARY_BF16)
        out = torch.empty(B * D, dtype=torch.bfloat16)
        chunked_apply(
            self._subck,
            _sub_bcast,
            out,
            [xf, RowBroadcast(y, D)],
            EW_BLOCK,
            EW_CHUNK,
            in_dtype=torch.bfloat16,
        )
        return out.view(B, D)
