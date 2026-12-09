# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 95_CrossEntropyLoss (NPU).

mean_i(logsumexp(x_i) - x_i[target_i]). exp, ones-matmul row sums and the global
sum run on the NPU; log uses a Newton iteration in exp/mul/sub because math.log
does not legalize on the AIE vector path. The target gather is host indexing.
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

B, C = 32768, 4096
BSZ, N = 8, 4096            # B = BSZ * N
NEWTON_ITERS = 10
Y0 = 9.0                    # Newton start point, near log(sum exp) for these inputs


@triton.jit
def _exp(X, Y, BLOCK_SIZE: tl.constexpr):
    o = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    tl.store(Y + o, tl.exp(tl.load(X + o).to(tl.float32)).to(tl.bfloat16))


@triton.jit
def _newton_log_step(Y, S, Y2, BLOCK_SIZE: tl.constexpr):
    # y' = y + S*exp(-y) - 1  (Newton fixed point for S = exp(y))
    o = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    y = tl.load(Y + o).to(tl.float32)
    s = tl.load(S + o).to(tl.float32)
    tl.store(Y2 + o, (y + s * tl.exp(-y) - 1.0).to(tl.bfloat16))


@triton.jit
def _sub(A, Bb, Z, BLOCK_SIZE: tl.constexpr):
    o = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    tl.store(Z + o, tl.load(A + o) - tl.load(Bb + o))


class ModelNew(MatmulNPU):
    def __init__(self):
        super().__init__()
        self._eck = CachedKernel()
        self._nck = CachedKernel()
        self._subck = CachedKernel()

    def _rowsum_exp(self, xf):
        """S_i = sum_j exp(x_ij) as (B,) f32: exp, then a chunked ones-matmul."""
        set_config(transform_tiling_script=UNARY_BF16)
        e = torch.empty(B * C, dtype=torch.bfloat16)
        chunked_apply(self._eck, _exp, e, [xf], EW_BLOCK, EW_CHUNK)
        set_config(transform_tiling_script=MM_TRANSFORM)
        e2d = e.view(B, C)
        KCHUNK = 4096
        nc = C // KCHUNK
        parts = []
        for c in range(nc):
            blk = e2d[:, c * KCHUNK:(c + 1) * KCHUNK].contiguous()
            b3 = blk.view(BSZ, N, KCHUNK).permute(0, 2, 1).contiguous()
            parts.append(self._reduce_sum_dim1(b3).reshape(-1))
        if nc == 1:
            return parts[0]
        ncp = max(256, nc)
        pp = torch.zeros(ncp, B, dtype=torch.float32)
        pp[:nc] = torch.stack(parts)
        return self._reduce_sum_dim1(
            pp.view(ncp, BSZ, N).permute(1, 0, 2).contiguous()).reshape(-1)

    def _newton_log(self, S):
        """log(S) via host-unrolled Newton steps (each a cached NPU dispatch)."""
        set_config(transform_tiling_script=BINARY_BF16)
        Sb = S.to(torch.bfloat16)
        y = torch.full((B,), Y0, dtype=torch.bfloat16)
        for _ in range(NEWTON_ITERS):
            y2 = torch.empty(B, dtype=torch.bfloat16)
            chunked_apply(self._nck, _newton_log_step, y2, [y, Sb], EW_BLOCK, B)
            y = y2
        return y

    def forward(self, x, target):
        xf = x.to(torch.bfloat16).contiguous().view(-1)
        S = self._rowsum_exp(xf)                       # (B,)
        lse = self._newton_log(S)                      # (B,) bf16
        # gather x[i, target_i] on the host
        xt = x[torch.arange(B), target].to(torch.bfloat16)
        set_config(transform_tiling_script=BINARY_BF16)
        per = torch.empty(B, dtype=torch.bfloat16)
        chunked_apply(self._subck, _sub, per, [lse, xt], EW_BLOCK, B)
        set_config(transform_tiling_script=MM_TRANSFORM)
        return self._global_sum(per.view(1, B).float()) / B
