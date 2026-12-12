# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 93_masked_cumsum (NPU).

gate = x * mask in a bf16 NPU kernel (AIE2P has no f32 vector multiply), then
the prefix sum as two NPU matmul passes
(``scan_util.PrefixSumNPU._cumsum_matmul``).
"""

import sys
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.backends.amd_triton_npu.config import set_config

sys.path.append(str(Path(__file__).resolve().parent.parent))
from scan_util import PrefixSumNPU
from npu_util import (
    CachedKernel,
    chunked_apply,
    BINARY_BF16,
    EW_BLOCK,
    EW_CHUNK,
    block_offsets,
)


@triton.jit
def _mul(A, B, Y, BLOCK_SIZE: tl.constexpr):
    o = tl.program_id(0) * BLOCK_SIZE + block_offsets(BLOCK_SIZE)
    tl.store(Y + o, tl.load(A + o) * tl.load(B + o))


class ModelNew(PrefixSumNPU):
    def __init__(self, dim=1):
        super().__init__()
        self.dim = dim
        self._scan_ck = CachedKernel()

    def forward(self, x, mask):
        assert self.dim == 1
        set_config(transform_tiling_script=BINARY_BF16)
        gate = torch.empty(x.numel(), dtype=torch.bfloat16)
        chunked_apply(
            self._scan_ck,
            _mul,
            gate,
            [x.reshape(-1), mask.reshape(-1)],
            EW_BLOCK,
            EW_CHUNK,
            in_dtype=torch.bfloat16,
        )
        return self._cumsum_matmul(gate.view_as(x))
