# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 90_cumprod (NPU).

cumprod over dim=1 as a blocked prefix scan (``scan_util.blocked_scan``), with
every product done by a bf16 NPU kernel: AIE2P has no f32 vector multiply.
"""

import sys
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.backends.amd_triton_npu.config import set_config

sys.path.append(str(Path(__file__).resolve().parent.parent))
from npu_util import CachedKernel, BINARY_BF16, EW_BLOCK, EW_CHUNK, block_offsets
from scan_util import blocked_scan, BLOCK_ROWS

#: Rows per call; rows are independent, so this bounds peak memory.
ROWS = 4096


@triton.jit
def _mul(A, Bb, Z, BLOCK_SIZE: tl.constexpr):
    o = tl.program_id(0) * BLOCK_SIZE + block_offsets(BLOCK_SIZE)
    tl.store(Z + o, tl.load(A + o) * tl.load(Bb + o))


class ModelNew(torch.nn.Module):
    def __init__(self, dim=1):
        super().__init__()
        self.dim = dim
        self._ck = CachedKernel()

    def _ew(self, kernel, out, a, b, n):
        chunk = min(EW_CHUNK, n)
        grid = (chunk // EW_BLOCK,)
        for base in range(0, n, chunk):
            s = slice(base, base + chunk)
            self._ck(kernel, grid, a[s], b[s], out[s], BLOCK_SIZE=EW_BLOCK)

    def forward(self, x):
        assert self.dim == 1
        set_config(transform_tiling_script=BINARY_BF16)
        B, K = x.shape
        out = torch.empty(B, K, dtype=torch.bfloat16)
        for r0 in range(0, B, ROWS):
            rows = min(ROWS, B - r0)
            out[r0 : r0 + rows] = blocked_scan(
                self._ck,
                _mul,
                x[r0 : r0 + rows].to(torch.bfloat16).contiguous(),
                BLOCK_ROWS,
                torch.bfloat16,
                1.0,
                self._ew,
            )
        return out
