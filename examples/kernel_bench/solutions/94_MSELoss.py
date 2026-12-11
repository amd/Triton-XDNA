# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 94_MSELoss (NPU).

mean((a-b)^2): one NPU kernel for the difference, the square and a partial row
sum, then a staged ones-matmul global sum on the NPU.
"""

import sys
from pathlib import Path
import triton, triton.language as tl

sys.path.append(str(Path(__file__).resolve().parent.parent))
from matmul_util import MatmulNPU
from npu_util import CachedKernel


@triton.jit
def _sqdiff(A, B, Z, BLOCK_SIZE: tl.constexpr, R: tl.constexpr):
    # the block as R rows; the f32 sum of (a-b)^2 down them
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE // R)
    o = pid * BLOCK_SIZE + tl.arange(0, R)[:, None] * (BLOCK_SIZE // R) + cols[None, :]
    d = tl.load(A + o) - tl.load(B + o)
    # the trailing + 0.0 gives the transform a last elementwise op to allocate for
    tl.store(
        Z + pid * (BLOCK_SIZE // R) + cols, tl.sum((d * d).to(tl.float32), axis=0) + 0.0
    )


class ModelNew(MatmulNPU):
    def __init__(self):
        super().__init__()
        self._eck = CachedKernel()

    def forward(self, a, b):
        return self._loss_mean_rows(self._eck, _sqdiff, a, b)
