# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 96_HuberLoss (NPU).

smooth_l1 = 0.5*q^2 + (|d| - q) with q = min(|d|, 1): one NPU kernel for the
loss and a partial row sum, then a staged ones-matmul global sum on the NPU.
"""

import sys
from pathlib import Path
import triton, triton.language as tl

sys.path.append(str(Path(__file__).resolve().parent.parent))
from matmul_util import MatmulNPU
from npu_util import CachedKernel


@triton.jit
def _huber(A, B, Y, BLOCK_SIZE: tl.constexpr, R: tl.constexpr):
    # the block as R rows; the f32 sum of the loss down them
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE // R)
    o = pid * BLOCK_SIZE + tl.arange(0, R)[:, None] * (BLOCK_SIZE // R) + cols[None, :]
    d = tl.load(A + o) - tl.load(B + o)
    ad = tl.maximum(d, -d)
    q = -tl.maximum(-ad, -1.0)  # min(ad, 1)
    tl.store(
        Y + pid * (BLOCK_SIZE // R) + cols,
        tl.sum((0.5 * q * q + (ad - q)).to(tl.float32), axis=0) + 0.0,
    )


class ModelNew(MatmulNPU):
    def __init__(self):
        super().__init__()
        self._eck = CachedKernel()

    def forward(self, a, b):
        return self._loss_mean_rows(self._eck, _huber, a, b)
