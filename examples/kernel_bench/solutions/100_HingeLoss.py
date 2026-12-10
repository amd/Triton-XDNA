# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 100_HingeLoss (NPU).

mean(max(1 - a*b, 0)): one NPU kernel for the loss and a partial row sum, then
a staged ones-matmul global sum on the NPU.
"""

import sys
from pathlib import Path
import triton, triton.language as tl

sys.path.append(str(Path(__file__).resolve().parent.parent))
import torch

from matmul_util import MatmulNPU
from npu_util import CachedKernel, Repeat, EW_CHUNK


@triton.jit
def _hinge(A, B, Y, BLOCK_SIZE: tl.constexpr, R: tl.constexpr):
    # the block as R rows; the f32 sum of the loss down them
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE // R)
    o = pid * BLOCK_SIZE + tl.arange(0, R)[:, None] * (BLOCK_SIZE // R) + cols[None, :]
    h = tl.maximum(1.0 - tl.load(A + o) * tl.load(B + o), 0.0)
    tl.store(Y + pid * (BLOCK_SIZE // R) + cols, tl.sum(h.to(tl.float32), axis=0) + 0.0)


class ModelNew(MatmulNPU):
    def __init__(self):
        super().__init__()
        self._eck = CachedKernel()

    def forward(self, a, b):
        # a 1-D target broadcasts over a's last dim: build one chunk of that
        # tiling and repeat it per launch
        if b.dim() == 1:
            b = Repeat(b.to(torch.bfloat16).repeat(EW_CHUNK // b.numel()))
        return self._loss_mean_rows(self._eck, _hinge, a, b)
