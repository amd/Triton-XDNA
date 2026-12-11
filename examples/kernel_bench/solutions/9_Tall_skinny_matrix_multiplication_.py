# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 9_Tall_skinny_matrix_multiplication (NPU). C = A @ B.

The contracted dimension is 32: zero-pad it to a 128 tile and dispatch the
large output in row bands. The matmul runs on the NPU.
"""

import sys
from pathlib import Path

import torch.nn.functional as F

sys.path.append(str(Path(__file__).resolve().parent.parent))
from matmul_util import MatmulNPU


class ModelNew(MatmulNPU):
    def __init__(self):
        super().__init__()

    def forward(self, A, B):
        K = A.shape[1]
        Kp = 128  # the smallest K the matmul transform accepts
        a = F.pad(A, (0, Kp - K))
        b = F.pad(B, (0, 0, 0, Kp - K))
        return self._run_rowbands(a, b)
