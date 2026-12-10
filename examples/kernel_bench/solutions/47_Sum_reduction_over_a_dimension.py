# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 47_Sum_reduction_over_a_dimension (NPU).
sum over dim=1 of (B,K,N) = ones(1,K) @ x[b] (linear reduction as matmul)."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from matmul_util import MatmulNPU


class ModelNew(MatmulNPU):
    def __init__(self, dim=1):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        assert self.dim == 1
        return self._reduce_sum_dim1(x).unsqueeze(1)  # keepdim=True
