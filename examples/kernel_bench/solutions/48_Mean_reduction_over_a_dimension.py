# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 48_Mean_reduction_over_a_dimension (NPU).
mean over dim=1 of (B,K,N) = (ones(1,K) @ x[b]) / K."""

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
        K = x.shape[1]
        return self._reduce_sum_dim1(x) / K
