# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 89_cumsum (NPU).

cumsum over dim=1 as two NPU matmul passes (``scan_util.PrefixSumNPU._cumsum_matmul``):
one gives each block of 256 the sum of the blocks before it, the other finishes
the prefix sum inside each block.
"""
import sys
from pathlib import Path


sys.path.append(str(Path(__file__).resolve().parent.parent))
from scan_util import PrefixSumNPU


class ModelNew(PrefixSumNPU):
    def __init__(self, dim=1):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        assert self.dim == 1
        return self._cumsum_matmul(x)
