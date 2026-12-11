# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 91_cumsum_reverse (NPU).

Inclusive suffix sum out[b,i] = sum_{j >= i} x[b,j] as two NPU matmul passes
(``scan_util.PrefixSumNPU._cumsum_matmul``) with the step matrix and the
triangle mirrored, so nothing is flipped on the host.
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
        return self._cumsum_matmul(x, reverse=True)
