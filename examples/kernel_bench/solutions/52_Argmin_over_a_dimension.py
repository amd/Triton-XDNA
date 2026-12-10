# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 52_Argmin (NPU).

argmin over dim=1 as a tree of exact 8-bit bf16 compares and selects on the
NPU (argmax_util.py). Ties break to the lowest index, as torch does.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from argmax_util import ArgReduceNPU


class ModelNew(ArgReduceNPU):
    def __init__(self, dim=1):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        return self.forward_arg(x, self.dim, largest=False)
