# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 50_conv_standard_2D (NPU).
im2col on the host, conv matmul on the NPU, with the bias folded into the matmul
as a ones column.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from conv_util import ConvNPU


class ModelNew(ConvNPU):
    def __init__(self, num_classes=None):
        super().__init__()

    def forward(self, x):
        return self._conv2d(x)
