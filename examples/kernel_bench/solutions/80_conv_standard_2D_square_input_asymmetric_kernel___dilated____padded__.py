# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 80_conv_standard_2D_square_input_asymmetric_kernel___dilated____padded__ (NPU).

Dilated padded conv2d with an asymmetric kernel as host im2col plus an NPU
matmul (ConvNPU._conv_nd).
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from conv_util import ConvNPU


class ModelNew(ConvNPU):
    def __init__(self, *args, **kwargs):
        super().__init__()
