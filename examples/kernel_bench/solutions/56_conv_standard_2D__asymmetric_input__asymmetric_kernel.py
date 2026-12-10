# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 56_conv_standard_2D__asymmetric_input__asymmetric_kernel (NPU).

Conv2d as im2col columns built on the host plus an NPU matmul (ConvNPU._conv).
Weights come from the reference model.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from conv_util import ConvNPU


class ModelNew(ConvNPU):
    def __init__(self, *args, **kwargs):
        super().__init__()
