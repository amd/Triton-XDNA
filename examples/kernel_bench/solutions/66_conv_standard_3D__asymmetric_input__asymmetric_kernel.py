# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 66_conv_standard_3D__asymmetric_input__asymmetric_kernel (NPU).

3D conv as im2col columns built per kernel tap on the host plus an NPU matmul
(ConvNPU._conv3d). Weights come from the reference model.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from conv_util import ConvNPU


class ModelNew(ConvNPU):
    def __init__(self, *args, **kwargs):
        super().__init__()

    def forward(self, x):
        return self._conv3d(x)
