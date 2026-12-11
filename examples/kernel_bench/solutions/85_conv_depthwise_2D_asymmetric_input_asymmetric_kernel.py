# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 85_conv_depthwise_2D_asymmetric_input_asymmetric_kernel (NPU).

Depthwise conv with an asymmetric kernel run as a dense conv whose weight is
zero outside each channel's own block (ConvNPU._conv_nd), one NPU matmul per
sample.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from conv_util import ConvNPU


class ModelNew(ConvNPU):
    def __init__(self, *args, **kwargs):
        super().__init__()

    def forward(self, x):
        return self._depthwise(x)
