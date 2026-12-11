# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 63_conv_standard_2D (NPU).

Conv2d as im2col columns built on the host plus an NPU matmul over Cin*kh*kw
(ConvNPU._conv2d). Weights come from the reference model.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from conv_util import ConvNPU


class ModelNew(ConvNPU):
    def __init__(
        self,
        in_channels=None,
        out_channels=None,
        kernel_size=None,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        bias=False,
    ):
        super().__init__()

    def forward(self, x):
        return self._conv2d(x)
