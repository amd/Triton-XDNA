# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 67_conv_standard_1D (NPU).

Conv1d as im2col columns built on the host plus an NPU matmul over Cin*k
(ConvNPU._conv1d). Weights come from the reference model.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from conv_util import ConvNPU


class ModelNew(ConvNPU):
    GROUP = False  # one sample a launch, written in place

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
        return self._conv1d(x)
