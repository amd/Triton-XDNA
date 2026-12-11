# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 76_conv_standard_1D_dilated_strided__ (NPU).

Dilated strided conv1d as host im2col (F.unfold) plus an NPU matmul
(ConvNPU._conv_nd).
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from conv_util import ConvNPU


class ModelNew(ConvNPU):
    def __init__(self, *args, **kwargs):
        super().__init__()
