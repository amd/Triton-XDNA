# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 75_conv_transposed_2D_asymmetric_input_asymmetric_kernel_strided__grouped____padded____dilated__ (NPU).

Transposed conv run as a forward conv per group, on a stride-dilated,
asymmetrically padded input with a flipped/transposed weight
(ConvNPU._conv_transpose).
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from conv_util import ConvNPU


class ModelNew(ConvNPU):
    def __init__(self, *args, **kwargs):
        super().__init__()

    def forward(self, x):
        return self._conv_transpose(x)
