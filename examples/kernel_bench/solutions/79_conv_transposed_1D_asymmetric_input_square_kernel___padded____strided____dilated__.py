# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 79_conv_transposed_1D_asymmetric_input_square_kernel___padded____strided____dilated__ (NPU).

Transposed conv as a forward conv on a zero-inserted, asymmetrically padded
input with a flipped and transposed weight (ConvNPU._conv_transpose); the conv
itself is an NPU matmul.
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
