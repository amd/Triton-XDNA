# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 44_Average_Pooling_1D (NPU).
Uniform box filter over the length dim (ConvNPU._avgpool_nd): the window sums
and the 1/k scale both run on the NPU.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from conv_util import ConvNPU


class ModelNew(ConvNPU):
    def __init__(self, kernel_size, stride=1, padding=0):
        super().__init__()
        self.ksize = (kernel_size,)
        self.stride = (kernel_size if stride is None else stride,)
        self.pad = (padding,)

    def load_reference(self, ref):
        pass  # avg pool has no learnable weights

    def forward(self, x):
        return self._avgpool_nd(x, self.ksize, self.stride, self.pad, 1)
