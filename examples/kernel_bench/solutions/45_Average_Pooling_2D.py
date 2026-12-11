# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 45_Average_Pooling_2D (NPU).
Uniform box filter over H and W (ConvNPU._avgpool_nd): the window sums and the
1/(kh*kw) scale both run on the NPU. stride defaults to kernel_size when None.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from conv_util import ConvNPU


class ModelNew(ConvNPU):
    def __init__(self, kernel_size, stride=None, padding=0):
        super().__init__()
        s = kernel_size if stride is None else stride
        self.ksize = (kernel_size, kernel_size)
        self.stride = (s, s)
        self.pad = (padding, padding)

    def load_reference(self, ref):
        pass  # avg pool has no learnable weights

    def forward(self, x):
        return self._avgpool_nd(x, self.ksize, self.stride, self.pad, 2)
