# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 43_Max_Pooling_3D (NPU).
Shifted window slices reduced with elementwise bf16 max on the NPU
(ConvNPU._maxpool_nd). Padding is -inf, matching PyTorch MaxPool.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from conv_util import ConvNPU


class ModelNew(ConvNPU):
    def __init__(self, kernel_size, stride=None, padding=0, dilation=1, *a, **k):
        super().__init__()
        s = kernel_size if stride is None else stride
        self.ksize = (kernel_size, kernel_size, kernel_size)
        self.stride = (s, s, s)
        self.pad = (padding, padding, padding)
        self.dil = (dilation, dilation, dilation)

    def load_reference(self, ref):
        pass  # max pool has no learnable weights

    def forward(self, x):
        return self._maxpool_nd(x, self.ksize, self.stride, self.pad, self.dil, 3)
