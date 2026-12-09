# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 86_conv_depthwise_separable_2D (NPU).

Depthwise conv followed by a pointwise 1x1 conv, run as the single dense conv
they compose to, which is one NPU matmul per sample.
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from conv_util import ConvNPU


class ModelNew(ConvNPU):
    def __init__(self, *args, **kwargs):
        super().__init__()

    def load_reference(self, ref):
        # W[o, c, i, j] = Wp[o, c] * Wd[c, i, j]
        dw, pw = ref.depthwise, ref.pointwise
        assert dw.bias is None and pw.bias is None
        self.weight = (pw.weight.detach()[:, :, 0, 0, None, None]
                       * dw.weight.detach()[None, :, 0])
        self.stride, self.padding, self.dilation = dw.stride, dw.padding, dw.dilation
        self.bias, self.groups = None, 1

    def forward(self, x):
        return self._conv2d(x)
