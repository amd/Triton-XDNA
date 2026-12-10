# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 19_ReLU (NPU). y = max(x, 0).

One kernel is compiled for a fixed CHUNK and the flattened tensor is streamed
through it on the NPU.
"""

import sys
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.backends.amd_triton_npu.config import set_config

sys.path.append(str(Path(__file__).resolve().parent.parent))
from npu_util import CachedKernel, chunked_apply

_TRANSFORM = str(Path(__file__).with_suffix(".mlir"))
BLOCK = 65536
CHUNK = 256 * BLOCK


@triton.jit
def _relu_kernel(X, Y, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + offs)
    tl.store(Y + offs, tl.maximum(x, 0.0))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()
        set_config(transform_tiling_script=_TRANSFORM)
        self._ck = CachedKernel()

    def forward(self, x):
        xf = x.contiguous().view(-1)
        y = torch.empty(xf.numel(), dtype=torch.bfloat16)
        chunked_apply(
            self._ck, _relu_kernel, y, [xf], BLOCK, CHUNK, in_dtype=torch.bfloat16
        )
        return y.view_as(x)
