# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 20_LeakyReLU (NPU). leaky_relu(x)=max(x, slope*x)."""

import sys
from pathlib import Path

import triton
import triton.language as tl

sys.path.append(str(Path(__file__).resolve().parent.parent))
from npu_util import UnaryNPU, UNARY_BF16, block_offsets


@triton.jit
def _k(X, Y, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + block_offsets(BLOCK_SIZE)
    x = tl.load(X + offs).to(tl.float32)
    y = tl.maximum(x, 0.01 * x)
    tl.store(Y + offs, y.to(tl.bfloat16))


class ModelNew(UnaryNPU):
    KERNEL = _k
    TRANSFORM = UNARY_BF16

    def __init__(self, negative_slope=0.01):
        assert negative_slope == 0.01
        super().__init__()
