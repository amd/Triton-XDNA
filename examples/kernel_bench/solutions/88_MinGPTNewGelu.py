# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 88_MinGPTNewGelu (NPU).

Tanh-approx GELU 0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715*x^3))) in one NPU kernel,
with tanh(z) = 2*sigmoid(2z) - 1.
"""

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
    inner = 0.7978845608028654 * (x + 0.044715 * x * x * x)
    tanh = (
        2.0 * (1.0 / (1.0 + tl.exp(-2.0 * inner))) - 1.0
    )  # keep the 1.0/x form: only that hits the AIE2P reciprocal
    y = 0.5 * x * (1.0 + tanh)
    tl.store(Y + offs, y.to(tl.bfloat16))


class ModelNew(UnaryNPU):
    KERNEL = _k
    TRANSFORM = UNARY_BF16
