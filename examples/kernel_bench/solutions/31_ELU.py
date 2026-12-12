# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 31_ELU (NPU). Branchless:
elu(x) = max(x,0) + alpha*(exp(min(x,0)) - 1)."""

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
    neg = -tl.maximum(-x, 0.0)  # min(x,0) = -max(-x,0); minnumf unsupported
    y = tl.maximum(x, 0.0) + 1.0 * (tl.exp(neg) - 1.0)
    tl.store(Y + offs, y.to(tl.bfloat16))


class ModelNew(UnaryNPU):
    KERNEL = _k
    TRANSFORM = UNARY_BF16

    def __init__(self, alpha=1.0):
        assert alpha == 1.0
        super().__init__()
