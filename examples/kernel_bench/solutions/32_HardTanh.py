# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 32_HardTanh (NPU). hardtanh(x)=clamp(x,-1,1)."""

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
    # clamp(x,-1,1); min(a,b) = -max(-a,-b) since minnumf is unsupported
    lo = tl.maximum(x, -1.0)
    y = -tl.maximum(-lo, -1.0)
    tl.store(Y + offs, y.to(tl.bfloat16))


class ModelNew(UnaryNPU):
    KERNEL = _k
    TRANSFORM = UNARY_BF16

    def __init__(self, min_val=-1.0, max_val=1.0):
        assert min_val == -1.0 and max_val == 1.0
        super().__init__()
