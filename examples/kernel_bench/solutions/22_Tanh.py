# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 22_Tanh (NPU), exp-free.

tanh(x) ~ x * P(x^2) / Q(x^2), a Pade rational approximation evaluated on the
NPU as two Horner polynomials over one reciprocal, then clamped to [-1, 1].
"""
import sys
from pathlib import Path

import triton
import triton.language as tl

sys.path.append(str(Path(__file__).resolve().parent.parent))
from npu_util import UnaryNPU, UNARY_BF16

@triton.jit
def _k(X, Y, BLOCK_SIZE: tl.constexpr):
    o = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + o)
    y2 = x * x
    # Horner, innermost first; unrolled because a @jit range loop makes the index a tensor.
    # Coefficients are pre-divided by 135135: bf16 would round 135135 itself badly.
    p = y2 * 0.0 + 7.4000740007e-06           # 1/135135
    p = 2.7972027972e-03 + y2 * p             # 378/135135
    p = 1.2820512821e-01 + y2 * p             # 17325/135135
    p = 1.0 + y2 * p
    q = y2 * 0.0 + 2.0719020719e-04           # 28/135135
    q = 2.3310023310e-02 + y2 * q             # 3150/135135
    q = 4.6153846154e-01 + y2 * q             # 62370/135135
    q = 1.0 + y2 * q
    y = (x * p) * (1.0 / q)   # only 1.0/x reaches the hardware reciprocal; never write a / b
    # Clamp to [-1, 1]: the rational grows linearly for large |x|. minnumf on
    # vector<16xbf16> is illegal on AIE2P, so min(a, b) = -max(-a, -b).
    y = tl.maximum(y, -1.0)
    y = -tl.maximum(-y, -1.0)
    tl.store(Y + o, y)


class ModelNew(UnaryNPU):
    KERNEL = _k
    TRANSFORM = UNARY_BF16
