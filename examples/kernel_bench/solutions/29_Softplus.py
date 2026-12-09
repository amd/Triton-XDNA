# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 29_Softplus (NPU), exp-free and log-free.
softplus(x) = max(x,0) + log(2) - log(1 - t) with t = tanh(-|x|/2), the log
written as an atanh series. Only multiply, add, divide and maxnumf are used.
"""
import sys
from pathlib import Path

import triton
import triton.language as tl

sys.path.append(str(Path(__file__).resolve().parent.parent))
from triton.backends.amd_triton_npu.config import set_config

from npu_util import UnaryNPU, UNARY_BF16

# Constants are inlined below: @jit cannot read a plain module global.


@triton.jit
def _k(X, Y, BLOCK_SIZE: tl.constexpr):
    o = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + o)

    # Stable split: softplus(x) = max(x,0) + softplus(-|x|).
    ax = tl.maximum(x, -x)
    h = ax * -0.5                              # u/2, with u = -|x| <= 0

    # t = tanh(h) as a Pade rational: two Horner polynomials over one
    # reciprocal, coefficients pre-divided by 135135 (bf16 rounds 135135 badly).
    h2 = h * h
    p = h2 * 0.0 + 7.4000740007e-06           # 1/135135
    p = 2.7972027972e-03 + h2 * p             # 378/135135
    p = 1.2820512821e-01 + h2 * p             # 17325/135135
    p = 1.0 + h2 * p
    q = h2 * 0.0 + 2.0719020719e-04           # 28/135135
    q = 2.3310023310e-02 + h2 * q             # 3150/135135
    q = 4.6153846154e-01 + h2 * q             # 62370/135135
    q = 1.0 + h2 * q
    t = (h * p) * (1.0 / q)   # only 1.0/x hits the hardware reciprocal
    t = tl.maximum(t, -1.0)
    t = -tl.maximum(-t, -1.0)                  # min(t, 1.0); minnumf is illegal

    # atanh(a) = a * (1 + a^2/3 + a^4/5 + ...), Horner in a^2, |a| <= 1/3.
    a = t * (1.0 / (2.0 - t))
    a2 = a * a
    s = a2 * 0.0 + (1.0 / 7.0)
    s = (1.0 / 5.0) + a2 * s
    s = (1.0 / 3.0) + a2 * s
    s = 1.0 + a2 * s

    tl.store(Y + o, tl.maximum(x, 0.0) + (0.6931471805599453 + 2.0 * (a * s)))


class ModelNew(UnaryNPU):
    KERNEL = _k
    TRANSFORM = UNARY_BF16

    def __init__(self):
        # the inlined rational + series needs more than aircc's default stack
        set_config(core_stack_size=4096)
        super().__init__()
