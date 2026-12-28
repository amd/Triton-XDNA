# Copyright (c) 2020-2026 the Triton authors. MIT licensed.
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""
Libdevice (`tl.extra.libdevice`) function
==========================================
Triton's tutorial 07 (python/tutorials/07-extern-functions.py) on the NPU.
`asin_kernel` is the tutorial's, unmodified (reformatted by black) at triton
commit c8e7cc932320, and launched as the tutorial launches it with the
default libdevice: `libdevice.asin` is the NPU's (tl.extra.npu.libdevice),
lowered as a polynomial in the cores' vector arithmetic. The tutorial's
second launch, with a libdevice path of CUDA's or HIP's own, is left out.

The tutorial prints the largest difference from torch.asin; the unit test
checks every element against a bound for the NPU's arithmetic instead:
inputs to its multiplies are rounded to bf16, so asin(x) is off by about a
bf16 step of x times the slope 1 / sqrt(1 - x^2), and a bf16 step of the
result; twice that, for the polynomial's own multiplies.
"""

import os
import sys

import torch

import triton
import triton.language as tl
from triton.language.extra import libdevice

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import benchmark  # noqa: E402

# Before DEVICE is read from the active driver.
benchmark.select_npu_backend()

DEVICE = triton.runtime.driver.active.get_active_torch_device()


@triton.jit
def asin_kernel(
    x_ptr,
    y_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    x = libdevice.asin(x)
    tl.store(y_ptr + offsets, x, mask=mask)


def run(size):
    """How many elements of the NPU's asin fall outside the bound, for the
    tutorial's input (uniform in [0, 1)) of `size` elements."""
    torch.manual_seed(0)
    x = torch.rand(size, device=DEVICE)
    output_triton = torch.empty_like(x)
    grid = lambda meta: (triton.cdiv(size, meta["BLOCK_SIZE"]),)  # noqa: E731
    asin_kernel[grid](x, output_triton, size, BLOCK_SIZE=1024)
    xd = x.double()
    ref = torch.asin(xd)
    slope = 1 / torch.sqrt(1 - xd * xd)
    bound = 2.0**-7 * (slope * xd.abs() + ref.abs())
    # (a NaN or inf is outside any bound: written as "not within")
    within = (output_triton.double() - ref).abs() <= bound
    return int((~within).sum())


if __name__ == "__main__":
    failed = 0
    # the tutorial's size, and one that is not a whole number of blocks
    for size in (98432, 1000):
        bad = run(size)
        print(f"{'✅' if bad == 0 else '❌'} asin of {size}: {bad} outside the bound")
        failed += bad != 0
    sys.exit(1 if failed else 0)
