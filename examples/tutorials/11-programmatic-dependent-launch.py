# Copyright (c) 2020-2026 the Triton authors. MIT licensed.
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""
Programmatic Dependent Launch
=============================
Triton's tutorial 11 (python/tutorials/11-programmatic-dependent-launch.py) on
the NPU: its kernel and `add`, unmodified (reformatted by black) at triton
commit c8e7cc932320. The benchmark is left out; it times CUDA graphs.

With USE_GDC the kernel calls `tl.extra.cuda.gdc_wait()` and
`gdc_launch_dependents()`, and `add` launches it with `launch_pdl=True`. On the
NPU a launch finishes before the next one starts, so the wait has nothing to
wait for and there is no dependent launch to start early: the compiler drops
both calls and the launcher ignores the flag.

The unit test runs `add` on the NPU through the normal compiler path, with no
transform script, with and without PDL, over the tutorial's length and
lengths that are and are not a multiple of the block. It also runs two
launches back to back, the second reading what the first wrote, as PDL is
meant for. Each result must equal `npu_sum`'s exactly: the cores add f32 in
their accumulators, which first round the smaller operand to the larger one's
precision. For the first add (`torch.rand`'s values are multiples of 2**-24)
that rounding is exact and the result is torch's.
"""

import os
import sys

import torch
import triton
import triton.language as tl

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import benchmark  # noqa: E402

# Before DEVICE is read from the active driver.
benchmark.select_npu_backend()

DEVICE = triton.runtime.driver.active.get_active_torch_device()


@triton.jit
def add_kernel(
    x_ptr,  #
    y_ptr,  #
    output_ptr,  #
    n_elements,  #
    BLOCK_SIZE: tl.constexpr,  #
    USE_GDC: tl.constexpr,  #
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    if USE_GDC:
        # GDC wait waits for ALL programs in the the prior kernel to complete before continuing.
        # This ensures any memory operations happen before the wait in program order,
        # e.g. if the prior kernel writes to x or y the new values will be visible.
        tl.extra.cuda.gdc_wait()

    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    if USE_GDC:
        # GDC launch dependents hints the runtime system to launch dependent kernels.
        # These dependent kernels must also be launched with PDL enabled.
        # Once GDC launch has been issued by ALL programs or
        # programs have finished, the dependent grid can begin if there are enough resources.
        # Note: this by itself provides no additional memory-ordering guarentees, unlike `gdc_wait`
        tl.extra.cuda.gdc_launch_dependents()
    output = x + y
    tl.store(output_ptr + offsets, output, mask=mask)


def add(x: torch.Tensor, y: torch.Tensor, launch_pdl: bool = True):
    output = torch.empty_like(x)
    assert x.device == y.device and output.device == x.device
    n_elements = output.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    add_kernel[grid](
        x,
        y,
        output,
        n_elements,
        BLOCK_SIZE=1024,
        USE_GDC=launch_pdl,  # set constexpr in kernel to use grid dependence control
        launch_pdl=launch_pdl,  # launch kernel with PDL flag set enabled
    )
    return output


# (length, launch_pdl): the tutorial's length with and without PDL, a
# multiple of the block, and lengths shorter than one block and one past a
# multiple of it.
CASES = [
    (1024, True),
    (1024, False),
    (98432, True),
    (98432, False),
    (1000, True),
    (7, True),
    (65537, True),
]


def npu_sum(x, y):
    """x + y as the cores' f32 add computes it: the operand of smaller
    magnitude rounded (to nearest, ties to even) to a multiple of the larger
    one's unit in the last place, then the sum rounded to f32. Matches the
    NPU's result bit for bit; torch's when the first rounding is exact."""
    big = torch.where(x.abs() >= y.abs(), x, y).double()
    small = torch.where(x.abs() >= y.abs(), y, x).double()
    _, e = torch.frexp(big.float())
    ulp = torch.ldexp(torch.ones_like(big), e.long() - 24)
    return (big + torch.round(small / ulp) * ulp).float()


def run(size, launch_pdl):
    """The largest difference between the cores' sum and the NPU's."""
    torch.manual_seed(0)
    x = torch.rand(size, device=DEVICE, dtype=torch.float32)
    y = torch.rand(size, device=DEVICE, dtype=torch.float32)
    assert torch.equal(npu_sum(x, y), x + y)
    return float((add(x, y, launch_pdl) - npu_sum(x, y)).abs().max())


def run_chained(size):
    """Two dependent launches: the second adds y to what the first wrote."""
    torch.manual_seed(1)
    x = torch.rand(size, device=DEVICE, dtype=torch.float32)
    y = torch.rand(size, device=DEVICE, dtype=torch.float32)
    return float((add(add(x, y), y) - npu_sum(npu_sum(x, y), y)).abs().max())


if __name__ == "__main__":
    failed = 0
    for size, launch_pdl in CASES:
        diff = run(size, launch_pdl)
        print(
            f"{'✅' if diff == 0 else '❌'} {size} launch_pdl={launch_pdl}: "
            f"max difference {diff}"
        )
        failed += diff != 0
    diff = run_chained(98432)
    print(f"{'✅' if diff == 0 else '❌'} 98432 chained: max difference {diff}")
    failed += diff != 0
    if failed:
        print(f"{failed} case(s) failed")
        sys.exit(1)
    print("PASS!")
