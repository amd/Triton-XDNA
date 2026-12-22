# Copyright (c) 2020-2026 the Triton authors. MIT licensed.
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""
Fused Softmax
=============
Triton's tutorial 02 (python/tutorials/02-fused-softmax.py) on the NPU.
`DEVICE`, `is_hip`, `is_cdna`, the kernel and `softmax` -- which sizes its
grid from the device's properties -- are the tutorial's, unmodified
(reformatted by black) at triton commit c8e7cc932320. The unit test runs them
on the NPU through the normal compiler path, with no transform script, and
checks each result against the exact softmax with a bound for the NPU's
arithmetic (see `err_bound`). The tutorial's benchmark is left out.
"""

import os
import sys

import torch

import triton
import triton.language as tl
from triton.runtime import driver

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import benchmark  # noqa: E402

# Before DEVICE is read from the active driver.
benchmark.select_npu_backend()

DEVICE = triton.runtime.driver.active.get_active_torch_device()


def is_hip():
    return triton.runtime.driver.active.get_current_target().backend == "hip"


def is_cdna():
    return is_hip() and triton.runtime.driver.active.get_current_target().arch in (
        "gfx940",
        "gfx941",
        "gfx942",
        "gfx90a",
        "gfx908",
    )


@triton.jit
def softmax_kernel(
    output_ptr,
    input_ptr,
    input_row_stride,
    output_row_stride,
    n_rows,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
    num_stages: tl.constexpr,
):
    # starting row of the program
    row_start = tl.program_id(0)
    row_step = tl.num_programs(0)
    for row_idx in tl.range(row_start, n_rows, row_step, num_stages=num_stages):
        # The stride represents how much we need to increase the pointer to advance 1 row
        row_start_ptr = input_ptr + row_idx * input_row_stride
        # The block size is the next power of two greater than n_cols, so we can fit each
        # row in a single block
        col_offsets = tl.arange(0, BLOCK_SIZE)
        input_ptrs = row_start_ptr + col_offsets
        # Load the row into SRAM, using a mask since BLOCK_SIZE may be > than n_cols
        mask = col_offsets < n_cols
        row = tl.load(input_ptrs, mask=mask, other=-float("inf"))
        # Subtract maximum for numerical stability
        row_minus_max = row - tl.max(row, axis=0)
        # Note that exponentiation in Triton is fast but approximate (i.e., think __expf in CUDA)
        numerator = tl.exp(row_minus_max)
        denominator = tl.sum(numerator, axis=0)
        softmax_output = numerator / denominator
        # Write back output to DRAM
        output_row_start_ptr = output_ptr + row_idx * output_row_stride
        output_ptrs = output_row_start_ptr + col_offsets
        tl.store(output_ptrs, softmax_output, mask=mask)


properties = driver.active.utils.get_device_properties(DEVICE.index)
NUM_SM = properties["multiprocessor_count"]
NUM_REGS = properties["max_num_regs"]
SIZE_SMEM = properties["max_shared_mem"]
WARP_SIZE = properties["warpSize"]
target = triton.runtime.driver.active.get_current_target()
kernels = {}


def softmax(x):
    n_rows, n_cols = x.shape

    # The block size of each loop iteration is the smallest power of two greater than the number of columns in `x`
    BLOCK_SIZE = triton.next_power_of_2(n_cols)

    # Another trick we can use is to ask the compiler to use more threads per row by
    # increasing the number of warps (`num_warps`) over which each row is distributed.
    # You will see in the next tutorial how to auto-tune this value in a more natural
    # way so you don't have to come up with manual heuristics yourself.
    num_warps = 8

    # Number of software pipelining stages.
    num_stages = 4 if SIZE_SMEM > 200000 else 2

    # Allocate output
    y = torch.empty_like(x)

    # pre-compile kernel to get register usage and compute thread occupancy.
    kernel = softmax_kernel.warmup(
        y,
        x,
        x.stride(0),
        y.stride(0),
        n_rows,
        n_cols,
        BLOCK_SIZE=BLOCK_SIZE,
        num_stages=num_stages,
        num_warps=num_warps,
        grid=(1,),
    )
    kernel._init_handles()
    n_regs = kernel.n_regs
    size_smem = kernel.metadata.shared
    if is_hip():
        # NUM_REGS represents the number of regular purpose registers. On CDNA architectures this is half of all registers available.
        # However, this is not always the case. In most cases all registers can be used as regular purpose registers.
        # ISA SECTION (3.6.4 for CDNA3)
        # VGPRs are allocated out of two pools: regular VGPRs and accumulation VGPRs. Accumulation VGPRs are used
        # with matrix VALU instructions, and can also be loaded directly from memory. A wave may have up to 512 total
        # VGPRs, 256 of each type. When a wave has fewer than 512 total VGPRs, the number of each type is flexible - it is
        # not required to be equal numbers of both types.
        NUM_GPRS = NUM_REGS
        if is_cdna():
            NUM_GPRS = NUM_REGS * 2

        # MAX_NUM_THREADS represents maximum number of resident threads per multi-processor.
        # When we divide this number with WARP_SIZE we get maximum number of waves that can
        # execute on a CU (multi-processor)  in parallel.
        MAX_NUM_THREADS = properties["max_threads_per_sm"]
        max_num_waves = MAX_NUM_THREADS // WARP_SIZE
        occupancy = min(NUM_GPRS // WARP_SIZE // n_regs, max_num_waves) // num_warps
    else:
        occupancy = NUM_REGS // (n_regs * WARP_SIZE * num_warps)
    occupancy = min(occupancy, SIZE_SMEM // size_smem)
    num_programs = NUM_SM * occupancy

    num_programs = min(num_programs, n_rows)

    # Create a number of persistent programs.
    kernel[(num_programs, 1, 1)](
        y, x, x.stride(0), y.stride(0), n_rows, n_cols, BLOCK_SIZE, num_stages
    )
    return y


# (rows, columns): the tutorial's unit test, and some of its benchmark's,
# and rows too long for a core streamed a vector at a time (5008 is 16 x 313),
# one of them alone.
CASES = [
    (1823, 781),
    (4096, 256),
    (4096, 1024),
    (4096, 12672),
    (37, 1000),
    (4, 5008),
    (1, 12672),
]
# (rows, columns, offset, constant): rows far from 0, where a max not exact
# would make exp overflow or underflow, and rows of one value.
OFFSETS = [
    (37, 1000, 1e5, False),
    (37, 1000, -1e5, False),
    (37, 1000, 1e5, True),
    (37, 1000, -1e5, True),
    (4, 12672, 1e5, True),
]


def err_bound(x):
    """Per-element bound on the NPU's softmax of the rows of `x` (float64).

    The cores have no f32 exp. An exp of d = x - max <= 0 takes d rounded to
    bf16, times log2(e) held in bf16 (0.18% high), through the AIE2P exp2
    instruction, which interpolates 2**f linearly between powers of two
    (6.1% high at most) and rounds to bf16. The first two put an error of
    about |d| * 2**-8 into the exponent, so the exp is off by at most
    eps(d) = 0.062 + 3 * |d| * 2**-8 + 2**-7 relatively (a margin over the
    6.1%, 1.6 * |d| * 2**-8 and 2**-8 these give; measured: 16% at d = -11.5,
    the bound 20%). The max is exact. A row's softmax
    y_i = e_i / sum(e_j) is then off by at most
    y_i * (eps_i + sum(y_j * eps_j)) / (1 - sum(y_j * eps_j)).
    """
    d = x - x.amax(1, keepdim=True)
    y = torch.softmax(x, 1)
    eps = 0.062 + 3 * d.abs() * 2.0**-8 + 2.0**-7
    mean = (y * eps).sum(1, keepdim=True)
    return y * (eps + mean) / (1 - mean) + 2.0**-24


def run(n_rows, n_cols, offset=0.0, constant=False):
    """How many elements of the NPU's softmax fall outside the bound, for
    random rows (or rows of 0 with `constant`) plus `offset`."""
    torch.manual_seed(0)
    x = torch.randn(n_rows, n_cols, device=DEVICE)
    if constant:
        x.zero_()
    x += offset
    y = softmax(x)
    xd = x.double()
    bad = (y.double() - torch.softmax(xd, 1)).abs() > err_bound(xd)
    return int(bad.sum()) + int(y.isnan().sum())


if __name__ == "__main__":
    failed = 0
    for n_rows, n_cols in CASES:
        bad = run(n_rows, n_cols)
        print(
            f"{'✅' if bad == 0 else '❌'} {n_rows}x{n_cols}: {bad} outside the bound"
        )
        failed += bad != 0
    for n_rows, n_cols, offset, constant in OFFSETS:
        bad = run(n_rows, n_cols, offset, constant)
        what = "rows of" if constant else "random rows +"
        print(
            f"{'✅' if bad == 0 else '❌'} {n_rows}x{n_cols}, {what} {offset:g}: "
            f"{bad} outside the bound"
        )
        failed += bad != 0
    if failed:
        print(f"{failed} case(s) failed")
        sys.exit(1)
    print("PASS!")
