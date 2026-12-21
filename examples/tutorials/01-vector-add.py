# Copyright (c) 2020-2026 the Triton authors. MIT licensed.
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""
Vector Addition
===============
Triton's tutorial 01 (python/tutorials/01-vector-add.py) on the NPU. `DEVICE`,
the kernel and `add` are the tutorial's, unmodified (reformatted by black) at
triton commit c8e7cc932320. The unit test runs them on the NPU through the
normal compiler path, with no transform script, over lengths that are and are
not a multiple of the block, and checks each result equals torch's, as the
tutorial does. The tutorial's benchmark is left out.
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
    x_ptr,  # *Pointer* to first input vector.
    y_ptr,  # *Pointer* to second input vector.
    output_ptr,  # *Pointer* to output vector.
    n_elements,  # Size of the vector.
    BLOCK_SIZE: tl.constexpr,  # Number of elements each program should process.
    # NOTE: `constexpr` so it can be used as a shape value.
):
    # There are multiple 'programs' processing different data. We identify which program
    # we are here:
    pid = tl.program_id(axis=0)  # We use a 1D launch grid so axis is 0.
    # This program will process inputs that are offset from the initial data.
    # For instance, if you had a vector of length 256 and block_size of 64, the programs
    # would each access the elements [0:64, 64:128, 128:192, 192:256].
    # Note that offsets is a list of pointers:
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    # Create a mask to guard memory operations against out-of-bounds accesses.
    mask = offsets < n_elements
    # Load x and y from DRAM, masking out any extra elements in case the input is not a
    # multiple of the block size.
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    output = x + y
    # Write x + y back to DRAM.
    tl.store(output_ptr + offsets, output, mask=mask)


def add(x: torch.Tensor, y: torch.Tensor):
    # We need to preallocate the output.
    output = torch.empty_like(x)
    assert x.device == DEVICE and y.device == DEVICE and output.device == DEVICE
    n_elements = output.numel()
    # The SPMD launch grid denotes the number of kernel instances that run in parallel.
    # It is analogous to CUDA launch grids. It can be either Tuple[int], or Callable(metaparameters) -> Tuple[int].
    # In this case, we use a 1D grid where the size is the number of blocks:
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    # NOTE:
    #  - Each torch.tensor object is implicitly converted into a pointer to its first element.
    #  - `triton.jit`'ed functions can be indexed with a launch grid to obtain a callable GPU kernel.
    #  - Don't forget to pass meta-parameters as keywords arguments.
    add_kernel[grid](x, y, output, n_elements, BLOCK_SIZE=1024)
    # We return a handle to z but, since `torch.cuda.synchronize()` hasn't been called, the kernel is still
    # running asynchronously at this point.
    return output


# (length, dtype): the tutorial's size, a multiple of the block, lengths
# shorter than one block and one past a multiple of it.
CASES = [
    (98432, torch.float32),
    (4096, torch.float32),
    (1000, torch.float32),
    (7, torch.float32),
    (65537, torch.float32),
    (98432, torch.float16),
    (98432, torch.bfloat16),
]


def run(size, dtype):
    """The largest difference between torch's sum and the NPU's."""
    torch.manual_seed(0)
    x = torch.rand(size, device=DEVICE).to(dtype)
    y = torch.rand(size, device=DEVICE).to(dtype)
    return float((add(x, y) - (x + y)).abs().max())


if __name__ == "__main__":
    failed = 0
    for size, dtype in CASES:
        diff = run(size, dtype)
        print(
            f"{'✅' if diff == 0 else '❌'} {size} {str(dtype)[6:]}: max difference {diff}"
        )
        failed += diff != 0
    if failed:
        print(f"{failed} case(s) failed")
        sys.exit(1)
    print("PASS!")
