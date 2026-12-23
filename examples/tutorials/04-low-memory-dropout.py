"""
Low-Memory Dropout
==================
Triton's tutorial 04 (python/tutorials/04-low-memory-dropout.py) on the NPU.
`DEVICE`, the kernels, `dropout` and `seeded_dropout` are the tutorial's,
unmodified (reformatted by black) at triton commit c8e7cc932320. The unit test
runs them on the NPU through the normal compiler path, with no transform
script:

- `dropout`, with a keep mask, against torch's `where(keep, x / (1 - p), 0)`;
- `seeded_dropout`, whose mask `tl.rand` draws from Triton's Philox,
  against the same kernel run by triton-cpu, which must give the same bits.

The tutorial prints its results in tables; those and its comparison with
torch's dropout are left out.
"""

import os
import sys

import torch
import triton
import triton.language as tl

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import benchmark  # noqa: E402

benchmark.select_npu_backend()

DEVICE = triton.runtime.driver.active.get_active_torch_device()


@triton.jit
def _dropout(
    x_ptr,  # pointer to the input
    x_keep_ptr,  # pointer to a mask of 0s and 1s
    output_ptr,  # pointer to the output
    n_elements,  # number of elements in the `x` tensor
    p,  # probability that an element of `x` is changed to zero
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    # Load data
    x = tl.load(x_ptr + offsets, mask=mask)
    x_keep = tl.load(x_keep_ptr + offsets, mask=mask)
    # The line below is the crucial part, described in the paragraph above!
    output = tl.where(x_keep, x / (1 - p), 0.0)
    # Write-back output
    tl.store(output_ptr + offsets, output, mask=mask)


def dropout(x, x_keep, p):
    output = torch.empty_like(x)
    assert x.is_contiguous()
    n_elements = x.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    _dropout[grid](x, x_keep, output, n_elements, p, BLOCK_SIZE=1024)
    return output


@triton.jit
def _seeded_dropout(
    x_ptr,
    output_ptr,
    n_elements,
    p,
    seed,
    BLOCK_SIZE: tl.constexpr,
):
    # compute memory offsets of elements handled by this instance
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    # load data from x
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    # randomly prune it
    random = tl.rand(seed, offsets)
    x_keep = random > p
    # write-back
    output = tl.where(x_keep, x / (1 - p), 0.0)
    tl.store(output_ptr + offsets, output, mask=mask)


def seeded_dropout(x, p, seed):
    output = torch.empty_like(x)
    assert x.is_contiguous()
    n_elements = x.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    _seeded_dropout[grid](x, output, n_elements, p, seed, BLOCK_SIZE=1024)
    return output


# (elements, p): the tutorial's 10, lengths that are and are not a multiple of
# the block, and other drop rates.
CASES = [(10, 0.5), (1000, 0.5), (4096, 0.5), (98432, 0.25), (65537, 0.75)]
SEEDS = [123, 512]


def run_dropout(n, p):
    """How many elements of the NPU's dropout are more than 1 ulp off torch's.
    The cores' vector unit has no divide: x / (1 - p) is x times the
    reciprocal of 1 - p, which can be 1 ulp off the rounded quotient (for
    p = 0.25, say; dividing by a power of two is exact)."""
    torch.manual_seed(0)
    x = torch.randn(size=(n,), device=DEVICE)
    x_keep = (torch.rand(size=(n,), device=DEVICE) > p).to(torch.int32)
    want = torch.where(x_keep.bool(), x / (1 - p), 0.0)
    got = dropout(x, x_keep=x_keep, p=p)
    ulps = (got.view(torch.int32).long() - want.view(torch.int32).long()).abs()
    return int((ulps > 1).sum())


def run_seeded(n, p, seed):
    """How many elements of the NPU's seeded dropout differ from triton-cpu's."""
    torch.manual_seed(0)
    x = torch.randn(size=(n,), device=DEVICE)
    got = seeded_dropout(x, p=p, seed=seed)
    benchmark.select_cpu_backend()
    try:
        want = seeded_dropout(x, p=p, seed=seed)
    finally:
        benchmark.select_npu_backend()
    return int((got != want).sum())


if __name__ == "__main__":
    failed = 0
    for n, p in CASES:
        bad = run_dropout(n, p)
        print(f"{'✅' if bad == 0 else '❌'} dropout {n}, p={p}: {bad} off by > 1 ulp")
        failed += bad != 0
        for seed in SEEDS:
            bad = run_seeded(n, p, seed)
            print(
                f"{'✅' if bad == 0 else '❌'} seeded_dropout {n}, p={p}, "
                f"seed={seed}: {bad} differ from triton-cpu"
            )
            failed += bad != 0
    if failed:
        print(f"{failed} case(s) failed")
        sys.exit(1)
    print("PASS!")
