# Copyright (c) 2020-2026 the Triton authors. MIT licensed.
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""
Block Scaled Matrix Multiplication
==================================
Triton's tutorial 10 (python/tutorials/10-block-scaled-matmul.py) on the NPU:
its AMD kernel, `block_scaled_matmul_kernel_cdna4`, and `shuffle_scales_cdna4`,
unmodified (reformatted by black) at triton commit c8e7cc932320. The NVIDIA
kernels (tensor descriptors, nvfp4 and mxfp8 scale layouts) and the proton
benchmark are left out; they need a GPU's tensor memory accelerator.

The kernel multiplies mxfp4 operands (two e2m1 values a byte, along K) with
e8m0 scales, one per 32 values along K, shuffled in memory for CDNA4's matrix
cores and unshuffled by the kernel. On the NPU the cores decode each K step's
operands to bf16 and multiply them in bf16 with f32 accumulation: the decoded
values and their products are exact, as on CDNA4, down to bf16's smallest
normal value (the cores have no subnormals).

The unit test runs the kernel through the normal compiler path, with no
transform script, as the tutorial's `validate_block_scaled_amd` does (its
sizes, 8192 x 8192 x 8192, for both `mfma_nonkdim`), and on smaller sizes,
one of a single K step, one with scales near both ends of e8m0; each result
checked as the tutorial checks it.
"""

import os
import sys

import torch
import triton
import triton.language as tl
from triton.tools.mxfp import MXFP4Tensor

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import benchmark  # noqa: E402

benchmark.select_npu_backend()
DEVICE = triton.runtime.driver.active.get_active_torch_device()


@triton.jit
def block_scaled_matmul_kernel_cdna4(
    a_ptr,
    b_ptr,
    c_ptr,
    a_scales_ptr,
    b_scales_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_ck,
    stride_cm,
    stride_cn,
    stride_asm,
    stride_ask,
    stride_bsn,
    stride_bsk,
    # Meta-parameters
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    mfma_nonkdim: tl.constexpr,
):
    """Kernel for computing the matmul C = A x B.
    A and B inputs are in the microscale fp4 (mxfp4) format.
    A_scales and B_scales are in e8m0 format.
    A has shape (M, K), B has shape (K, N) and C has shape (M, N)
    """

    pid = tl.program_id(axis=0)

    num_pid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n

    # We assume 32 elements along K share the same scale.
    SCALE_GROUP_SIZE: tl.constexpr = 32
    num_k_iter = tl.cdiv(K, BLOCK_K // 2)
    # Create pointers for first block of A and B input matrices
    # The BLOCK sizes are of the elements and in fp4 we pack 2 per uint8 container.
    offs_k = tl.arange(0, BLOCK_K // 2)
    offs_k_split = offs_k
    offs_am = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M
    offs_bn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
    a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k_split[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k_split[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    # Create pointers for the first block of A and B scales
    offs_asn = (pid_n * (BLOCK_N // 32) + tl.arange(0, (BLOCK_N // 32))) % N
    offs_ks = tl.arange(0, BLOCK_K // SCALE_GROUP_SIZE * 32)

    # B scales are N x K even though B operand is K x N.
    b_scale_ptrs = (
        b_scales_ptr + offs_asn[:, None] * stride_bsn + offs_ks[None, :] * stride_bsk
    )
    offs_asm = (pid_m * (BLOCK_M // 32) + tl.arange(0, (BLOCK_M // 32))) % M
    a_scale_ptrs = (
        a_scales_ptr + offs_asm[:, None] * stride_asm + offs_ks[None, :] * stride_ask
    )
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k in range(0, num_k_iter):
        # Here we "undo" the shuffle done in global memory (shuffle_scales_cdna4 function).
        if mfma_nonkdim == 32:
            a_scales = (
                tl.load(a_scale_ptrs)
                .reshape(BLOCK_M // 32, BLOCK_K // SCALE_GROUP_SIZE // 8, 2, 32, 4, 1)
                .permute(0, 3, 1, 4, 2, 5)
                .reshape(BLOCK_M, BLOCK_K // SCALE_GROUP_SIZE)
            )
            b_scales = (
                tl.load(b_scale_ptrs)
                .reshape(BLOCK_N // 32, BLOCK_K // SCALE_GROUP_SIZE // 8, 2, 32, 4, 1)
                .permute(0, 3, 1, 4, 2, 5)
                .reshape(BLOCK_N, BLOCK_K // SCALE_GROUP_SIZE)
            )
        elif mfma_nonkdim == 16:
            a_scales = (
                tl.load(a_scale_ptrs)
                .reshape(
                    BLOCK_M // 32, BLOCK_K // SCALE_GROUP_SIZE // 8, 4, 16, 2, 2, 1
                )
                .permute(0, 5, 3, 1, 4, 2, 6)
                .reshape(BLOCK_M, BLOCK_K // SCALE_GROUP_SIZE)
            )
            b_scales = (
                tl.load(b_scale_ptrs)
                .reshape(
                    BLOCK_N // 32, BLOCK_K // SCALE_GROUP_SIZE // 8, 4, 16, 2, 2, 1
                )
                .permute(0, 5, 3, 1, 4, 2, 6)
                .reshape(BLOCK_N, BLOCK_K // SCALE_GROUP_SIZE)
            )

        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs, cache_modifier=None)

        accumulator += tl.dot_scaled(a, a_scales, "e2m1", b, b_scales, "e2m1")

        # Advance the ptrs to the next K block.
        a_ptrs += (BLOCK_K // 2) * stride_ak
        b_ptrs += (BLOCK_K // 2) * stride_bk

        a_scale_ptrs += BLOCK_K * stride_ask
        b_scale_ptrs += BLOCK_K * stride_bsk

    c = accumulator.to(c_ptr.type.element_ty)

    # Write back the block of the output matrix C with masks.
    offs_cm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    offs_cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)

    tl.store(c_ptrs, c, mask=c_mask, cache_modifier=".wt")


def shuffle_scales_cdna4(scales: torch.Tensor, mfma_nonkdim: int):
    scales_shuffled = scales.clone()
    sm, sn = scales_shuffled.shape

    if mfma_nonkdim == 32:
        scales_shuffled = scales_shuffled.view(sm // 32, 32, sn // 8, 4, 2, 1)
        scales_shuffled = scales_shuffled.permute(0, 2, 4, 1, 3, 5).contiguous()
    elif mfma_nonkdim == 16:
        scales_shuffled = scales_shuffled.view(sm // 32, 2, 16, sn // 8, 2, 4, 1)
        scales_shuffled = scales_shuffled.permute(0, 3, 5, 2, 4, 1, 6).contiguous()

    scales_shuffled = scales_shuffled.view(sm // 32, sn * 32)
    return scales_shuffled


# The tutorial's configuration (initialize_block_scaled_amd).
CONFIG = dict(BLOCK_M=128, BLOCK_N=128, BLOCK_K=256, num_stages=2, num_warps=8)

# (M, N, K, mfma_nonkdim)
CASES = [
    (8192, 8192, 8192, 16),
    (8192, 8192, 8192, 32),
    (256, 256, 512, 16),
    (512, 256, 1024, 32),
    # one K step (BLOCK_K values): no K loop is left in the kernel
    (256, 256, 256, 16),
]

#: the scale bytes drawn for A and B (from, up to but excluding): the
#: tutorial's, and A's near the bottom of e8m0 against B's near the top, whose
#: products are near 1. A's start at 2^-125, where e2m1's smallest value, 0.5,
#: decodes to 2^-126, bf16's smallest normal value: the cores flush bf16
#: values below it to zero (a block scaled by e8m0's 0, 2^-127, contributes
#: nothing). B's stop at 2^123, where 6 times it is still finite.
SCALES = {"tutorial": ((124, 128), (124, 128)), "extreme": ((2, 5), (248, 251))}


def e8m0_to_f32(x):
    x_f32 = 2 ** ((x - 127).to(torch.float32))
    x_f32[x_f32 == 128] = float("nan")
    return x_f32


def run(M, N, K, mfma_nonkdim, scales="tutorial"):
    """The kernel's result and the tutorial's reference
    (validate_block_scaled_amd's run_torch), on its operands."""
    torch.manual_seed(5)
    x = MXFP4Tensor(size=(M, K), device=DEVICE).random()
    w = MXFP4Tensor(size=(N, K), device=DEVICE).random()
    (x_lo, x_hi), (w_lo, w_hi) = SCALES[scales]
    x_scales = torch.randint(x_lo, x_hi, (K // 32, M), dtype=torch.uint8).T
    w_scales = torch.randint(w_lo, w_hi, (K // 32, N), dtype=torch.uint8).T
    x_scales_triton = shuffle_scales_cdna4(x_scales, mfma_nonkdim)
    w_scales_triton = shuffle_scales_cdna4(w_scales, mfma_nonkdim)

    # (block_scaled_matmul_amd)
    xp = x.to_packed_tensor(dim=1)
    wp = w.to_packed_tensor(dim=1).T
    out = torch.empty((M, N))
    grid = (triton.cdiv(M, CONFIG["BLOCK_M"]) * triton.cdiv(N, CONFIG["BLOCK_N"]), 1)
    block_scaled_matmul_kernel_cdna4[grid](
        xp,
        wp,
        out,
        x_scales_triton,
        w_scales_triton,
        M,
        N,
        xp.shape[1],
        xp.stride(0),
        xp.stride(1),
        wp.stride(0),
        wp.stride(1),
        0,
        out.stride(0),
        out.stride(1),
        x_scales_triton.stride(0),
        x_scales_triton.stride(1),
        w_scales_triton.stride(0),
        w_scales_triton.stride(1),
        CONFIG["BLOCK_M"],
        CONFIG["BLOCK_N"],
        CONFIG["BLOCK_K"],
        mfma_nonkdim,
        num_warps=CONFIG["num_warps"],
        num_stages=CONFIG["num_stages"],
        matrix_instr_nonkdim=mfma_nonkdim,
    )

    xs = e8m0_to_f32(x_scales.repeat_interleave(32, dim=1).to(torch.float32))
    ws = e8m0_to_f32(w_scales.repeat_interleave(32, dim=1).to(torch.float32))
    ref = torch.mm(x.to(torch.float32) * xs, (w.to(torch.float32) * ws).T)
    return out, ref


if __name__ == "__main__":
    failed = 0
    cases = [(*c, "tutorial") for c in CASES] + [(256, 256, 512, 16, "extreme")]
    for M, N, K, nonk, scales in cases:
        out, ref = run(M, N, K, nonk, scales)
        name = f"mxfp4 {M}x{N}x{K} mfma_nonkdim {nonk}, {scales} scales"
        try:
            torch.testing.assert_close(ref, out)
            print(f"✅ {name}")
        except AssertionError as e:
            print(f"❌ {name}: {e}")
            failed += 1
    if failed:
        print(f"{failed} case(s) failed")
        sys.exit(1)
    print("PASS!")
