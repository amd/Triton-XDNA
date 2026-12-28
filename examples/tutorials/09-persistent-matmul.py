# Copyright (c) 2020-2026 the Triton authors. MIT licensed.
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""
Persistent Matmul
=================
Triton's tutorial 09 (python/tutorials/09-persistent-matmul.py) on the NPU:
its naive and persistent kernels and their launchers, unmodified (reformatted
by black) at triton commit c8e7cc932320. The TMA, CLC and tensor descriptor
kernels, cuBLAS/hipBLAS and the proton benchmark are left out; they need a
GPU's tensor memory accelerator or libraries.

The unit test runs the two kernels on the NPU through the normal compiler
path, with no transform script, and checks each result against the exact
product with a bound for the NPU's arithmetic (as tutorial 03's test does):
operands read as bfp16 (8 values along K sharing an exponent), f16 converted
to bf16, f32 accumulation, an f16 result (then the output's type). B is
passed transposed, as the tutorial's `validate` does (`matmul(a, b.T)` with b
contiguous N x K): K runs along its columns' memory.

`matmul_persistent` sizes its launch by the GPU's SM count; the test launches
the persistent kernel itself with NUM_SMS programs instead.
"""

import os
import sys

import torch
import triton
import triton.language as tl

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import benchmark  # noqa: E402

# Before the kernels: their autotune configs are made when they are defined,
# and with no NPU driver active the first query of the active driver
# initializes HIP, whose runtime then holds the NPU device.
benchmark.select_npu_backend()


def _matmul_launch_metadata(grid, kernel, args):
    ret = {}
    M, N, K, WS = args["M"], args["N"], args["K"], args.get("WARP_SPECIALIZE", False)
    ws_str = "_ws" if WS else ""
    ret["name"] = f"{kernel.name}{ws_str} [M={M}, N={N}, K={K}]"
    if "c_ptr" in args:
        bytes_per_elem = args["c_ptr"].element_size()
    else:
        bytes_per_elem = 1 if args["FP8_OUTPUT"] else 2
    ret[f"flops{bytes_per_elem * 8}"] = 2.0 * M * N * K
    ret["bytes"] = bytes_per_elem * (M * K + N * K + M * N)
    return ret


def matmul_get_configs(pre_hook=None):
    return [
        triton.Config(
            {
                "BLOCK_SIZE_M": BM,
                "BLOCK_SIZE_N": BN,
                "BLOCK_SIZE_K": BK,
                "GROUP_SIZE_M": 8,
            },
            num_stages=s,
            num_warps=w,
            pre_hook=pre_hook,
        )
        for BM in [128]
        for BN in [128, 256]
        for BK in [64, 128]
        for s in ([2, 3, 4])
        for w in [4, 8]
    ]


@triton.autotune(
    configs=matmul_get_configs(),
    key=["M", "N", "K"],
)
@triton.jit(launch_metadata=_matmul_launch_metadata)
def matmul_kernel(
    a_ptr,
    b_ptr,
    c_ptr,  #
    M,
    N,
    K,  #
    stride_am,
    stride_ak,  #
    stride_bk,
    stride_bn,  #
    stride_cm,
    stride_cn,  #
    BLOCK_SIZE_M: tl.constexpr,  #
    BLOCK_SIZE_N: tl.constexpr,  #
    BLOCK_SIZE_K: tl.constexpr,  #
    GROUP_SIZE_M: tl.constexpr,  #
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    start_m = pid_m * BLOCK_SIZE_M
    start_n = pid_n * BLOCK_SIZE_N

    offs_am = start_m + tl.arange(0, BLOCK_SIZE_M)
    offs_bn = start_n + tl.arange(0, BLOCK_SIZE_N)
    offs_am = tl.where(offs_am < M, offs_am, 0)
    offs_bn = tl.where(offs_bn < N, offs_bn, 0)

    offs_am = tl.max_contiguous(tl.multiple_of(offs_am, BLOCK_SIZE_M), BLOCK_SIZE_M)
    offs_bn = tl.max_contiguous(tl.multiple_of(offs_bn, BLOCK_SIZE_N), BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_SIZE_K, other=0.0)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_SIZE_K, other=0.0)
        accumulator = tl.dot(a, b, accumulator)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    if c_ptr.dtype.element_ty == tl.float8e4nv:
        c = accumulator.to(tl.float8e4nv)
    else:
        c = accumulator.to(tl.float16)

    offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    tl.store(c_ptrs, c, mask=c_mask)


def matmul(a, b):
    # Check constraints.
    assert a.shape[1] == b.shape[0], "Incompatible dimensions"
    assert a.dtype == b.dtype, "Incompatible dtypes"
    M, K = a.shape
    K, N = b.shape
    dtype = a.dtype

    c = torch.empty((M, N), device=a.device, dtype=dtype)
    # 1D launch kernel where each block gets its own program.
    grid = lambda META: (
        triton.cdiv(M, META["BLOCK_SIZE_M"]) * triton.cdiv(N, META["BLOCK_SIZE_N"]),
    )
    matmul_kernel[grid](
        a,
        b,
        c,  #
        M,
        N,
        K,  #
        a.stride(0),
        a.stride(1),  #
        b.stride(0),
        b.stride(1),  #
        c.stride(0),
        c.stride(1),  #
    )
    return c


@triton.jit
def _compute_pid(tile_id, num_pid_in_group, num_pid_m, GROUP_SIZE_M, NUM_SMS):
    group_id = tile_id // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (tile_id % group_size_m)
    pid_n = (tile_id % num_pid_in_group) // group_size_m
    return pid_m, pid_n


@triton.autotune(
    configs=matmul_get_configs(),
    key=["M", "N", "K"],
)
@triton.jit(launch_metadata=_matmul_launch_metadata)
def matmul_kernel_persistent(
    a_ptr,
    b_ptr,
    c_ptr,  #
    M,
    N,
    K,  #
    stride_am,
    stride_ak,  #
    stride_bk,
    stride_bn,  #
    stride_cm,
    stride_cn,  #
    BLOCK_SIZE_M: tl.constexpr,  #
    BLOCK_SIZE_N: tl.constexpr,  #
    BLOCK_SIZE_K: tl.constexpr,  #
    GROUP_SIZE_M: tl.constexpr,  #
    NUM_SMS: tl.constexpr,  #
):
    start_pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    k_tiles = tl.cdiv(K, BLOCK_SIZE_K)
    num_tiles = num_pid_m * num_pid_n

    # NOTE: There is currently a bug in blackwell pipelining that means it can't handle a value being
    # used in both the prologue and epilogue, so we duplicate the counters as a work-around.
    tile_id_c = start_pid - NUM_SMS

    offs_k_for_mask = tl.arange(0, BLOCK_SIZE_K)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n

    for tile_id in tl.range(start_pid, num_tiles, NUM_SMS, flatten=True):
        pid_m, pid_n = _compute_pid(
            tile_id, num_pid_in_group, num_pid_m, GROUP_SIZE_M, NUM_SMS
        )
        start_m = pid_m * BLOCK_SIZE_M
        start_n = pid_n * BLOCK_SIZE_N
        offs_am = start_m + tl.arange(0, BLOCK_SIZE_M)
        offs_bn = start_n + tl.arange(0, BLOCK_SIZE_N)
        offs_am = tl.where(offs_am < M, offs_am, 0)
        offs_bn = tl.where(offs_bn < N, offs_bn, 0)
        offs_am = tl.max_contiguous(tl.multiple_of(offs_am, BLOCK_SIZE_M), BLOCK_SIZE_M)
        offs_bn = tl.max_contiguous(tl.multiple_of(offs_bn, BLOCK_SIZE_N), BLOCK_SIZE_N)

        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        for ki in range(k_tiles):
            offs_k = ki * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K)
            a_ptrs = a_ptr + (
                offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak
            )
            b_ptrs = b_ptr + (
                offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn
            )

            a = tl.load(
                a_ptrs, mask=offs_k_for_mask[None, :] < K - ki * BLOCK_SIZE_K, other=0.0
            )
            b = tl.load(
                b_ptrs, mask=offs_k_for_mask[:, None] < K - ki * BLOCK_SIZE_K, other=0.0
            )
            accumulator = tl.dot(a, b, accumulator)

        tile_id_c += NUM_SMS
        pid_m, pid_n = _compute_pid(
            tile_id_c, num_pid_in_group, num_pid_m, GROUP_SIZE_M, NUM_SMS
        )
        offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
        c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
        if c_ptr.dtype.element_ty == tl.float8e4nv:
            c = accumulator.to(tl.float8e4nv)
        else:
            c = accumulator.to(tl.float16)
        tl.store(c_ptrs, c, mask=c_mask)


def matmul_persistent(a, b):
    # Check constraints.
    assert a.shape[1] == b.shape[0], "Incompatible dimensions"
    assert a.dtype == b.dtype, "Incompatible dtypes"
    NUM_SMS = torch.cuda.get_device_properties("cuda").multi_processor_count
    M, K = a.shape
    K, N = b.shape
    dtype = a.dtype
    # Allocates output.
    c = torch.empty((M, N), device=a.device, dtype=dtype)
    # 1D launch kernel where each block gets its own program.
    grid = lambda META: (
        min(
            NUM_SMS,
            triton.cdiv(M, META["BLOCK_SIZE_M"]) * triton.cdiv(N, META["BLOCK_SIZE_N"]),
        ),
    )
    matmul_kernel_persistent[grid](
        a,
        b,
        c,  #
        M,
        N,
        K,  #
        a.stride(0),
        a.stride(1),  #
        b.stride(0),
        b.stride(1),  #
        c.stride(0),
        c.stride(1),  #
        NUM_SMS=NUM_SMS,  #
    )
    return c


# %%
# Unit Test
# ---------
#
# The tutorial's block shapes (its autotune configs' 128 x 128 and 128 x 256,
# BLOCK_SIZE_K 64 and 128) and 64 x 64; aligned shapes, M/N boundary tiles, a
# K tail, `validate`'s 32 x 32 x 32 (every dim shorter than a block); tile
# counts not a multiple of NUM_SMS, and one tile a program; f16 and bf16; B
# transposed (the tutorial's) or row-major.

CONFIGS = {
    "128x256x64": dict(BLOCK_SIZE_M=128, BLOCK_SIZE_N=256, BLOCK_SIZE_K=64),
    "128x128x128": dict(BLOCK_SIZE_M=128, BLOCK_SIZE_N=128, BLOCK_SIZE_K=128),
    "64x64x64": dict(BLOCK_SIZE_M=64, BLOCK_SIZE_N=64, BLOCK_SIZE_K=64),
}

# (kernel, M, N, K, dtype, B transposed, config, NUM_SMS for the persistent)
CASES = [
    ("naive", 512, 512, 512, torch.float16, True, "128x256x64", None),
    ("persistent", 512, 512, 512, torch.float16, True, "128x256x64", 4),
    ("naive", 32, 32, 32, torch.float16, True, "128x256x64", None),
    ("persistent", 32, 32, 32, torch.float16, True, "128x256x64", 4),
    ("naive", 300, 200, 228, torch.bfloat16, True, "128x128x128", None),
    ("persistent", 300, 200, 228, torch.bfloat16, True, "128x128x128", 3),
    ("persistent", 300, 48, 100, torch.float16, False, "64x64x64", 4),
    ("persistent", 512, 512, 164, torch.bfloat16, True, "64x64x64", 16),
]


def err_bound(x, dim):
    """Per-element error of `x` read as bfp16 along `dim`, after bf16."""
    xa = x.abs()
    n = xa.shape[dim]
    pad = [0, 0] * xa.dim()
    pad[2 * (xa.dim() - 1 - dim) + 1] = -n % 8
    blocks = torch.nn.functional.pad(xa, pad).unflatten(dim, (-1, 8))
    top = blocks.amax(dim + 1, keepdim=True).expand(*blocks.shape)
    return top.flatten(dim, dim + 1).narrow(dim, 0, n) * 2.0**-7 + xa * 2.0**-9


def run(kernel, M, N, K, dtype, transposed, config, num_sms):
    """How many elements of the NPU's result fall outside the bound."""
    g = torch.Generator().manual_seed(0)
    a = (torch.rand((M, K), generator=g) - 0.5).to(dtype)
    b = (torch.rand((K, N), generator=g) - 0.5).to(dtype)
    if transposed:
        b = b.T.contiguous().T
    c = torch.full((M, N), float("nan"), dtype=dtype)
    tiles = triton.cdiv(M, CONFIGS[config]["BLOCK_SIZE_M"]) * triton.cdiv(
        N, CONFIGS[config]["BLOCK_SIZE_N"]
    )
    args = (a, b, c, M, N, K, *a.stride(), *b.stride(), *c.stride())
    meta = dict(**CONFIGS[config], GROUP_SIZE_M=8, num_stages=3, num_warps=4)
    if kernel == "naive":
        matmul_kernel.fn[(tiles,)](*args, **meta)
    else:
        grid = (min(num_sms, tiles),)
        matmul_kernel_persistent.fn[grid](*args, NUM_SMS=num_sms, **meta)
    ad, bd = a.double(), b.double()
    ea, eb = err_bound(ad, 1), err_bound(bd, 0)
    ref = ad @ bd
    tol = ad.abs() @ eb + ea @ bd.abs() + ea @ eb + (ad.abs() @ bd.abs()) * K * 2.0**-24
    # (the f16 result, then the output's type)
    out = 2.0**-11 + (2.0**-8 if dtype == torch.bfloat16 else 0.0)
    tol = tol + ref.abs() * out + 2.0**-25
    return int(((c.double() - ref).abs() > tol).sum()) + int(c.isnan().sum())


if __name__ == "__main__":
    failed = 0
    for case in CASES:
        kernel, M, N, K, dtype, transposed, config, num_sms = case
        bad = run(*case)
        name = (
            f"{kernel} {M}x{N}x{K} {str(dtype)[6:]} {config}"
            f" B{'^T' if transposed else ''}"
            + (f" NUM_SMS={num_sms}" if num_sms else "")
        )
        print(f"{'✅' if bad == 0 else '❌'} {name}: {bad} outside the bound")
        failed += bad != 0
    if failed:
        print(f"{failed} case(s) failed")
        sys.exit(1)
    print("PASS!")
