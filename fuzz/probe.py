# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""A device health probe: the examples/autotune-matmul kernel at one config.

That example is one CI runs with no transform script, so it compiles with an
auto-generated schedule and is expected to pass on a working install.
fuzz.run launches it before the first case and after every hang. If it
fails, the NPU (or the install) is broken and later results would mean
nothing, so the run stops.
"""

import math

import torch
import triton
import triton.language as tl

from .case import Case, Tol, register

M = N = K = 256


@triton.jit
def _probe_matmul(
    A,
    B,
    C,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_cm: tl.constexpr,
    stride_cn: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_block = tl.load(A + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_block = tl.load(B + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn)
    c_block = tl.dot(a_block, b_block)
    tl.store(C + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn, c_block)


def _make_inputs(g):
    scale = 1.0 / math.sqrt(K)
    a = (torch.randn((M, K), generator=g) * scale).to(torch.bfloat16)
    b = (torch.randn((K, N), generator=g) * scale).to(torch.bfloat16)
    return {"a": a, "b": b, "c": torch.empty((M, N), dtype=torch.float32)}


def _launch(t):
    a, b, c = t["a"], t["b"], t["c"]
    _probe_matmul[(M // 128, N // 256)](
        a, b, c, M, N, K,
        a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
        BLOCK_SIZE_M=128, BLOCK_SIZE_N=256, BLOCK_SIZE_K=K,
    )  # fmt: skip


PROBE_ID = "probe/matmul-bf16-256"
register(
    [
        Case(
            id=PROBE_ID,
            make_inputs=_make_inputs,
            launch=_launch,
            reference=lambda t: {"c": t["a"].float() @ t["b"].float()},
            outputs=("c",),
            # examples/autotune-matmul's tolerance at K=256.
            tol={"c": Tol(1.5e-3 * math.sqrt(8192 / K), 1.6e-2)},
            cpu_oracle=False,
            timeout_s=300,
            tags=("probe",),
        )
    ]
)
