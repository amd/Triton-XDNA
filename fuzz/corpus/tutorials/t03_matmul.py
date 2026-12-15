# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""Tutorial 03: matrix multiplication. Host side is the tutorial's matmul().

Two kinds of case:

* fixed: the un-autotuned kernel (matmul_kernel.fn) with one of the configs
  the tutorial's get_autotune_config() hands a non-CUDA backend, so a compile
  failure points at one block shape rather than at the autotuner;
* autotune: matmul_kernel exactly as the tutorial calls it, autotuner and all.
"""

import torch
import triton

from ...case import Case, Tol, register
from ...npu_precision import matmul_reference
from . import _upstream_03 as up

# The tutorial's check: torch.allclose(triton, torch, atol=1e-2, rtol=0).
TOL = Tol(1e-2, 0.0)

# The non-CUDA configs from get_hip_autotune_config(), without the
# AMD-GPU-only matrix_instr_nonkdim (the autotune case keeps it).
FIXED_CONFIGS = {
    "32x32x64": dict(BLOCK_SIZE_M=32, BLOCK_SIZE_N=32, BLOCK_SIZE_K=64, GROUP_SIZE_M=6),
    "64x64x64": dict(BLOCK_SIZE_M=64, BLOCK_SIZE_N=64, BLOCK_SIZE_K=64, GROUP_SIZE_M=6),
    "128x128x64": dict(
        BLOCK_SIZE_M=128, BLOCK_SIZE_N=128, BLOCK_SIZE_K=64, GROUP_SIZE_M=4
    ),
    "256x256x64": dict(
        BLOCK_SIZE_M=256, BLOCK_SIZE_N=256, BLOCK_SIZE_K=64, GROUP_SIZE_M=6
    ),
}


def _case(M, N, K, dtype, activation, config):
    def make_inputs(g):
        # The tutorial's unit test: uniform in [-0.5, 0.5).
        a = (torch.rand((M, K), generator=g) - 0.5).to(dtype)
        b = (torch.rand((K, N), generator=g) - 0.5).to(dtype)
        c = torch.empty((M, N), dtype=torch.float16)
        return {"a": a, "b": b, "c": c}

    def launch(t):
        a, b, c = t["a"], t["b"], t["c"]
        grid = lambda META: (
            triton.cdiv(M, META["BLOCK_SIZE_M"]) * triton.cdiv(N, META["BLOCK_SIZE_N"]),
        )
        args = (a, b, c, M, N, K)
        args += (a.stride(0), a.stride(1), b.stride(0), b.stride(1))
        args += (c.stride(0), c.stride(1))
        if config == "autotune":
            up.matmul_kernel[grid](*args, ACTIVATION=activation)
        else:
            up.matmul_kernel.fn[grid](
                *args,
                **FIXED_CONFIGS[config],
                ACTIVATION=activation,
                num_warps=8,
                num_stages=2,
            )

    def reference(t):
        acc = t["a"].float() @ t["b"].float()
        if activation == "leaky_relu":
            acc = torch.where(acc >= 0, acc, 0.01 * acc)
        return {"c": acc.to(torch.float16)}

    def npu_reference(t):
        # the NPU's precision: the operands as bfp16,
        # the f32 accumulator out, then the kernel's epilogue (the activation
        # in f32, on the host) and its cast to fp16
        if not activation:
            ref, tol = matmul_reference(t["a"], t["b"], (torch.float32, torch.float16))
            return {"c": (ref, tol)}
        ref, tol = matmul_reference(t["a"], t["b"], (torch.float32,))
        ref, tol = ref.double(), tol.double()
        # leaky_relu: 0.01 x below 0; near 0 either branch is in reach
        y = torch.where(ref >= 0, ref, 0.01 * ref)
        tol = torch.where(ref.abs() <= tol, tol, torch.where(ref >= 0, tol, 0.01 * tol))
        # its f32 product, then the f16 cast: half an ulp of each
        tol = tol + y.abs() * (2.0**-24 + 2.0**-11) + 2.0**-25
        return {"c": (y.to(torch.float16), tol)}

    dt = str(dtype).replace("torch.", "")
    act = f",{activation}" if activation else ""
    return Case(
        id=f"tutorials/03-matmul[{M}x{N}x{K},{dt},{config}{act}]",
        make_inputs=make_inputs,
        launch=launch,
        reference=reference,
        outputs=("c",),
        tol={"c": TOL},
        npu_reference=npu_reference,
        # Autotuning on triton-cpu compiles and times every config; the
        # fixed cases already cover each config there.
        cpu_oracle=config != "autotune",
        timeout_s=3600 if config == "autotune" else 900,
        tags=("tutorial", "matmul", "mask", "k-loop")
        + (("autotune",) if config == "autotune" else ()),
    )


F16, BF16 = torch.float16, torch.bfloat16
CASES = register(
    # The tutorial's unit test, with every config it would try.
    [_case(512, 512, 512, F16, "", cfg) for cfg in FIXED_CONFIGS]
    + [
        _case(512, 512, 512, F16, "leaky_relu", "64x64x64"),
        _case(512, 512, 512, BF16, "", "64x64x64"),
        # Benchmark sweep sizes (128 * i).
        _case(256, 256, 256, F16, "", "64x64x64"),
        _case(1024, 1024, 1024, F16, "", "128x128x64"),
        # Not multiples of the block: exercises the % M / % N wrap and the
        # K mask.
        _case(300, 200, 100, F16, "", "64x64x64"),
        _case(1, 512, 512, F16, "", "32x32x64"),
        _case(512, 512, 512, F16, "", "autotune"),
    ]
)
