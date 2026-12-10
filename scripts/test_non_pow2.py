# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""Block shapes that are not powers of two: allowed for NPU kernels, rejected
elsewhere.

The power-of-two rule is a GPU layout assumption. NPUOptions.allow_non_pow2
lifts it per kernel (third_party/triton.patch): the frontend checks while
tracing, and the TTIR verifier through the module's tt.allow_non_pow2. Other
backends keep it, checked here on triton-cpu.

Needs an NPU (aie2p) for the NPU half.
"""

import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

from triton.backends.amd_triton_npu.config import set_config
from triton.backends.amd_triton_npu.driver import NPUDriver
from triton.backends.amd_triton_npu.driver_scope import driver_scope

TRANSFORM = (
    Path(__file__).resolve().parent.parent / "examples/vec-add/transform_aie2p.mlir"
)

# 3 * 512: not a power of two.
N, B = 6144, 1536

failures = []


def check(ok, what):
    print(f"  {'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        failures.append(what)


@triton.jit
def add(X, Y, Z, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    tl.store(Z + i, tl.load(X + i) + tl.load(Y + i))


def main():
    x = (torch.arange(N) % 64).to(torch.bfloat16)
    y = torch.ones(N, dtype=torch.bfloat16)

    triton.runtime.driver.set_active(NPUDriver())
    set_config(transform_tiling_script=str(TRANSFORM))
    z = torch.empty_like(x)
    add[(N // B,)](x, y, z, B=B)
    check(torch.equal(z, x + y), f"NPU: a block of {B} elements")

    with driver_scope("cpu"):
        xf, yf, zf = x.float(), y.float(), torch.empty(N)
        try:
            add[(N // B,)](xf, yf, zf, B=B)
            check(False, "triton-cpu: rejects a block of {B} elements")
        except Exception as e:
            check(
                "power of 2" in str(e), f"triton-cpu: rejects it ({type(e).__name__})"
            )

    if failures:
        print(f"FAIL: {len(failures)} check(s)")
        return 1
    print("PASS: non-power-of-two blocks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
