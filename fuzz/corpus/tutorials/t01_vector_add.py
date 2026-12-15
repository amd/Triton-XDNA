# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""Tutorial 01: vector addition. Host side is the tutorial's add()."""

import torch
import triton

from ...case import Case, Tol, register
from . import _upstream_01 as up

# The tutorial expects an exact match ("The maximum difference between torch
# and triton is 0.0"): one rounding of the same two operands.
EXACT = Tol(0.0, 0.0)


def _case(n, dtype):
    def make_inputs(g):
        x = torch.rand(n, generator=g).to(dtype)
        y = torch.rand(n, generator=g).to(dtype)
        return {"x": x, "y": y, "output": torch.empty_like(x)}

    def launch(t):
        n_elements = t["output"].numel()
        grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
        up.add_kernel[grid](t["x"], t["y"], t["output"], n_elements, BLOCK_SIZE=1024)

    def reference(t):
        return {"output": t["x"] + t["y"]}

    dt = str(dtype).replace("torch.", "")
    return Case(
        id=f"tutorials/01-vector-add[n={n},{dt}]",
        make_inputs=make_inputs,
        launch=launch,
        reference=reference,
        outputs=("output",),
        tol={"output": EXACT},
        tags=("tutorial", "elementwise", "mask"),
    )


# 98432 is the tutorial's unit-test size; 2**12..2**24 sample its benchmark
# sweep; the rest are small or not a multiple of BLOCK_SIZE.
SIZES = [98432, 4096, 2**16, 2**20, 2**24, 1, 7, 1000, 1024, 65537]
CASES = register(
    [_case(n, torch.float32) for n in SIZES]
    + [_case(n, dt) for dt in (torch.float16, torch.bfloat16) for n in (98432, 4096)]
)
