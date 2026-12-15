# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""Tutorial 02: fused softmax. Host side is the tutorial's softmax().

The tutorial sizes the persistent grid from the GPU's register file and SM
count (kernel.n_regs, multiprocessor_count), which have no NPU meaning. The
cases instead launch either one program per row or a fixed small number of
persistent programs, so the persistent tl.range loop is exercised both with
one and with several iterations per program. num_stages follows the
tutorial's rule on the driver's reported max_shared_mem.
"""

import torch
import triton

from ...case import Case, Tol, register
from . import _upstream_02 as up

# The tutorial's check is torch.allclose with its defaults.
TOL = Tol(1e-8, 1e-5)


def _case(n_rows, n_cols, programs):
    def make_inputs(g):
        x = torch.randn(n_rows, n_cols, generator=g)
        return {"x": x, "y": torch.empty_like(x)}

    def launch(t):
        x, y = t["x"], t["y"]
        n_rows, n_cols = x.shape
        BLOCK_SIZE = triton.next_power_of_2(n_cols)
        num_warps = 8
        props = triton.runtime.driver.active.utils.get_device_properties(0)
        num_stages = 4 if props["max_shared_mem"] > 200000 else 2
        num_programs = n_rows if programs == "rows" else min(programs, n_rows)
        up.softmax_kernel[(num_programs, 1, 1)](
            y,
            x,
            x.stride(0),
            y.stride(0),
            n_rows,
            n_cols,
            BLOCK_SIZE,
            num_stages,
            num_warps=num_warps,
        )

    def reference(t):
        return {"y": torch.softmax(t["x"], axis=1)}

    return Case(
        id=f"tutorials/02-fused-softmax[{n_rows}x{n_cols},programs={programs}]",
        make_inputs=make_inputs,
        launch=launch,
        reference=reference,
        outputs=("y",),
        tol={"y": TOL},
        tags=("tutorial", "reduction", "mask", "persistent"),
    )


# 1823x781 is the tutorial's unit test; 4096 x {256, 1024, 4096, 12672} sample
# its benchmark sweep (128 * i columns); the rest are small or odd.
SHAPES = [(1823, 781), (4096, 256), (4096, 1024), (4096, 4096), (4096, 12672)]
SHAPES += [(1, 7), (37, 1000), (128, 128)]
CASES = register(
    [_case(m, n, "rows") for m, n in SHAPES]
    + [_case(m, n, 4) for m, n in [(1823, 781), (128, 128)]]
)
