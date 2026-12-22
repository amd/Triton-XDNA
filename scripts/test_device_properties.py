#!/usr/bin/env python3
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Checks for the device properties the NPU driver reports in a GPU's terms
(amd_triton_npu/backend/driver.py, NPUUtils), as mlir-air's compute model maps
them: one multiprocessor (the NPU holds one program at a time), the array's
compute cores as its registers, warps of one thread, the array's L2 as its
shared memory, and a compiled kernel using a core per warp and all of the L2.
Tutorial 02 (fused softmax) sizes its grid from these: it must get one
program, whatever its num_warps.

Needs no NPU: each target is checked in a process of its own, set with
AMD_TRITON_NPU_TARGET. Exits 77 when the NPU backend is not installed.
"""

import os
import sys

failures = []


def check(ok, what):
    print(f"  {'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        failures.append(what)


# (target, compute cores, L2 bytes): 4 and 8 columns of 4 cores and a
# 512 KiB memory tile.
TARGETS = [("npu1", 16, 4 * 2**19), ("npu2", 32, 8 * 2**19)]


def check_target(target, cores, l2):
    import torch
    import triton
    import triton.language as tl

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "examples"))
    import benchmark

    benchmark.select_npu_backend()

    @triton.jit
    def copy(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
        o = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        tl.store(y_ptr + o, tl.load(x_ptr + o, mask=o < n), mask=o < n)

    print(f"{target}:")
    active = triton.runtime.driver.active
    check(active.get_current_target().arch == target, "the target's arch")
    p = active.utils.get_device_properties(0)
    check(p["multiprocessor_count"] == 1, "one program at a time")
    check(p["max_num_regs"] == cores, f"{cores} cores: {p['max_num_regs']}")
    check(p["warpSize"] == 1, "warps of one thread")
    check(p["max_shared_mem"] == l2, f"{l2} bytes of L2: {p['max_shared_mem']}")

    x = torch.zeros(100)
    k = copy.warmup(x, x, 100, BLOCK=64, grid=(2,), num_warps=8)
    k._init_handles()
    check(k.n_regs == 1, f"a core per warp: n_regs {k.n_regs}")
    check(k.metadata.shared == l2, f"all of L2: shared {k.metadata.shared}")

    # Tutorial 02's grid: multiprocessors times the programs that fit.
    programs = []
    for num_warps in (1, 2, 4, 8, 16):
        occupancy = min(
            p["max_num_regs"] // (k.n_regs * p["warpSize"] * num_warps),
            p["max_shared_mem"] // k.metadata.shared,
        )
        programs.append(p["multiprocessor_count"] * occupancy)
    check(programs == [1] * 5, f"tutorial 02 launches one program: {programs}")


def main():
    import subprocess
    import tempfile

    try:
        import triton.backends.amd_triton_npu  # noqa: F401
    except ImportError as e:
        print(f"skipped: {e}")
        return 77
    if len(sys.argv) > 1:
        target = sys.argv[1]
        cores, l2 = next((c, m) for t, c, m in TARGETS if t == target)
        check_target(target, cores, l2)
        return 1 if failures else 0
    # A process per target: the target is read from the environment once, and
    # what was compiled for it is cached under it.
    rc = 0
    for target, _, _ in TARGETS:
        with tempfile.TemporaryDirectory() as cache:
            env = dict(os.environ, AMD_TRITON_NPU_TARGET=target, TRITON_CACHE_DIR=cache)
            rc |= subprocess.call([sys.executable, __file__, target], env=env)
    print("all checks passed" if rc == 0 else "checks failed")
    return 1 if rc else 0


if __name__ == "__main__":
    sys.exit(main())
