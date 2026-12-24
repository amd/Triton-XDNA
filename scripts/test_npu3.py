#!/usr/bin/env python3
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Checks for the npu3 (AIE4) target: how it is selected, which output formats
and runtimes it takes, and tutorial 01's vector add cross-compiled for it to an
ELF with AMD_TRITON_NPU_COMPILE_ONLY.

Needs the compiler toolchain (mlir-air, mlir-aie, Peano) but no NPU. Exits 77
when the backend is not installed.
"""

import os
import subprocess
import sys
import tempfile
import textwrap

failures = []


def check(ok, what):
    print(f"  {'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        failures.append(what)


def raises(fn, exc=Exception):
    try:
        fn()
    except exc:
        return True
    return False


def check_target(config):
    print("selecting the target:")
    cfg = config._NPUConfig()
    os.environ["AMD_TRITON_NPU_TARGET"] = "NPU3"
    try:
        check(cfg.target == "npu3", f"from the environment: {cfg.target}")
    finally:
        del os.environ["AMD_TRITON_NPU_TARGET"]
    cfg.target = "npu3"
    check(cfg.target == "npu3", "set in Python")
    check(
        raises(lambda: setattr(cfg, "target", "npu4"), ValueError),
        "an unknown target is refused",
    )


def check_output_format(driver):
    from triton.backends.amd_triton_npu.config import npu_config

    print("output format and runtime:")
    cases = [
        ("npu1", "xrt", None, "xclbin"),
        ("npu2", "xrt", None, "elf"),
        ("npu3", "xrt", None, "elf"),
        ("npu3", "xrt", "elf", "elf"),
        ("npu3", "xrt", "xclbin", RuntimeError),
        ("npu3", "xrt", "pdi", RuntimeError),
        ("npu3", "hsa", None, RuntimeError),
        ("npu3", "hsa", "elf", RuntimeError),
    ]
    try:
        for target, runtime, configured, expected in cases:
            npu_config.target = target
            npu_config.output_format = configured
            what = f"{target}, {runtime}, output_format={configured}"
            if expected is RuntimeError:
                check(
                    raises(lambda: driver._get_output_format(runtime), RuntimeError),
                    f"{what}: refused",
                )
            else:
                got = driver._get_output_format(runtime)
                check(got == expected, f"{what}: {got}")
    finally:
        npu_config.reset()


# Tutorial 01's kernel, compiled for npu3 without dispatching it.
VADD = textwrap.dedent("""
    import sys
    import torch
    import triton
    import triton.language as tl
    from triton.backends.amd_triton_npu.driver import NPUDriver

    @triton.jit
    def add_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
        pid = tl.program_id(axis=0)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask)
        y = tl.load(y_ptr + offsets, mask=mask)
        tl.store(output_ptr + offsets, x + y, mask=mask)

    triton.runtime.driver.set_active(NPUDriver())
    dtype = getattr(torch, sys.argv[1])
    n = 4096
    x = torch.rand(n, dtype=dtype)
    y = torch.rand(n, dtype=dtype)
    out = torch.empty(n, dtype=dtype)
    add_kernel[(triton.cdiv(n, 1024),)](x, y, out, n, BLOCK_SIZE=1024)
    """)


def check_compile():
    print("tutorial 01 compiled for npu3:")
    for dtype in ("bfloat16", "float32"):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "vadd.py")
            with open(src, "w") as f:
                f.write(VADD)
            env = dict(
                os.environ,
                AMD_TRITON_NPU_TARGET="npu3",
                AMD_TRITON_NPU_COMPILE_ONLY="1",
                TRITON_CACHE_DIR=os.path.join(tmp, "cache"),
            )
            env.pop("AIR_TRANSFORM_TILING_SCRIPT", None)
            r = subprocess.run(
                [sys.executable, src, dtype],
                cwd=tmp,
                env=env,
                capture_output=True,
                text=True,
            )
            elfs = [
                os.path.join(d, f)
                for d, _, files in os.walk(os.path.join(tmp, "cache"))
                for f in files
                if f == "aie.elf"
            ]
            check(r.returncode == 0 and len(elfs) == 1, f"{dtype}: one aie.elf")
            if r.returncode != 0:
                print(r.stderr[-3000:])
            if elfs:
                with open(elfs[0], "rb") as f:
                    head = f.read(20)
                check(head[:4] == b"\x7fELF", f"{dtype}: an ELF file")


def check_stack_size(driver):
    print("core stack size:")
    from triton.backends.amd_triton_npu.config import npu_config

    try:
        check(driver._core_stack_size("npu3") == 8192, "npu3, unset: 8192")
        check(driver._core_stack_size("npu2") == 2048, "npu2, unset: 2048")
        npu_config.core_stack_size = 4096
        check(driver._core_stack_size("npu3") == 4096, "npu3, set: kept")
    finally:
        npu_config.reset()


def main():
    try:
        from triton.backends.amd_triton_npu import config, driver
    except ImportError as e:
        print(f"skipped: {e}")
        return 77
    check_target(config)
    check_output_format(driver)
    check_stack_size(driver)
    check_compile()
    if failures:
        print(f"{len(failures)} check(s) failed")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
