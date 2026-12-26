# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""A kernel whose cores need more stack than the default is compiled again
with what aiecc measures they need.

aiecc measures each core's stack and fails a core whose stack_size is less
(``stack_size = N is insufficient: this core needs M bytes``). An unmodified
Triton kernel cannot say how much stack it needs, so ``_aircc_compile`` with
``fit_stack`` compiles once more with the largest M; a stack size set in
``npu_config`` is kept, and the compile fails as before. aircc is stubbed out,
so this needs no NPU and no mlir-air toolchain beyond the import.
"""

import subprocess
import sys

import triton.backends.amd_triton_npu.driver as drv
from triton.backends.amd_triton_npu.config import npu_config

failures = []


def check(ok, what):
    print(f"  {'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        failures.append(what)


NEEDS = (
    b"error: stack_size = 2048 is insufficient: this core needs 3776 bytes; "
    b"increase stack_size to 3776\n"
    b"error: stack_size = 2048 is insufficient: this core needs 4096 bytes; "
    b"increase stack_size to 4096\n"
)


def run(outputs, fit_stack):
    """`_aircc_compile` with aircc stubbed: each call fails with the next of
    `outputs` (None: succeeds). Returns the stack sizes aircc was given and
    whether the compile raised."""
    stacks = []

    def fake_run(cmd, env=None, quiet_failure=False):
        stacks.append(int(cmd[cmd.index("--stack-size") + 1]))
        out = outputs[len(stacks) - 1]
        if out is not None:
            raise subprocess.CalledProcessError(1, cmd, output=out)

    saved = drv._run_compile, drv._find_mlir_air_binary, drv.find_peano_root
    drv._run_compile = fake_run
    drv._find_mlir_air_binary = lambda name: "/bin/" + name
    drv.find_peano_root = lambda: "/peano"
    try:
        drv._aircc_compile(
            "/tmp/k.mlir",
            "xclbin",
            "npu2",
            "/tmp/air_project",
            stack_size=2048,
            fit_stack=fit_stack,
        )
        raised = False
    except subprocess.CalledProcessError:
        raised = True
    finally:
        drv._run_compile, drv._find_mlir_air_binary, drv.find_peano_root = saved
    return stacks, raised


print("stack fitted to aiecc's measurement:")
stacks, raised = run([NEEDS, None], fit_stack=True)
check(stacks == [2048, 4096] and not raised, f"2048, then the most needed: {stacks}")

print("a stack size that was set is kept:")
stacks, raised = run([NEEDS], fit_stack=False)
check(stacks == [2048] and raised, f"one compile, which fails: {stacks}")

print("another failure is not retried:")
stacks, raised = run([b"error: something else\n"], fit_stack=True)
check(stacks == [2048] and raised, f"one compile, which fails: {stacks}")

print("compiled once more only:")
stacks, raised = run([NEEDS, NEEDS], fit_stack=True)
check(stacks == [2048, 4096] and raised, f"two compiles, the second fails: {stacks}")

print("the default stack size is not 'set':")
npu_config.reset()
check(not npu_config.core_stack_size_is_set, "after reset")
npu_config.core_stack_size = 4096
check(npu_config.core_stack_size_is_set, "after core_stack_size = 4096")
npu_config.reset()

if failures:
    print(f"{len(failures)} check(s) failed")
    sys.exit(1)
print("all checks passed")
