# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""Checks for the zero-config route's integration in the NPU backend.

- which kernels the driver hands to the route: no transform script, no matmul
  schedule derived from the IR, the route enabled, npu2;
- the launcher rebuilds the kernel's call from the launch's arguments, and
  reports the launch's time when the autotuner asks for it;
- tensors sharing memory are found, so that such launches stay on the CPU;
- the transform ops around a schedule run only inside the route's scope, and
  mark the kernel's memref arguments `llvm.noalias` only there;
- NPUOptions accepts AMD GPU tuning options;
- the device cache key follows the toolchain.

Needs no NPU.
"""

import os
import sys
import tempfile

import torch

failures = []


def check(ok, what):
    print(f"  {'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        failures.append(what)


def check_applies():
    from triton.backends.amd_triton_npu import driver
    from triton.backends.amd_triton_npu.config import config_context

    print("driver decision:")
    applies = driver._zero_config_applies
    with config_context(target="npu2"):
        check(applies(None, None), "no script, no matmul schedule, npu2: route")
        check(not applies("t.mlir", None), "a transform script: not the route")
        check(not applies(None, {"m": 64}), "a derived matmul schedule: not the route")
        with config_context(zero_config=False):
            check(not applies(None, None), "zero_config disabled: not the route")
    with config_context(target="npu1"):
        check(not applies(None, None), "npu1: not the route")


def check_launcher():
    import triton
    import triton.language as tl
    from triton.backends.amd_triton_npu import driver
    from triton.backends.amd_triton_npu.zero_config import Launcher, route

    print("launcher:")

    @triton.jit
    def k(X, Y, n, BLOCK: tl.constexpr):
        pass

    class Src:
        fn = k

    calls = []
    real = route.launch
    route.launch = lambda fn, grid, args, kwargs: calls.append((fn, grid, args, kwargs))
    cwd = os.getcwd()
    try:
        x, y = torch.zeros(4), torch.zeros(4)
        Launcher(Src())(3, 1, 1, (x, y, 4, 32))
        fn, grid, args, kwargs = calls[0]
        check(fn is k and grid == (3, 1, 1), "launches the kernel on the grid")
        check(
            args == () and list(kwargs) == ["X", "Y", "n", "BLOCK"],
            "the arguments by name, constexprs included",
        )
        check(kwargs["X"] is x and kwargs["BLOCK"] == 32, "the values passed through")
        with tempfile.TemporaryDirectory() as d:
            os.chdir(d)
            driver.autotune_time = True
            Launcher(Src())(1, 1, 1, (x, y, 4, 32))
            ok = os.path.exists("data.txt") and float(open("data.txt").read()) >= 0
            check(ok, "reports the launch's time in data.txt for the autotuner")
    finally:
        driver.autotune_time = False
        os.chdir(cwd)
        route.launch = real


def check_overlap():
    from triton.backends.amd_triton_npu.zero_config.route import _overlap

    print("overlap:")
    a, b = torch.zeros(64), torch.zeros(64)
    check(_overlap((a, b, 3), {}) is None, "separate tensors do not overlap")
    check(_overlap((a,), {"y": a}) is not None, "a tensor passed twice overlaps")
    check(_overlap((a[:40], a[30:]), {}) is not None, "overlapping views overlap")
    check(
        _overlap((a[:32], a[32:]), {}) is not None,
        "two slices of one storage count as overlapping (pointer arithmetic may "
        "leave a view)",
    )
    check(_overlap((torch.zeros(0), a), {}) is None, "an empty tensor is ignored")


PAYLOAD = """
module {
  func.func @k(%arg0: memref<*xf32>, %arg1: memref<*xf32>, %arg2: i32) {
    return
  }
}
"""

MARKED = """
module attributes {transform.with_named_sequence} {
  transform.named_sequence @sl_forward_read_views() {
    transform.yield
  }
  transform.named_sequence @__transform_main(%arg0: !transform.any_op {transform.readonly}) {
    transform.yield
  }
}
"""


def check_fixups():
    import air.ir as ir
    from triton.backends.amd_triton_npu import driver
    from triton.backends.amd_triton_npu.zero_config import fixups

    print("fixups:")
    fixups.install()
    with ir.Context(), ir.Location.unknown():
        m = ir.Module.parse(PAYLOAD)
        driver.run_transform(ir.Module.parse(MARKED), m)
        check("llvm.noalias" not in str(m), "outside the scope the schedule runs alone")
        with fixups.scope():
            driver.run_transform(ir.Module.parse(MARKED), m)
        text = str(m)
        check(
            text.count("llvm.noalias") == 2, "inside, the memref arguments are noalias"
        )
        check("%arg2: i32 {llvm.noalias" not in text, "and only the memref ones")


def check_options():
    from triton.backends.amd_triton_npu.compiler import NPUBackend
    from triton.backends.compiler import GPUTarget

    print("options:")
    opts = NPUBackend(GPUTarget("npu", "npu2", 0)).parse_options(
        {"matrix_instr_nonkdim": 16, "waves_per_eu": 2, "kpack": 2, "num_warps": 4}
    )
    check(
        opts.matrix_instr_nonkdim == 16 and opts.waves_per_eu == 2 and opts.kpack == 2,
        "AMD GPU tuning options are accepted",
    )


def check_build_key():
    from triton.backends.amd_triton_npu.zero_config import toolchain

    print("build key:")
    toolchain.build_key.cache_clear()
    k1 = toolchain.build_key()
    check(len(k1) == 16 and k1 == toolchain.build_key(), "a stable 16-digit key")
    saved = os.environ.get("MLIR_AIR_INSTALL_DIR")
    os.environ["MLIR_AIR_INSTALL_DIR"] = "/elsewhere"
    try:
        toolchain.build_key.cache_clear()
        check(toolchain.build_key() != k1, "another mlir-air install gives another key")
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "bin"))
            tool = os.path.join(d, "bin", "air-opt")
            open(tool, "w").write("a")
            os.utime(tool, ns=(1, 1))
            os.environ["MLIR_AIR_INSTALL_DIR"] = d
            toolchain.build_key.cache_clear()
            k2 = toolchain.build_key()
            open(tool, "w").write("ab")
            toolchain.build_key.cache_clear()
            check(
                toolchain.build_key() != k2,
                "an air-opt rebuilt in place gives another key",
            )
    finally:
        if saved is None:
            os.environ.pop("MLIR_AIR_INSTALL_DIR")
        else:
            os.environ["MLIR_AIR_INSTALL_DIR"] = saved
        toolchain.build_key.cache_clear()


def main():
    check_applies()
    check_launcher()
    check_overlap()
    check_fixups()
    check_options()
    check_build_key()
    if failures:
        print(f"{len(failures)} check(s) failed")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
