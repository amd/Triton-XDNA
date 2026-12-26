# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""Checks for tl.extra.libdevice on the NPU and the vector math the cores have
no form of:

- the backend maps tl.extra.libdevice to tl.extra.npu.libdevice, and each of
  its functions is one triton-shared lowers to the math dialect: tutorial
  07's libdevice.asin compiles to a math.asin;
- math of _POLYNOMIAL_MATH on vectors (asin, log) is expanded as a polynomial
  in f32 vector arithmetic, its fused multiply-adds as vector.fma, and the
  module marked for bf16 emulation; a kernel with none (an exp in bf16) is
  left as it is, unmarked.

Needs no NPU (the target is npu2).
"""

import os
import sys

os.environ.setdefault("AMD_TRITON_NPU_TARGET", "npu2")

import torch  # noqa: E402
import triton  # noqa: E402
import triton.backends.amd_triton_npu.driver as drv  # noqa: E402
from air.ir import Context, Module  # noqa: E402
from triton.backends.amd_triton_npu.compiler import NPUBackend  # noqa: E402

failures = []


def check(ok, what):
    print(f"  {'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        failures.append(what)


sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "examples"))
sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "..", "examples", "tutorials")
)
import importlib  # noqa: E402

# (selects the NPU's driver)
tut = importlib.import_module("07-extern-functions")

print("libdevice:")
target = triton.runtime.driver.active.get_current_target()
mod = NPUBackend(target).get_module_map()["triton.language.extra.libdevice"]
check(mod.__name__ == "triton.language.extra.npu.libdevice", mod.__name__)

x = torch.zeros(1024)
k = tut.asin_kernel.warmup(x, x, 1024, BLOCK_SIZE=1024, grid=(1,))
ir = k.asm["ttsharedir"]
ir = ir if isinstance(ir, str) else ir.decode()
check("math.asin" in ir, "tutorial 07's libdevice.asin is a math.asin")

VECTOR_MATH = """
func.func @f(%x: vector<16xf32>, %y: vector<16xbf16>)
    -> (vector<16xf32>, vector<16xbf16>) {
  %a = OP %x : vector<16xf32>
  %e = math.exp %y : vector<16xbf16>
  return %a, %e : vector<16xf32>, vector<16xbf16>
}
"""


def expanded(op):
    """VECTOR_MATH with `op` after _expand_vector_math, and whether the
    module was marked for bf16 emulation."""
    with Context():
        m = Module.parse(VECTOR_MATH.replace("OP", op))
        drv._expand_vector_math(m)
        m.operation.verify()
        return str(m), drv._BF16_EMULATION in m.operation.attributes


print("vector math the cores have no form of:")
for op in ("math.asin", "math.log"):
    out, marked = expanded(op)
    check(op not in out, f"{op}: expanded")
    check("vector.fma" in out and "math.fma" not in out, f"{op}: its fmas vector.fma")
    check(marked, f"{op}: the module marked for bf16 emulation")
    check("math.exp" in out, f"{op}: the bf16 exp beside it left as it is")
out, marked = expanded("math.absf")
check(
    "math.absf" in out and "math.exp" in out and not marked,
    "a kernel with none: left as it is, unmarked",
)

if failures:
    print(f"{len(failures)} check(s) failed")
    sys.exit(1)
print("all checks passed")
