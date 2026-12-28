# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""Checks for what tutorial 09's persistent matmul takes on its way to the
cores (amd_triton_npu/backend/driver.py and compiler.py), each on a small
fixture:

- a program's loop over its tiles (from its id, by the number of programs)
  runs from 0 by 1, its index computed from the iteration, when every
  program runs as many iterations; not when they differ;
- an integer that loop carries and adds a step to each iteration is
  computed from the iteration instead, and the loop carries nothing;
- a loop running loops that accumulate a product goes on the cores (a
  persistent program); a K loop alone (one tile a program) does not;
- a kernel clamping a block's rows with tl.where(offs < M, offs, 0) is lowered
  again for a launch keeping every program's rows below M, its loads then
  blocks; for a launch where they pass M it is not.

Needs no NPU.
"""

import os
import sys

os.environ.setdefault("AMD_TRITON_NPU_TARGET", "npu2")

import triton.backends.amd_triton_npu.driver as drv  # noqa: E402
from triton.backends.amd_triton_npu.codegen import _kernel_func  # noqa: E402
from air.ir import Context, Module  # noqa: E402
import air.passmanager  # noqa: E402

failures = []


def check(ok, what):
    print(f"  {'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        failures.append(what)


# One program's loop over its tiles: tile_id from the program's id to 16 by
# the 4 programs, and a second count of them carried (tile_id_c in the
# tutorial), stored where tile_id is.
TILES = """
func.func @k(%buf: memref<64xi32>, %nx: i32, %ny: i32, %nz: i32,
             %px: i32, %py: i32, %pz: i32) {{
  %c4 = arith.constant 4 : i32
  %c3 = arith.constant 3 : i32
  %ub = arith.constant {ub} : i32
  %p = arith.minui %px, %c3 : i32
  %start = arith.subi %p, %c4 : i32
  %r = scf.for %t = %p to %ub step %c4 iter_args(%tc = %start) -> (i32) : i32 {{
    %next = arith.addi %tc, %c4 : i32
    %i = arith.index_cast %t : i32 to index
    memref.store %next, %buf[%i] : memref<64xi32>
    scf.yield %next : i32
  }}
  return
}}
"""


def uniform(ub):
    """TILES with its loop's bound `ub`, after _uniform_program_loops over 4
    programs: (whether it applied, the module's text after canonicalize)."""
    with Context() as ctx:
        m = Module.parse(TILES.format(ub=ub))
        ok = drv._uniform_program_loops(_kernel_func(m), (4, 1, 1), {})
        air.passmanager.PassManager.parse(
            "builtin.module(canonicalize,cse)", context=ctx
        ).run(m.operation)
        m.operation.verify()
        return ok, str(m)


def trips(text):
    """The upper bound of the loop of `text` when it runs from 0 by 1."""
    import re

    loop = re.search(r"scf\.for %\S+ = %c0_i32 to %c(\d+)_i32 step %c1_i32", text)
    return int(loop.group(1)) if loop else None


print("A program's loop over its tiles:")
ok, text = uniform(16)
check(ok, "every program runs 4 iterations: normalized")
check(trips(text) == 4, "the loop runs from 0 to 4 by 1")
check("iter_args" not in text, "the carried tile count is computed, not carried")
# tile_id = min(pid, 3) + k * 4; the carried count after k iterations is
# start + (k + 1) * 4 = min(pid, 3) + k * 4 as well: one value stored.
check(
    text.count("arith.muli") == 1 and "memref.store" in text,
    "the store's value and index are the same computed tile id",
)
ok, text = uniform(18)
check(not ok, "programs running 5 and 4 iterations: left alone")

PRODUCT_LOOP = """
func.func @k(%a: tensor<8x8xf32>, %b: tensor<8x8xf32>, %n: i32) -> {res} {{
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %z = arith.constant 0.0 : f32
  %e = tensor.empty() : tensor<8x8xf32>
  %f = linalg.fill ins(%z : f32) outs(%e : tensor<8x8xf32>) -> tensor<8x8xf32>
  {body}
}}
"""
K_LOOP = """%k = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %f) -> (tensor<8x8xf32>) : i32 {
      %m = linalg.matmul ins(%a, %b : tensor<8x8xf32>, tensor<8x8xf32>)
          outs(%acc : tensor<8x8xf32>) -> tensor<8x8xf32>
      scf.yield %m : tensor<8x8xf32>
    }"""


def over_products(body, res):
    with Context():
        m = Module.parse(PRODUCT_LOOP.format(body=body, res=res))
        f = _kernel_func(m)
        loops = [
            o.operation
            for o in f.regions[0].blocks[0].operations
            if o.operation.name == "scf.for"
        ]
        return drv._loops_over_products(loops)


print("Programs whose loops accumulate products:")
persistent = (
    "%t = scf.for %j = %c0 to %n step %c1 iter_args(%x = %c0) -> (i32) : i32 {"
    + K_LOOP
    + """
    %y = arith.addi %x, %c1 : i32
    scf.yield %y : i32
  }
  return %t : i32"""
)
check(over_products(persistent, "i32"), "a loop over tiles, each a K loop: on cores")
naive = K_LOOP + "\n  return %k : tensor<8x8xf32>"
check(
    not over_products(naive, "tensor<8x8xf32>"),
    "a K loop alone: left to the matmul schedule",
)


def relowered(M):
    """Whether a kernel clamping its rows to M is lowered again with fewer
    gathers for a launch of 4 programs of 64 rows."""
    import triton
    import triton.language as tl
    from triton.backends.amd_triton_npu.compiler import count_gathers

    @triton.jit
    def clamp_rows(x_ptr, y_ptr, M, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        offs = tl.where(offs < M, offs, 0)
        cols = tl.arange(0, 16)
        ptrs = offs[:, None] * 16 + cols[None, :]
        tl.store(y_ptr + ptrs, tl.load(x_ptr + ptrs))

    src = triton.compiler.ASTSource(
        fn=clamp_rows,
        signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "M": "i32", "BLOCK": "constexpr"},
        constexprs={"BLOCK": 64},
    )
    target = triton.runtime.driver.active.get_current_target()
    k = triton.compile(src, target=target)
    ttir, asm = k.asm["ttir"], k.asm["ttsharedir"]
    before = count_gathers(asm)
    text = drv.relower(ttir, asm, {2: M}, (4, 1, 1), False)
    return before, None if text is None else count_gathers(text)


print("A kernel clamping its rows, lowered again for a launch:")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "examples"))
import benchmark  # noqa: E402

benchmark.select_npu_backend()
before, after = relowered(256)
check(before > 0, f"lowered for any M, its loads are gathers ({before})")
check(after == 0, "M 256 over 4 programs of 64 rows: blocks")
_, after = relowered(200)
check(after is None, "M 200: the last program's rows pass M, not lowered again")

if failures:
    print(f"{len(failures)} check(s) failed")
    sys.exit(1)
print("PASS!")
