# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""Checks for what tutorial 08's grouped GEMM takes on its way to the cores
(amd_triton_npu/backend/driver.py), each on a small fixture:

- a launch's integer tensors small enough are given to the kernel as
  tables; float, bool and larger ones are not;
- a kernel reading its groups' pointers from tables, lowered for a launch
  with the tables given, takes the memory they point to as arguments of its
  own: for each, the bytes any program reads or writes there, and whether
  one writes;
- a program computing a product in each of two K loops one after the other
  (a tile of each of two groups) goes on the cores, as a persistent
  program's loop over its tiles does; one K loop alone does not, nor do
  loops carrying other state besides (an attention's).

Needs no NPU.
"""

import os
import sys

os.environ.setdefault("AMD_TRITON_NPU_TARGET", "npu2")

import torch  # noqa: E402

import triton.backends.amd_triton_npu.driver as drv  # noqa: E402
from air.ir import Context, Module  # noqa: E402

failures = []


def check(ok, what):
    print(f"  {'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        failures.append(what)


print("A launch's tables:")
args = (
    torch.tensor([1, 2, 3], dtype=torch.int64),
    torch.zeros(4, dtype=torch.float32),
    torch.tensor([True, False]),
    torch.zeros(drv._MAX_TABLE + 1, dtype=torch.int32),
    torch.tensor([[7, 8], [9, 10]], dtype=torch.int32),
    5,
)
tables = drv._launch_tables(args, [0, 1, 2, 3, 4, 5])
check(tables.get(0) == [1, 2, 3], "an int64 tensor: a table")
check(tables.get(4) == [7, 8, 9, 10], "a 2-D int32 tensor: its elements in order")
check(
    not any(k in tables for k in (1, 2, 3, 5)),
    "a float, a bool, a too-large tensor and a scalar: not tables",
)
check(
    drv._tables_key({4: [7], 0: [1, 2]}) == drv._tables_key({0: [1, 2], 4: [7]}),
    "a table set's key does not depend on its order",
)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "examples"))
import benchmark  # noqa: E402

benchmark.select_npu_backend()

import triton  # noqa: E402
import triton.language as tl  # noqa: E402


@triton.jit
def copy_groups(src_ptrs, dst_ptrs, n_groups, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    for g in range(n_groups):
        src = tl.load(src_ptrs + g).to(tl.pointer_type(tl.float32))
        dst = tl.load(dst_ptrs + g).to(tl.pointer_type(tl.float32))
        tl.store(dst + offs, tl.load(src + offs))


print("Memory a kernel reaches through its tables:")
src = triton.compiler.ASTSource(
    fn=copy_groups,
    signature={
        "src_ptrs": "*i64",
        "dst_ptrs": "*i64",
        "n_groups": "i32",
        "BLOCK": "constexpr",
    },
    constexprs={"BLOCK": 16},
)
k = triton.compile(src, target=triton.runtime.driver.active.get_current_target())
# (two groups, over two programs of 16 elements: 128 bytes of each)
addresses = {0: [0x10000, 0x20000], 1: [0x30000, 0x40000]}
text = drv._lower_for_launch(k.asm["ttir"], {2: 2}, (2, 1, 1), False, tables=addresses)
check(text is not None and "npu.extern_buffers" in text, "lowered: extern buffers")
ext = drv._extern_args(text, (2, 1, 1), 3) if text else None
spans = {a: (lo, hi, w, size) for a, lo, hi, w, size in ext or []}
check(
    spans.get(0x10000) == (0, 127, False, 4)
    and spans.get(0x20000) == (0, 127, False, 4),
    f"the sources: bytes 0..127, read, f32 ({spans.get(0x10000)})",
)
check(
    spans.get(0x30000) == (0, 127, True, 4) and spans.get(0x40000) == (0, 127, True, 4),
    f"the destinations: bytes 0..127, written ({spans.get(0x30000)})",
)

print("Products a program computes one after another:")
K_LOOP = """
    %r{n} = scf.for %k{n} = %c0 to %c2 step %c1 iter_args(%acc = %z) -> (tensor<8x8xf32>) {{
      %m = linalg.matmul ins(%a, %b : tensor<8x8xbf16>, tensor<8x8xbf16>)
          outs(%acc : tensor<8x8xf32>) -> tensor<8x8xf32>
      scf.yield %m : tensor<8x8xf32>
    }}
"""
PROGRAM = """
func.func @k(%a: tensor<8x8xbf16>, %b: tensor<8x8xbf16>, %z: tensor<8x8xf32>) {{
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  {loops}
  return
}}
"""


def over_products(n):
    with Context():
        m = Module.parse(
            PROGRAM.format(loops="".join(K_LOOP.format(n=i) for i in range(n)))
        )
        func = m.body.operations[0]
        loops = [
            o.operation
            for o in func.regions[0].blocks[0].operations
            if o.operation.name == "scf.for"
        ]
        return drv._loops_over_products(loops)


check(over_products(2), "two K loops one after the other: on the cores")
check(not over_products(1), "one K loop: left to the matmul schedule")

# Two loops carrying a product and other state besides (an attention's
# blocks before the diagonal and on it, with row maxima): not such products.
STATEFUL = """
    %r{n}:2 = scf.for %k{n} = %c0 to %c2 step %c1 iter_args(%acc = %z, %mx = %z) -> (tensor<8x8xf32>, tensor<8x8xf32>) {{
      %m = linalg.matmul ins(%a, %b : tensor<8x8xbf16>, tensor<8x8xbf16>)
          outs(%acc : tensor<8x8xf32>) -> tensor<8x8xf32>
      %x = arith.maximumf %mx, %m : tensor<8x8xf32>
      scf.yield %m, %x : tensor<8x8xf32>, tensor<8x8xf32>
    }}
"""
with Context():
    m = Module.parse(
        PROGRAM.format(loops="".join(STATEFUL.format(n=i) for i in range(2)))
    )
    func = m.body.operations[0]
    loops = [
        o.operation
        for o in func.regions[0].blocks[0].operations
        if o.operation.name == "scf.for"
    ]
    check(
        not drv._loops_over_products(loops),
        "two loops carrying a product and a row maximum: not on the cores so",
    )

if failures:
    print(f"{len(failures)} check(s) failed")
    sys.exit(1)
print("PASS!")
