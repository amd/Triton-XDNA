# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""Checks for what tutorial 08's grouped GEMM takes on its way to the cores
(amd_triton_npu/backend/driver.py), each on a small fixture:

- a launch's integer tensors small enough are given to the kernel as
  tables; float, bool, larger and non-contiguous ones are not;
- a kernel reading its groups' pointers from tables, lowered for a launch
  with the tables given, takes the memory they point to as arguments of its
  own: for each, the bytes any program reads or writes there, and whether
  one writes; one element read or written alone there is not worked out;
  the module without the addresses is the same for other allocations;
- a program computing a product in each of two K loops one after the other
  (a tile of each of two groups) goes on the cores, as a persistent
  program's loop over its tiles does; one K loop alone does not, nor do
  loops carrying other state besides (an attention's);
- a program with no tile of a group runs that group's last tile again only
  when the stored values do not depend on the program (no seed of its id).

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
    torch.tensor([[1, 2], [3, 4]], dtype=torch.int32).t(),
)
tables = drv._launch_tables(args, [0, 1, 2, 3, 4, 5, 6])
check(tables.get(0) == [1, 2, 3], "an int64 tensor: a table")
check(tables.get(4) == [7, 8, 9, 10], "a 2-D int32 tensor: its elements in order")
check(
    not any(k in tables for k in (1, 2, 3, 5)),
    "a float, a bool, a too-large tensor and a scalar: not tables",
)
check(
    6 not in tables,
    "a transposed view (its logical order not its memory's): not a table",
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

# The addresses leave the module once they are the launch's arguments: two
# launches on other allocations then compile one module.
other = {0: [0x50000, 0x60000], 1: [0x70000, 0x80000]}
text2 = drv._lower_for_launch(k.asm["ttir"], {2: 2}, (2, 1, 1), False, tables=other)
check(
    text2 is not None
    and text2 != text
    and drv._without_extern_buffers(text) == drv._without_extern_buffers(text2)
    and "npu.extern_buffers" not in drv._without_extern_buffers(text),
    "without its addresses, the module is the same for other allocations",
)


@triton.jit
def copy_first(src_ptrs, dst_ptrs, n_groups):
    for g in range(n_groups):
        src = tl.load(src_ptrs + g).to(tl.pointer_type(tl.float32))
        dst = tl.load(dst_ptrs + g).to(tl.pointer_type(tl.float32))
        tl.store(dst, tl.load(src))


src = triton.compiler.ASTSource(
    fn=copy_first,
    signature={"src_ptrs": "*i64", "dst_ptrs": "*i64", "n_groups": "i32"},
)
k = triton.compile(src, target=triton.runtime.driver.active.get_current_target())
text = drv._lower_for_launch(k.asm["ttir"], {2: 2}, (1, 1, 1), False, tables=addresses)
check(
    text is not None and drv._extern_args(text, (1, 1, 1), 3) is None,
    "one element read and written alone through them: not worked out (an error)",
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

print("A tile another program's idle run stores again:")
# A loop storing a tile computed from a buffer and a seed: SEED the seed.
IDLE = """
#m = affine_map<(d0, d1) -> (d0, d1)>
func.func @k(%out: memref<4x4xf32>, %nx: i32, %ny: i32, %nz: i32,
             %px: i32, %py: i32, %pz: i32) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  scf.for %i = %c0 to %c2 step %c1 {
    %buf = memref.alloc() : memref<4x4xf32>
    %t = bufferization.to_tensor %buf restrict : memref<4x4xf32> to tensor<4x4xf32>
    %e = tensor.empty() : tensor<4x4xf32>
    %s = SEED
    %f = linalg.fill ins(%s : f32) outs(%e : tensor<4x4xf32>) -> tensor<4x4xf32>
    %g = linalg.generic {indexing_maps = [#m, #m, #m],
        iterator_types = ["parallel", "parallel"]}
        ins(%t, %f : tensor<4x4xf32>, tensor<4x4xf32>) outs(%e : tensor<4x4xf32>) {
    ^bb0(%x: f32, %y: f32, %o: f32):
      %r = arith.addf %x, %y : f32
      linalg.yield %r : f32
    } -> tensor<4x4xf32>
    bufferization.materialize_in_destination %g in writable %out
        : (tensor<4x4xf32>, memref<4x4xf32>) -> ()
  }
  return
}
"""


def program_free(seed):
    with Context():
        m = Module.parse(IDLE.replace("SEED", seed))
        func = m.body.operations[0]
        loop = next(
            o.operation
            for o in func.regions[0].blocks[0].operations
            if o.operation.name == "scf.for"
        )
        return drv._stores_program_free(loop, func)


check(program_free("arith.constant 1.0 : f32"), "a constant seed: stored alike")
check(
    not program_free("arith.sitofp %px : i32 to f32"),
    "a seed of the program's id: an idle run would store another value",
)

if failures:
    print(f"{len(failures)} check(s) failed")
    sys.exit(1)
print("PASS!")
