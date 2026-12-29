# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""Checks for the rewrites tutorial 06's fused attention takes on its way to
the cores (amd_triton_npu/backend/driver.py), each on a small fixture:

- a division by a value broadcast along some dims becomes a multiply by its
  reciprocal, computed once per element of the value; a divisor read once
  per element divided, or also used otherwise, is left alone;
- truncf(extf(x)) of a bf16 x is x, the extension kept while used elsewhere;
- a buffer only filled (and deallocated) is erased, one also read is kept;
- packs of one tensor into one layout in one block become one; another
  layout, or another block (an if's two branches), keeps its own;
- an unpack whose buffer is only copied to the host becomes one copy of the
  packed buffer; not when the buffer is also written otherwise, the packed
  buffer is written before the copy, or the unpack drops a partial tile's
  padding;
- a core loop reading two or more blocks from the host's memory each trip
  (K and V) asks for the host's feeds in program order; one reading one
  block, or reading from L2, does not.

Needs no NPU.
"""

import os
import sys

os.environ.setdefault("AMD_TRITON_NPU_TARGET", "npu2")

import triton.backends.amd_triton_npu.driver as drv  # noqa: E402
from air.ir import Context, Module  # noqa: E402

failures = []


def check(ok, what):
    print(f"  {'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        failures.append(what)


def rewritten(fn, ir):
    """`ir` after `fn`, as text."""
    with Context():
        m = Module.parse(ir)
        fn(m)
        m.operation.verify()
        return str(m)


DIVIDE = """
#o = affine_map<(d0, d1) -> (d0, d1)>
#l = affine_map<(d0, d1) -> ({l})>
func.func @f(%o: tensor<4x8xf32>, %l: tensor<{lt}xf32>) -> tensor<4x8xf32> {{
  %e = tensor.empty() : tensor<4x8xf32>
  %r = linalg.generic {{indexing_maps = [#o, #l, #o],
      iterator_types = ["parallel", "parallel"]}}
      ins(%o, %l : tensor<4x8xf32>, tensor<{lt}xf32>) outs(%e : tensor<4x8xf32>) {{
  ^bb0(%a: f32, %b: f32, %c: f32):
    %d = arith.divf %a, %b : f32
    {extra}
    linalg.yield %d : f32
  }} -> tensor<4x8xf32>
  return %r : tensor<4x8xf32>
}}
"""

print("reciprocal of a broadcast divisor:")
out = rewritten(
    drv._reciprocal_of_broadcast_divisor, DIVIDE.format(l="d0", lt="4", extra="")
)
check(out.count("arith.divf") == 1, "one division left")
check(
    "arith.divf %cst, %in" in out and "-> tensor<4xf32>" in out,
    "the reciprocal of each row's value, over the rows",
)
check("arith.mulf %in, %in_0" in out, "the quotient a multiply")
out = rewritten(
    drv._reciprocal_of_broadcast_divisor,
    DIVIDE.format(l="d0, d1", lt="4x8", extra=""),
)
check("arith.mulf" not in out, "a divisor read once per element divided: left alone")
out = rewritten(
    drv._reciprocal_of_broadcast_divisor,
    DIVIDE.format(l="d0", lt="4", extra="%x = arith.addf %b, %b : f32"),
)
check("arith.mulf" not in out, "a divisor also used otherwise: left alone")

CASTS = """
func.func @f(%x: vector<16xbf16>) -> (vector<16xbf16>, vector<16xf32>) {
  %e = arith.extf %x : vector<16xbf16> to vector<16xf32>
  %t = arith.truncf %e : vector<16xf32> to vector<16xbf16>
  %n = math.exp %t : vector<16xbf16>
  return %n, %RET : vector<16xbf16>, vector<16xf32>
}
"""

print("cast round trips:")
cst = "%c = arith.constant dense<0.0> : vector<16xf32>\n  "
out = rewritten(
    drv._fold_cast_round_trips,
    CASTS.replace("%RET", "%c").replace("  %n", "  " + cst + "%n"),
)
check("arith.truncf" not in out and "arith.extf" not in out, "both casts gone")
check("math.exp %arg0" in out, "the bf16 value used directly")
out = rewritten(drv._fold_cast_round_trips, CASTS.replace("%RET", "%e"))
check(
    "arith.truncf" not in out and "arith.extf" in out,
    "the extension kept while used elsewhere",
)

BUFFERS = """
func.func @f(%x: memref<8xf32>) {
  %z = arith.constant 0.0 : f32
  %a = memref.alloc() : memref<8xf32, 2>
  linalg.fill ins(%z : f32) outs(%a : memref<8xf32, 2>)
  %b = memref.alloc() : memref<8xf32, 2>
  linalg.fill ins(%z : f32) outs(%b : memref<8xf32, 2>)
  memref.copy %b, %x : memref<8xf32, 2> to memref<8xf32>
  memref.dealloc %a : memref<8xf32, 2>
  memref.dealloc %b : memref<8xf32, 2>
  return
}
"""

print("write-only buffers:")
out = rewritten(drv._erase_write_only_buffers, BUFFERS)
check(out.count("memref.alloc") == 1, "the buffer only filled is erased")
check(out.count("linalg.fill") == 1, "with its fill")
check("memref.copy" in out, "the buffer read is kept")

PACKS = """
func.func @f(%q: tensor<64x64xbf16>, %c: i1) -> (tensor<8x16x8x4xbf16>,
    tensor<8x16x8x4xbf16>, tensor<8x16x4x8xbf16>, tensor<8x16x8x4xbf16>) {
  %e0 = tensor.empty() : tensor<8x16x8x4xbf16>
  %p0 = linalg.pack %q inner_dims_pos = [0, 1] inner_tiles = [8, 4]
      into %e0 : tensor<64x64xbf16> -> tensor<8x16x8x4xbf16>
  %e1 = tensor.empty() : tensor<8x16x8x4xbf16>
  %p1 = linalg.pack %q inner_dims_pos = [0, 1] inner_tiles = [8, 4]
      into %e1 : tensor<64x64xbf16> -> tensor<8x16x8x4xbf16>
  %e2 = tensor.empty() : tensor<8x16x4x8xbf16>
  %p2 = linalg.pack %q inner_dims_pos = [1, 0] inner_tiles = [4, 8]
      into %e2 : tensor<64x64xbf16> -> tensor<8x16x4x8xbf16>
  %p3 = scf.if %c -> tensor<8x16x8x4xbf16> {
    %e3 = tensor.empty() : tensor<8x16x8x4xbf16>
    %p = linalg.pack %q inner_dims_pos = [0, 1] inner_tiles = [8, 4]
        into %e3 : tensor<64x64xbf16> -> tensor<8x16x8x4xbf16>
    scf.yield %p : tensor<8x16x8x4xbf16>
  } else {
    scf.yield %p0 : tensor<8x16x8x4xbf16>
  }
  return %p0, %p1, %p2, %p3 : tensor<8x16x8x4xbf16>, tensor<8x16x8x4xbf16>,
      tensor<8x16x4x8xbf16>, tensor<8x16x8x4xbf16>
}
"""

print("alike packs:")
out = rewritten(drv._merge_alike_packs, PACKS)
check(out.count("linalg.pack") == 3, "the second alike pack merged into the first")
check("inner_dims_pos = [1, 0]" in out, "a pack into another layout keeps its own")
check(
    out.split("scf.if")[1].count("linalg.pack") == 1,
    "a pack in another block keeps its own",
)

IF_PACKS = """
func.func @f(%q: tensor<64x64xbf16>, %c: i1) -> tensor<8x16x8x4xbf16> {
  %r = scf.if %c -> tensor<8x16x8x4xbf16> {
    %e = tensor.empty() : tensor<8x16x8x4xbf16>
    %p = linalg.pack %q inner_dims_pos = [0, 1] inner_tiles = [8, 4]
        into %e : tensor<64x64xbf16> -> tensor<8x16x8x4xbf16>
    scf.yield %p : tensor<8x16x8x4xbf16>
  } else {
    %e = tensor.empty() : tensor<8x16x8x4xbf16>
    %p = linalg.pack %q inner_dims_pos = [0, 1] inner_tiles = [8, 4]
        into %e : tensor<64x64xbf16> -> tensor<8x16x8x4xbf16>
    scf.yield %p : tensor<8x16x8x4xbf16>
  }
  return %r : tensor<8x16x8x4xbf16>
}
"""

out = rewritten(drv._merge_alike_packs, IF_PACKS)
check(
    out.count("linalg.pack") == 2, "packs in an if's two branches each keep their own"
)

UNPACK = """
func.func @f(%p: memref<ROWSx1x8x8xf32, 2>, %h: memref<NxMxf32>, %x: memref<NxMxf32>) {
  %d = memref.alloc() : memref<NxMxf32, 2>
  linalg.unpack %p inner_dims_pos = [0, 1] inner_tiles = [8, 8]
      into %d : memref<ROWSx1x8x8xf32, 2> -> memref<NxMxf32, 2>
  BEFORE
  memref.copy %d, %h : memref<NxMxf32, 2> to memref<NxMxf32>
  EXTRA
  memref.dealloc %d : memref<NxMxf32, 2>
  return
}
"""


def unpack_ir(rows, n, extra="", before=""):
    return (
        UNPACK.replace("EXTRA", extra)
        .replace("BEFORE", before)
        .replace("ROWS", str(rows))
        .replace("NxM", f"{n}x8")
    )


print("unpack into a copy's destination:")
out = rewritten(drv._unpack_into_copy_destination, unpack_ir(2, 16))
check(
    "linalg.unpack" not in out and "memref.reinterpret_cast" in out,
    "whole tiles: one copy of the packed buffer, the host viewed in its order",
)
out = rewritten(
    drv._unpack_into_copy_destination,
    unpack_ir(2, 16, "memref.copy %x, %d : memref<16x8xf32> to memref<16x8xf32, 2>"),
)
check("linalg.unpack" in out, "a buffer also copied into: kept")
out = rewritten(
    drv._unpack_into_copy_destination,
    unpack_ir(
        2,
        16,
        before="linalg.fill ins(%z : f32) outs(%p : memref<2x1x8x8xf32, 2>)",
    ).replace("{\n  %d", "{\n  %z = arith.constant 0.0 : f32\n  %d", 1),
)
check(
    "linalg.unpack" in out,
    "the packed buffer written between the unpack and the copy: kept",
)
out = rewritten(drv._unpack_into_copy_destination, unpack_ir(2, 10))
check("linalg.unpack" in out, "a partial tile (10 rows of 8): kept")

HERD = """
func.func @f(%k: memref<128x64xbf16>, %v: memref<128x64xbf16>,
             %l2: memref<128x64xbf16, 1>) {
  %c1 = arith.constant 1 : index
  air.herd @h tile (%x, %y) in (%sx=%c1, %sy=%c1)
      args(%ak=%k, %av=%v, %al=%l2) : memref<128x64xbf16>, memref<128x64xbf16>,
      memref<128x64xbf16, 1> {
    %c0 = arith.constant 0 : index
    %c1_0 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c32 = arith.constant 32 : index
    %c64 = arith.constant 64 : index
    %bk = memref.alloc() : memref<32x64xbf16, 2>
    %bv = memref.alloc() : memref<32x64xbf16, 2>
    scf.for %i = %c0 to %c4 step %c1_0 {
      %o = arith.muli %i, %c32 : index
      air.dma_memcpy_nd (%bk[] [] [], %ak[%o, %c0] [%c32, %c64] [%c64, %c1_0])
          : (memref<32x64xbf16, 2>, memref<128x64xbf16>)
      air.dma_memcpy_nd (%bv[] [] [], %SECOND[%o, %c0] [%c32, %c64] [%c64, %c1_0])
          : (memref<32x64xbf16, 2>, memref<128x64xbf16SPACE>)
    }
  }
  return
}
"""

print("host blocks read in turn:")
with Context():
    for second, space, want, what in (
        ("%av", "", True, "K and V from the host each trip: in program order"),
        ("%al", ", 1", False, "V from L2: no"),
    ):
        m = Module.parse(HERD.replace("%SECOND", second).replace("SPACE", space))
        check(drv._reads_host_blocks_in_turn(m) == want, what)
    one = HERD.replace(
        "      air.dma_memcpy_nd (%bv[] [] [], %SECOND[%o, %c0] [%c32, %c64] "
        "[%c64, %c1_0])\n          : (memref<32x64xbf16, 2>, "
        "memref<128x64xbf16SPACE>)\n",
        "",
    )
    m = Module.parse(one)
    check(not drv._reads_host_blocks_in_turn(m), "one block a trip: no")

if failures:
    print(f"{len(failures)} check(s) failed")
    sys.exit(1)
print("all checks passed")
