#!/usr/bin/env python3
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Checks for the f16 conversions the NPU backend builds from integer
operations (amd_triton_npu/backend/bfp16_rewrite.py) for AIE cores, which have no f16
arithmetic.

The scalar IR each conversion builds is interpreted here over every f16 value
(f16 -> bf16, f16 -> f32) and over f32 values across and past the f16 range
(f32 -> f16), against numpy's conversions with the documented exception:
f16 subnormals become 0 in bf16. Then a module with a contraction over f16
tiles is rewritten and its tiles checked: bf16 throughout, converted in place
after their DMA; a tile a DMA fills a block of (a tile past a boundary) too,
converting that block alone; a tile filled in parts through views is not, and
its conversions go element by element.

Runs on the air Python bindings; no NPU. Exits 77 when air is not installed.
"""

import struct
import sys

import numpy as np

failures = []


def check(ok, what):
    print(f"  {'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        failures.append(what)


def interpret(func, arg_bits):
    """Run scalar function `func` (integer and bitcast arith ops) on one
    argument given as its bit pattern; returns the result's bit pattern."""
    from air.ir import IntegerType

    def width(t):
        s = str(t)
        return {"f16": 16, "bf16": 16, "f32": 32}.get(s) or IntegerType(t).width

    block = func.regions[0].blocks[0]
    env = {block.arguments[0]: arg_bits}
    for op in block.operations:
        op = op.operation
        name = op.name
        if name == "func.return":
            return env[op.operands[0]]
        if name == "arith.constant":
            env[op.results[0]] = op.attributes["value"].value
            continue
        w = width(op.results[0].type)
        m = (1 << w) - 1
        ins = [env[v] for v in op.operands]
        if name == "arith.bitcast":
            r = ins[0]
        elif name == "arith.extui":
            r = ins[0]
        elif name == "arith.trunci":
            r = ins[0] & m
        else:
            a, b = ins
            sa = a - (1 << w) if a >> (w - 1) else a
            sb = b - (1 << w) if b >> (w - 1) else b
            r = {
                "arith.andi": lambda: a & b,
                "arith.ori": lambda: a | b,
                "arith.addi": lambda: a + b,
                "arith.subi": lambda: a - b,
                "arith.shli": lambda: a << b,
                "arith.shrui": lambda: a >> b,
                "arith.shrsi": lambda: sa >> b,
                "arith.minsi": lambda: min(sa, sb),
                "arith.maxsi": lambda: max(sa, sb),
            }[name]()
        env[op.results[0]] = r & m


def build(kind):
    """A scalar function converting its argument as `kind`."""
    from air.dialects import func as fn
    from air.ir import BF16Type, F16Type, F32Type, FunctionType, InsertionPoint
    from air.ir import Module
    from triton.backends.amd_triton_npu import bfp16_rewrite

    src, dst = {
        "f32>f16": (F32Type, F16Type),
        "f16>f32": (F16Type, F32Type),
        "f16>bf16": (BF16Type, BF16Type),
    }[kind]
    m = Module.create()
    with InsertionPoint(m.body):
        f = fn.FuncOp("conv", FunctionType.get([src.get()], [dst.get()]))
        block = f.add_entry_block()
        with InsertionPoint(block):
            out = bfp16_rewrite._convert_scalar(
                bfp16_rewrite._Ops(), block.arguments[0], kind
            )
            fn.ReturnOp([out])
    return m, f


def f32_bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def bf16_bits_of_f32(f):
    """Nearest-even bf16 bits of f32 bits (no NaN among the inputs here)."""
    return ((f + 0x7FFF + ((f >> 16) & 1)) >> 16) & 0xFFFF


def check_f16_to_bf16():
    print("f16 -> bf16, every f16 value:")
    m, f = build("f16>bf16")
    bad = []
    for h in range(1 << 16):
        got = interpret(f, h)
        x = np.array([h], np.uint16).view(np.float16)[0]
        exp = (h >> 10) & 0x1F
        if exp == 0:  # zero, subnormal: 0 of its sign
            want = h & 0x8000
        elif exp == 31 and h & 0x3FF:  # NaN: any bf16 NaN of its sign
            if (got & 0xFF80) != ((h & 0x8000) | 0x7F80) or not got & 0x7F:
                bad.append((hex(h), hex(got), "a NaN"))
            continue
        elif exp == 31:  # inf
            want = (h & 0x8000) | 0x7F80
        else:
            want = bf16_bits_of_f32(f32_bits(float(x)))
        if got != want:
            bad.append((hex(h), hex(got), hex(want)))
    check(not bad, f"all 65536 values {bad[:3]}")


def check_f16_to_f32():
    print("f16 -> f32, every f16 value:")
    m, f = build("f16>f32")
    bad = []
    for h in range(1 << 16):
        got = interpret(f, h)
        exp = (h >> 10) & 0x1F
        if exp == 31:
            want = ((h & 0x8000) << 16) | 0x7F800000 | ((h & 0x3FF) << 13)
        else:
            x = np.array([h], np.uint16).view(np.float16)[0]
            want = f32_bits(float(x))
        if got != want:
            bad.append((hex(h), hex(got), hex(want)))
    check(not bad, f"all 65536 values {bad[:3]}")


def check_f32_to_f16():
    print("f32 -> f16, across and past the f16 range:")
    m, f = build("f32>f16")
    rng = np.random.default_rng(0)
    vals = np.concatenate(
        [
            rng.standard_normal(20000).astype(np.float32) * s
            for s in (1e-6, 1e-3, 1, 100, 6e4, 1e6)
        ]
        + [
            np.array(
                [0.0, -0.0, 65504.0, 65520.0, 6.1035e-05, 6.1e-05, 1.0, -2.5]
                # f16 subnormals and the halfway points between them
                + [k * 2.0**-25 for k in range(-2100, 2100)]
                + [2.0**-25, 2.0**-26, 1e-30, 1e-45],
                np.float32,
            )
        ]
    )
    bad = []
    for x in vals:
        got = interpret(f, f32_bits(float(x)))
        with np.errstate(over="ignore"):
            want = int(np.array([x], np.float32).astype(np.float16).view(np.uint16)[0])
        if got != want:
            bad.append((float(x), hex(got), hex(want)))
    check(not bad, f"{len(vals)} values {bad[:3]}")
    inf, nan = float("inf"), float("nan")
    special = [(inf, 0x7C00), (-inf, 0xFC00), (nan, 0x7E00), (-nan, 0xFE00)]
    got = [(x, hex(interpret(f, f32_bits(x)))) for x, _ in special]
    check(
        all(int(g, 16) == w for (_, g), (_, w) in zip(got, special)),
        f"inf stays inf, NaN a quiet NaN of its sign: {got}",
    )


TILE = """
module {
  func.func @k(%in: memref<64xf16, 1>) {
    %c1 = arith.constant 1 : index
    %t = memref.alloc() : memref<64xf16, 2>
    air.herd @h tile (%x, %y) in (%sx=%c1, %sy=%c1) args(%a=%t, %b=%in)
        : memref<64xf16, 2>, memref<64xf16, 1> {
      %c0 = arith.constant 0 : index
      %pad = arith.constant 0.0 : f16
      %acc = arith.constant dense<0.0> : vector<8x8xf32>
      air.dma_memcpy_nd (%a[] [] [], %b[] [] [])
          : (memref<64xf16, 2>, memref<64xf16, 1>)
      %v = vector.transfer_read %a[%c0], %pad {in_bounds = [true]}
          : memref<64xf16, 2>, vector<64xf16>
      %s = vector.shape_cast %v : vector<64xf16> to vector<8x8xf16>
      %e = arith.extf %s : vector<8x8xf16> to vector<8x8xf32>
      %r = vector.contract {indexing_maps = [
              affine_map<(i, j, k) -> (i, k)>, affine_map<(i, j, k) -> (k, j)>,
              affine_map<(i, j, k) -> (i, j)>],
            iterator_types = ["parallel", "parallel", "reduction"],
            kind = #vector.kind<add>} %e, %e, %acc
          : vector<8x8xf32>, vector<8x8xf32> into vector<8x8xf32>
    }
    memref.dealloc %t : memref<64xf16, 2>
    return
  }
}
"""


# The tile is filled in two halves, through subviews: converting it whole
# after each DMA would convert the first half twice. It stays f16 and its
# extf is converted element by element; so is a scalar truncf.
HALVES = """
module {
  func.func @k(%in: memref<64xf16, 1>, %x: f32, %out: memref<1xf16>) {
    %c1 = arith.constant 1 : index
    %t = memref.alloc() : memref<64xf16, 2>
    air.herd @h tile (%hx, %hy) in (%sx=%c1, %sy=%c1) args(%a=%t, %b=%in)
        : memref<64xf16, 2>, memref<64xf16, 1> {
      %c0 = arith.constant 0 : index
      %pad = arith.constant 0.0 : f16
      %acc = arith.constant dense<0.0> : vector<8x8xf32>
      %c1_0 = arith.constant 1 : index
      %c32 = arith.constant 32 : index
      %lo = memref.subview %a[0] [32] [1] : memref<64xf16, 2> to memref<32xf16, strided<[1]>, 2>
      %hi = memref.subview %a[32] [32] [1] : memref<64xf16, 2> to memref<32xf16, strided<[1], offset: 32>, 2>
      air.dma_memcpy_nd (%lo[] [] [], %b[%c0] [%c32] [%c1_0])
          : (memref<32xf16, strided<[1]>, 2>, memref<64xf16, 1>)
      air.dma_memcpy_nd (%hi[] [] [], %b[%c32] [%c32] [%c1_0])
          : (memref<32xf16, strided<[1], offset: 32>, 2>, memref<64xf16, 1>)
      %v = vector.transfer_read %a[%c0], %pad {in_bounds = [true]}
          : memref<64xf16, 2>, vector<64xf16>
      %s = vector.shape_cast %v : vector<64xf16> to vector<8x8xf16>
      %e = arith.extf %s : vector<8x8xf16> to vector<8x8xf32>
      %r = vector.contract {indexing_maps = [
              affine_map<(i, j, k) -> (i, k)>, affine_map<(i, j, k) -> (k, j)>,
              affine_map<(i, j, k) -> (i, j)>],
            iterator_types = ["parallel", "parallel", "reduction"],
            kind = #vector.kind<add>} %e, %e, %acc
          : vector<8x8xf32>, vector<8x8xf32> into vector<8x8xf32>
    }
    memref.dealloc %t : memref<64xf16, 2>
    %h = arith.truncf %x : f32 to f16
    %c0_0 = arith.constant 0 : index
    memref.store %h, %out[%c0_0] : memref<1xf16>
    return
  }
}
"""


# A DMA fills the first 6 of the tile's 8 rows (the rows in a matrix of 6):
# the tile is converted where the DMA writes, rows 0 to 6, not the rest (which
# holds what was there: converted again, it would change).
BLOCK = TILE.replace(
    "air.dma_memcpy_nd (%a[] [] [], %b[] [] [])",
    "air.dma_memcpy_nd (%a[0] [48] [1], %b[0] [48] [1])",
)


def check_block_tile():
    from air.ir import Context, Location, Module
    from triton.backends.amd_triton_npu import bfp16_rewrite

    print("an f16 tile a DMA fills a block of:")
    with Context(), Location.unknown():
        m = Module.parse(BLOCK)
        n = bfp16_rewrite.emulate_f16(m)
        text = str(m)
    check(n == 1, f"one tile converted ({n})")
    check("xf16, 2>" not in text, "the tile is bf16")
    loop = text[text.index("scf.for") :].split("\n")[0]
    check(
        "%c0" in loop and "%c48" in loop,
        f"the conversion runs over the block alone ({loop.strip()})",
    )


def check_partial_tile():
    from air.ir import Context, Location, Module
    from triton.backends.amd_triton_npu import bfp16_rewrite

    print("a tile filled in parts, and a scalar truncf:")
    with Context(), Location.unknown():
        m = Module.parse(HALVES)
        n = bfp16_rewrite.emulate_f16(m)
        text = str(m)
    check("memref<64xf16, 2>" in text, "the tile stays f16")
    check("bf16" not in text, "no in-place conversion")
    check("vector<8x8xf16> to vector<8x8xf32>" not in text, "no f16 extf is left")
    check("arith.truncf" not in text, "no f16 truncf is left")
    check(
        "vector.bitcast" in text
        and "scf.for" in text
        and "memref.load" in text
        and "memref.store" in text,
        "the vector extf converts each element, in a loop over its bits",
    )
    check(n == 2, f"two conversions rewritten element by element ({n})")


def check_tile_rewrite():
    from air.ir import Context, Location, Module
    from triton.backends.amd_triton_npu import bfp16_rewrite

    print("an f16 tile read only into a contraction:")
    with Context(), Location.unknown():
        m = Module.parse(TILE)
        n = bfp16_rewrite.emulate_f16(m)
        text = str(m)
    check(n == 1, f"one tile converted ({n})")
    check(
        "xf16, 2>" not in text
        and "vector<64xf16>" not in text
        and "vector<8x8xf16>" not in text,
        "the tile and the vectors read from it are bf16",
    )
    check(
        "memref.load" in text and "memref.store" in text and "scf.for" in text,
        "a loop converts the tile in place",
    )
    dma = text.index("air.dma_memcpy_nd")
    check(
        dma < text.index("scf.for") < text.index("vector.transfer_read"),
        "after the DMA and before the tile is read",
    )
    check(
        "arith.extf %" in text and "vector<8x8xbf16> to vector<8x8xf32>" in text,
        "the contraction reads bf16 extended to f32 (the MAC pattern)",
    )


def main():
    try:
        import air.ir  # noqa: F401
        from triton.backends.amd_triton_npu import bfp16_rewrite  # noqa: F401
    except ImportError as e:
        print(f"skipped: {e}")
        return 77
    from air.ir import Context, Location

    with Context(), Location.unknown():
        check_f16_to_bf16()
        check_f16_to_f32()
        check_f32_to_f16()
    check_tile_rewrite()
    check_block_tile()
    check_partial_tile()
    if failures:
        print(f"{len(failures)} check(s) failed")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
