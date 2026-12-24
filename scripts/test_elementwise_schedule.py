#!/usr/bin/env python3
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Checks for the schedule the NPU backend generates for an elementwise kernel
(amd_triton_npu/backend/driver.py): what `_detect_elementwise` accepts, the
schedule `_elementwise_transform` writes for each element type and target,
and that schedule run through the transform interpreter on tutorial 01's
kernel (vector add, masked), its boundary tiles normalized, and on tutorial
04's kernels: dropout (a mask, then a select, fused into one op) vectorized,
and seeded dropout (Philox's 32-bit multiplies, which the cores' vector unit
has no form of) on the cores' scalar unit.

Runs on the air Python bindings; no NPU. Exits 77 when air is not installed.
"""

import os
import sys

os.environ.setdefault("AMD_TRITON_NPU_TARGET", "npu2")

failures = []


def check(ok, what):
    print(f"  {'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        failures.append(what)


# Tutorial 01's add_kernel as triton-shared lowers it, n specialized: each
# program adds a block of 1024 elements, masked by n.
VADD = """
#map = affine_map<(d0) -> (d0)>
module {{
  func.func @add_kernel(%arg0: memref<*x{t}>, %arg1: memref<*x{t}>, %arg2: memref<*x{t}>, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i32, %arg7: i32, %arg8: i32, %arg9: i32) {{
    %cn = arith.constant {n} : index
    %c1024_i32 = arith.constant 1024 : i32
    %c1024 = arith.constant 1024 : index
    %0 = arith.muli %arg7, %c1024_i32 : i32
    %1 = arith.index_cast %0 : i32 to index
    %rx = memref.reinterpret_cast %arg0 to offset: [%1], sizes: [1024], strides: [1] : memref<*x{t}> to memref<1024x{t}, strided<[1], offset: ?>>
    %2 = arith.addi %1, %c1024 : index
    %3 = arith.minsi %2, %cn : index
    %4 = arith.maxsi %3, %1 : index
    %5 = arith.subi %4, %1 : index
    %ax = memref.alloc() : memref<1024x{t}>
    %sx = memref.subview %rx[0] [%5] [1] : memref<1024x{t}, strided<[1], offset: ?>> to memref<?x{t}, strided<[1], offset: ?>>
    %dx = memref.subview %ax[0] [%5] [1] : memref<1024x{t}> to memref<?x{t}, strided<[1]>>
    memref.copy %sx, %dx : memref<?x{t}, strided<[1], offset: ?>> to memref<?x{t}, strided<[1]>>
    %6 = bufferization.to_tensor %ax restrict writable : memref<1024x{t}> to tensor<1024x{t}>
    %ry = memref.reinterpret_cast %arg1 to offset: [%1], sizes: [1024], strides: [1] : memref<*x{t}> to memref<1024x{t}, strided<[1], offset: ?>>
    %ay = memref.alloc() : memref<1024x{t}>
    %sy = memref.subview %ry[0] [%5] [1] : memref<1024x{t}, strided<[1], offset: ?>> to memref<?x{t}, strided<[1], offset: ?>>
    %dy = memref.subview %ay[0] [%5] [1] : memref<1024x{t}> to memref<?x{t}, strided<[1]>>
    memref.copy %sy, %dy : memref<?x{t}, strided<[1], offset: ?>> to memref<?x{t}, strided<[1]>>
    %7 = bufferization.to_tensor %ay restrict writable : memref<1024x{t}> to tensor<1024x{t}>
    %8 = linalg.generic {{indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]}} ins(%6, %7 : tensor<1024x{t}>, tensor<1024x{t}>) outs(%6 : tensor<1024x{t}>) {{
    ^bb0(%in: {t}, %in_7: {t}, %out: {t}):
      %9 = {op} %in, %in_7 : {t}
      linalg.yield %9 : {t}
    }} -> tensor<1024x{t}>
    %ro = memref.reinterpret_cast %arg2 to offset: [%1], sizes: [1024], strides: [1] : memref<*x{t}> to memref<1024x{t}, strided<[1], offset: ?>>
    %slice = tensor.extract_slice %8[0] [%5] [1] : tensor<1024x{t}> to tensor<?x{t}>
    %so = memref.subview %ro[0] [%5] [1] : memref<1024x{t}, strided<[1], offset: ?>> to memref<?x{t}, strided<[1], offset: ?>>
    bufferization.materialize_in_destination %slice in writable %so : (tensor<?x{t}>, memref<?x{t}, strided<[1], offset: ?>>) -> ()
    return
  }}
}}
"""

# A sum over rows: a generic, but a reduction.
ROWSUM = """
#in = affine_map<(d0, d1) -> (d0, d1)>
#out = affine_map<(d0, d1) -> (d0)>
func.func @k(%a: tensor<16x64xf32>, %o: tensor<16xf32>) -> tensor<16xf32> {
  %r = linalg.generic {indexing_maps = [#in, #out], iterator_types = ["parallel", "reduction"]} ins(%a : tensor<16x64xf32>) outs(%o : tensor<16xf32>) {
  ^bb0(%x: f32, %acc: f32):
    %s = arith.addf %x, %acc : f32
    linalg.yield %s : f32
  } -> tensor<16xf32>
  return %r : tensor<16xf32>
}
"""

# An add followed by a multiply: two elementwise ops.
TWO_OPS = """
#map = affine_map<(d0) -> (d0)>
func.func @k(%a: tensor<64xf32>, %b: tensor<64xf32>) -> tensor<64xf32> {
  %e = tensor.empty() : tensor<64xf32>
  %s = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%a, %b : tensor<64xf32>, tensor<64xf32>) outs(%e : tensor<64xf32>) {
  ^bb0(%x: f32, %y: f32, %o: f32):
    %v = arith.addf %x, %y : f32
    linalg.yield %v : f32
  } -> tensor<64xf32>
  %p = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%s, %b : tensor<64xf32>, tensor<64xf32>) outs(%e : tensor<64xf32>) {
  ^bb0(%x: f32, %y: f32, %o: f32):
    %v = arith.mulf %x, %y : f32
    linalg.yield %v : f32
  } -> tensor<64xf32>
  return %p : tensor<64xf32>
}
"""

# x + s, s a scalar argument the body captures.
CAPTURED = """
#map = affine_map<(d0) -> (d0)>
func.func @k(%a: tensor<64xf32>, %s: f32) -> tensor<64xf32> {
  %e = tensor.empty() : tensor<64xf32>
  %r = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%a : tensor<64xf32>) outs(%e : tensor<64xf32>) {
  ^bb0(%x: f32, %o: f32):
    %v = arith.addf %x, %s : f32
    linalg.yield %v : f32
  } -> tensor<64xf32>
  return %r : tensor<64xf32>
}
"""

# a + b, b a row added to every row of a.
BROADCAST = """
#row = affine_map<(d0, d1) -> (d1)>
#map = affine_map<(d0, d1) -> (d0, d1)>
func.func @k(%a: tensor<8x64xf32>, %b: tensor<64xf32>) -> tensor<8x64xf32> {
  %e = tensor.empty() : tensor<8x64xf32>
  %r = linalg.generic {indexing_maps = [#map, #row, #map], iterator_types = ["parallel", "parallel"]} ins(%a, %b : tensor<8x64xf32>, tensor<64xf32>) outs(%e : tensor<8x64xf32>) {
  ^bb0(%x: f32, %y: f32, %o: f32):
    %v = arith.addf %x, %y : f32
    linalg.yield %v : f32
  } -> tensor<8x64xf32>
  return %r : tensor<8x64xf32>
}
"""


def vadd(t="f32", n=98432, op=None):
    op = op or ("arith.addi" if t.startswith("i") else "arith.addf")
    return VADD.format(t=t, n=n, op=op)


def air_input(src, ctx):
    """`src` after the passes the driver runs before the schedule."""
    import air.passmanager
    from air.ir import Module

    m = Module.parse(src, context=ctx)
    air.passmanager.PassManager.parse(
        "builtin.module(air-resolve-tensor-opoperand-conflicts,"
        "air-override-memref-memory-space{scope=func memory-space=1})",
        context=ctx,
    ).run(m.operation)
    return m


def check_detection(driver):
    import air.ir

    print("what is detected:")
    for t in ("f32", "bf16", "f16"):
        info = driver._detect_elementwise(air_input(vadd(t), air.ir.Context()))
        check(
            info is not None and info["types"] == [t, t, t],
            f"tutorial 01 in {t}: {info and info['types']}",
        )
    cases = [
        ("an i32 add", vadd("i32")),
        ("a reduction", ROWSUM),
        ("two elementwise ops", TWO_OPS),
        ("a row broadcast over the rows of the other input", BROADCAST),
    ]
    for what, src in cases:
        info = driver._detect_elementwise(air_input(src, air.ir.Context()))
        check(info is None, f"{what}: not an elementwise schedule")
    try:
        info = driver._detect_elementwise(air_input(CAPTURED, air.ir.Context()))
        check(
            info is not None and info["types"] == ["f32", "f32"],
            f"x + a scalar it captures: {info and info['types']}",
        )
    except Exception as e:
        check(False, f"x + a scalar it captures: {type(e).__name__}: {e}")


def check_generation(driver):
    print("the schedule written:")
    s = driver._elementwise_transform(["bf16"] * 3, "npu2")
    check("@flatten_tile_forall_aie2p" in s, "npu2: split over 8 columns")
    check("@vectorize_generics_at_32" in s, "npu2 bf16: 32 lanes")
    s = driver._elementwise_transform(["f32"] * 3, "npu2")
    check("@vectorize_generics_at_16" in s, "npu2 f32: 16 lanes")
    check(
        "padding_values=[0.0 : f32, 0.0 : f32, 0.0 : f32]" in s,
        "pad values of the operands' type",
    )
    check(s.count("bufferize_to_allocation %p") == 3, "every operand in L1")
    s = driver._elementwise_transform(["f16", "f16"], "npu1")
    check(
        "@flatten_tile_forall " in s or "@flatten_tile_forall\n" in s,
        "npu1: the 4-column split",
    )
    check(
        "@vectorize_generics_at_16" in s and s.count("bufferize_to_allocation %p") == 2,
        "npu1, a unary op: 16 lanes, two operands",
    )
    for t in ("bf16", "f32"):
        s = driver._elementwise_transform([t] * 3, "npu3")
        check("@flatten_tile_forall_aie4" in s, f"npu3 {t}: the npu3 split")
        check(
            "@vectorize_generics_at" not in s
            and "@air_herd_mapping\n" in s
            and "@air_herd_mapping_and_vectorize" not in s,
            f"npu3 {t}: not vectorized",
        )


# The herd an elementwise schedule makes, by target: its width, and whether its
# body is vectorized.
HERDS = {"npu1": (4, True), "npu2": (8, True), "npu3": (2, False)}


def check_applied(driver, target):
    import re

    import air.ir
    import air.passmanager
    from air.compiler.util import run_transform
    from air.ir import Module

    width, vectorized = HERDS[target]
    print(f"tutorial 01, boundary tiles normalized, through the {target} schedule:")
    driver.detect_npu_version = lambda *a, **k: target
    for t in ("f32", "bf16", "f16"):
        r = driver.normalize_boundary(vadd(t).encode(), (97, 1, 1))
        if r is None:
            check(False, f"{t}: normalized")
            continue
        src, grid, actual, tile, _ = r
        check(
            (grid, actual, tile) == ((97, 1, 1), [98432, 0], [1024, 1]),
            f"{t}: 97 tiles of 1024, 98432 elements: {grid} {actual} {tile}",
        )
        ctx = air.ir.Context()
        m = air_input(src.decode(), ctx)
        info = driver._detect_elementwise(m)
        if t == "f16":
            air.passmanager.PassManager.parse(
                "builtin.module(func.func(arith-emulate-unsupported-floats"
                "{source-types=f16 target-type=f32}))",
                context=ctx,
            ).run(m.operation)
        try:
            script = driver._get_transform_ir_string(elementwise_info=info)
            run_transform(Module.parse(script, context=ctx), m)
            text = str(m)
            sizes = re.findall(
                r"air\.herd @\w+\s+tile \([^)]*\) in \(%\w+=%c(\d+)", text
            )
            check(sizes == [str(width)], f"{t}: a herd of {width}: {sizes}")
            check(
                ("vector.transfer_read" in text) == vectorized,
                f"{t}: {'vectorized' if vectorized else 'scalar'}",
            )
        except Exception as e:
            check(False, f"{t}: {type(e).__name__}: {str(e)[:200]}")


def tutorial04_ir(which):
    """Tutorial 04's `_dropout` or `_seeded_dropout` in triton-shared's IR,
    specialized as a launch over 98432 elements with p 0.5 (seed 123)."""
    import importlib

    import torch
    from triton.backends.amd_triton_npu import driver

    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.join(here, "..", "examples", "tutorials"))
    tut = importlib.import_module("04-low-memory-dropout")
    n = 98432
    x = torch.zeros(n)
    grid = ((n + 1023) // 1024, 1, 1)
    if which == "dropout":
        keep = torch.zeros(n, dtype=torch.int32)
        k = tut._dropout.warmup(x, keep, x, n, 0.5, BLOCK_SIZE=1024, grid=grid)
        values = {3: n, 4: 0.5}
    else:
        k = tut._seeded_dropout.warmup(x, x, n, 0.5, 123, BLOCK_SIZE=1024, grid=grid)
        values = {2: n, 3: 0.5, 4: 123}
    src = k.asm["ttsharedir"]
    src = src if isinstance(src, bytes) else src.encode()
    return driver.specialize_kernel(src, values, grid), grid


def check_tutorial04(driver):
    # (the tutorial's NPU: check_applied leaves the last target it tried)
    driver.detect_npu_version = lambda *a, **k: "npu2"
    import air.ir
    from air.compiler.util import run_transform
    from air.ir import Module

    print("tutorial 04, its steps fused into one op, through the schedule:")
    s = driver._elementwise_transform(["i32", "f32", "f32"], "npu2")
    check("padding_values=[0 : i32, 0.0 : f32, 0.0 : f32]" in s, "an i32 pads with 0")
    s = driver._elementwise_transform(["f32", "f32"], "npu2", vector=False)
    check(
        "vectorize_generics" not in s and "include @air_herd_mapping\n" in s,
        "without a vector form: a herd, not vectorized",
    )
    for which, types, vector in (
        ("dropout", ["i32", "f32", "f32"], True),
        ("seeded dropout", ["f32", "f32"], False),
    ):
        try:
            src, grid = tutorial04_ir(which)
            r = driver.normalize_boundary(src, grid)
            # The last block is partial; seeded dropout fills its tile from
            # the seed, which is no element of the tile.
            check(r is not None, f"{which}: the partial last block is normalized")
            if r is not None:
                src = r[0]
            ctx = air.ir.Context()
            m = air_input(src.decode(), ctx)
            driver._fuse_elementwise_chain(m)
            info = driver._detect_elementwise(m)
            check(
                info is not None
                and info["types"] == types
                and info.get("vector", True) == vector,
                f"{which}: one op of {types}, "
                f"{'vectorized' if vector else 'scalar'}: {info}",
            )
            if info is None:
                continue
            script = driver._get_transform_ir_string(elementwise_info=info)
            run_transform(Module.parse(script, context=ctx), m)
            text = str(m)
            vectors = "vector.transfer_read" in text
            check(
                "air.herd @" in text and vectors == vector,
                f"{which}: a herd, {'' if vector else 'not '}vectorized",
            )
        except Exception as e:
            check(False, f"{which}: {type(e).__name__}: {str(e)[:300]}")


def main():
    try:
        import air.ir  # noqa: F401
        from triton.backends.amd_triton_npu import driver
    except ImportError as e:
        print(f"skipped: {e}")
        return 77
    # The target is detected from the NPU; these checks do not need one.
    driver.detect_npu_version = lambda *a, **k: "npu2"
    check_detection(driver)
    check_generation(driver)
    for target in HERDS:
        check_applied(driver, target)
    check_tutorial04(driver)
    if failures:
        print(f"{len(failures)} check(s) failed")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
