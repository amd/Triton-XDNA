#!/usr/bin/env python3
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Checks for the matmul schedule the NPU backend generates from a detected
matmul (amd_triton_npu/backend/driver.py, matmul_transform.py): what
`_detect_matmul` accepts, the parameters it leads to, the K-tail parts of the
schedule, the schedule run on tutorial 03's kernel, normalized for
boundary tiles and K tails (scripts/test_boundary.py), through the transform
interpreter, and the driver's per-core slicing of the L1 tiles a K loop's herd
shares with its tail's.

Runs on the air Python bindings; no NPU. Exits 77 when air is not installed.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

failures = []


def check(ok, what):
    print(f"  {'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        failures.append(what)


MATMUL = """
#map = affine_map<(d0, d1) -> (d0, d1)>
func.func @k(%a: tensor<64x{k}xbf16>, %b: tensor<{k}x64xbf16>, %bias: tensor<64x64xf32>) -> tensor<64x64xf32> {{
  %c0 = arith.constant 0.0 : f32
  %e = tensor.empty() : tensor<64x64xf32>
  %z = linalg.fill ins(%c0 : f32) outs(%e : tensor<64x64xf32>) -> tensor<64x64xf32>
  %mm = linalg.matmul ins(%a, %b : tensor<64x{k}xbf16>, tensor<{k}x64xbf16>) outs(%z : tensor<64x64xf32>) -> tensor<64x64xf32>
{rest}
}}
"""

RETURN = "  return %mm : tensor<64x64xf32>"

# A ReLU on the result: an epilogue.
RELU = """  %r = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%mm : tensor<64x64xf32>) outs(%e : tensor<64x64xf32>) {
  ^bb0(%x: f32, %o: f32):
    %m = arith.maximumf %x, %c0 : f32
    linalg.yield %m : f32
  } -> tensor<64x64xf32>
  return %r : tensor<64x64xf32>"""

# A leaky ReLU: a compare and a select, whose inputs (the result, the mask,
# the scaled result) are all computed from the result.
LEAKY = """  %k = arith.constant 0.01 : f32
  %f = tensor.empty() : tensor<64x64xi1>
  %neg = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%mm : tensor<64x64xf32>) outs(%f : tensor<64x64xi1>) {
  ^bb0(%x: f32, %o: i1):
    %c = arith.cmpf olt, %x, %c0 : f32
    linalg.yield %c : i1
  } -> tensor<64x64xi1>
  %sc = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%mm : tensor<64x64xf32>) outs(%e : tensor<64x64xf32>) {
  ^bb0(%x: f32, %o: f32):
    %m = arith.mulf %x, %k : f32
    linalg.yield %m : f32
  } -> tensor<64x64xf32>
  %r = linalg.generic {indexing_maps = [#map, #map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%neg, %sc, %mm : tensor<64x64xi1>, tensor<64x64xf32>, tensor<64x64xf32>) outs(%e : tensor<64x64xf32>) {
  ^bb0(%n: i1, %s: f32, %x: f32, %o: f32):
    %v = arith.select %n, %s, %x : f32
    linalg.yield %v : f32
  } -> tensor<64x64xf32>
  return %r : tensor<64x64xf32>"""

# A bias added to the result: a second tensor input, from outside.
BIAS = """  %r = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%mm, %bias : tensor<64x64xf32>, tensor<64x64xf32>) outs(%e : tensor<64x64xf32>) {
  ^bb0(%x: f32, %y: f32, %o: f32):
    %m = arith.mulf %x, %y : f32
    linalg.yield %m : f32
  } -> tensor<64x64xf32>
  return %r : tensor<64x64xf32>"""

# A row sum: a reduction.
ROWSUM = """  %s = tensor.empty() : tensor<64xf32>
  %r = linalg.generic {indexing_maps = [#map, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%mm : tensor<64x64xf32>) outs(%s : tensor<64xf32>) {
  ^bb0(%x: f32, %o: f32):
    %m = arith.addf %x, %o : f32
    linalg.yield %m : f32
  } -> tensor<64xf32>
  return %mm, %r : tensor<64x64xf32>, tensor<64xf32>"""

# A second contraction of K = `k`, accumulating onto the first (a peeled K
# tail, after the folds the schedule starts with).
TAIL = """  %t = linalg.matmul ins(%ta, %tb : tensor<64x{k}xbf16>, tensor<{k}x64xbf16>) outs(%mm : tensor<64x64xf32>) -> tensor<64x64xf32>
  return %t : tensor<64x64xf32>"""


def module(k=64, rest=RETURN, tail_k=None):
    text = MATMUL.format(k=k, rest=rest)
    if tail_k is not None:
        text = text.replace(
            "%bias: tensor<64x64xf32>)",
            f"%bias: tensor<64x64xf32>, %ta: tensor<64x{tail_k}xbf16>, "
            f"%tb: tensor<{tail_k}x64xbf16>)",
        )
    return text


def check_detection(driver):
    print("detection:")
    info = driver._detect_matmul(module())
    check(
        info is not None
        and (info["m"], info["k"], info["n"]) == (64, 64, 64)
        and not info["epilogue"]
        and not info["k_loop"],
        f"a plain matmul: {info}",
    )
    info = driver._detect_matmul(module(rest=RELU))
    check(info is not None and info["epilogue"], "an elementwise epilogue")
    info = driver._detect_matmul(module(rest=LEAKY))
    check(info is not None and info["epilogue"], "a leaky ReLU (compare, select)")
    check(driver._detect_matmul(module(rest=BIAS)) is None, "a bias: declined")
    rowsum = module(rest=ROWSUM).replace(
        ") -> tensor<64x64xf32> {", ") -> (tensor<64x64xf32>, tensor<64xf32>) {"
    )
    check(driver._detect_matmul(rowsum) is None, "a reduction: declined")
    tail = module(rest=TAIL.format(k=40), tail_k=40)
    info = driver._detect_matmul(tail, k_tail=36)
    check(
        info is not None and info["k_tail"] == 36 and info["k_loop"],
        f"a K tail of 36, padded to 40: {info}",
    )
    check(
        driver._detect_matmul(tail, k_tail=30) is None,
        "a tail whose K is not the padded k_tail: declined",
    )
    check(driver._detect_matmul(tail) is None, "two contractions without k_tail")

    params = driver._matmul_transform_params(
        driver._detect_matmul(tail, k_tail=36), "npu2"
    )
    check(
        params["k_tail"] == 36 and params["l1_k"] == 8 and params["k_loop"],
        f"with a K tail each core step is one K block: {params['l1_k']}",
    )
    # Operands the cores decode (tl.dot_scaled) with K one step: triton-shared
    # folds the one-trip K loop away, and the kernel is that step.
    one_step = dict(
        driver._detect_matmul(module(k=256)), decoded=(("i8", "i8"), ("i8", "i8"))
    )
    params = driver._matmul_transform_params(one_step, "npu2")
    check(params["k_loop"], "decoded operands, one K step: a K loop's step")
    from triton.backends.amd_triton_npu import matmul_transform

    check(
        "decoded_lhs" in matmul_transform.generate_matmul_transform(**params),
        "decoded operands, one K step: a schedule",
    )
    check(
        params["l1_k"] == 256,
        f"decoded operands: a core step of whole scale blocks: {params['l1_k']}",
    )
    # (a core step of whole blocks of 32 along K, and no K tail: the decodes
    # read a scale per 32 values)
    decoded = (("i8", "i8"), ("i8", "i8"))
    check(
        driver._matmul_transform_params(
            dict(driver._detect_matmul(module(k=48)), decoded=decoded), "npu2"
        )
        is None,
        "decoded operands, K not whole blocks of 32: declined",
    )
    check(
        driver._matmul_transform_params(
            dict(driver._detect_matmul(tail, k_tail=36), decoded=decoded), "npu2"
        )
        is None,
        "decoded operands with a K tail: declined",
    )
    check(
        driver._matmul_transform_params(
            dict(driver._detect_matmul(module(k=256)), decoded=decoded), "npu1"
        )
        is None,
        "decoded operands on npu1 (packs of 4 rows or columns): declined",
    )
    f16 = driver._detect_matmul(module().replace("xbf16", "xf16"))
    check(
        driver._matmul_transform_params(f16, "npu2") is not None,
        "f16 operands have a schedule",
    )
    try:
        driver._matmul_transform_params(driver._detect_matmul(module()), "npu3")
        check(False, "npu3: refused")
    except NotImplementedError:
        check(True, "npu3: refused")


def check_generation(mt):
    print("the K tail's schedule:")
    base = dict(l1_m=16, l1_n=16, l2_k=64, l1_k=8, k_loop=True)
    for k_tail, peel, what in (
        (32, None, "whole blocks: no peel"),
        (4, None, "one partial block: no peel"),
        (12, "peel_front = true", "two blocks, the last partial: the first peeled"),
        (36, "transform.loop.peel %outer", "five blocks, the last partial"),
    ):
        text = mt.generate_matmul_transform(**base, k_tail=k_tail)
        peels = text.count("transform.loop.peel") + text.count('"transform.loop.peel"')
        check(
            (peel is None and peels == 0) or (peel is not None and peel in text),
            f"K tail {k_tail}, {what}",
        )
    try:
        mt.generate_matmul_transform(l1_m=16, l1_n=16, k_tail=4)
        check(False, "a K tail without a K loop: rejected")
    except ValueError:
        check(True, "a K tail without a K loop: rejected")

    print("loop optimizations:")
    hoist = "hoist_loop_invariant_transfers"
    big = dict(l1_m=32, l1_n=32, l2_k=64, l1_k=16, k_loop=True)
    check(hoist in mt.generate_matmul_transform(**big), "4 packs per core: on")
    check(
        hoist not in mt.generate_matmul_transform(**dict(big, l1_m=16)),
        "2 packs per core along M: off",
    )
    check(
        hoist not in mt.generate_matmul_transform(**dict(big, l1_k=8), k_tail=36),
        "with a K tail: off",
    )


def check_on_tutorial(driver):
    import air.ir
    import air.passmanager
    from air.compiler.util import run_transform
    from air.ir import Module

    import test_boundary as tb

    print("tutorial 03's kernel, normalized, through the schedule:")
    for shape in ((256, 256, 100), (256, 256, 78), (300, 200, 228), (256, 256, 1000)):
        r, _, _ = tb.run(*shape)
        if r is None:
            check(False, f"{shape}: normalized")
            continue
        src, _, _, _, k_tail = r
        info = driver._detect_matmul(src.decode(), k_tail=k_tail)
        params = driver._matmul_transform_params(info, "npu2")
        if params is None:
            check(False, f"{shape}: a schedule")
            continue
        ctx = air.ir.Context()
        m = Module.parse(src.decode(), context=ctx)
        air.passmanager.PassManager.parse(
            "builtin.module(air-resolve-tensor-opoperand-conflicts,"
            "air-override-memref-memory-space{scope=func memory-space=1})",
            context=ctx,
        ).run(m.operation)
        try:
            script = driver._get_transform_ir_string(matmul_info=params)
            run_transform(Module.parse(script, context=ctx), m)
            herds = str(m).count("air.herd @")
            check(herds > 0, f"{shape}, K tail {k_tail}: the schedule applies")
        except Exception as e:
            check(False, f"{shape}: {type(e).__name__}: {str(e)[:200]}")


# A K loop's herd and its tail's sharing an L1 tile (%a) that each core uses
# whole, and an accumulator (%acc) each core accesses at its own tile; %one
# goes to a single core, %other is also written outside the herds.
L1_TILES = """
module {
  func.func @f() {
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c0 = arith.constant 0 : index
    %z = arith.constant 0.0 : bf16
    %a = memref.alloc() : memref<8x8xbf16, 2 : i32>
    %acc = memref.alloc() : memref<2x2x8x8xbf16, 2 : i32>
    %one = memref.alloc() : memref<8x8xbf16, 2 : i32>
    %other = memref.alloc() : memref<8x8xbf16, 2 : i32>
    memref.store %z, %other[%c0, %c0] : memref<8x8xbf16, 2 : i32>
    air.herd @loop tile (%tx, %ty) in (%sx=%c2, %sy=%c2) args(%x=%a, %y=%acc, %w=%other) : memref<8x8xbf16, 2 : i32>, memref<2x2x8x8xbf16, 2 : i32>, memref<8x8xbf16, 2 : i32> {
      %i = arith.constant 0 : index
      %zero = arith.constant 0.0 : bf16
      linalg.fill ins(%zero : bf16) outs(%x : memref<8x8xbf16, 2 : i32>)
      %v = memref.load %x[%i, %i] : memref<8x8xbf16, 2 : i32>
      memref.store %v, %y[%tx, %ty, %i, %i] : memref<2x2x8x8xbf16, 2 : i32>
      linalg.fill ins(%zero : bf16) outs(%w : memref<8x8xbf16, 2 : i32>)
    }
    air.herd @tail tile (%tx, %ty) in (%sx=%c2, %sy=%c2) args(%x=%a, %y=%acc) : memref<8x8xbf16, 2 : i32>, memref<2x2x8x8xbf16, 2 : i32> {
      %i = arith.constant 0 : index
      %v = memref.load %x[%i, %i] : memref<8x8xbf16, 2 : i32>
      memref.store %v, %y[%tx, %ty, %i, %i] : memref<2x2x8x8xbf16, 2 : i32>
    }
    air.herd @single tile (%tx, %ty) in (%sx=%c1, %sy=%c1) args(%x=%one) : memref<8x8xbf16, 2 : i32> {
      %zero = arith.constant 0.0 : bf16
      linalg.fill ins(%zero : bf16) outs(%x : memref<8x8xbf16, 2 : i32>)
    }
    memref.dealloc %a : memref<8x8xbf16, 2 : i32>
    return
  }
}
"""


def check_l1_tiles_per_core(driver):
    import air.ir
    from air.ir import Module

    print("L1 tiles shared by a K loop's herd and its tail's:")
    m = Module.parse(L1_TILES, context=air.ir.Context())
    driver._l1_tiles_per_core(m)
    text = str(m)
    herds = text.split("air.herd @")[1:]
    check(m.operation.verify(), "the module verifies")
    check(
        text.count("memref.alloc() : memref<2x2x8x8xbf16, 2 : i32>") == 2
        and text.count("memref.alloc() : memref<8x8xbf16, 2 : i32>") == 2,
        "the tile gets the herd sizes as leading dims; the others keep their shape",
    )
    check(
        all(
            "memref.subview %arg4[%arg0, %arg1, 0, 0] [1, 1, 8, 8]" in h
            for h in herds[:2]
        ),
        "the loop's herd and the tail's each use the slice of their tile",
    )
    check(
        text.count("memref.subview") == 2
        and all(
            "%arg5[%arg0, %arg1, %c0_3, %c0_3] : memref<2x2x8x8xbf16" in h
            for h in herds[:2]
        ),
        "the accumulator, at tile offsets, is left as it is",
    )
    check(
        "memref.subview" not in herds[2]
        and "outs(%arg6 : memref<8x8xbf16, 2 : i32>)" in herds[0],
        "a single core's tile and a tile used outside the herds are left as they are",
    )


def check_options():
    from triton.backends.amd_triton_npu.compiler import NPUOptions

    print("options:")
    try:
        NPUOptions(matrix_instr_nonkdim=16, waves_per_eu=2, kpack=2)
        check(True, "AMD GPU tuning knobs are accepted")
    except TypeError as e:
        check(False, f"AMD GPU tuning knobs are accepted: {e}")
    # Tutorial 11 launches with launch_pdl; jit rejects a keyword argument
    # that is neither the kernel's nor an option.
    check(
        NPUOptions(launch_pdl=True).launch_pdl and not NPUOptions().launch_pdl,
        "launch_pdl is an option, off by default",
    )


def main():
    try:
        import air.ir  # noqa: F401
        from triton.backends.amd_triton_npu import driver
        from triton.backends.amd_triton_npu import matmul_transform as mt
    except ImportError as e:
        print(f"skipped: {e}")
        return 77
    check_detection(driver)
    check_generation(mt)
    check_on_tutorial(driver)
    check_l1_tiles_per_core(driver)
    check_options()
    if failures:
        print(f"{len(failures)} check(s) failed")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
