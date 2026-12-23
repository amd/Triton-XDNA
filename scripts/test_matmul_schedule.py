#!/usr/bin/env python3
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Checks for the matmul schedule the NPU backend generates from a detected
matmul (amd_triton_npu/backend/driver.py, matmul_transform.py): what
`_detect_matmul` accepts, the parameters it leads to, the K-tail parts of the
schedule, and the schedule run on tutorial 03's kernel, normalized for
boundary tiles and K tails (scripts/test_boundary.py), through the transform
interpreter.

Runs on the air Python bindings; no NPU. Exits 77 when air is not installed.
"""

import os
import re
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
    f16 = driver._detect_matmul(module().replace("xbf16", "xf16"))
    check(
        driver._matmul_transform_params(f16, "npu2") is not None,
        "f16 operands have a schedule",
    )
    npu3 = driver._matmul_transform_params(driver._detect_matmul(module()), "npu3")
    check(
        npu3 is not None and npu3["pack_sizes"] == (8, 64, 32) and npu3["contract_afn"],
        f"npu3 bf16: packed for AIE4's 8x32x64 MAC, contractions afn: {npu3}",
    )
    check(
        not driver._matmul_transform_params(driver._detect_matmul(module()), "npu2")[
            "contract_afn"
        ],
        "npu2: contractions keep their flags",
    )
    f16_npu3 = driver._matmul_transform_params(f16, "npu3")
    check(
        f16_npu3 is not None and f16_npu3["pack_sizes"] == (8, 64, 32),
        "npu3 f16: the bf16 schedule",
    )
    f32 = driver._detect_matmul(module().replace("xbf16", "xf32"))
    check(
        driver._matmul_transform_params(f32, "npu3") is None,
        "npu3 f32: no schedule",
    )
    k64 = driver._matmul_transform_params(driver._detect_matmul(module(k=64)), "npu3")
    check(k64["l2_k"] == 32, f"npu3, K 64: two K tiles of 32: {k64['l2_k']}")
    epi = driver._matmul_transform_params(
        driver._detect_matmul(module(rest=RELU)), "npu3"
    )
    check(
        epi is not None and epi["tail_lanes"] == 32, "npu3, an epilogue: 32-lane tail"
    )
    tall = dict(m=1024, k=64, n=256, in_elem="i8", out_elem="i32")
    tall.update(k_loop=False, epilogue=False, k_tail=None)
    check(
        driver._matmul_transform_params(tall, "npu3") is None,
        "npu3, a block whose core tiles overflow a core's memory: no schedule",
    )


def check_generation(mt):
    print("afn on the contractions:")
    base = dict(l1_m=16, l1_n=128, l2_k=64, pack_sizes=(8, 64, 32))
    annotate = 'transform.annotate %contracts_afn "fastmath" = %afn'
    check(
        annotate in mt.generate_matmul_transform(**base, contract_afn=True),
        "contract_afn: annotated",
    )
    check(
        "fastmath" not in mt.generate_matmul_transform(**base),
        "by default: not",
    )
    print("the epilogue tail on 64-wide packs:")
    ep = mt.generate_matmul_transform(**base, epilogue=True, tail_lanes=32)
    check("tile_sizes [1, 1, 1, 32]" in ep, "each op is half a packed row")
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

    # A packed tile allocated with no memory space is in L3, where a core
    # cannot read it.
    l3_tile = re.compile(r"memref\.alloc\(\)[^\n]*: memref<(\d+x){4}\w+>\n")
    print("tutorial 03's kernel, normalized, through the schedule:")
    shapes = ((256, 256, 100), (256, 256, 78), (300, 200, 228), (256, 256, 1000))
    for target, shape in [("npu2", s) for s in shapes] + [("npu3", s) for s in shapes]:
        r, _, _ = tb.run(*shape)
        if r is None:
            check(False, f"{shape}: normalized")
            continue
        src, _, _, _, k_tail = r
        info = driver._detect_matmul(src.decode(), k_tail=k_tail)
        params = driver._matmul_transform_params(info, target)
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
            check(
                herds > 0 and not l3_tile.search(str(m)),
                f"{target} {shape}, K tail {k_tail}: the schedule applies, "
                "packed tiles in L1",
            )
        except Exception as e:
            check(False, f"{shape}: {type(e).__name__}: {str(e)[:200]}")


def check_options():
    from triton.backends.amd_triton_npu.compiler import NPUOptions

    print("options:")
    try:
        NPUOptions(matrix_instr_nonkdim=16, waves_per_eu=2, kpack=2)
        check(True, "AMD GPU tuning knobs are accepted")
    except TypeError as e:
        check(False, f"AMD GPU tuning knobs are accepted: {e}")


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
    check_options()
    if failures:
        print(f"{len(failures)} check(s) failed")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
