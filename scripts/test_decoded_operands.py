#!/usr/bin/env python3
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Checks for the rewrite of the decodes feeding a matmul
(amd_triton_npu/backend/decoded_operands.py), on what triton-shared makes of
tutorial 10's `tl.dot_scaled` of two mxfp4 operands: each operand decoded by
one generic from its bytes (two e2m1 values each, along K) and its scales.

The cores vectorize a decode a block at a time. That needs, after the
rewrite: inputs read through projected permutations once a block's dims are
tiled to one; the nibble of a byte chosen by a dim of its own (a constant
once vectorized), not by a remainder of an index; and the scale, one per row
of a block, converted once per scale by a generic of its own rather than
once per element.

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


# triton-shared --triton-arith-to-linalg on tt.dot_scaled %a scale %as, %b
# scale %bs (lhs = rhs = e2m1): A is 32x64 e2m1 (32x32 bytes, K packed), B is
# 64x32 (32x32 bytes, K packed), one e8m0 scale per 32 values along K.
MXFP4 = """
#bytes_a = affine_map<(d0, d1) -> (d0, d1 floordiv 2)>
#scale_a = affine_map<(d0, d1) -> (d0, d1 floordiv 32)>
#id = affine_map<(d0, d1) -> (d0, d1)>
#bytes_b = affine_map<(d0, d1) -> (d0 floordiv 2, d1)>
#scale_b = affine_map<(d0, d1) -> (d1, d0 floordiv 32)>
func.func @mxfp4(%a: tensor<32x32xi8>, %as: tensor<32x2xi8>,
                 %b: tensor<32x32xi8>, %bs: tensor<32x2xi8>,
                 %acc: tensor<32x32xf32>) -> tensor<32x32xf32> {
  %nan = arith.constant 0x7FC0 : bf16
  %m1 = arith.constant -1 : i8
  %sign = arith.constant -32768 : i16
  %c8 = arith.constant 8 : i16
  %c1 = arith.constant 1 : i16
  %c0_16 = arith.constant 0 : i16
  %half = arith.constant 16128 : i16
  %c6 = arith.constant 6 : i16
  %c7 = arith.constant 7 : i16
  %c64 = arith.constant 64 : i16
  %c15 = arith.constant 15 : i8
  %c0_8 = arith.constant 0 : i8
  %c4 = arith.constant 4 : i8
  %c0 = arith.constant 0 : index
  %c2 = arith.constant 2 : index
  %ea = tensor.empty() : tensor<32x64xbf16>
  %da = linalg.generic {indexing_maps = [#bytes_a, #scale_a, #id], iterator_types = ["parallel", "parallel"]} ins(%a, %as : tensor<32x32xi8>, tensor<32x2xi8>) outs(%ea : tensor<32x64xbf16>) {
  ^bb0(%in: i8, %s: i8, %out: bf16):
    BODY(1)
  } -> tensor<32x64xbf16>
  %eb = tensor.empty() : tensor<64x32xbf16>
  %db = linalg.generic {indexing_maps = [#bytes_b, #scale_b, #id], iterator_types = ["parallel", "parallel"]} ins(%b, %bs : tensor<32x32xi8>, tensor<32x2xi8>) outs(%eb : tensor<64x32xbf16>) {
  ^bb0(%in: i8, %s: i8, %out: bf16):
    BODY(0)
  } -> tensor<64x32xbf16>
  %r = linalg.matmul ins(%da, %db : tensor<32x64xbf16>, tensor<64x32xbf16>) outs(%acc : tensor<32x32xf32>) -> tensor<32x32xf32>
  return %r : tensor<32x32xf32>
}
"""

# The decode of one element: the byte's low or high 4 bits as the index along
# K is even or odd, e2m1 to bf16, times the scale (0: 2^-127, 0xFF: NaN).
BODY = """%k = linalg.index {k} : index
    %odd = arith.remui %k, %c2 : index
    %isodd = arith.cmpi ne, %odd, %c0 : index
    %shift = arith.select %isodd, %c4, %c0_8 : i8
    %sh = arith.shrui %in, %shift : i8
    %nib = arith.andi %sh, %c15 : i8
    %n = arith.extui %nib : i8 to i16
    %m = arith.andi %n, %c7 : i16
    %m64 = arith.shli %m, %c6 : i16
    %normal = arith.addi %m64, %half : i16
    %zero = arith.cmpi eq, %m, %c0_16 : i16
    %one = arith.cmpi eq, %m, %c1 : i16
    %mag1 = arith.select %one, %half, %normal : i16
    %mag = arith.select %zero, %c0_16, %mag1 : i16
    %neg = arith.cmpi uge, %n, %c8 : i16
    %sg = arith.select %neg, %sign, %c0_16 : i16
    %bits = arith.ori %mag, %sg : i16
    %v = arith.bitcast %bits : i16 to bf16
    %s16 = arith.extui %s : i8 to i16
    %e = arith.shli %s16, %c7 : i16
    %tiny = arith.cmpi eq, %s, %c0_8 : i8
    %ebits = arith.select %tiny, %c64, %e : i16
    %sc = arith.bitcast %ebits : i16 to bf16
    %isnan = arith.cmpi eq, %s, %m1 : i8
    %scale = arith.select %isnan, %nan, %sc : bf16
    %x = arith.mulf %v, %scale : bf16
    linalg.yield %x : bf16"""


# `tl.dot(a.to(tl.bfloat16), b)` of an f32 A: converted elementwise, read
# through the identity, which the matmul schedule packs as it is.
CONVERTED = """
#id = affine_map<(d0, d1) -> (d0, d1)>
func.func @converted(%a: tensor<32x64xf32>, %b: tensor<64x32xbf16>,
                     %acc: tensor<32x32xf32>) -> tensor<32x32xf32> {
  %e = tensor.empty() : tensor<32x64xbf16>
  %ca = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]} ins(%a : tensor<32x64xf32>) outs(%e : tensor<32x64xbf16>) {
  ^bb0(%in: f32, %out: bf16):
    %x = arith.truncf %in : f32 to bf16
    linalg.yield %x : bf16
  } -> tensor<32x64xbf16>
  %r = linalg.matmul ins(%ca, %b : tensor<32x64xbf16>, tensor<64x32xbf16>) outs(%acc : tensor<32x32xf32>) -> tensor<32x32xf32>
  return %r : tensor<32x32xf32>
}
"""


def mxfp4_k32():
    """MXFP4 with K of 32: one scale along K, scales of 32 x 1."""
    text = MXFP4.replace("BODY(1)", BODY.format(k=1)).replace(
        "BODY(0)", BODY.format(k=0)
    )
    for old, new in (
        (
            "%a: tensor<32x32xi8>, %as: tensor<32x2xi8>",
            "%a: tensor<32x16xi8>, %as: tensor<32x1xi8>",
        ),
        (
            "%b: tensor<32x32xi8>, %bs: tensor<32x2xi8>",
            "%b: tensor<16x32xi8>, %bs: tensor<32x1xi8>",
        ),
        (
            "%as : tensor<32x32xi8>, tensor<32x2xi8>",
            "%as : tensor<32x16xi8>, tensor<32x1xi8>",
        ),
        (
            "%bs : tensor<32x32xi8>, tensor<32x2xi8>",
            "%bs : tensor<16x32xi8>, tensor<32x1xi8>",
        ),
        ("tensor<32x64xbf16>", "tensor<32x32xbf16>"),
        ("tensor<64x32xbf16>", "tensor<32x32xbf16>"),
    ):
        assert old in text, old
        text = text.replace(old, new)
    return text


def evaluate(e, point):
    """The affine expression `e` at the dims' values `point`."""
    from air.ir import (
        AffineAddExpr,
        AffineCeilDivExpr,
        AffineConstantExpr,
        AffineDimExpr,
        AffineFloorDivExpr,
        AffineModExpr,
        AffineMulExpr,
    )

    e = e.maybe_downcast()
    if isinstance(e, AffineDimExpr):
        return point[e.position]
    if isinstance(e, AffineConstantExpr):
        return e.value
    lhs, rhs = evaluate(e.lhs, point), evaluate(e.rhs, point)
    if isinstance(e, AffineAddExpr):
        return lhs + rhs
    if isinstance(e, AffineMulExpr):
        return lhs * rhs
    if isinstance(e, AffineModExpr):
        return lhs % rhs
    if isinstance(e, AffineFloorDivExpr):
        return lhs // rhs
    if isinstance(e, AffineCeilDivExpr):
        return -(-lhs // rhs)
    raise ValueError(e)


def reads_in_bounds(op):
    """Whether every input of the generic `op` is read within its shape at
    every point of the iteration space (that of its output)."""
    import itertools

    maps = maps_of(op)
    space = list(op.results[0].type.shape)
    for point in itertools.product(*map(range, space)):
        for m, v in zip(maps[:-1], op.operands):
            shape = list(v.type.shape)
            idx = [evaluate(e, point) for e in m.results]
            if any(not 0 <= i < n for i, n in zip(idx, shape)):
                return False
    return True


def walk(op):
    for region in op.regions:
        for block in region.blocks:
            for o in block.operations:
                yield o
                yield from walk(o)


def maps_of(op):
    from air.ir import AffineMapAttr, ArrayAttr

    return [AffineMapAttr(m).value for m in ArrayAttr(op.attributes["indexing_maps"])]


def within_block(m, outer):
    """Each result of `m` a function of the `outer` dims alone, or one other
    dim, no dim twice."""
    from air.ir import AffineDimExpr
    from triton.backends.amd_triton_npu import decoded_operands

    dims = []
    for e in m.results:
        if decoded_operands._dims_of(e) <= outer:
            continue
        e = e.maybe_downcast()
        if not isinstance(e, AffineDimExpr):
            return False
        dims.append(e.position)
    return len(dims) == len(set(dims))


def body_ops(op):
    return [o.operation for o in op.regions[0].blocks[0].operations]


def main():
    try:
        from air.ir import Context, Location, Module
        from triton.backends.amd_triton_npu import decoded_operands
    except ImportError as e:
        print(f"skipped: {e}")
        return 77

    with Context() as ctx, Location.unknown():
        ctx.allow_unregistered_dialects = True
        flags = decoded_operands.decoded_operands(Module.parse(CONVERTED))
        check(flags is None, f"an operand converted elementwise: not a decode: {flags}")

    text = MXFP4.replace("BODY(1)", BODY.format(k=1)).replace(
        "BODY(0)", BODY.format(k=0)
    )
    print("a decode the kernel also returns:")
    with Context() as ctx, Location.unknown():
        ctx.allow_unregistered_dialects = True
        both = text.replace(
            "-> tensor<32x32xf32> {", "-> (tensor<32x32xf32>, tensor<32x64xbf16>) {"
        ).replace(
            "return %r : tensor<32x32xf32>",
            "return %r, %da : tensor<32x32xf32>, tensor<32x64xbf16>",
        )
        flags = decoded_operands.decoded_operands(Module.parse(both))
        check(flags == ((), ("i8", "i8")), f"  only B's decode rewritten: {flags}")

    print("K of 32 (scales of 32 x 1):")
    with Context() as ctx, Location.unknown():
        ctx.allow_unregistered_dialects = True
        module = Module.parse(mxfp4_k32())
        decoded_operands.rewrite(module, b_k_contiguous=True)
        module.operation.verify()
        generics = [
            o
            for o in walk(module.operation)
            if o.name == "linalg.generic"
            and any(
                k in o.attributes
                for m in decoded_operands.DECODED
                for k in (m, m + "_input")
            )
        ]
        check(
            len(generics) == 4, f"  two decodes, two scale conversions: {len(generics)}"
        )
        check(
            all(reads_in_bounds(o) for o in generics),
            "  each input read within its shape",
        )

    with Context() as ctx, Location.unknown():
        ctx.allow_unregistered_dialects = True
        module = Module.parse(text)
        print("detection:")
        flags = decoded_operands.decoded_operands(module)
        check(flags == (("i8", "i8"), ("i8", "i8")), f"both operands decoded: {flags}")

        tiles, kinds = decoded_operands.rewrite(module, b_k_contiguous=True)
        module.operation.verify()
        ops = list(walk(module.operation))
        decodes = {
            mark: next(o for o in ops if mark in o.attributes)
            for mark in decoded_operands.DECODED
        }
        scales = {
            mark: [o for o in ops if mark + "_input" in o.attributes]
            for mark in decoded_operands.DECODED
        }

        for idx, mark in enumerate(decoded_operands.DECODED):
            side = "AB"[idx]
            print(f"{side}'s decode:")
            decode = decodes[mark]
            maps = maps_of(decode)
            rank = maps[-1].n_dims
            # [K/8, M/8 | N/8, 8 (row), 4 (byte), 2 (nibble)], K innermost
            check(rank == 5, f"split within a block: {rank} dims")
            check(
                tiles[idx] == (1, 1, 4),
                f"a part of a block at a time, 4 rows of 8 values: {tiles[idx]}",
            )
            # once the blocks' dims are tiled to one (and dropped), each
            # result a constant or one of a block's dims, none twice
            ok = all(within_block(m, outer={0, 1}) for m in maps[:-1])
            check(ok, "inputs read through a dim each within a block")
            names = [o.name for o in body_ops(decode)]
            check(
                "arith.remui" not in names,
                "the nibble chosen by a dim, not a remainder",
            )
            kind = kinds[idx][1]
            check(
                len(scales[mark]) == 1 and isinstance(kind, tuple) and kind[1],
                f"the scale converted by a generic of its own: {kind}",
            )
            if scales[mark]:
                s = scales[mark][0]
                check(
                    all(str(m) == str(maps_of(s)[-1]) for m in maps_of(s)),
                    "  elementwise over the scales",
                )
                check(
                    str(s.results[0].type).endswith("xbf16>"),
                    f"  to bf16: {s.results[0].type}",
                )
                shape = list(s.results[0].type.shape)
                per_tile = 1
                for n in shape[len(kind[0]) :]:
                    per_tile *= n
                check(
                    len(kind[0]) < len(shape) and per_tile <= 32,
                    f"  a vector of at most 32 at a time: {kind[0]} of {shape}",
                )
                check(
                    "arith.mulf" in names and "arith.bitcast" in names,
                    "  the decode multiplies by the converted scale",
                )
            check(
                kinds[idx][0] is True,
                "the bytes read through a view of the tensor loaded",
            )

    check_through_driver()

    if failures:
        print(f"{len(failures)} check(s) failed")
        return 1
    print("all checks passed")
    return 0


class _Captured(Exception):
    pass


def check_through_driver():
    """Tutorial 10's kernel, from the example, through the driver up to its
    matmul schedule, which is then applied here: the packed accumulator in L1
    (a core's local memory) whether K takes two steps or one (a K loop that
    triton-shared folds away). Skipped without triton and torch."""
    import importlib.util
    import tempfile

    os.environ.setdefault("AMD_TRITON_NPU_TARGET", "npu2")
    os.environ["AMD_TRITON_NPU_COMPILE_ONLY"] = "1"
    try:
        import triton.backends.amd_triton_npu.driver as driver
        from air.compiler.util import run_transform
        from air.ir import Context, Module
    except ImportError as e:
        print(f"through the driver: skipped: {e}")
        return
    path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..",
        "examples",
        "tutorials",
        "10-block-scaled-matmul.py",
    )
    try:
        spec = importlib.util.spec_from_file_location("tutorial10", path)
        example = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(example)
    except ImportError as e:
        print(f"through the driver: skipped: {e}")
        return

    original = driver.run_transform

    def capture(script, payload):
        if "decoded_lhs" in str(script):
            raise _Captured(str(script), str(payload))
        return original(script, payload)

    print("through the driver:")
    driver.run_transform = capture
    try:
        for k in (512, 256):
            with tempfile.TemporaryDirectory() as tmp:
                os.environ["TRITON_CACHE_DIR"] = os.path.join(tmp, "cache")
                os.environ["AMD_TRITON_NPU_AIR_PROJECT_PATH"] = os.path.join(tmp, "ir")
                try:
                    example.run(256, 256, k, 16)
                    check(False, f"K {k}: the decoded matmul's schedule")
                    continue
                except _Captured as c:
                    script, payload = c.args
            with Context():
                module = Module.parse(payload)
                run_transform(Module.parse(script), module)
                text = str(module)
            accs = [
                line
                for line in text.splitlines()
                if "memref.alloc()" in line and "x8x8xf32" in line
            ]
            check(
                accs and all("xf32, 2" in a for a in accs),
                f"K {k}: the packed accumulator in L1: {accs}",
            )
    finally:
        driver.run_transform = original


if __name__ == "__main__":
    sys.exit(main())
