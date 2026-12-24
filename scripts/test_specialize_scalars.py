#!/usr/bin/env python3
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Checks for the launch-time specialization of a kernel's linalg module
(`specialize` in amd_triton_npu/backend/codegen.py).

The NPU module is compiled for one launch, and its host-memory transfers,
runtime sequence and loops are static. `kernel_static_params` finds the
integer arguments that reach an operand that must be static. The driver
compiles those in as constants, and also every other scalar argument the
kernel uses (`_used_scalar`): the launchers pass the kernel only its buffers,
so a scalar used only in the cores' arithmetic (an epsilon, a scale) has no
other way to the cores. A size or a condition that is still computed is
evaluated over every program of the grid and every loop iteration, and
becomes a constant when it takes one value.

Runs on IR fixtures with the air Python bindings; no NPU. Exits 77 when air
is not installed.
"""

import sys

failures = []


def check(ok, what):
    print(f"  {'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        failures.append(what)


# The last six arguments are triton-shared's: num_programs x, y, z and
# program_id x, y, z. %arg1 (K) bounds the loop, %arg2 (stride) is a
# host-memory stride, %arg3 (row) only offsets the host-memory access, %arg4
# (scale) and %arg6 only enter the cores' arithmetic, %arg5 (n) sizes a view.
ARGS = """
func.func @k(%arg0: memref<*xf32>, %arg1: i32, %arg2: i32, %arg3: i32,
             %arg4: f32, %arg5: i32, %arg6: i32,
             %nx: i32, %ny: i32, %nz: i32, %px: i32, %py: i32, %pz: i32) {
  %c0 = arith.constant 0 : index
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %stride = arith.index_cast %arg2 : i32 to index
  %row = arith.index_cast %arg3 : i32 to index
  %off = arith.muli %row, %stride : index
  %n = arith.index_cast %arg5 : i32 to index
  %bias = arith.sitofp %arg6 : i32 to f32
  scf.for %i = %c0_i32 to %arg1 step %c1_i32 : i32 {
    %v = memref.reinterpret_cast %arg0 to offset: [%off], sizes: [64, 64],
        strides: [%stride, 1]
        : memref<*xf32> to memref<64x64xf32, strided<[?, 1], offset: ?>>
    %s = memref.subview %v[0, 0] [%n, 64] [1, 1]
        : memref<64x64xf32, strided<[?, 1], offset: ?>>
        to memref<?x64xf32, strided<[?, 1], offset: ?>>
    %x = memref.load %s[%c0, %c0] : memref<?x64xf32, strided<[?, 1], offset: ?>>
    %y = arith.mulf %x, %arg4 : f32
    %z = arith.addf %y, %bias : f32
    memref.store %z, %s[%c0, %c0] : memref<?x64xf32, strided<[?, 1], offset: ?>>
  }
  return
}
"""

# The rows a program's tile has: min(M - pid * 256, 256), with M = %arg1; and
# a K mask on the loop variable (min(512 - 64 k, 64)), and a size computed
# from a loop-carried offset (the wrap of a % M load).
UNIFORM = """
func.func @u(%arg0: memref<*xf32>, %arg1: i32,
             %nx: i32, %ny: i32, %nz: i32, %px: i32, %py: i32, %pz: i32) {
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c256 = arith.constant 256 : index
  %c512 = arith.constant 512 : index
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %c8_i32 = arith.constant 8 : i32
  %c64_i32 = arith.constant 64 : i32
  %c256_i32 = arith.constant 256 : i32
  %c512_i32 = arith.constant 512 : i32
  %m = arith.index_cast %arg1 : i32 to index
  %p = arith.muli %px, %c256_i32 : i32
  %pi = arith.index_cast %p : i32 to index
  %left = arith.subi %m, %pi : index
  %rows = arith.minsi %left, %c256 : index
  %v = memref.reinterpret_cast %arg0 to offset: [%pi], sizes: [%rows, 64],
      strides: [64, 1] : memref<*xf32> to memref<?x64xf32, strided<[64, 1], offset: ?>>
  %r = scf.for %k = %c0_i32 to %c8_i32 step %c1_i32 iter_args(%o = %pi) -> (index) : i32 {
    %km = arith.muli %k, %c64_i32 : i32
    %kl = arith.subi %c512_i32, %km : i32
    %kli = arith.index_cast %kl : i32 to index
    %kc = arith.minsi %kli, %c64 : index
    %w0 = arith.remsi %o, %c512 : index
    %w1 = arith.addi %w0, %c256 : index
    %w2 = arith.minsi %w1, %c512 : index
    %w = arith.subi %w2, %w0 : index
    %s = memref.subview %v[0, 0] [%w, %kc] [1, 1]
        : memref<?x64xf32, strided<[64, 1], offset: ?>>
        to memref<?x?xf32, strided<[64, 1], offset: ?>>
    %x = memref.load %s[%c0, %c0] : memref<?x?xf32, strided<[64, 1], offset: ?>>
    memref.store %x, %s[%c0, %c0] : memref<?x?xf32, strided<[64, 1], offset: ?>>
    %o2 = arith.addi %o, %c512 : index
    scf.yield %o2 : index
  }
  return
}
"""


# %arg1 squared 25 times, used only in the cores' arithmetic: each square
# uses its operand twice.
SQUARES = (
    """
func.func @q(%arg0: memref<*xi32>, %arg1: i32,
             %nx: i32, %ny: i32, %nz: i32, %px: i32, %py: i32, %pz: i32) {
  %c0 = arith.constant 0 : index
  %x0 = arith.addi %arg1, %arg1 : i32
"""
    + "".join(f"  %x{i + 1} = arith.muli %x{i}, %x{i} : i32\n" for i in range(25))
    + """  %v = memref.reinterpret_cast %arg0 to offset: [0], sizes: [1], strides: [1]
      : memref<*xi32> to memref<1xi32, strided<[1]>>
  memref.store %x25, %v[%c0] : memref<1xi32, strided<[1]>>
  return
}
"""
)

# %arg1 starts an offset a loop carries and steps, which sets a host-memory
# access in the loop.
CARRIED = """
func.func @c(%arg0: memref<*xf32>, %arg1: i32,
             %nx: i32, %ny: i32, %nz: i32, %px: i32, %py: i32, %pz: i32) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c64 = arith.constant 64 : index
  %start = arith.index_cast %arg1 : i32 to index
  %r = scf.for %i = %c0 to %c4 step %c1 iter_args(%o = %start) -> (index) {
    %v = memref.reinterpret_cast %arg0 to offset: [%o], sizes: [64], strides: [1]
        : memref<*xf32> to memref<64xf32, strided<[1], offset: ?>>
    %x = memref.load %v[%c0] : memref<64xf32, strided<[1], offset: ?>>
    memref.store %x, %v[%c0] : memref<64xf32, strided<[1], offset: ?>>
    %o2 = arith.addi %o, %c64 : index
    scf.yield %o2 : index
  }
  return
}
"""

# %n = i + 1 in an outer loop over i in [0, 2). An inner loop from 4 i to 4
# runs only at i = 0, where %n sizes a view as 1; after it, %n sizes another
# view as 1 and then 2.
PER_USE = """
func.func @p(%arg0: memref<*xf32>,
             %nx: i32, %ny: i32, %nz: i32, %px: i32, %py: i32, %pz: i32) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c4 = arith.constant 4 : index
  %v = memref.reinterpret_cast %arg0 to offset: [0], sizes: [8], strides: [1]
      : memref<*xf32> to memref<8xf32, strided<[1]>>
  scf.for %i = %c0 to %c2 step %c1 {
    %n = arith.addi %i, %c1 : index
    %lo = arith.muli %i, %c4 : index
    scf.for %j = %lo to %c4 step %c1 {
      %s = memref.subview %v[0] [%n] [1]
          : memref<8xf32, strided<[1]>> to memref<?xf32, strided<[1]>>
      %x = memref.load %s[%c0] : memref<?xf32, strided<[1]>>
      memref.store %x, %s[%c0] : memref<?xf32, strided<[1]>>
    }
    %t = memref.subview %v[0] [%n] [1]
        : memref<8xf32, strided<[1]>> to memref<?xf32, strided<[1]>>
    %y = memref.load %t[%c0] : memref<?xf32, strided<[1]>>
    memref.store %y, %t[%c0] : memref<?xf32, strided<[1]>>
  }
  return
}
"""


# A shift by 32 of an i32, which MLIR leaves unfolded (poison), and the size
# of a rank-reducing subview, whose sizes do not line up with its dims.
SHIFT_AND_RANK_REDUCED = """
func.func @k(%arg0: memref<*xf32>, %n: index, %nx: i32, %ny: i32, %nz: i32,
             %px: i32, %py: i32, %pz: i32) {
  %c1 = arith.constant 1 : i32
  %c32 = arith.constant 32 : i32
  %s = arith.shli %c1, %c32 : i32
  %c0 = arith.constant 0 : index
  %v = memref.reinterpret_cast %arg0 to offset: [0], sizes: [1, %n], strides: [64, 1]
      : memref<*xf32> to memref<1x?xf32, strided<[64, 1]>>
  %r = memref.subview %v[0, 0] [1, %n] [1, 1]
      : memref<1x?xf32, strided<[64, 1]>> to memref<?xf32, strided<[1]>>
  %d = memref.dim %r, %c0 : memref<?xf32, strided<[1]>>
  return
}
"""

# Binary integer ops `_Eval` evaluates, and comparisons by predicate.
BINARY = [
    "addi",
    "subi",
    "muli",
    "divsi",
    "remsi",
    "ceildivsi",
    "floordivsi",
    "divui",
    "remui",
    "minsi",
    "maxsi",
    "minui",
    "maxui",
    "andi",
    "ori",
    "xori",
    "shli",
    "shrsi",
    "shrui",
]
DIVISIONS = {f"arith.{op}" for op in BINARY if "div" in op or "rem" in op}
SHIFTS = {f"arith.{op}" for op in BINARY if op.startswith("sh")}
PREDICATES = ["eq", "ne", "slt", "sle", "sgt", "sge", "ult", "ule", "ugt", "uge"]
SAMPLES = [0, 1, 3, 7, 31, -1, -8, 2147483647, -2147483648]


def check_eval_matches_folding(codegen):
    """`_Eval` gives what MLIR's folding gives, for every op above on every
    pair of i32 samples MLIR folds."""
    import air.passmanager
    from air.ir import Context, Module

    cases = [(f"arith.{op}", op, "i32") for op in BINARY] + [
        (f"arith.cmpi {p},", f"cmpi_{p}", "i1") for p in PREDICATES
    ]
    pairs = [(a, b) for a in SAMPLES for b in SAMPLES]
    body = []
    for i, (a, b) in enumerate(pairs):
        body.append(f"  %a{i} = arith.constant {a} : i32")
        body.append(f"  %b{i} = arith.constant {b} : i32")
        for spelling, name, ty in cases:
            body.append(f"  %{name}_{i} = {spelling} %a{i}, %b{i} : i32")
            body.append(f'  "test.use"(%{name}_{i}) : ({ty}) -> ()')
    text = "func.func @k() {\n" + "\n".join(body) + "\n  return\n}"

    def uses(m):
        block = codegen._kernel_func(m).regions[0].blocks[0]
        return [o.operation for o in block.operations if o.operation.name == "test.use"]

    with Context() as ctx:
        ctx.allow_unregistered_dialects = True
        m = Module.parse(text)
        got = []
        for use in uses(m):
            try:
                got.append(codegen._Eval({}, [codegen.EVAL_BUDGET])(use.operands[0]))
            except codegen._Unknown:
                got.append(None)
        air.passmanager.PassManager.parse(
            "builtin.module(canonicalize)", context=ctx
        ).run(m.operation)
        wrong, unknown, folded = [], [], 0
        for (spelling, i), x, use in zip(
            ((c[0], i) for i in range(len(pairs)) for c in cases), got, uses(m)
        ):
            owner = use.operands[0].owner
            owner = getattr(owner, "operation", owner)
            if owner.name != "arith.constant":
                continue  # not folded: poison, or a division by zero
            value = str(owner.attributes["value"]).split(":")[0].strip()
            want = {"true": 1, "false": 0}.get(value)
            want = int(value) if want is None else want
            folded += 1
            if x is None:
                unknown.append((spelling, pairs[i]))
            elif int(x) != want:
                wrong.append((spelling, pairs[i], x, want))
    check(folded > 2000, f"MLIR folds {folded} of the cases")
    check(not wrong, f"_Eval gives no value MLIR does not: {wrong[:5]}")

    # Unknown is safe (the operand stays computed); it is expected only where
    # the op has no value: a division by zero, a shift by the width or more.
    def undefined(op, b):
        return (op in DIVISIONS and b == 0) or (op in SHIFTS and not 0 <= b < 32)

    check(
        all(undefined(op, b) for op, (a, b) in unknown),
        "_Eval leaves unknown only ops without a value: "
        + str([u for u in unknown if not undefined(u[0], u[1][1])][:5]),
    )


def lines_with(text, word):
    return [l.strip() for l in text.splitlines() if word in l]


def main():
    try:
        from triton.backends.amd_triton_npu import codegen
    except ImportError as e:
        print(f"skipped: {e}")
        return 77

    src = ARGS.encode()
    print("arguments the module needs static:")
    params, _ = codegen.kernel_static_params(src)
    check(1 in params, "a loop bound (K)")
    check(2 in params, "a host-memory stride")
    check(3 in params, "a host-memory offset")
    check(5 in params, "a view's size")
    check(4 not in params, "a float used only in the cores' arithmetic: not")
    check(6 not in params, "an integer used only in the cores' arithmetic: not")
    check(0 not in params, "the buffer: not")

    print("specialized:")
    out = codegen.specialize(src, {1: 8, 2: 512, 3: 3, 5: 48}, (1, 1, 1)).decode()
    loop = lines_with(out, "scf.for")[0]
    cast = lines_with(out, "reinterpret_cast")[0]
    view = lines_with(out, "memref.subview")[0]
    check("to %c8_i32" in loop, f"the loop runs to the constant 8: {loop}")
    check(
        "offset: [1536]" in cast and "strides: [512, 1]" in cast,
        f"the host access at offset 3 * 512 with stride 512: {cast}",
    )
    check("[48, 64]" in view, f"the view is 48 x 64: {view}")
    check(
        "%arg4" in out and "%arg6" in out,
        "the arguments used only in the cores are still used",
    )
    check(
        "func.func @k(%arg0: memref<*xf32>, %arg1: i32" in out,
        "the function keeps its signature (the launcher still passes them)",
    )

    print("scalar arguments the kernel uses (compiled in at launch):")
    from triton.backends.amd_triton_npu import driver

    used = [k for k in range(7) if driver._used_scalar(ARGS.encode(), k)]
    check(
        4 in used and 6 in used,
        f"those used only in the cores' arithmetic, a float and an integer: {used}",
    )
    check(not driver._used_scalar(ARGS.encode(), 99), "a position past the arguments")

    print("sizes over the grid:")
    src = UNIFORM.encode()
    params, computed = codegen.kernel_static_params(src)
    check(computed, "computed sizes are found")
    out = codegen.specialize(src, {1: 512}, (2, 1, 1)).decode()
    cast = lines_with(out, "reinterpret_cast")[0]
    check("sizes: [256, 64]" in cast, f"M=512, 2 programs: 256 rows each: {cast}")
    check(
        "?x" not in out and "x?" not in out,
        "the K mask (loop variable) and the wrap (loop-carried offset) fold: "
        "no dynamic size is left",
    )
    out = codegen.specialize(src, {1: 640}, (3, 1, 1)).decode()
    cast = lines_with(out, "reinterpret_cast")[0]
    check(
        "sizes: [256, 64]" not in cast and "sizes: [128, 64]" not in cast,
        f"M=640, 3 programs: 256, 256, 128 rows stay computed: {cast}",
    )

    print("an argument squared 25 times, used only in the cores:")
    import time

    start = time.time()
    params, _ = codegen.kernel_static_params(SQUARES.encode())
    took = time.time() - start
    check(1 not in params, "not static")
    check(took < 5, f"found in {took:.2f} s, each value visited once")

    print("an offset a loop carries from an argument:")
    params, _ = codegen.kernel_static_params(CARRIED.encode())
    check(1 in params, "static")

    print("a size uniform at one use and not at another:")
    out = codegen.specialize(PER_USE.encode(), {}, (1, 1, 1)).decode()
    views = lines_with(out, "memref.subview")
    check(
        len(views) == 2 and "[1]" in views[0] and "[%" in views[1],
        f"1 in the inner loop, still computed after it: {views}",
    )

    print("integer arithmetic as MLIR folds it:")
    check_eval_matches_folding(codegen)

    print("values the evaluation does not take:")
    from air.ir import Context, Module

    with Context():
        m = Module.parse(SHIFT_AND_RANK_REDUCED)
        func = codegen._kernel_func(m)
        ops = [o for o in func.regions[0].blocks[0].operations]
        shift = next(o for o in ops if o.operation.name == "arith.shli")
        dim = next(o for o in ops if o.operation.name == "memref.dim")
        for what, op in (
            ("a shift by the width", shift),
            ("a rank-reducing view's size", dim),
        ):
            try:
                codegen._Eval({}, [codegen.EVAL_BUDGET])(op.result)
                check(False, f"{what}: evaluated")
            except codegen._Unknown:
                check(True, f"{what}: unknown, not a crash")

    print("program ids of a 2-D grid:")
    with Context():
        m = Module.parse(ARGS)
        func = codegen._kernel_func(m)
        env, programs = codegen.grid_programs(func, (2, 3, 1))
        args = list(func.regions[0].blocks[0].arguments)
        check(
            [env[a] for a in args[-6:-3]] == [2, 3, 1],
            "num_programs x, y, z",
        )
        ids = [tuple(p[a] for a in args[-3:]) for p in programs]
        check(
            sorted(ids) == [(x, y, 0) for x in range(2) for y in range(3)],
            f"every (x, y) once: {ids}",
        )

    if failures:
        print(f"{len(failures)} check(s) failed")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
