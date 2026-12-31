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
  blocks; for a launch where they pass M it is not;
- a persistent program's block a core holds is not split; one it does not
  is split in the fewest parts that fit, the larger dim halved first;
- the rest of a packed tile the host fills part of is boxes covering exactly
  the elements outside the part;
- a tile wholly past the matrix moves back as far as its end passes the
  edge, a partial one as far as its part falls short, a whole one not;
- a core buffer copied whole into another, then only read, is read in place
  when nothing writes the first after the copy; not when something does,
  or when the second is read outside the copy's block;
- a tile whose values depend on its position or its program (a seed of the
  program's id, linalg.index) is not moved to another window.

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
        signature={
            "x_ptr": "*fp32",
            "y_ptr": "*fp32",
            "M": "i32",
            "BLOCK": "constexpr",
        },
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


print("A persistent program's block split among sub-programs:")
BLOCKS = """
func.func @k(%a: tensor<{m}x{k}xf16>, %b: tensor<{k}x{n}xf16>, %c: memref<*xf16>,
             %t: i32) {{
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %z = arith.constant 0.0 : f32
  %e = tensor.empty() : tensor<{m}x{n}xf32>
  %f = linalg.fill ins(%z : f32) outs(%e : tensor<{m}x{n}xf32>) -> tensor<{m}x{n}xf32>
  scf.for %j = %c0 to %t step %c1 : i32 {{
    %p = scf.for %i = %c0 to %t step %c1 iter_args(%acc = %f) -> (tensor<{m}x{n}xf32>) : i32 {{
      %q = linalg.matmul ins(%a, %b : tensor<{m}x{k}xf16>, tensor<{k}x{n}xf16>)
          outs(%acc : tensor<{m}x{n}xf32>) -> tensor<{m}x{n}xf32>
      scf.yield %q : tensor<{m}x{n}xf32>
    }}
    %o = tensor.empty() : tensor<{m}x{n}xf16>
    %h = linalg.generic {{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
        affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]}}
        ins(%p : tensor<{m}x{n}xf32>) outs(%o : tensor<{m}x{n}xf16>) {{
    ^bb0(%x: f32, %y: f16):
      %r = arith.truncf %x : f32 to f16
      linalg.yield %r : f16
    }} -> tensor<{m}x{n}xf16>
    %v = memref.reinterpret_cast %c to offset: [0], sizes: [{m}, {n}], strides: [{n}, 1]
        : memref<*xf16> to memref<{m}x{n}xf16, strided<[{n}, 1]>>
    bufferization.materialize_in_destination %h in writable %v
        : (tensor<{m}x{n}xf16>, memref<{m}x{n}xf16, strided<[{n}, 1]>>) -> ()
  }}
  return
}}
"""
for (m_, n_, k_), want in (
    ((64, 64, 64), None),
    ((128, 128, 64), (2, 2)),
    ((128, 256, 64), (2, 4)),
):
    got = drv._block_parts(BLOCKS.format(m=m_, n=n_, k=k_))
    check(got == want, f"{m_}x{n_}x{k_} f16: {want} ({got})")

print("The rest of a packed tile the host fills part of:")


def rest_exact(extents, dims, tiles, perm, shape):
    import itertools

    import numpy as np

    rank = len(extents)
    inside = np.zeros(shape, bool)
    cover = np.zeros(shape, int)
    for at in itertools.product(*[range(n) for n in shape]):
        inside[at] = all(
            at[perm.index(d)] * tiles[dims.index(d)] + at[rank + dims.index(d)]
            < extents[d]
            for d in range(rank)
        )
    for offs, sizes in drv._packed_rest(extents, dims, tiles, perm, shape):
        cover[tuple(slice(o, o + z) for o, z in zip(offs, sizes))] += 1
    return bool(((cover == 1) == ~inside).all() and (cover <= 1).all())


for args in (
    ([48, 64], [0, 1], [8, 8], [0, 1], [8, 8, 8, 8]),
    ([44, 36], [0, 1], [8, 8], [1, 0], [8, 8, 8, 8]),
    ([5, 3], [1, 0], [4, 2], [1, 0], [2, 4, 4, 2]),
    ([64, 64], [0, 1], [8, 8], [0, 1], [8, 8, 8, 8]),
):
    check(rest_exact(*args), f"extents {args[0]}: each element outside once")

print("How far a tile passes the matrix's edge:")
EDGE = """
func.func @k(%s: index) -> index {
  %c32 = arith.constant 32 : index
  %c64 = arith.constant 64 : index
  %e = arith.addi %s, %c64 : index
  %lo = arith.minsi %e, %c32 : index
  %hi = arith.maxsi %lo, %s : index
  %x = arith.subi %hi, %s : index
  return %x : index
}
"""


def past_edge(start):
    from air.dialects import arith, func as fn
    from air.ir import InsertionPoint, IntegerAttr, IndexType, Location

    with Context() as ctx, Location.unknown():
        m = Module.parse(EDGE)
        f = _kernel_func(m)
        block = f.regions[0].blocks[0]
        ret = list(block.operations)[-1]
        with InsertionPoint(ret):
            c = arith.ConstantOp(
                IndexType.get(), IntegerAttr.get(IndexType.get(), start)
            )
            block.arguments[0].replace_all_uses_with(c.result)
            back = drv._past_edge(ret.operands[0], 64)
        ret.operands[0] = back
        air.passmanager.PassManager.parse(
            "builtin.module(canonicalize)", context=ctx
        ).run(m.operation)
        cst = [o for o in _kernel_func(m).regions[0].blocks[0].operations][0]
        return IntegerAttr(cst.attributes["value"]).value


for start, want in ((96, 128), (0, 32), (-64, 0)):
    got = past_edge(start)
    check(got == want, f"a 64 tile from {start}, edge 32: back {want} ({got})")

print("A core buffer copied whole into another, then only read:")
SHARE = """
func.func @k(%h: memref<6x8xbf16>, %n: index) -> vector<8xbf16> {{
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %z = arith.constant 0.0 : bf16
  %a = memref.alloc() : memref<8x8xbf16, 2 : i32>
  %pa = memref.subview %a[0, 0] [6, 8] [1, 1]
      : memref<8x8xbf16, 2 : i32> to memref<6x8xbf16, strided<[8, 1]>, 2 : i32>
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%v = %z) -> (bf16) {{
    memref.copy %h, %pa : memref<6x8xbf16> to memref<6x8xbf16, strided<[8, 1]>, 2 : i32>
    %b = memref.alloc() : memref<8x8xbf16, 2 : i32>
    memref.copy %a, %b : memref<8x8xbf16, 2 : i32> to memref<8x8xbf16, 2 : i32>
    %pb = memref.subview %b[0, 0] [6, 8] [1, 1]
        : memref<8x8xbf16, 2 : i32> to memref<6x8xbf16, strided<[8, 1]>, 2 : i32>
    memref.copy %pa, %pb : memref<6x8xbf16, strided<[8, 1]>, 2 : i32>
        to memref<6x8xbf16, strided<[8, 1]>, 2 : i32>
    %x = memref.load %b[%c0, %c0] : memref<8x8xbf16, 2 : i32>
    {after}
    memref.dealloc %b : memref<8x8xbf16, 2 : i32>
    scf.yield %x : bf16
  }}
  %w = vector.broadcast %r : bf16 to vector<8xbf16>
  return %w : vector<8xbf16>
}}
"""


def shared(after):
    with Context():
        m = Module.parse(SHARE.format(after=after))
        drv._share_refilled_tiles(m)
        return str(m)


text = shared("")
check(
    text.count("memref.alloc()") == 1 and text.count("memref.copy") == 1,
    "read in place: the second buffer and both copies gone",
)
text = shared("memref.store %z, %a[%c0, %c0] : memref<8x8xbf16, 2 : i32>")
check(
    text.count("memref.alloc()") == 2,
    "the first written after the copy: left as it is",
)

# Both buffers outside the loop the copy is in; after the loop, the first is
# written and the second read: the read wants the copy's snapshot.
OUTSIDE = """
func.func @k(%h: memref<8x8xbf16>, %n: index) -> bf16 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %z = arith.constant 0.0 : bf16
  %a = memref.alloc() : memref<8x8xbf16, 2 : i32>
  %b = memref.alloc() : memref<8x8xbf16, 2 : i32>
  scf.for %i = %c0 to %n step %c1 {
    memref.copy %h, %a : memref<8x8xbf16> to memref<8x8xbf16, 2 : i32>
    memref.copy %a, %b : memref<8x8xbf16, 2 : i32> to memref<8x8xbf16, 2 : i32>
  }
  memref.store %z, %a[%c0, %c0] : memref<8x8xbf16, 2 : i32>
  %x = memref.load %b[%c0, %c0] : memref<8x8xbf16, 2 : i32>
  memref.dealloc %b : memref<8x8xbf16, 2 : i32>
  return %x : bf16
}
"""
with Context():
    m = Module.parse(OUTSIDE)
    drv._share_refilled_tiles(m)
    text = str(m)
check(
    text.count("memref.alloc()") == 2,
    "the second read outside the copy's block: left as it is",
)

# A tile from a buffer and a seed, added elementwise: SEED is the seed's
# value, BODY the add's body (its operands %x and %y).
SEEDED = """
#m = affine_map<(d0, d1) -> (d0, d1)>
func.func @k(%nx: i32, %ny: i32, %nz: i32, %px: i32, %py: i32, %pz: i32)
    -> tensor<4x4xf32> {
  %buf = memref.alloc() : memref<4x4xf32>
  %t = bufferization.to_tensor %buf restrict : memref<4x4xf32> to tensor<4x4xf32>
  %e = tensor.empty() : tensor<4x4xf32>
  %s = SEED
  %f = linalg.fill ins(%s : f32) outs(%e : tensor<4x4xf32>) -> tensor<4x4xf32>
  %g = linalg.generic {indexing_maps = [#m, #m, #m],
      iterator_types = ["parallel", "parallel"]}
      ins(%t, %f : tensor<4x4xf32>, tensor<4x4xf32>) outs(%e : tensor<4x4xf32>) {
  ^bb0(%x: f32, %y: f32, %o: f32):
    BODY
  } -> tensor<4x4xf32>
  return %g : tensor<4x4xf32>
}
"""


def same_at_each_point(
    seed, body="%r = arith.addf %x, %y : f32\n    linalg.yield %r : f32"
):
    with Context():
        m = Module.parse(SEEDED.replace("SEED", seed).replace("BODY", body))
        func = _kernel_func(m)
        ret = list(func.regions[0].blocks[0].operations)[-1]
        pids = list(func.regions[0].blocks[0].arguments)[-3:]
        try:
            drv._tiles(ret.operands[0], pids)
            return True
        except drv._Decline:
            return False


print("A tile's values, the same wherever its window lies:")
check(same_at_each_point("arith.constant 1.0 : f32"), "a constant seed")
check(
    not same_at_each_point("arith.sitofp %px : i32 to f32"),
    "a seed of the program's id: declined",
)
check(
    not same_at_each_point(
        "arith.constant 1.0 : f32",
        "%i = linalg.index 0 : index\n"
        "    %j = arith.index_cast %i : index to i32\n"
        "    %k = arith.sitofp %j : i32 to f32\n"
        "    %r = arith.addf %x, %k : f32\n"
        "    linalg.yield %r : f32",
    ),
    "an add of the element's position: declined",
)
check(
    not same_at_each_point(
        "arith.constant 1.0 : f32",
        "%k = arith.sitofp %py : i32 to f32\n"
        "    %r = arith.addf %x, %k : f32\n"
        "    linalg.yield %r : f32",
    ),
    "an add of the program's id from outside the op: declined",
)


def relowered_wraps(M, N):
    """(wraps lowered for any M and N, wraps lowered again for a launch over
    M x N in 64 x 64 tiles or None when not taken) of a product wrapping its
    operands' rows and columns at M and N, as Triton's matmul tutorial
    does."""
    import triton
    import triton.language as tl
    from triton.backends.amd_triton_npu.compiler import count_wraps

    @triton.jit
    def wrap_tiles(a_ptr, b_ptr, c_ptr, M, N, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        tiles_n = tl.cdiv(N, BLOCK)
        pid_m, pid_n = pid // tiles_n, pid % tiles_n
        offs_m = (pid_m * BLOCK + tl.arange(0, BLOCK)) % M
        offs_n = (pid_n * BLOCK + tl.arange(0, BLOCK)) % N
        k = tl.arange(0, 16)
        a = tl.load(a_ptr + offs_m[:, None] * 16 + k[None, :])
        b = tl.load(b_ptr + k[:, None] * N + offs_n[None, :])
        rm = pid_m * BLOCK + tl.arange(0, BLOCK)
        rn = pid_n * BLOCK + tl.arange(0, BLOCK)
        mask = (rm[:, None] < M) & (rn[None, :] < N)
        tl.store(c_ptr + rm[:, None] * N + rn[None, :], tl.dot(a, b), mask=mask)

    src = triton.compiler.ASTSource(
        fn=wrap_tiles,
        signature={
            "a_ptr": "*bf16",
            "b_ptr": "*bf16",
            "c_ptr": "*fp32",
            "M": "i32",
            "N": "i32",
            "BLOCK": "constexpr",
        },
        constexprs={"BLOCK": 64},
    )
    target = triton.runtime.driver.active.get_current_target()
    k = triton.compile(src, target=target)
    ttir, asm = k.asm["ttir"], k.asm["ttsharedir"]
    grid = (-(-M // 64) * -(-N // 64), 1, 1)
    text = drv.relower(ttir, asm, {3: M, 4: N}, grid, False)
    return count_wraps(asm), None if text is None else count_wraps(text)


print("A kernel wrapping its tiles at M and N, lowered again for a launch:")
before, after = relowered_wraps(256, 256)
check(before > 0, f"lowered for any M and N, its offsets wrap ({before})")
check(after == 0, f"whole tiles: no wrap left, taken ({after})")
_, after = relowered_wraps(300, 256)
check(
    after is None,
    f"300 rows: the last row of tiles still wraps, not taken ({after})",
)

if failures:
    print(f"{len(failures)} check(s) failed")
    sys.exit(1)
print("PASS!")
