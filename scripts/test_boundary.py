#!/usr/bin/env python3
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Checks for the boundary tiles of a matmul (amd_triton_npu/backend/
driver.py, normalize_boundary), on triton-shared's IR of Triton tutorial 03's matmul_kernel
(f16, BLOCK 64 x 64 x 64, GROUP_SIZE_M 6; its 1-D grid, % M / % N wrapped
loads, K mask and masked store as the tutorial writes them).

Specialized for a shape, the kernel is normalized for air-split-launch-for-
padding: its grid becomes the grid of tile coordinates, its loads and store
whole tiles, and the matrix's extents come back as the actual sizes. A shape
that is a multiple of the block is left as it is. A K tail (K not a multiple
of the block) keeps its mask, the masked part being zeros the sum needs: the
K loop's last step is peeled off, and its tiles are the in-bounds part padded
to the pack size, its last, partial pack block copied on its own. A long K
loop takes several steps at a time, the steps left over joining the tail.

Runs on the air Python bindings; no NPU. Exits 77 when air is not installed.
"""

import sys

failures = []


def check(ok, what):
    print(f"  {'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        failures.append(what)


# matmul_kernel(a, b, c, M, N, K, stride_am, stride_bk, stride_cm; the
# strides along K, N and N are 1 and specialized away) and triton-shared's
# six grid arguments.
TUT03 = """
#map = affine_map<(d0, d1) -> (d0, d1)>
module attributes {tt.allow_non_pow2} {
  func.func @matmul_kernel(%arg0: memref<*xf16> {tt.divisibility = 16 : i32}, %arg1: memref<*xf16> {tt.divisibility = 16 : i32}, %arg2: memref<*xf16> {tt.divisibility = 16 : i32}, %arg3: i32, %arg4: i32, %arg5: i32 {tt.divisibility = 16 : i32}, %arg6: i32 {tt.divisibility = 16 : i32}, %arg7: i32, %arg8: i32, %arg9: i32, %arg10: i32, %arg11: i32, %arg12: i32, %arg13: i32, %arg14: i32) {
    %cst = arith.constant 0.000000e+00 : f32
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c64 = arith.constant 64 : index
    %cst_0 = arith.constant 0.000000e+00 : f16
    %c0_i32 = arith.constant 0 : i32
    %c63_i32 = arith.constant 63 : i32
    %c1_i32 = arith.constant 1 : i32
    %c64_i32 = arith.constant 64 : i32
    %true = arith.constant true
    %c6_i32 = arith.constant 6 : i32
    %0 = tensor.empty() : tensor<64x64xf32>
    %1 = linalg.fill ins(%cst : f32) outs(%0 : tensor<64x64xf32>) -> tensor<64x64xf32>
    %2 = arith.addi %arg3, %c63_i32 : i32
    %3 = arith.divsi %2, %c64_i32 : i32
    %4 = arith.addi %arg4, %c63_i32 : i32
    %5 = arith.divsi %4, %c64_i32 : i32
    %6 = arith.muli %5, %c6_i32 : i32
    %7 = arith.divsi %arg12, %6 : i32
    %8 = arith.muli %7, %c6_i32 : i32
    %9 = arith.subi %3, %8 : i32
    %10 = arith.minsi %9, %c6_i32 : i32
    %11 = arith.remsi %arg12, %6 : i32
    %12 = arith.remsi %11, %10 : i32
    %13 = arith.addi %8, %12 : i32
    %14 = arith.divsi %11, %10 : i32
    %15 = arith.cmpi sge, %13, %c0_i32 : i32
    llvm.intr.assume %15 : i1
    %16 = arith.cmpi sge, %14, %c0_i32 : i32
    llvm.intr.assume %16 : i1
    %17 = arith.cmpi sgt, %arg6, %c0_i32 : i32
    llvm.intr.assume %17 : i1
    llvm.intr.assume %true : i1
    llvm.intr.assume %true : i1
    %18 = arith.cmpi sgt, %arg7, %c0_i32 : i32
    llvm.intr.assume %18 : i1
    %19 = arith.cmpi sgt, %arg8, %c0_i32 : i32
    llvm.intr.assume %19 : i1
    llvm.intr.assume %true : i1
    %20 = arith.muli %13, %c64_i32 : i32
    %21 = arith.index_cast %20 : i32 to index
    %22 = arith.muli %14, %c64_i32 : i32
    %23 = arith.index_cast %22 : i32 to index
    %24 = arith.index_cast %arg3 : i32 to index
    %25 = arith.index_cast %arg6 : i32 to index
    %26 = arith.muli %21, %25 : index
    %27 = arith.muli %24, %25 : index
    %28 = arith.index_cast %arg7 : i32 to index
    %29 = arith.index_cast %arg4 : i32 to index
    %30 = arith.addi %arg5, %c63_i32 : i32
    %31 = arith.divsi %30, %c64_i32 : i32
    %32:3 = scf.for %arg15 = %c0_i32 to %31 step %c1_i32 iter_args(%arg16 = %26, %arg17 = %c0, %arg18 = %1) -> (index, index, tensor<64x64xf32>)  : i32 {
      %48 = arith.addi %arg17, %23 : index
      %49 = arith.remsi %48, %29 : index
      %50 = arith.subi %48, %49 : index
      %51 = arith.addi %49, %c64 : index
      %52 = arith.minsi %51, %29 : index
      %53 = arith.subi %52, %49 : index
      %reinterpret_cast_1 = memref.reinterpret_cast %arg1 to offset: [%48], sizes: [64, %53], strides: [%28, 1] : memref<*xf16> to memref<64x?xf16, strided<[?, 1], offset: ?>>
      %54 = arith.subi %c64, %53 : index
      %reinterpret_cast_2 = memref.reinterpret_cast %arg1 to offset: [%50], sizes: [64, %54], strides: [%28, 1] : memref<*xf16> to memref<64x?xf16, strided<[?, 1], offset: ?>>
      %55 = arith.remsi %arg16, %25 : index
      %56 = arith.addi %27, %55 : index
      %57 = arith.subi %56, %arg16 : index
      %58 = arith.divsi %57, %25 : index
      %59 = arith.minsi %58, %c64 : index
      %reinterpret_cast_3 = memref.reinterpret_cast %arg0 to offset: [%arg16], sizes: [%59, 64], strides: [%25, 1] : memref<*xf16> to memref<?x64xf16, strided<[?, 1], offset: ?>>
      %60 = arith.subi %c64, %59 : index
      %reinterpret_cast_4 = memref.reinterpret_cast %arg0 to offset: [%55], sizes: [%60, 64], strides: [%25, 1] : memref<*xf16> to memref<?x64xf16, strided<[?, 1], offset: ?>>
      %61 = arith.muli %arg15, %c64_i32 : i32
      %62 = arith.subi %arg5, %61 : i32
      %63 = arith.index_cast %62 : i32 to index
      %64 = arith.minsi %63, %c64 : index
      %65 = arith.maxsi %64, %c0 : index
      %alloc = memref.alloc() : memref<64x64xf16>
      %66 = arith.cmpi slt, %65, %c64 : index
      scf.if %66 {
        linalg.fill ins(%cst_0 : f16) outs(%alloc : memref<64x64xf16>)
      }
      %dim = memref.dim %reinterpret_cast_3, %c0 : memref<?x64xf16, strided<[?, 1], offset: ?>>
      %dim_5 = memref.dim %reinterpret_cast_4, %c0 : memref<?x64xf16, strided<[?, 1], offset: ?>>
      %subview_6 = memref.subview %reinterpret_cast_3[0, 0] [%dim, %65] [1, 1] : memref<?x64xf16, strided<[?, 1], offset: ?>> to memref<?x?xf16, strided<[?, 1], offset: ?>>
      %subview_7 = memref.subview %reinterpret_cast_4[0, 0] [%dim_5, %65] [1, 1] : memref<?x64xf16, strided<[?, 1], offset: ?>> to memref<?x?xf16, strided<[?, 1], offset: ?>>
      %subview_8 = memref.subview %alloc[0, 0] [%dim, %65] [1, 1] : memref<64x64xf16> to memref<?x?xf16, strided<[64, 1]>>
      %subview_9 = memref.subview %alloc[%dim, 0] [%dim_5, %65] [1, 1] : memref<64x64xf16> to memref<?x?xf16, strided<[64, 1], offset: ?>>
      memref.copy %subview_6, %subview_8 : memref<?x?xf16, strided<[?, 1], offset: ?>> to memref<?x?xf16, strided<[64, 1]>>
      memref.copy %subview_7, %subview_9 : memref<?x?xf16, strided<[?, 1], offset: ?>> to memref<?x?xf16, strided<[64, 1], offset: ?>>
      %67 = bufferization.to_tensor %alloc restrict writable : memref<64x64xf16> to tensor<64x64xf16>
      %alloc_10 = memref.alloc() : memref<64x64xf16>
      scf.if %66 {
        linalg.fill ins(%cst_0 : f16) outs(%alloc_10 : memref<64x64xf16>)
      }
      %dim_11 = memref.dim %reinterpret_cast_1, %c1 : memref<64x?xf16, strided<[?, 1], offset: ?>>
      %dim_12 = memref.dim %reinterpret_cast_2, %c1 : memref<64x?xf16, strided<[?, 1], offset: ?>>
      %subview_13 = memref.subview %reinterpret_cast_1[0, 0] [%65, %dim_11] [1, 1] : memref<64x?xf16, strided<[?, 1], offset: ?>> to memref<?x?xf16, strided<[?, 1], offset: ?>>
      %subview_14 = memref.subview %reinterpret_cast_2[0, 0] [%65, %dim_12] [1, 1] : memref<64x?xf16, strided<[?, 1], offset: ?>> to memref<?x?xf16, strided<[?, 1], offset: ?>>
      %subview_15 = memref.subview %alloc_10[0, 0] [%65, %dim_11] [1, 1] : memref<64x64xf16> to memref<?x?xf16, strided<[64, 1]>>
      %subview_16 = memref.subview %alloc_10[0, %dim_11] [%65, %dim_12] [1, 1] : memref<64x64xf16> to memref<?x?xf16, strided<[64, 1], offset: ?>>
      memref.copy %subview_13, %subview_15 : memref<?x?xf16, strided<[?, 1], offset: ?>> to memref<?x?xf16, strided<[64, 1]>>
      memref.copy %subview_14, %subview_16 : memref<?x?xf16, strided<[?, 1], offset: ?>> to memref<?x?xf16, strided<[64, 1], offset: ?>>
      %68 = bufferization.to_tensor %alloc_10 restrict writable : memref<64x64xf16> to tensor<64x64xf16>
      %69 = linalg.matmul ins(%67, %68 : tensor<64x64xf16>, tensor<64x64xf16>) outs(%1 : tensor<64x64xf32>) -> tensor<64x64xf32>
      %70 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%arg18, %69 : tensor<64x64xf32>, tensor<64x64xf32>) outs(%arg18 : tensor<64x64xf32>) {
      ^bb0(%in: f32, %in_17: f32, %out: f32):
        %75 = arith.addf %in, %in_17 fastmath<contract> : f32
        linalg.yield %75 : f32
      } -> tensor<64x64xf32>
      %71 = arith.addi %arg16, %c64 : index
      %72 = arith.muli %arg7, %c64_i32 : i32
      %73 = arith.index_cast %72 : i32 to index
      %74 = arith.addi %arg17, %73 : index
      scf.yield %71, %74, %70 : index, index, tensor<64x64xf32>
    }
    %33 = tensor.empty() : tensor<64x64xf16>
    %34 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%32#2 : tensor<64x64xf32>) outs(%33 : tensor<64x64xf16>) {
    ^bb0(%in: f32, %out: f16):
      %48 = arith.truncf %in : f32 to f16
      linalg.yield %48 : f16
    } -> tensor<64x64xf16>
    %35 = arith.index_cast %arg8 : i32 to index
    %36 = arith.muli %21, %35 : index
    %37 = arith.addi %36, %23 : index
    %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [%37], sizes: [64, 64], strides: [%35, 1] : memref<*xf16> to memref<64x64xf16, strided<[?, 1], offset: ?>>
    %38 = arith.addi %21, %c64 : index
    %39 = arith.minsi %38, %24 : index
    %40 = arith.maxsi %39, %21 : index
    %41 = arith.subi %40, %21 : index
    %42 = arith.addi %23, %c64 : index
    %43 = arith.minsi %42, %29 : index
    %44 = arith.maxsi %43, %23 : index
    %45 = arith.subi %44, %23 : index
    %46 = arith.minsi %41, %c64 : index
    %47 = arith.minsi %45, %c64 : index
    %extracted_slice = tensor.extract_slice %34[0, 0] [%46, %47] [1, 1] : tensor<64x64xf16> to tensor<?x?xf16>
    %subview = memref.subview %reinterpret_cast[0, 0] [%46, %47] [1, 1] : memref<64x64xf16, strided<[?, 1], offset: ?>> to memref<?x?xf16, strided<[?, 1], offset: ?>>
    bufferization.materialize_in_destination %extracted_slice in writable %subview : (tensor<?x?xf16>, memref<?x?xf16, strided<[?, 1], offset: ?>>) -> ()
    return
  }
}
"""

BLOCK = 64


def cdiv(a, b):
    return -(-a // b)


def run(M, N, K, kernel=None):
    """Specialize `kernel` (TUT03 by default) for an M x K by K x N product
    (contiguous operands) and normalize it: (normalize's result, the
    specialized IR, the grid)."""
    from triton.backends.amd_triton_npu import codegen, driver

    grid = (cdiv(M, BLOCK) * cdiv(N, BLOCK), 1, 1)
    args = {3: M, 4: N, 5: K, 6: K, 7: N, 8: N}
    src = codegen.specialize((kernel or TUT03).encode(), args, grid)
    return driver.normalize_boundary(src, grid), src, grid


def elementwise_2d(M, N, block):
    """out = x + 1 over an M x N matrix in block x block tiles, a program per
    tile on a 2-D grid, specialized. None without the NPU backend."""
    import os

    os.environ.setdefault("AMD_TRITON_NPU_TARGET", "npu2")
    try:
        import torch
        import triton
        import triton.language as tl
        from triton.backends.amd_triton_npu import codegen

        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "examples"))
        import benchmark

        benchmark.select_npu_backend()
    except ImportError:
        return None

    @triton.jit
    def add_one(x_ptr, o_ptr, M, N, B: tl.constexpr):
        r = tl.program_id(0) * B + tl.arange(0, B)[:, None]
        c = tl.program_id(1) * B + tl.arange(0, B)[None, :]
        m = (r < M) & (c < N)
        tl.store(o_ptr + r * N + c, tl.load(x_ptr + r * N + c, mask=m) + 1.0, mask=m)

    x = torch.zeros(M, N)
    grid = (triton.cdiv(M, block), triton.cdiv(N, block), 1)
    k = add_one.warmup(x, x, M, N, B=block, grid=grid[:2])
    asm = k.asm["ttsharedir"]
    asm = asm if isinstance(asm, bytes) else asm.encode()
    return codegen.specialize(asm, {2: M, 3: N}, grid)


def store_offsets(src, grid):
    """The host offsets the kernel's programs store their tiles at."""
    from air.ir import Context, Module
    from triton.backends.amd_triton_npu import codegen, driver

    offsets = []
    with Context():
        m = Module.parse(src.decode())
        func = codegen._kernel_func(m)
        st = next(
            o
            for o in driver._walk(func.operation)
            if o.name == "bufferization.materialize_in_destination"
        )
        view = driver._owner(st.operands[1])
        while view.name != "memref.reinterpret_cast":
            view = driver._owner(view.operands[0])
        grid_env, programs = codegen.grid_programs(func, grid)
        codegen.each_point(
            st,
            func.operation,
            grid_env,
            programs,
            [codegen.EVAL_BUDGET],
            lambda ev: offsets.append(driver._ints(ev, view, driver.OFFSETS)[0]),
        )
    return sorted(offsets)


def check_whole(r, src, grid, what):
    """`r`, normalize_boundary's result for a kernel whose tiles along M and N
    are all whole: the kernel launched over the grid of tile coordinates
    (`_delinearized`), its programs storing their tiles at the same offsets,
    and nothing padded."""
    if r is None:
        check(False, f"{what}: launched over the tile coordinates")
        return
    out, new_grid, actual, tile, k_tail = r
    check(
        (actual, tile, k_tail) == (None, None, None),
        f"{what}: nothing padded: {(actual, tile, k_tail)}",
    )
    check(
        new_grid[0] * new_grid[1] == grid[0] and new_grid[1] > 1,
        f"{what}: the grid of tile coordinates: {new_grid}",
    )
    check(
        store_offsets(out, new_grid) == store_offsets(src, grid),
        f"{what}: the same store offsets",
    )


def views(text):
    return [
        l
        for l in text.splitlines()
        if "= memref.reinterpret_cast" in l or "= memref.subview" in l
    ]


def main():
    try:
        from triton.backends.amd_triton_npu import driver  # noqa: F401
    except ImportError as e:
        print(f"skipped: {e}")
        return 77

    print("a multiple of the block:")
    r, src, grid = run(512, 512, 512)
    check_whole(r, src, grid, "not padded")

    print("300 x 200 (K = 128):")
    r, src, grid = run(300, 200, 128)
    check(r is not None, "normalized")
    if r is not None:
        out, new_grid, actual, tile, k_tail = r
        text = out.decode()
        check(k_tail is None, f"no K tail: {k_tail}")
        check(new_grid == (5, 4, 1), f"the grid of tile coordinates: {new_grid}")
        check(actual == [300, 200], f"the actual sizes: {actual}")
        check(tile == [64, 64], f"the tile sizes: {tile}")
        check(
            not any("?x" in l or "x?" in l for l in views(text)),
            "no dynamic size left: whole tiles are loaded and stored "
            + str([l for l in views(text) if "?x" in l or "x?" in l][:2]),
        )
        check(text.count("memref.copy") == 2, "one copy for A, one for B")
        check(
            "tensor.extract_slice" not in text and "linalg.fill ins" in text,
            "the store takes the whole tile (the accumulator's fill stays)",
        )
        check(
            store_offsets(src, grid) == store_offsets(out, new_grid),
            "the programs store at the same places as the tutorial's",
        )

    print("300 x 256 (N a multiple of the block):")
    r, _, _ = run(300, 256, 128)
    check(r is not None and r[2] == [300, 0], f"actual sizes [300, 0]: {r and r[2]}")

    print("1 x 512 (one row of tiles):")
    r, _, _ = run(1, 512, 512)
    check(r is not None, "normalized")
    if r is not None:
        check(r[1] == (1, 8, 1), f"the 1-D grid moved to y: {r[1]}")
        check(r[2] == [1, 0] and r[3] == [64, 64], f"sizes {r[2]}, tiles {r[3]}")

    print("a K tail (K = 100: 64 and 36), M and N multiples of the block:")
    r, _, _ = run(256, 256, 100)
    check(r is not None, "normalized")
    if r is not None:
        out, new_grid, actual, tile, k_tail = r
        text = out.decode()
        check(actual is None and new_grid == (16, 1, 1), "no M / N boundary")
        check(k_tail == 36, f"a tail of 36: {k_tail}")
        check(
            text.count("linalg.matmul") == 2,
            "the loop's step and the peeled tail: two contractions",
        )
        check(
            "high[0, 4]" in text and "high[4, 0]" in text,
            "A's and B's tail tiles padded from 36 to 40",
        )
        copies = [l for l in text.splitlines() if "memref.copy" in l]
        check(
            any("64x32xf16" in l for l in copies)
            and any("64x4xf16" in l for l in copies)
            and any("32x64xf16" in l for l in copies)
            and any("4x64xf16" in l for l in copies),
            "the tail's whole blocks (32) and its last block (4) copied apart",
        )
        check(
            "linalg.fill ins(%cst_0 : f16)" not in text,
            "no fill of the tail's tiles: the padding gives their zeros",
        )
        check(
            "k_stage_a" in text and "k_stage_b" in text,
            "the staging buffers are marked for the schedule",
        )

    print("a K tail and M / N boundaries (300 x 200 x 100):")
    r, _, _ = run(300, 200, 100)
    check(
        r is not None and r[1] == (5, 4, 1) and r[2] == [300, 200] and r[4] == 36,
        f"grid, sizes and tail: {r and r[1:]}",
    )

    print("a K tail of whole blocks (K = 96: 64 and 32):")
    r, _, _ = run(256, 256, 96)
    check(r is not None and r[4] == 32, f"a tail of 32: {r and r[4]}")
    if r is not None:
        text = r[0].decode()
        check("tensor.pad" not in text, "a tail of whole blocks pads nothing")

    print("a K tail of two blocks, the last partial (K = 78: 64, then 8 and 6):")
    r, _, _ = run(256, 256, 78)
    check(r is not None and r[4] == 14, f"a tail of 14: {r and r[4]}")
    if r is not None:
        copies = [l for l in r[0].decode().splitlines() if "memref.copy" in l]
        check(
            any("64x8xf16" in l for l in copies)
            and any("64x6xf16" in l for l in copies),
            "the tail's whole block (8) and its last block (6) copied apart",
        )

    print("a long K loop before a tail (K = 1000: 15 steps of 64 and 40):")
    r, _, _ = run(256, 256, 1000)
    check(r is not None, "normalized")
    if r is not None:
        text = r[0].decode()
        loop = [l for l in text.splitlines() if "scf.for" in l]
        check(
            len(loop) == 1 and "to %c768_i32 step %c256_i32" in loop[0],
            f"3 steps of 4 x 64: {loop[:1]}",
        )
        check(r[4] == 232, f"the 3 steps left over join the tail: {r[4]}")
        check(
            "memref<64x256xf16>" in text and "memref<256x64xf16>" in text,
            "staging tiles of 256 along K",
        )
        check("%c65536" in text, "B's offset steps by 256 rows of 256")

    print("a K loop of 4 steps before a tail is left as it is (K = 292):")
    r, _, _ = run(256, 256, 292)
    loop = [l for l in r[0].decode().splitlines() if "scf.for" in l] if r else []
    check(
        r is not None and r[4] == 36 and "step %c64_i32" in "".join(loop),
        f"steps of 64, a tail of 36: {r and r[4]}",
    )

    print("a K tail whose masked loads fill with 1.0 is left as it is:")
    # The padding is zeros: the 28 masked products of each output would
    # otherwise drop out of the sum.
    ones = TUT03.replace(
        "%cst_0 = arith.constant 0.000000e+00 : f16",
        "%cst_0 = arith.constant 1.000000e+00 : f16",
    )
    check(ones != TUT03, "the variant differs")
    r, src, grid = run(256, 256, 100, ones)
    check_whole(r, src, grid, "not padded")

    print("an i8 matmul with a K tail pads with an integer zero:")
    i8 = (
        TUT03.replace("f16", "i8")
        .replace("f32", "i32")
        .replace("0.000000e+00", "0")
        .replace("arith.addf %in, %in_17 fastmath<contract>", "arith.addi %in, %in_17")
        .replace("arith.truncf %in : i32 to i8", "arith.trunci %in : i32 to i8")
    )
    r, _, _ = run(256, 256, 100, i8)
    text = r[0].decode() if r else ""
    check(r is not None and r[4] == 36, f"a tail of 36: {r and r[4]}")
    check(
        "tensor.pad" in text and "arith.constant 0 : i8" in text,
        "the tail tiles padded with an i8 zero",
    )

    print("A K loop of one, partial step (K = 40 < 64) is not padded:")
    r, src, grid = run(256, 256, 40)
    check_whole(r, src, grid, "not padded")

    print("loads that miss stored elements are left as they are:")
    # A's rows wrap at M - 1 while the store writes M rows: the last row of
    # the boundary tile would be loaded from elsewhere.
    short = TUT03.replace(
        "%27 = arith.muli %24, %25 : index",
        "%m1 = arith.subi %24, %c1 : index\n    %27 = arith.muli %m1, %25 : index",
    )
    check(short != TUT03, "the variant differs")
    r, _, _ = run(300, 200, 128, short)
    check(r is None, "not normalized")

    print("a tile besides A's and B's (C = A @ B + D) is left as it is:")
    plus_d = TUT03.replace(
        "%38 = arith.addi %21, %c64 : index",
        """%rd = memref.reinterpret_cast %arg2 to offset: [%37], sizes: [64, 64], strides: [%35, 1] : memref<*xf16> to memref<64x64xf16, strided<[?, 1], offset: ?>>
    %ad = memref.alloc() : memref<64x64xf16>
    memref.copy %rd, %ad : memref<64x64xf16, strided<[?, 1], offset: ?>> to memref<64x64xf16>
    %td = bufferization.to_tensor %ad restrict writable : memref<64x64xf16> to tensor<64x64xf16>
    %with_d = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%34, %td : tensor<64x64xf16>, tensor<64x64xf16>) outs(%33 : tensor<64x64xf16>) {
    ^bb0(%in: f16, %in_d: f16, %out: f16):
      %sd = arith.addf %in, %in_d : f16
      linalg.yield %sd : f16
    } -> tensor<64x64xf16>
    %38 = arith.addi %21, %c64 : index""",
    ).replace("tensor.extract_slice %34[", "tensor.extract_slice %with_d[")
    check(plus_d.count("%with_d") == 2, "the variant differs")
    for shape in ((256, 256, 100), (300, 200, 128)):
        try:
            r, src, grid = run(*shape, plus_d)
            if shape[0] % BLOCK or shape[1] % BLOCK:
                check(r is None, f"{shape}: not normalized")
            else:
                check_whole(r, src, grid, f"{shape}: not padded")
        except Exception as e:
            check(False, f"{shape}: raised {type(e).__name__}: {e}")

    print("rows the NPU's DMAs cannot address:")
    from triton.backends.amd_triton_npu import driver

    def word_rows(src):
        try:
            driver.check_word_rows(src)
            return None
        except RuntimeError as e:
            return str(e)

    _, src, _ = run(300, 200, 100)
    check(word_rows(src) is None, "f16 rows of 100 and 200 elements")
    _, src, _ = run(300, 200, 77)
    err = word_rows(src)
    check(
        err is not None and "rows of 77 f16 elements (154 bytes)" in err,
        f"f16 rows of 77 elements: {err}",
    )

    print("a 1-D kernel (n = 100, blocks of 64):")
    from triton.backends.amd_triton_npu import driver

    out = driver.normalize_boundary(VEC.encode(), (2, 1, 1))
    check(out is not None, "normalized")
    if out is not None:
        src, grid, actual, tile, k_tail = out
        src = src.decode()
        check(grid == (2, 1, 1), f"the grid stays: {grid}")
        check(
            (actual, tile) == ([100, 0], [64, 1]),
            f"as 100 x 1 in 64 x 1 tiles: {actual} {tile}",
        )
        check(k_tail is None, "no K tail")
        check("memref.subview" not in src, "the load and the store take whole blocks")

    print("1-D tiles the padding path cannot clip:")
    empty = VEC.replace("arith.constant 100 : index", "arith.constant 64 : index")
    check(
        driver.normalize_boundary(empty.encode(), (2, 1, 1)) is None,
        "64 elements in two blocks of 64: the second stores nothing",
    )
    fixed = VEC.replace(
        "%src = memref.reinterpret_cast %arg0 to offset: [%off]",
        "%zero = arith.constant 0 : index\n"
        "  %src = memref.reinterpret_cast %arg0 to offset: [%zero]",
    )
    check(
        driver.normalize_boundary(fixed.encode(), (2, 1, 1)) is None,
        "a load at a fixed offset, not moving with the tile",
    )

    print("a 2-D elementwise tile (100 x 100 in 64 x 64 tiles):")
    src2d = elementwise_2d(100, 100, 64)
    if src2d is None:
        check(False, "compiled")
    else:
        check(
            driver.normalize_boundary(src2d, (2, 2, 1)) is None,
            "left as it is: its inputs would need padding along both dims",
        )

    print("a row minus its max, the row masked (100 of 128, -inf past it):")
    check(
        driver.normalize_boundary(ROW_MAX.encode(), (1, 1, 1)) is None,
        "left as it is: the max reads the whole row",
    )

    if failures:
        print(f"{len(failures)} check(s) failed")
        return 1
    print("all checks passed")
    return 0


# out[i] = x[i] for i < n, a 64-wide block per program; n = 100.
VEC = """
func.func @copy(%arg0: memref<*xf32>, %arg1: memref<*xf32>,
                %nx: i32, %ny: i32, %nz: i32, %px: i32, %py: i32, %pz: i32) {
  %c64 = arith.constant 64 : index
  %c100 = arith.constant 100 : index
  %p = arith.index_cast %px : i32 to index
  %off = arith.muli %p, %c64 : index
  %end = arith.addi %off, %c64 : index
  %lim = arith.minsi %end, %c100 : index
  %n = arith.subi %lim, %off : index
  %src = memref.reinterpret_cast %arg0 to offset: [%off], sizes: [64],
      strides: [1] : memref<*xf32> to memref<64xf32, strided<[1], offset: ?>>
  %buf = memref.alloc() : memref<64xf32>
  %s = memref.subview %src[0] [%n] [1]
      : memref<64xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1], offset: ?>>
  %d = memref.subview %buf[0] [%n] [1]
      : memref<64xf32> to memref<?xf32, strided<[1]>>
  memref.copy %s, %d : memref<?xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1]>>
  %t = bufferization.to_tensor %buf restrict writable : memref<64xf32> to tensor<64xf32>
  %part = tensor.extract_slice %t[0] [%n] [1] : tensor<64xf32> to tensor<?xf32>
  %dst = memref.reinterpret_cast %arg1 to offset: [%off], sizes: [64],
      strides: [1] : memref<*xf32> to memref<64xf32, strided<[1], offset: ?>>
  %dv = memref.subview %dst[0] [%n] [1]
      : memref<64xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1], offset: ?>>
  bufferization.materialize_in_destination %part in writable %dv
      : (tensor<?xf32>, memref<?xf32, strided<[1], offset: ?>>) -> ()
  return
}
"""

# out[r, c] = x[r, c] - max(x[r, :100]) for c < 100, a row of 128 per program
# loaded with -inf past the 100th element.
ROW_MAX = """
#map = affine_map<(d0) -> (d0)>
func.func @row_max(%arg0: memref<*xf32>, %arg1: memref<*xf32>,
                   %nx: i32, %ny: i32, %nz: i32, %px: i32, %py: i32, %pz: i32) {
  %c100 = arith.constant 100 : index
  %ninf = arith.constant 0xFF800000 : f32
  %p = arith.index_cast %px : i32 to index
  %off = arith.muli %p, %c100 : index
  %src = memref.reinterpret_cast %arg0 to offset: [%off], sizes: [128],
      strides: [1] : memref<*xf32> to memref<128xf32, strided<[1], offset: ?>>
  %buf = memref.alloc() : memref<128xf32>
  linalg.fill ins(%ninf : f32) outs(%buf : memref<128xf32>)
  %s = memref.subview %src[0] [100] [1]
      : memref<128xf32, strided<[1], offset: ?>> to memref<100xf32, strided<[1], offset: ?>>
  %d = memref.subview %buf[0] [100] [1]
      : memref<128xf32> to memref<100xf32, strided<[1]>>
  memref.copy %s, %d : memref<100xf32, strided<[1], offset: ?>> to memref<100xf32, strided<[1]>>
  %t = bufferization.to_tensor %buf restrict writable : memref<128xf32> to tensor<128xf32>
  %e0 = tensor.empty() : tensor<f32>
  %i0 = linalg.fill ins(%ninf : f32) outs(%e0 : tensor<f32>) -> tensor<f32>
  %r = linalg.reduce ins(%t : tensor<128xf32>) outs(%i0 : tensor<f32>) dimensions = [0]
    (%in: f32, %init: f32) {
      %m = arith.maxnumf %in, %init : f32
      linalg.yield %m : f32
    }
  %mx = tensor.extract %r[] : tensor<f32>
  %e = tensor.empty() : tensor<128xf32>
  %b = linalg.fill ins(%mx : f32) outs(%e : tensor<128xf32>) -> tensor<128xf32>
  %o = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]}
      ins(%t, %b : tensor<128xf32>, tensor<128xf32>) outs(%e : tensor<128xf32>) {
  ^bb0(%x: f32, %y: f32, %z: f32):
    %v = arith.subf %x, %y : f32
    linalg.yield %v : f32
  } -> tensor<128xf32>
  %part = tensor.extract_slice %o[0] [100] [1] : tensor<128xf32> to tensor<100xf32>
  %dst = memref.reinterpret_cast %arg1 to offset: [%off], sizes: [128],
      strides: [1] : memref<*xf32> to memref<128xf32, strided<[1], offset: ?>>
  %dv = memref.subview %dst[0] [100] [1]
      : memref<128xf32, strided<[1], offset: ?>> to memref<100xf32, strided<[1], offset: ?>>
  bufferization.materialize_in_destination %part in writable %dv
      : (tensor<100xf32>, memref<100xf32, strided<[1], offset: ?>>) -> ()
  return
}
"""


if __name__ == "__main__":
    sys.exit(main())
