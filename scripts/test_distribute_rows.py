#!/usr/bin/env python3
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Checks for a program's loop over rows spread over cores
(amd_triton_npu/backend/driver.py: distribute_rows, the row schedule), on
tutorial 02's softmax kernel compiled to triton-shared's IR and specialized
as a launch would:

- the loop over 37 rows becomes a forall over 8 cores of 4 rows each and one
  over the 5 left, each marked so that a single core is not folded away;
- iterations that would touch memory another one stores to are left alone,
  in-place rows are not;
- programs running different numbers of rows run their last row again
  rather than one past it, unless rows are in place;
- a masked row's -inf padding fills only the part the load does not write;
- a single row is put on a core; a kernel that does not work on rows is not;
- the row schedule makes the foralls herds, vectorized, exp in bf16 and the
  max exact, on the f32 bits as integers;
- a row too long for a core is streamed: its chunks copied from the input
  or filled with the padding, the result's stored straight to the output,
  the passes sharing one buffer;
- the launchers copy back every argument a kernel may store to;
- tutorial 05's forward: its scalar stores staged through a buffer, its
  repeated loads of a row one load unless a store between may touch the row,
  and the loads every program makes alike gathered into one transfer, unless
  a store ahead of one may touch its source; gathered loads with a padding
  value of their own;
- tutorial 05's dwdb (a loop accumulating 2-D tiles, then reduced): the
  tile schedule streams the tiles in chunks of rows, the partial tile's rows
  on their own; one tile, with no loop left, also goes to the cores; a part
  of the columns (the last program's) is left alone.

Needs no NPU (the target is npu2). Exits 77 when the NPU backend is not
installed.
"""

import os
import re
import sys

os.environ.setdefault("AMD_TRITON_NPU_TARGET", "npu2")

failures = []


def check(ok, what):
    print(f"  {'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        failures.append(what)


def softmax_ir(triton, torch, n_rows, n_cols, programs, stride=None):
    """Tutorial 02's kernel in triton-shared's IR, specialized for a launch
    of `programs` programs over an n_rows x n_cols input (rows `stride`
    elements apart, n_cols by default)."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "examples"))
    sys.path.insert(
        0, os.path.join(os.path.dirname(__file__), "..", "examples", "tutorials")
    )
    import importlib

    tut = importlib.import_module("02-fused-softmax")
    from triton.backends.amd_triton_npu import driver

    x = torch.zeros(n_rows, n_cols)
    k = tut.softmax_kernel.warmup(
        x,
        x,
        n_cols,
        n_cols,
        n_rows,
        n_cols,
        BLOCK_SIZE=triton.next_power_of_2(n_cols),
        num_stages=2,
        num_warps=8,
        grid=(programs,),
    )
    src = k.asm["ttsharedir"]
    src = src if isinstance(src, bytes) else src.encode()
    stride = stride or n_cols
    values = {2: stride, 3: stride, 4: n_rows, 5: n_cols}
    return driver.specialize_kernel(src, values, (programs, 1, 1)), tut


def layer_norm_ir(triton, torch, M, N):
    """Tutorial 05's forward kernel in triton-shared's IR, specialized for a
    launch of one program per row of an M x N f32 input."""
    import importlib

    sys.path.insert(
        0, os.path.join(os.path.dirname(__file__), "..", "examples", "tutorials")
    )
    tut = importlib.import_module("05-layer-norm")
    from triton.backends.amd_triton_npu import driver

    x = torch.zeros(M, N)
    w = torch.zeros(N)
    stats = torch.zeros(M)
    block = triton.next_power_of_2(N)
    k = tut._layer_norm_fwd_fused.warmup(
        x,
        x,
        w,
        w,
        stats,
        stats,
        N,
        N,
        1e-5,
        BLOCK_SIZE=block,
        num_warps=min(max(block // 256, 1), 8),
        num_ctas=1,
        grid=(M,),
    )
    src = k.asm["ttsharedir"]
    src = src if isinstance(src, bytes) else src.encode()
    return driver.specialize_kernel(src, {6: N, 7: N, 8: 1e-5}, (M, 1, 1))


def check_layer_norm(triton, torch, driver):
    print("tutorial 05's forward, 4 rows of 1000 (blocks of 1024):")
    src = layer_norm_ir(triton, torch, 4, 1000)
    # x, y, weight, bias, mean, rstd apart; 4-byte elements
    apart = {i: ((i + 1) << 32, 4) for i in range(6)}
    out = driver.distribute_rows(src, (4, 1, 1), apart, 4)
    check(out is not None, "on a core")
    text = out.decode() if out else ""
    staged = re.findall(
        r"memref\.copy %\w+, %\w+ : memref<1xf32> to memref<1xf32, strided", text
    )
    check(
        len(staged) == 2 and "affine.store" not in text,
        f"the mean and rstd stored into a buffer each, then copied out: {len(staged)}",
    )
    rows = re.findall(r"memref\.alloc\(\) : memref<1024xf32>", text)
    check(len(rows) == 1, f"x's three loads of the row one buffer: {len(rows)}")
    shared = re.findall(r"memref\.alloc\(\) : memref<2048xf32>", text)
    forall = text.index("scf.forall")
    gathered = re.findall(
        r"memref\.copy %\w+, %\w+ : memref<1000xf32, strided<\[1\]>> to "
        r"memref<1000xf32, strided<\[1\](, offset: 1024)?>>",
        text[:forall],
    )
    check(
        len(shared) == 2 and len(gathered) == 2,
        "weight and bias copied into one shared buffer before the cores, "
        f"which one transfer brings in: {len(shared)} buffers, {len(gathered)} copies",
    )

    # (each core copies y, the mean and rstd out: three of the eight shim
    # channels out of the array it may take, so two cores)
    check(
        "scf.forall (%" in text
        and " in (2)" in text
        and "npu.programs_per_launch = 2" in text,
        "the 4 programs on 2 cores at a time, as many as the shim channels feed",
    )

    print("37 rows (19 launches of 2):")
    src37 = layer_norm_ir(triton, torch, 37, 1000)
    out37 = driver.distribute_rows(src37, (37, 1, 1), apart, 4)
    text37 = out37.decode() if out37 else ""
    check(
        "npu.programs_per_launch = 2" in text37 and "arith.minsi" in text37,
        "the cores past the last program run it again",
    )
    in_place = dict(apart)
    in_place[1] = apart[0]  # y over x
    out37b = driver.distribute_rows(src37, (37, 1, 1), in_place, 4)
    text37b = out37b.decode() if out37b else ""
    check(
        "arith.minsi" not in text37b and "npu.programs_per_launch" not in text37b,
        "in place a program may not run again: one core per launch (37 is prime)",
    )

    print("the mean stored over x (aliased):")
    over = dict(apart)
    over[4] = apart[0]
    out2 = driver.distribute_rows(src, (4, 1, 1), over, 4)
    text2 = out2.decode() if out2 else ""
    rows2 = re.findall(r"memref\.alloc\(\) : memref<1024xf32>", text2)
    check(
        len(rows2) == 2,
        f"the load after the store is not the earlier one's buffer: {len(rows2)}",
    )

    print("the mean stored over the weight (aliased), before the weight's load:")
    over_w = dict(apart)
    over_w[4] = apart[2]
    out3 = driver.distribute_rows(src, (4, 1, 1), over_w, 4)
    text3 = out3.decode() if out3 else ""
    check(
        out3 is not None and "memref<2048xf32>" not in text3,
        "the weight's load is not moved ahead of the store: not gathered",
    )

    print("shared loads with a padding value of their own (other=1):")

    @triton.jit
    def center_scale(X, W, B, Y, N, BLOCK: triton.language.constexpr):
        row = triton.language.program_id(0)
        cols = triton.language.arange(0, BLOCK)
        mask = cols < N
        x = triton.language.load(X + row * N + cols, mask=mask, other=0.0)
        w = triton.language.load(W + cols, mask=mask, other=1.0)
        b = triton.language.load(B + cols, mask=mask, other=1.0)
        mean = triton.language.sum(x, axis=0) / N
        triton.language.store(Y + row * N + cols, (x - mean) * w + b, mask=mask)

    x = torch.zeros(4, 1000)
    w = torch.zeros(1000)
    k = center_scale.warmup(x, w, w, x, 1000, BLOCK=1024, grid=(4,))
    asm = k.asm["ttsharedir"]
    asm = asm if isinstance(asm, bytes) else asm.encode()
    spec = driver.specialize_kernel(asm, {4: 1000}, (4, 1, 1))
    four = {i: ((i + 1) << 32, 4) for i in range(4)}
    out4 = driver.distribute_rows(spec, (4, 1, 1), four, 4)
    try:
        import air.ir
        from air.ir import Module

        Module.parse(out4.decode(), context=air.ir.Context())
        parsed = True
    except Exception as e:  # noqa: BLE001
        parsed = f"{type(e).__name__}: {str(e)[:200]}"
    check(
        out4 is not None and parsed is True and "memref<2048xf32>" in out4.decode(),
        f"w and b gathered, every padding fill after the buffer it fills: {parsed}",
    )


def dwdb_ir(triton, torch, G, N):
    """Tutorial 05's dwdb kernel in triton-shared's IR, specialized for a
    launch over a G x N f32 partial sum, 128 columns a program."""
    import importlib

    tut = importlib.import_module("05-layer-norm")
    from triton.backends.amd_triton_npu import driver

    dw = torch.zeros(G, N)
    fdw = torch.zeros(N)
    grid = (triton.cdiv(N, 128), 1, 1)
    k = tut._layer_norm_bwd_dwdb.warmup(
        dw, dw, fdw, fdw, G, N, BLOCK_SIZE_M=32, BLOCK_SIZE_N=128, num_ctas=1, grid=grid
    )
    src = k.asm["ttsharedir"]
    src = src if isinstance(src, bytes) else src.encode()
    return driver.specialize_kernel(src, {4: G, 5: N}, grid), grid


def check_dwdb(triton, torch, driver):
    import air.ir
    import air.passmanager
    from air.ir import Module

    apart = {i: ((i + 1) << 32, 4) for i in range(4)}

    def tiles(G, N):
        src, grid = dwdb_ir(triton, torch, G, N)
        out = driver.distribute_rows(src, grid, apart, 4)
        if out is None:
            return None, None
        ctx = air.ir.Context()
        m = Module.parse(out.decode(), context=ctx)
        air.passmanager.PassManager.parse(
            "builtin.module(air-resolve-tensor-opoperand-conflicts,"
            "air-override-memref-memory-space{scope=func memory-space=1})",
            context=ctx,
        ).run(m.operation)
        return m, ctx

    print("tutorial 05's dwdb, 37 rows of 1024 (tiles of 32 x 128):")
    m, ctx = tiles(37, 1024)
    info = driver._detect_tiles(m) if m is not None else None
    check(info is not None and info["types"] == ["f32"], f"detected: {info}")
    if info:
        try:
            driver._schedule_tiles(m, ctx, **info)
            t = str(m)
            herds = len(re.findall(r'"?air\.herd"?[ (]', t))
            check(herds == 1, f"one herd: {herds}")
            # each input: the 5 rows both tiles have, then the first tile's
            # other 27 rows in 3 chunks of 9
            allocs = re.findall(r'"memref\.alloc"\(\).* -> memref<(\w+), 2>', t)
            check(
                sorted(allocs) == ["5x128xf32"] * 4 + ["9x128xf32"] * 2,
                "core buffers for the rows both tiles have (two of each input) "
                f"and the chunks of 9 rows of the first tile's rest: {sorted(allocs)}",
            )
            check("vector<16xf32>" in t, "vectorized")
        except Exception as e:
            check(False, f"{type(e).__name__}: {str(e)[:300]}")

    for G in (32, 5):
        print(f"{G} rows of 1024: one tile, its loop folded away:")
        mg, _ = tiles(G, 1024)
        info_g = driver._detect_tiles(mg) if mg is not None else None
        check(info_g is not None, f"on a core, a tile schedule: {info_g}")

    print("37 rows of 1000: the last program's 104 columns:")
    m2, _ = tiles(37, 1000)
    check(
        m2 is None or driver._detect_tiles(m2) is None,
        "a part of the columns is left alone",
    )


def main():
    try:
        import torch
        import triton
        from triton.backends.amd_triton_npu import driver
    except ImportError as e:
        print(f"skipped: {e}")
        return 77

    # Input and output far apart, 4-byte elements.
    apart = {0: (1 << 32, 4), 1: (1 << 33, 4)}

    print("37 rows of 1000 (masked to blocks of 1024), one program, 8 cores:")
    src, tut = softmax_ir(triton, torch, 37, 1000, 1)
    out = driver.distribute_rows(src, (1, 1, 1), apart, 8)
    check(out is not None, "spread")
    text = out.decode() if out else ""
    foralls = re.findall(r"scf\.forall \(%\w+\) in \((\d+)\)", text)
    check(foralls == ["8", "5"], f"8 cores, then 5 for the rows left: {foralls}")
    check(text.count("mapping = [#gpu.thread<x>]") == 2, "both marked")
    check(
        re.search(
            r"linalg\.fill .* outs\(%\w+ : memref<24xf32, strided<\[1\], offset: 1000>>",
            text,
        )
        is not None,
        "the -inf fill writes the 24 elements past the row only",
    )

    print("whether rows may run at once:")
    same = {0: (1 << 32, 4), 1: (1 << 32, 4)}
    check(
        driver.distribute_rows(src, (1, 1, 1), same, 8) is not None,
        "in place: each row its own",
    )
    shifted = {0: (1 << 32, 4), 1: ((1 << 32) + 4000, 4)}
    check(
        driver.distribute_rows(src, (1, 1, 1), shifted, 8) is None,
        "output one row ahead of the input: rows overlap, left alone",
    )

    print("37 rows over 4 programs (10, 9, 9 and 9 rows), 4 cores each:")
    src4, _ = softmax_ir(triton, torch, 37, 1000, 4)
    out4 = driver.distribute_rows(src4, (4, 1, 1), apart, 4)
    check(out4 is not None, "spread")
    text4 = out4.decode() if out4 else ""
    foralls4 = re.findall(r"scf\.forall \(%\w+\) in \((\d+)\)", text4)
    check(foralls4 == ["4", "2"], f"4 cores of 2 rows, then 2 for the rest: {foralls4}")
    check(
        text4.count("arith.minsi") == 1,
        "the rows left stop at each program's last one",
    )
    check(
        driver.distribute_rows(src4, (4, 1, 1), same, 4) is None,
        "in place: a row run again would read its own result, left alone",
    )

    print("10 rows over 3 programs (4, 3 and 3 rows), 4 cores each:")
    src3, _ = softmax_ir(triton, torch, 10, 64, 3)
    out3 = driver.distribute_rows(src3, (3, 1, 1), apart, 4)
    text3 = out3.decode() if out3 else ""
    foralls3 = re.findall(r"scf\.forall \(%\w+\) in \((\d+)\)", text3)
    check(foralls3 == ["4"], f"one forall of 4 cores, a row each: {foralls3}")
    check("arith.minsi" in text3, "stopping at each program's last row")

    print("one row:")
    one, _ = softmax_ir(triton, torch, 1, 64, 1)
    out1 = driver.distribute_rows(one, (1, 1, 1), apart, 8)
    check(
        out1 is not None
        and "scf.forall (%" in out1.decode()
        and " in (1)" in out1.decode(),
        "on one core",
    )

    print("not rows:")

    @triton.jit
    def scale(x_ptr, n, BLOCK: triton.language.constexpr):
        o = triton.language.arange(0, BLOCK)
        for i in range(0, n):
            v = triton.language.load(x_ptr + i * BLOCK + o)
            triton.language.store(x_ptr + i * BLOCK + o, v * 2.0)

    x = torch.zeros(64)
    k = scale.warmup(x, 4, BLOCK=16, grid=(1,))
    asm = k.asm["ttsharedir"]
    asm = asm if isinstance(asm, bytes) else asm.encode()
    plain = driver.specialize_kernel(asm, {1: 4}, (1, 1, 1))
    check(
        driver.distribute_rows(plain, (1, 1, 1), {0: (1 << 32, 4)}, 8) is None,
        "a loop without a reduction of its row is left alone",
    )

    print("the row schedule:")
    import air.ir
    import air.passmanager
    from air.compiler.util import run_transform
    from air.ir import Module

    ctx = air.ir.Context()
    m = Module.parse(text, context=ctx)
    air.passmanager.PassManager.parse(
        "builtin.module(air-resolve-tensor-opoperand-conflicts,"
        "air-override-memref-memory-space{scope=func memory-space=1})",
        context=ctx,
    ).run(m.operation)
    info = driver._detect_rows(m)
    check(info is not None and info["length"] == 1024, f"detected: {info}")
    if info:
        try:
            script = driver._get_transform_ir_string(rows_info=info)
            run_transform(Module.parse(script, context=ctx), m)
            driver._exact_f32_max(m)
            t = str(m)
            # (printed generic: the herd's buffers are placed in L1 after it)
            herds = len(re.findall(r'"?air\.herd"?[ (]', t))
            check(herds == 2, f"two herds: {herds}")
            check(
                re.search(r"math\.exp.*vector<16xbf16>", t) is not None,
                "exp on bf16 vectors",
            )
            maxes = re.findall(
                r"kind = #vector\.kind<maxsi>\}> : \(vector<16xi32>\)", t
            )
            check(
                len(maxes) == 2 and "maxnumf" not in t and "maximumf" not in t,
                f"each herd's max exact, on the f32 bits as integers: {len(maxes)}",
            )
            # (tl.max is maxnumf: a NaN, told by its bits above +inf's,
            # keyed below every number, so that a number wins over it)
            check(
                "2139095040" in t and "-2147483648" in t,
                "NaNs keyed for maxnumf: below every number",
            )
        except Exception as e:
            check(False, f"{type(e).__name__}: {str(e)[:300]}")

    print("a row too long for a core (12672 of 16384, f32), streamed:")
    long_src, _ = softmax_ir(triton, torch, 4, 12672, 4)
    long_out = driver.distribute_rows(long_src, (4, 1, 1), apart, 8)
    lm = Module.parse(long_out.decode(), context=ctx)
    air.passmanager.PassManager.parse(
        "builtin.module(air-resolve-tensor-opoperand-conflicts,"
        "air-override-memref-memory-space{scope=func memory-space=1})",
        context=ctx,
    ).run(lm.operation)
    linfo = driver._detect_rows(lm)
    check(
        linfo is not None and linfo.get("valid") == 12672,
        f"detected, the load reading 12672: {linfo}",
    )
    if linfo:
        try:
            script = driver._get_transform_ir_string(rows_info=linfo)
            run_transform(Module.parse(script, context=ctx), lm)
            check(driver._stream_rows(lm, 16384), "the row's buffers forwarded")
            t = str(lm)
            check(
                re.search(r"memref\.alloc.*memref<16384x", t) is None,
                "no buffer of a whole row is left",
            )
            # the three passes' chunks of the loaded part: copies straight
            # from the input, into the one buffer the passes share
            head = re.findall(
                r'"memref\.copy"\(%\w+, (%\w+)\) : \(memref<704xf32, '
                r"strided<\[1\], offset: \?>>, memref<704xf32, 2>\)",
                t,
            )
            check(
                len(head) == 3 and len(set(head)) == 1,
                f"3 passes copy 704-element chunks from the input into one buffer: {head}",
            )
            # the padding's chunks: filled, in the passes that reduce; the
            # last pass's are not stored, so not computed
            tail_fills = re.findall(
                r"linalg\.fill.*memref<928xf32, 2>|\(f32, memref<928xf32, 2>\)", t
            )
            check(
                len(tail_fills) == 2,
                f"the padding filled in 2 passes: {len(tail_fills)}",
            )
            stores = re.findall(
                r'"memref\.copy"\(%\w+, %\w+\) : \(memref<704xf32(?:, 2 : i32)?>, '
                r"memref<704xf32, strided<\[1\], offset: \?>>\)",
                t,
            )
            check(
                len(stores) == 1, f"chunks stored straight to the output: {len(stores)}"
            )
            check(
                re.search(r"math\.exp.*vector<16xbf16>", t) is not None,
                "exp on bf16 vectors",
            )
        except Exception as e:
            check(False, f"{type(e).__name__}: {str(e)[:300]}")

    print("a long row stored over its own load, 16 elements on:")
    shifted_src, _ = softmax_ir(triton, torch, 4, 12672, 4, stride=12688)
    x0 = 1 << 32
    shifted = {0: (x0 + 64, 4), 1: (x0, 4)}
    sh_out = driver.distribute_rows(shifted_src, (4, 1, 1), shifted, 8)
    check(
        sh_out is not None and driver._SHIFTED_IN_PLACE in sh_out.decode(),
        "spread, and marked",
    )
    if sh_out is not None:
        sm = Module.parse(sh_out.decode(), context=ctx)
        air.passmanager.PassManager.parse(
            "builtin.module(air-resolve-tensor-opoperand-conflicts,"
            "air-override-memref-memory-space{scope=func memory-space=1})",
            context=ctx,
        ).run(sm.operation)
        check(driver._detect_rows(sm) is None, "not streamed")
    same_out = driver.distribute_rows(
        shifted_src, (4, 1, 1), {0: (x0, 4), 1: (x0, 4)}, 8
    )
    check(
        same_out is not None and driver._SHIFTED_IN_PLACE not in same_out.decode(),
        "stored exactly over its load: not marked",
    )

    print("the row analysis' cache key:")
    sp = {0: (100, 200), 1: (1000, 1100)}
    a = driver._alias_layout({0: (100, 4), 1: (1000, 4)}, sp)
    b = driver._alias_layout(
        {0: (5000, 4), 1: (300, 4)}, {0: (5000, 5100), 1: (300, 400)}
    )
    check(a == b, "two arguments in memory of their own: one key wherever they lie")
    c = driver._alias_layout({0: (100, 4), 1: (164, 4)}, {0: (100, 300), 1: (100, 300)})
    d = driver._alias_layout({0: (100, 4), 1: (100, 4)}, {0: (100, 300), 1: (100, 300)})
    check(c != d and c != a, "sharing memory: keyed by their offset")
    check(driver._ROWS_CACHE_SIZE > 0, "the cache is bounded")

    print("idle loops:")
    with air.ir.Context() as ictx, air.ir.Location.unknown():
        im = Module.parse("""
func.func @f(%n: index) -> f32 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %z = arith.constant 0.0 : f32
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%a = %z) -> (f32) {
    %b = arith.addf %a, %a : f32
    scf.yield %b : f32
  }
  scf.for %i = %c0 to %n step %c1 {
    %buf = memref.alloc() : memref<4xf32>
    memref.store %z, %buf[%c0] : memref<4xf32>
  }
  return %r : f32
}""")
        driver._erase_idle_loops(im.operation)
        loops = str(im).count("scf.for")
        check(loops == 1, f"the one whose result is returned is kept: {loops} loop(s)")

    check_layer_norm(triton, torch, driver)
    check_dwdb(triton, torch, driver)

    print("launchers copy back what a kernel may store to:")
    sig = {0: "*fp32", 1: "*fp32", 2: "i32"}
    for gen, bo in (
        (driver._generate_launcher, "bo_{}."),
        (driver._generate_elf_launcher, "p{}->"),
    ):
        some = gen({}, sig, "k", written={0})
        every = gen({}, sig, "k", written=None)
        back = bo + "sync(XCL_BO_SYNC_BO_FROM_DEVICE)"
        check(
            back.format(0) in some and back.format(1) not in some,
            f"{gen.__name__}: the first argument, the one stored to",
        )
        check(
            back.format(0) in every and back.format(1) in every,
            f"{gen.__name__}: all of them when that is not known",
        )
    xcl = driver._generate_launcher({}, sig, "k", written=None)
    elf = driver._generate_elf_launcher({}, sig, "k", written=None)
    alias = "if ((const void*)arg1 == (const void*)arg0 && size1 == size0)"
    check(
        alias + " bo_1 = bo_0;" in xcl,
        "xclbin launcher: an argument passed twice is one buffer",
    )
    check(
        alias + " p1 = p0;" in elf and "run.set_arg(1, *p1);" in elf,
        "ELF launcher: an argument passed twice is one buffer",
    )
    sig3 = {0: "*fp32", 1: "*fp32", 2: "*fp32", 3: "i32"}
    for gen in (driver._generate_launcher, driver._generate_elf_launcher):
        some = gen({}, sig3, "k", written={2})
        every = gen({}, sig3, "k", written=None)
        check(
            "shadow" not in some and "changed2" in some,
            f"{gen.__name__}: one argument copied back keeps no copy",
        )
        check(
            all(f"shadow{i}.assign" in every for i in range(3))
            and every.count("the kernel wrote both") == 3
            and all(f"if (changed{i}" in every for i in range(3)),
            f"{gen.__name__}: arguments copied back that may overlap keep a "
            "copy; one the kernel left as it was is not copied back, and two "
            "it wrote are refused",
        )

    if failures:
        print(f"{len(failures)} check(s) failed")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
