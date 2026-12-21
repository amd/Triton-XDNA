#!/usr/bin/env python3
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""`tl.extra.air.bfp16`: the argument mark, and the backend's rewrite of the
marked loads into a copy of bfp16 blocks and a decode, and of "air_tiles"
stores into an encode (bfp16_rewrite.py).

Compiles small kernels to the ttshared stage and checks the IR. Needs no NPU.

    python3 scripts/test_bfp16_storage.py
"""

import re
import sys

import torch
import triton
import triton.language as tl
from triton.backends.amd_triton_npu.driver_scope import driver_scope
from triton.language.extra.air import bfp16


def check(name, fn):
    try:
        fn()
    except Exception as e:  # noqa: BLE001 -- the report is the point
        print(f"  FAIL: {name}: {type(e).__name__}: {e}")
        return False
    print(f"  ok: {name}")
    return True


@triton.jit
def mm_rows(A, B, C, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    A = bfp16(A, "rows")
    om, on, ok = tl.arange(0, BM), tl.arange(0, BN), tl.arange(0, BK)
    a = tl.load(A + om[:, None] * BK + ok[None, :])
    b = tl.load(B + ok[:, None] * BN + on[None, :])
    tl.store(C + om[:, None] * BN + on[None, :], tl.dot(a, b))


@triton.jit
def rows_at(
    A,
    C,
    S: tl.constexpr,
    R0: tl.constexpr,
    K0: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    A = bfp16(A, "rows")
    om, ok = tl.arange(0, BM), tl.arange(0, BK)
    a = tl.load(A + (R0 + om)[:, None] * S + (K0 + ok)[None, :])
    tl.store(C + om[:, None] * BK + ok[None, :], a.to(tl.float32))


@triton.jit
def rows_dyn(
    A, C, i, j, S: tl.constexpr, RS: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr
):
    A = bfp16(A, "rows")
    om, ok = tl.arange(0, BM), tl.arange(0, BK)
    a = tl.load(A + (i * RS + om)[:, None] * S + (j * BK + ok)[None, :])
    tl.store(C + om[:, None] * BK + ok[None, :], a.to(tl.float32))


@triton.jit
def tiles_at(A, C, R0: tl.constexpr):
    A = bfp16(A, "air_tiles")
    om, ok = tl.arange(0, 32), tl.arange(0, 128)
    a = tl.load(A + (R0 + om)[:, None] * 256 + ok[None, :])
    tl.store(C + om[:, None] * 128 + ok[None, :], a.to(tl.float32))


@triton.jit
def rows_f32(A, C):
    A = bfp16(A, "rows", tl.float32)
    om, ok = tl.arange(0, 8), tl.arange(0, 16)
    tl.store(
        C + om[:, None] * 16 + ok[None, :], tl.load(A + om[:, None] * 64 + ok[None, :])
    )


@triton.jit
def rows_dyn_stride(A, C, S):
    A = bfp16(A, "rows")
    om, ok = tl.arange(0, 8), tl.arange(0, 16)
    a = tl.load(A + om[:, None] * S + ok[None, :])
    tl.store(C + om[:, None] * 16 + ok[None, :], a.to(tl.float32))


@triton.jit
def rows_gather(A, I, C):
    A = bfp16(A, "rows")
    o = tl.arange(0, 16)
    a = tl.load(A + tl.load(I + o))
    tl.store(C + o, a.to(tl.float32))


@triton.jit
def mm_bpk(
    A, W, C, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, KS: tl.constexpr
):
    Wt = bfp16(W, "air_b_packets", tl.float32)
    om, on, ok = tl.arange(0, BM), tl.arange(0, BN), tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kp in range(KS // BK):
        a = tl.load(A + om[:, None] * KS + (kp * BK + ok)[None, :])
        bt = tl.load(Wt + on[:, None] * KS + (kp * BK + ok)[None, :])
        acc += tl.dot(a, tl.trans(bt).to(tl.bfloat16))
    tl.store(C + om[:, None] * BN + on[None, :], acc)


@triton.jit
def bpk_masked(W, C, LIVE: tl.constexpr, OTHER: tl.constexpr):
    Wt = bfp16(W, "air_b_packets", tl.float32)
    on, ok = tl.arange(0, 512), tl.arange(0, 128)
    bt = tl.load(
        Wt + on[:, None] * 256 + ok[None, :], mask=(on < LIVE)[:, None], other=OTHER
    )
    tl.store(C + on[:, None] * 128 + ok[None, :], bt)


@triton.jit
def mm_tiles(
    A,
    B,
    C,
    K,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    KS: tl.constexpr,
    F32: tl.constexpr,
):
    if F32:
        A = bfp16(A, "air_tiles", tl.float32)
    else:
        A = bfp16(A, "air_tiles")
    om, on, ok = tl.arange(0, BM), tl.arange(0, BN), tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kp in range(KS // BK):
        a = tl.load(A + om[:, None] * KS + (kp * BK + ok)[None, :])
        b = tl.load(B + (kp * BK + ok)[:, None] * BN + on[None, :])
        acc += tl.dot(a.to(tl.bfloat16), b)
    tl.store(C + om[:, None] * BN + on[None, :], acc)


@triton.jit
def mark_bad_dtype(A, C, BM: tl.constexpr):
    A = bfp16(A, "rows", tl.float16)
    o = tl.arange(0, BM)
    tl.store(C + o, tl.load(A + o))


@triton.jit
def mark_bad_layout(A, C, BM: tl.constexpr):
    A = bfp16(A, "diagonal")
    o = tl.arange(0, BM)
    tl.store(C + o, tl.load(A + o))


@triton.jit
def mark_not_argument(A, C, BM: tl.constexpr):
    P = bfp16(A + 8, "rows")
    o = tl.arange(0, BM)
    tl.store(C + o, tl.load(P + o))


@triton.jit
def _mark(A):
    return bfp16(A, "rows")


@triton.jit
def mark_in_helper(A, C, BM: tl.constexpr):
    P = _mark(A)
    o = tl.arange(0, BM)
    tl.store(C + o, tl.load(P + o))


def _asm(kernel, *args, **kw):
    with driver_scope("npu"):
        ck = kernel.warmup(*args, grid=(1,), **kw)
    out = {}
    for k in ("ttir", "ttsharedir"):
        t = ck.asm[k]
        out[k] = t.decode() if isinstance(t, bytes) else t
    return out


def _rows_ir():
    M = N = K = 64
    a = torch.zeros(M * K * 9 // 8, dtype=torch.uint8)
    b = torch.zeros(K, N, dtype=torch.bfloat16)
    c = torch.zeros(M, N, dtype=torch.float32)
    return _asm(mm_rows, a, b, c, M, N, K)


def _tiles_ir(f32):
    M, N, K, BK = 64, 64, 512, 256
    a = torch.zeros(M * K * 9 // 8, dtype=torch.uint8)
    b = torch.zeros(K, N, dtype=torch.bfloat16)
    c = torch.zeros(M, N, dtype=torch.float32)
    return _asm(mm_tiles, a, b, c, K, M, N, BK, K, f32)


def test_mark():
    """The mark is an argument attribute, valued by layout."""
    ttir = _rows_ir()["ttir"]
    if not re.search(r"%A: !tt\.ptr<i8> \{[^}]*npu\.bfp16 = 1", ttir):
        raise AssertionError(
            "no npu.bfp16 = 1 on the rows argument:\n"
            + "\n".join(l for l in ttir.splitlines() if "func" in l)
        )
    ttir = _tiles_ir(False)["ttir"]
    if "npu.bfp16 = 2" not in ttir:
        raise AssertionError("no npu.bfp16 = 2 on the air_tiles argument")


def _expect_error(kernel, what):
    a = torch.zeros(64, dtype=torch.uint8)
    c = torch.zeros(8, dtype=torch.float32)
    try:
        _asm(kernel, a, c, 8)
    except Exception as e:  # noqa: BLE001 -- compile errors wrap the cause
        x, said = e, ""
        while x is not None:
            said += str(x)
            x = x.__cause__
        if what not in said:
            raise AssertionError(f"error does not say {what!r}: {e}") from e
        return
    raise AssertionError(f"{kernel.fn.__name__} compiled")


def test_mark_validates():
    _expect_error(mark_bad_dtype, "dtype must be bf16 or f32")
    _expect_error(mark_bad_layout, "blocks must be one of")
    _expect_error(mark_not_argument, "takes a pointer argument of the kernel")
    _expect_error(mark_in_helper, "an argument of a function the kernel calls")


def test_rows_rewrite():
    """A "rows" load: a view of the tile's blocks, a decode, an unpack; no
    bf16 view of the argument is left."""
    ir = _rows_ir()["ttsharedir"]
    for want in (
        # the 8x8 blocks of the 64x64 tile, 72 bytes each, row-major
        "sizes: [8, 8, 8, 9], strides: [576, 72, 9, 1]",
        "attrs =  {bfp16_decode}",
        "linalg.unpack",
        "outer_dims_perm = [1, 0] inner_dims_pos = [0, 1] inner_tiles = [8, 8]",
    ):
        if want not in ir:
            raise AssertionError(f"missing {want!r}")
    if re.search(r"memref\.reinterpret_cast %arg0 to .*xbf16", ir):
        raise AssertionError("the argument is still read as bf16")
    # the decode: exponent - 6, to the f32 exponent field, times the mantissa
    for want in (
        "arith.constant 6 : i32",
        "arith.constant 23 : i32",
        "arith.shli",
        "arith.sitofp",
        "arith.truncf",
    ):
        if want not in ir:
            raise AssertionError(f"decode lacks {want!r}")


def test_rows_offset():
    """A "rows" tile away from the origin starts at its first block: row
    block 1 and column block 2 of a 64-column array, (1 * 8 + 2) * 72 bytes."""
    a = torch.zeros(64 * 64 * 9 // 8, dtype=torch.uint8)
    c = torch.zeros(8, 16, dtype=torch.float32)
    ir = _asm(rows_at, a, c, 64, 8, 16, 8, 16)["ttsharedir"]
    if not re.search(
        r"%(\w+) = arith.constant 720 : index.*offset: \[%\1\], sizes: \[1, 2, 8, 9\], "
        r"strides: \[576, 72, 9, 1\]",
        ir,
        re.S,
    ):
        raise AssertionError(
            "wrong blocks: "
            + "\n".join(l for l in ir.splitlines() if "reinterpret_cast" in l)
        )


def test_rows_dynamic_offset():
    """A "rows" tile at run-time block indices: i block rows of 9 * 64 bytes
    a row of the array and j tiles of two 72-byte blocks along it."""
    a = torch.zeros(64 * 64 * 9 // 8, dtype=torch.uint8)
    c = torch.zeros(8, 16, dtype=torch.float32)
    ir = _asm(rows_dyn, a, c, 3, 1, 64, 8, 8, 16)["ttsharedir"]
    for want in (
        "arith.constant 576 : index",
        "arith.constant 144 : index",
        "sizes: [1, 2, 8, 9], strides: [576, 72, 9, 1]",
    ):
        if want not in ir:
            raise AssertionError(f"missing {want!r}")


def test_rows_dynamic_offset_off_blocks():
    """A run-time row offset that is not whole 8-row blocks is rejected."""
    a = torch.zeros(64 * 64 * 9 // 8, dtype=torch.uint8)
    c = torch.zeros(8, 16, dtype=torch.float32)
    try:
        _asm(rows_dyn, a, c, 3, 1, 64, 4, 8, 16)
    except Exception as e:
        if "whole 8x8 blocks" in str(e):
            return
        raise
    raise AssertionError("a row offset of 4-row steps was accepted")


def test_air_b_packets():
    """Weights as air-FLM's bf16 GEMM packs them, read transposed: tiles of
    64 rows by 128 columns, two 5120-byte packets each, at a byte offset
    linear in the K step; decoded straight to rows and columns of [N, K]."""
    M, N, K, BK = 32, 64, 512, 256
    a = torch.zeros(M, K, dtype=torch.bfloat16)
    w = torch.zeros(N // 64 * K // 128 * 10240, dtype=torch.uint8)
    c = torch.zeros(M, N, dtype=torch.float32)
    ir = _asm(mm_bpk, a, w, c, K, M, N, BK, K)["ttsharedir"]
    for want in (
        # one tile row of whole packets; a row of tiles is K/128 tiles of
        # 10240 bytes
        "sizes: [1, 2, 2, 5120], strides: [40960, 10240, 5120, 1]",
        # the decode reads row r of block (p, kb, i) by its byte in the packet
        "d1 * 1152 + d6 * 144 + d2 * 72 + d3 * 9",
        "tensor<1x4x2x8x2x2x8x8xf32>",
        "tensor.collapse_shape %",
    ):
        if want not in ir:
            raise AssertionError(f"missing {want!r}")
    if "linalg.unpack" in ir:
        raise AssertionError("the weights are unpacked")
    if "arith.divui" in ir or "arith.remui" in ir:
        raise AssertionError("the byte offset divides")
    if "arith.constant 20480 : index" not in ir:
        raise AssertionError("a K step of 256 is not 2 tiles (20480 bytes)")


def test_air_tiles_rewrite():
    """An "air_tiles" load in a loop over K steps: the tiles' blocks in memory
    order, at a byte offset linear in the step (no division), decoded in the
    order the matmul packs A, collapsed and unpacked."""
    ir = _tiles_ir(False)["ttsharedir"]
    for want in (
        # [M/32][BK/128][2][16][2] blocks; a row of tiles is K/128 * 4608 bytes
        "sizes: [2, 2, 2, 16, 2, 8, 9], strides: [18432, 4608, 2304, 144, 72, 9, 1]",
        "tensor<2x16x2x2x2x8x8xbf16>",
        "tensor.collapse_shape",
        "linalg.unpack",
    ):
        if want not in ir:
            raise AssertionError(f"missing {want!r}")
    if "arith.divui" in ir or "arith.remui" in ir:
        raise AssertionError("the byte offset divides")


def test_air_tiles_f32():
    """With dtype f32 the decode yields f32, not rounded to bf16."""
    ir = _tiles_ir(True)["ttsharedir"]
    dec = ir[ir.index("{bfp16_decode}") :]
    dec = dec[: dec.index("linalg.unpack")]
    if "tensor<2x16x2x2x2x8x8xf32>" not in ir or "arith.truncf" in dec:
        raise AssertionError("the f32 decode is not f32")


@triton.jit
def tile_too_small(A, C, BM: tl.constexpr, BK: tl.constexpr):
    A = bfp16(A, "air_tiles")
    om, ok = tl.arange(0, BM), tl.arange(0, BK)
    a = tl.load(A + om[:, None] * 256 + ok[None, :])
    tl.store(C + om[:, None] * BK + ok[None, :], a.to(tl.float32))


def test_rejects_partial_tiles():
    """An "air_tiles" load must take whole 32x128 tiles, or a K half of
    them."""
    a = torch.zeros(32 * 256 * 9 // 8, dtype=torch.uint8)
    c = torch.zeros(32, 32, dtype=torch.float32)
    try:
        _asm(tile_too_small, a, c, 32, 32)
    except Exception as e:  # noqa: BLE001
        if "whole 32x128 tiles" not in str(e):
            raise AssertionError(f"unexpected error: {e}") from e
        return
    raise AssertionError("a 32x32 air_tiles load compiled")


@triton.jit
def tiles_k_half(A, C, K0: tl.constexpr):
    A = bfp16(A, "air_tiles", tl.float32)
    om, ok = tl.arange(0, 32), tl.arange(0, 64)
    a = tl.load(A + om[:, None] * 128 + (K0 + ok)[None, :])
    tl.store(C + om[:, None] * 64 + ok[None, :], a)


def test_air_tiles_k_half():
    """A K half of an A tile, as air-FLM's mm_bfp16_pkt reads A against one
    weight packet: the tile's 8 column blocks of that half, [2][8][2], at
    its byte offset in the tile (1152 for the second half)."""
    a = torch.zeros(4608, dtype=torch.uint8)
    c = torch.zeros(32, 64, dtype=torch.float32)
    ir = _asm(tiles_k_half, a, c, 64)["ttsharedir"]
    for want in (
        "sizes: [1, 1, 2, 8, 2, 8, 9], strides: [4608, 4608, 2304, 144, 72, 9, 1]",
        "arith.constant 1152 : index",
        "tensor<1x8x1x2x2x8x8xf32>",
    ):
        if want not in ir:
            raise AssertionError(f"missing {want!r}")
    ir0 = _asm(tiles_k_half, a, c, 0)["ttsharedir"]
    if "arith.constant 1152 : index" in ir0:
        raise AssertionError("the first half is not at the tile's start")
    _raises("not on 32x64 tiles", tiles_k_half, a, c, 32)


@triton.jit
def bpk_one(W, C, K0: tl.constexpr):
    Wt = bfp16(W, "air_b_packets", tl.float32)
    on, ok = tl.arange(0, 64), tl.arange(0, 64)
    bt = tl.load(Wt + on[:, None] * 128 + (K0 + ok)[None, :])
    tl.store(C + on[:, None] * 64 + ok[None, :], bt)


def test_air_b_packets_one_packet():
    """One weight packet, a K half of a tile (the core's buffer for one
    packet, as air-FLM's b_l1): that packet alone, whole, at its byte offset
    in the tile (5120 for the second)."""
    w = torch.zeros(10240, dtype=torch.uint8)
    c = torch.zeros(64, 64, dtype=torch.float32)
    ir = _asm(bpk_one, w, c, 64)["ttsharedir"]
    for want in (
        "sizes: [1, 1, 1, 5120], strides: [10240, 10240, 5120, 1]",
        "arith.constant 5120 : index",
        "tensor<1x4x2x8x1x1x8x8xf32>",
    ):
        if want not in ir:
            raise AssertionError(f"missing {want!r}")
    _raises("not on 64x64 tiles", bpk_one, w, c, 32)


def _raises(what, kernel, *args):
    try:
        _asm(kernel, *args)
    except Exception as e:  # noqa: BLE001 -- compile errors wrap the cause
        x, said = e, ""
        while x is not None:
            said += str(x)
            x = x.__cause__
        if what not in said:
            raise AssertionError(f"error does not say {what!r}: {e}") from e
        return
    raise AssertionError(f"{kernel.fn.__name__} compiled")


@triton.jit
def tile16_load(A, C, R0: tl.constexpr, K0: tl.constexpr, S: tl.constexpr):
    A = bfp16(A, "air_tiles", tl.float32)
    om, ok = tl.arange(0, 16), tl.arange(0, 128)
    a = tl.load(A + (R0 + om)[:, None] * S + (K0 + ok)[None, :])
    tl.store(C + om[:, None] * 128 + ok[None, :], a)


def test_air_tiles_16_rows_offset():
    """A 16-row load reads a tensor of 16-row tiles (2304 bytes each), as a
    16-row store writes it: tile (1, 0) of a 256-column tensor 2 * 2304 bytes
    in, tile (0, 1) 2304, tile (1, 1) 3 * 2304; a row offset off the 16-row
    tiles is an error."""
    a = torch.zeros(2304 * 4, dtype=torch.uint8)
    c = torch.zeros(16, 128, dtype=torch.float32)
    for (r0, k0), want in (((16, 0), 4608), ((0, 128), 2304), ((16, 128), 6912)):
        ir = _asm(tile16_load, a, c, r0, k0, 256)["ttsharedir"]
        if f"arith.constant {want} : index" not in ir:
            raise AssertionError(f"tile at ({r0}, {k0}): no byte offset {want}")
    _raises("not on 16x128 tiles", tile16_load, a, c, 8, 0, 256)


def test_rejects_misaligned_tiles():
    """A static "air_tiles" offset off the 32x128 tiles is an error, not a
    read of the enclosing tile."""
    a = torch.zeros(64 * 256 * 9 // 8, dtype=torch.uint8)
    c = torch.zeros(32, 128, dtype=torch.float32)
    _raises("not on 32x128 tiles", tiles_at, a, c, 16)
    ir = _asm(tiles_at, a, c, 32)["ttsharedir"]
    if "arith.constant 9216 : index" not in ir:
        raise AssertionError("tile row 1 of a 256-column array is not at byte 9216")


def test_rows_f32():
    """A "rows" load as f32 decodes to f32."""
    a = torch.zeros(64 * 64 * 9 // 8, dtype=torch.uint8)
    c = torch.zeros(8, 16, dtype=torch.float32)
    ir = _asm(rows_f32, a, c)["ttsharedir"]
    if "tensor<2x1x8x8xf32>" not in ir:
        raise AssertionError("the decode is not f32")


def test_rejects_dynamic_stride():
    a = torch.zeros(64 * 64 * 9 // 8, dtype=torch.uint8)
    c = torch.zeros(8, 16, dtype=torch.float32)
    _raises("static sizes and strides", rows_dyn_stride, a, c, 64)


def test_rejects_other_uses():
    """A load the rewrite does not know is an error, not a read of the bytes
    as bf16."""
    a = torch.zeros(64 * 64 * 9 // 8, dtype=torch.uint8)
    i = torch.zeros(16, dtype=torch.int32)
    c = torch.zeros(16, dtype=torch.float32)
    _raises("is used other than by tile loads", rows_gather, a, i, c)


def test_masked_rows():
    """A load masked to its first whole tiles copies and decodes only those;
    the masked rows are zeros around the decode."""
    w = torch.zeros(8 * 2 * 10240, dtype=torch.uint8)
    c = torch.zeros(512, 128, dtype=torch.float32)
    ir = _asm(bpk_masked, w, c, 384, 0.0)["ttsharedir"]
    for want in (
        "sizes: [6, 1, 2, 5120]",
        "tensor<6x4x2x8x1x2x8x8xf32>",
        "tensor.insert_slice",
        "attrs =  {bfp16_decode}",
    ):
        if want not in ir:
            raise AssertionError(f"missing {want!r}")
    _raises("must be 0", bpk_masked, w, c, 384, 1.0)
    _raises("whole 64x128 tiles", bpk_masked, w, c, 352, 0.0)


@triton.jit
def bpk_and_words(W, C, D):
    Wt = bfp16(W, "air_b_packets", tl.float32)
    W16 = W.to(tl.pointer_type(tl.int16), bitcast=True)
    on, ok = tl.arange(0, 64), tl.arange(0, 64)
    tl.store(
        C + on[:, None] * 64 + ok[None, :],
        tl.load(Wt + on[:, None] * 128 + ok[None, :]),
    )
    o = tl.arange(0, 64)
    tl.store(D + o, tl.load(W16 + o))


def test_integer_view_untouched():
    """A buffer that holds packets of several formats (as a core's packet
    buffer, int4 packets in one loop and bf16 ones in another) is also read
    as integer words: those reads are the bytes, not blocks, and stay
    plain copies."""
    w = torch.zeros(10240, dtype=torch.uint8)
    c = torch.zeros(64, 64, dtype=torch.float32)
    d = torch.zeros(64, dtype=torch.int16)
    ir = _asm(bpk_and_words, w, c, d)["ttsharedir"]
    if "{bfp16_decode}" not in ir:
        raise AssertionError("the packet is not decoded")
    if not re.search(
        r"memref.reinterpret_cast %\S+ to offset: \[0\], sizes: \[64\], strides: \[1\] : memref<\*xi16>",
        ir,
    ):
        raise AssertionError("the words are not read as words")


@triton.jit
def bpk_twice(W, C, D):
    Wt = bfp16(W, "air_b_packets", tl.float32)
    on, ok = tl.arange(0, 64), tl.arange(0, 64)
    p = Wt + on[:, None] * 128 + ok[None, :]
    tl.store(C + on[:, None] * 64 + ok[None, :], tl.load(p))
    tl.store(D + on[:, None] * 64 + ok[None, :], tl.load(p))


def test_same_tile_twice():
    """The same packet loaded twice, as a paired loop reads one packet for
    both chunks: both loads decode it."""
    w = torch.zeros(10240, dtype=torch.uint8)
    c = torch.zeros(64, 64, dtype=torch.float32)
    d = torch.zeros(64, 64, dtype=torch.float32)
    ir = _asm(bpk_twice, w, c, d)["ttsharedir"]
    if ir.count("{bfp16_decode}") != 2:
        raise AssertionError(f"{ir.count('{bfp16_decode}')} decodes, not 2")


@triton.jit
def mark_cols(K, C):
    Kf = bfp16(K, "cols", tl.float32)
    tl.store(C + tl.arange(0, 8), tl.load(Kf + tl.arange(0, 8)))


@triton.jit
def mark_bf16_pointer(A, C):
    A = bfp16(A, "rows")
    om, ok = tl.arange(0, 8), tl.arange(0, 16)
    tl.store(
        C + om[:, None] * 16 + ok[None, :],
        tl.load(A + om[:, None] * 64 + ok[None, :]).to(tl.float32),
    )


def test_rejects_other_layouts_and_pointers():
    """No "cols" layout (its loads cannot be checked to cover every row); and
    the mark takes the bytes, not a pointer the decode would never see."""
    c = torch.zeros(8, dtype=torch.float32)
    _raises("blocks must be one of", mark_cols, torch.zeros(576, dtype=torch.uint8), c)
    _raises(
        "pointer to the blocks' bytes",
        mark_bf16_pointer,
        torch.zeros(64, 64, dtype=torch.bfloat16),
        torch.zeros(8, 16),
    )


@triton.jit
def tiles_off_tile(A, C, i):
    A = bfp16(A, "air_tiles")
    om, ok = tl.arange(0, 32), tl.arange(0, 128)
    a = tl.load(A + (i * 8 + om)[:, None] * 256 + ok[None, :])
    tl.store(C + om[:, None] * 128 + ok[None, :], a.to(tl.float32))


@triton.jit
def tiles_runtime_columns(A, C, n):
    A = bfp16(A, "air_tiles")
    om, ok = tl.arange(0, 32), tl.arange(0, 128)
    for kp in range(n):
        a = tl.load(A + om[:, None] * 256 + (kp * 128 + ok)[None, :])
        tl.store(C + om[:, None] * 128 + ok[None, :], a.to(tl.float32))


@triton.jit
def rows_wrap(A, C):
    A = bfp16(A, "rows")
    om, ok = tl.arange(0, 8), tl.arange(0, 16)
    for j in range(3):
        a = tl.load(A + om[:, None] * 64 + (j * 48 + ok)[None, :])
        tl.store(C + om[:, None] * 16 + ok[None, :], a.to(tl.float32))


@triton.jit
def rows_back(A, C):
    A = bfp16(A, "rows")
    om, ok = tl.arange(0, 8), tl.arange(0, 8)
    for j in range(2):
        a = tl.load(A + 512 + j * -8 + om[:, None] * 64 + ok[None, :])
        tl.store(C + om[:, None] * 8 + ok[None, :], a.to(tl.float32))


def test_rejects_offsets_off_layout():
    """A run-time offset must be shown to move by whole tiles and keep the
    load in its rows; it is never rounded to a tile."""
    a = torch.zeros(64 * 256 * 9 // 8, dtype=torch.uint8)
    c = torch.zeros(32, 128, dtype=torch.float32)
    _raises("whole 32x128 tiles", tiles_off_tile, a, c, 3)
    _raises("whole 32x128 tiles", tiles_runtime_columns, a, c, 2)
    _raises(
        "stay in its rows",
        rows_wrap,
        torch.zeros(64 * 64 * 9 // 8, dtype=torch.uint8),
        torch.zeros(8, 16),
    )
    _raises(
        "stay in its rows",
        rows_back,
        torch.zeros(64 * 64 * 9 // 8, dtype=torch.uint8),
        torch.zeros(8, 8),
    )


@triton.jit
def bpk_other_arg(W, C, x, n):
    Wt = bfp16(W, "air_b_packets", tl.float32)
    on, ok = tl.arange(0, 128), tl.arange(0, 128)
    for i in range(n):
        bt = tl.load(
            Wt + on[:, None] * 128 + ok[None, :], mask=(on < 64)[:, None], other=x
        )
        tl.store(C + i * 4 + on[:, None] * 128 + ok[None, :], bt)


def test_rejects_masked_other_not_zero():
    """Masked lanes filled with a run-time value are not zeros (even in a
    block that holds a constant 0 elsewhere)."""
    _raises(
        "must be 0",
        bpk_other_arg,
        torch.zeros(20480, dtype=torch.uint8),
        torch.zeros(128, 128),
        3.0,
        2,
    )


def test_unmarked_untouched():
    """Kernels without the mark come out of the stage unchanged."""
    from triton.backends.amd_triton_npu import bfp16_rewrite

    text = "module {\n  func.func @k(%arg0: memref<*xbf16>) {\n    return\n  }\n}\n"
    if bfp16_rewrite.rewrite(text) is not text:
        raise AssertionError("an unmarked module was rewritten")


@triton.jit
def tile_store(
    X,
    Q,
    R0: tl.constexpr,
    K0: tl.constexpr,
    BK: tl.constexpr,
    S: tl.constexpr,
    F32: tl.constexpr = False,
):
    if F32:
        Q = bfp16(Q, "air_tiles", tl.float32)
    else:
        Q = bfp16(Q, "air_tiles")
    om, ok = tl.arange(0, 32), tl.arange(0, BK)
    x = tl.load(X + om[:, None] * BK + ok[None, :])
    tl.store(Q + (R0 + om)[:, None] * S + (K0 + ok)[None, :], x)


@triton.jit
def tile16_store(
    X, Q, R0: tl.constexpr, K0: tl.constexpr, BK: tl.constexpr, S: tl.constexpr
):
    Q = bfp16(Q, "air_tiles", tl.float32)
    om, ok = tl.arange(0, 16), tl.arange(0, BK)
    x = tl.load(X + om[:, None] * BK + ok[None, :])
    tl.store(Q + (R0 + om)[:, None] * S + (K0 + ok)[None, :], x)


@triton.jit
def tile_update(Q):
    """An in-place update of one tile: the load and the store use the same
    pointers, so they can share one view of the argument."""
    Q = bfp16(Q, "air_tiles")
    om, ok = tl.arange(0, 32), tl.arange(0, 128)
    p = Q + om[:, None] * 128 + ok[None, :]
    tl.store(p, tl.load(p) * 2.0)


@triton.jit
def two_tile_stores(X, Q):
    Q = bfp16(Q, "air_tiles")
    om, ok = tl.arange(0, 32), tl.arange(0, 128)
    x = tl.load(X + om[:, None] * 128 + ok[None, :])
    tl.store(Q + om[:, None] * 256 + ok[None, :], x)
    tl.store(Q + om[:, None] * 256 + (128 + ok)[None, :], x * 2.0)


@triton.jit
def rows_store(X, Q):
    Q = bfp16(Q, "rows")
    om, ok = tl.arange(0, 32), tl.arange(0, 128)
    tl.store(
        Q + om[:, None] * 128 + ok[None, :],
        tl.load(X + om[:, None] * 128 + ok[None, :]),
    )


@triton.jit
def tile_store_dyn(X, Q, r0):
    Q = bfp16(Q, "air_tiles")
    om, ok = tl.arange(0, 32), tl.arange(0, 128)
    x = tl.load(X + om[:, None] * 128 + ok[None, :])
    tl.store(Q + (r0 + om)[:, None] * 128 + ok[None, :], x)


def _store_ir(kernel, dtype, *args, **kw):
    x = torch.zeros(32, 128, dtype=dtype)
    q = torch.zeros(4608 * 4, dtype=torch.uint8)
    return _asm(kernel, x, q, *args, **kw)["ttsharedir"]


def _encodes(ir, stride=256):
    return re.findall(
        r"aievec\.encode_bfp16_blocks %\w+\[%(\w+)\], %\w+\[%(\w+)\] "
        rf"\{{blocks = (\d+) : i64, inner = 2 : i64, stride = {stride} : i64\}}",
        ir,
    )


def _constants(ir):
    return dict(re.findall(r"%(\w+) = arith\.constant (\d+) : index", ir))


def _store_offsets(ir, stride=256):
    c = _constants(ir)
    return [(int(c[f]), int(c[o]), int(n)) for f, o, n in _encodes(ir, stride)]


def test_air_tiles_store():
    """A store of a whole tile: the tile transposed into a scratch buffer in a
    packed accumulator's order, then one encode per row block pair, 16 column
    blocks each, the second pair 2304 bytes after the first. The tile at row
    32, column 128 of a 256-column tensor starts at byte 2 * 4608 + 4608."""
    ir = _store_ir(tile_store, torch.bfloat16, 32, 128, 128, 256)
    if "memref.alloc() {bfp16_scratch} : memref<16x4x8x8xbf16>" not in ir:
        raise AssertionError("no bf16 scratch buffer in the accumulator's order")
    if "permutation = [2, 0, 1, 3]" not in ir:
        raise AssertionError("the tile is not transposed into the scratch")
    got = _store_offsets(ir)
    if got != [(0, 13824, 16), (128, 16128, 16)]:
        raise AssertionError(f"encodes (source, byte offset, blocks): {got}")


def test_air_tiles_store_k_half():
    """A K half of a tile: 8 column blocks a row block pair, the second half
    1152 bytes into the tile."""
    got = _store_offsets(_store_ir(tile_store, torch.bfloat16, 0, 64, 64, 128))
    if got != [(0, 1152, 8), (128, 3456, 8)]:
        raise AssertionError(f"second half: {got}")
    got = _store_offsets(_store_ir(tile_store, torch.bfloat16, 0, 0, 64, 128))
    if got != [(0, 0, 8), (128, 2304, 8)]:
        raise AssertionError(f"first half: {got}")


def test_air_tiles_store_k_quarter():
    """A K quarter of a tile: 4 column blocks a row block pair, quarter 3
    3 * 576 bytes into the tile."""
    got = _store_offsets(_store_ir(tile_store, torch.bfloat16, 32, 96, 32, 128))
    if got != [(0, 4608 + 1728, 4), (128, 4608 + 2304 + 1728, 4)]:
        raise AssertionError(f"quarter 3 of the second tile: {got}")


def test_air_tiles_store_16_rows():
    """A 16-row tile, as the row-split GEMM's A (one row block pair, 2304
    bytes; the tensor's tiles are 16-row tiles): one encode of its column
    blocks, the scratch [tk/8][2][8][8]. Its K quarter 1 at row 16, column
    128 of a 256-column tensor: tile (1, 1), 3 * 2304 bytes in, then 576."""
    x = torch.zeros(16, 32, dtype=torch.float32)
    q = torch.zeros(2304 * 4, dtype=torch.uint8)
    ir = _asm(tile16_store, x, q, 16, 160, 32, 256)["ttsharedir"]
    if "{bfp16_scratch} : memref<4x2x8x8xf32>" not in ir:
        raise AssertionError("no scratch buffer [4][2][8][8]")
    got = _store_offsets(ir, stride=128)
    if got != [(0, 3 * 2304 + 576, 4)]:
        raise AssertionError(f"encodes (source, byte offset, blocks): {got}")
    x = torch.zeros(16, 128, dtype=torch.float32)
    got = _store_offsets(
        _asm(tile16_store, x, q, 0, 0, 128, 128)["ttsharedir"], stride=128
    )
    if got != [(0, 0, 16)]:
        raise AssertionError(f"a whole 16-row tile: {got}")


def test_air_tiles_store_f32():
    """Through an f32 mark, f32 values are encoded from an f32 scratch buffer,
    not rounded to bf16 first."""
    ir = _store_ir(tile_store, torch.float32, 0, 0, 128, 128, F32=True)
    if (
        "{bfp16_scratch} : memref<16x4x8x8xf32>" not in ir
        or "memref<4096xf32>" not in ir
    ):
        raise AssertionError("the f32 store does not encode from f32")


def test_air_tiles_stores_share_scratch():
    """Two stores of one shape in a function share one scratch buffer."""
    x = torch.zeros(32, 128, dtype=torch.bfloat16)
    q = torch.zeros(4608 * 2, dtype=torch.uint8)
    ir = _asm(two_tile_stores, x, q)["ttsharedir"]
    if ir.count("{bfp16_scratch}") != 1:
        raise AssertionError(f"{ir.count('{bfp16_scratch}')} scratch buffers")
    got = _store_offsets(ir)
    if got != [(0, 0, 16), (128, 2304, 16), (0, 4608, 16), (128, 6912, 16)]:
        raise AssertionError(f"encodes: {got}")


def test_air_tiles_update_in_place():
    """A load and a store of the same tile: the load becomes a decode, the
    store an encode of the doubled values, even when the two share a view."""
    q = torch.zeros(4608, dtype=torch.uint8)
    ir = _asm(tile_update, q)["ttsharedir"]
    if "attrs =  {bfp16_decode}" not in ir:
        raise AssertionError("the load is not decoded")
    if re.search(r"memref\.reinterpret_cast %arg0 to .*xbf16", ir):
        raise AssertionError("the argument is still read or written as bf16")
    if _store_offsets(ir) != [(0, 0, 16), (128, 2304, 16)]:
        raise AssertionError(f"encodes: {_store_offsets(ir)}")


def test_rejects_unsupported_stores():
    """Stores the rewrite does not support are errors, not byte writes."""
    x = torch.zeros(32, 128, dtype=torch.bfloat16)
    q = torch.zeros(4608 * 4, dtype=torch.uint8)
    _raises('stores take the "air_tiles" layout only', rows_store, x, q)
    _raises("one 32x128 tile or 16-row tile", tile_store, x, q, 0, 0, 16, 128)
    _raises("is not on its tiles", tile_store, x, q, 0, 32, 64, 128)
    _raises("is not on its tiles", tile_store, x, q, 0, 16, 32, 128)
    _raises("stores need static sizes, strides and offset", tile_store_dyn, x, q, 32)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    ok = all([check(t.__name__, t) for t in tests])
    sys.exit(0 if ok else 1)
