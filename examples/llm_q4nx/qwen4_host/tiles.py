# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The row-split GEMM's A from float32 rows, bfp16 tiles, as a Triton CPU
kernel bit for bit mlir-air's host C (shared/fused_prefill/kernels/
hostops.c tile_a_rows, its AVX-512 path bfp_row_avx512): each value rounded
to bf16 (to nearest even), per 8 values along k one exponent byte (127 + the
largest exponent) and 8 int8 mantissas, value 2^(6 - exponent) rounded to
even; a mantissa that rounds to 128 moves the group up an exponent; groups
whose largest exponent is below 8 are zeros. A tile [TM / 16][TK / 8][2]
blocks (row block pairs, k groups, the pair's two), 72 bytes a block; row
block ty of K step s at tile ty dr + s dk."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rint(x):
    big = 12582912.0
    return (x + big) - big


@triton.jit
def _tile_rs(x, ldx, rows, t, d0, dr, dk, rs, KS, TM: tl.constexpr, TK: tl.constexpr):
    """One item rs (8 rows by one K step) of a job: rows[0 .. t) of x into
    the tiles at d0 (tile strides dr, dk)."""
    NB: tl.constexpr = TM // 8
    NK: tl.constexpr = TK // 8
    rb = rs // KS
    s = rs % KS
    ty = rb // NB
    b = rb % NB
    g = tl.arange(0, 8)
    kb = tl.arange(0, NK)
    c = tl.arange(0, 8)
    r = rb * 8 + g
    live = r < t
    row = tl.load(rows + r, mask=live, other=0)
    xp = (
        x + row[:, None, None] * ldx + s * TK + kb[None, :, None] * 8 + c[None, None, :]
    )
    v = tl.load(xp, mask=live[:, None, None], other=0.0)
    u = v.to(tl.int32, bitcast=True)
    u = (u + (0x7FFF + ((u >> 16) & 1))) & -65536  # bf16, to nearest even
    xv = u.to(tl.float32, bitcast=True)
    e = (u >> 23) & 0xFF
    em = tl.max(e, axis=2)  # [8 g][NK]
    sc = ((260 - tl.maximum(em, 8)) << 23).to(tl.float32, bitcast=True)
    p = xv * sc[:, :, None]
    m = _rint(p)
    top = tl.max(tl.abs(m), axis=2)
    up = top > 127.0
    m = tl.where(up[:, :, None], _rint(p * 0.5), m)
    small = em < 8
    em = tl.where(small, 0, em + up.to(tl.int32))
    m = tl.where(small[:, :, None], 0.0, m)
    tile = 72 * NB * NK
    d = (
        d0
        + (ty * dr + s * dk).to(tl.int64) * tile
        + 72 * (b % 2)
        + 144 * ((b // 2) * NK + kb[None, :])
        + 9 * g[:, None]
    )
    tl.store(d, em.to(tl.int8))
    tl.store(d[:, :, None] + 1 + c[None, None, :], m.to(tl.int32).to(tl.int8))


@triton.jit
def _tile_a_rows(x, ldx, rows, t, dst, dr, dk, KS, TM: tl.constexpr, TK: tl.constexpr):
    _tile_rs(x, ldx, rows, t, dst, dr, dk, tl.program_id(0), KS, TM, TK)


@triton.jit
def _tile_a_rows_n(
    x,
    ldx,
    rows,
    dst,
    job,
    first,
    r0,
    t,
    doff,
    dr,
    dk,
    KS,
    TM: tl.constexpr,
    TK: tl.constexpr,
):
    i = tl.program_id(0)
    j = tl.load(job + i)
    _tile_rs(x, ldx, rows + tl.load(r0 + j), tl.load(t + j), dst + tl.load(doff + j), tl.load(dr + j),
             tl.load(dk + j), i - tl.load(first + j), KS, TM, TK)  # fmt: skip


def tile_a_rows_n(x, jobs, dst, TM, TK):
    """tile_a_rows for each job (rows, byte offset into dst, dr, dk) in one
    launch (hostops.c tile_a_rows_n): x float32 [*, K], dst int8."""
    K = x.shape[1]
    ks = K // TK
    t = torch.tensor([len(r) for r, _, _, _ in jobs], dtype=torch.int64)
    items = (t + 7) // 8 * ks
    first = torch.cumsum(items, 0) - items
    job = torch.repeat_interleave(torch.arange(len(jobs)), items)
    rows = torch.cat([torch.as_tensor(r, dtype=torch.int64) for r, _, _, _ in jobs])
    r0 = torch.cumsum(t, 0) - t
    doff, dr, dk = (
        torch.tensor([j[i] for j in jobs], dtype=torch.int64) for i in (1, 2, 3)
    )
    n = int(items.sum())
    if n:
        _tile_a_rows_n[(n,)](x, x.stride(0), rows, dst, job, first, r0, t, doff, dr, dk, ks, TM, TK,
                             enable_fp_fusion=False)  # fmt: skip
    return dst


def tile_a_rows(x, rows, dst, dr, dk, TM, TK):
    """x float32 [*, K]; rows int64 [t]; dst int8 (the A buffer, tiles at
    dr / dk tile strides). As hostops.tile_a_rows(x, rows, dst, TM, TK)."""
    t, K = rows.numel(), x.shape[1]
    ks = K // TK
    _tile_a_rows[(triton.cdiv(t, 8) * ks,)](x, x.stride(0), rows, t, dst, dr, dk, ks, TM, TK,
                                            enable_fp_fusion=False)  # fmt: skip
    return dst


@triton.jit
def _rs_untile(c, dst, ldd, n, gnc, rounds, mg, hr, slot, F32: tl.constexpr):
    o = tl.program_id(0)
    g = o // 16
    i = o % 16
    k = tl.arange(0, 64)
    for p in range(0, tl.cdiv(n, 64)):
        if p < gnc * rounds:
            r = p // gnc
            tx = p % gnc
            live = p * 64 + k < n
            v = tl.load(
                c
                + (((tx * rounds + r) * mg + g) * hr + slot).to(tl.int64) * 1024
                + i * 64
                + k,
                mask=live,
            )
            d = dst + o.to(tl.int64) * ldd + p * 64 + k
            if F32:
                tl.store(
                    d, (v.to(tl.int32) << 16).to(tl.float32, bitcast=True), mask=live
                )
            else:
                tl.store(d, v, mask=live)


def rs_untile(c, rounds, mg, hr, slot, t, n, dst):
    """hostops.c rs_untile / rs_untile_f32 for one core row `slot`: the
    row-split GEMM's tiles c (bf16 bits, int16 [gnc, ...]) -> dst [t, >= n]
    (int16 bf16 bits, or float32), its first t rows and n columns."""
    _rs_untile[(t,)](
        c,
        dst,
        dst.stride(0),
        n,
        c.shape[0],
        rounds,
        mg,
        hr,
        slot,
        dst.dtype == torch.float32,
    )
    return dst


@triton.jit
def _q4k_prefill(src, dst):
    b = tl.program_id(0).to(tl.int64)
    s = src + b * 4736
    d = dst + b // 4 * 4 * 5120 + b % 4 // 2 * 2 * 5120 + b % 2 * 2560
    q = s + 512
    # the nibbles: t[(((p 4 + g) 4 + kq) 2 + o) 32 + j] of k half h
    h = tl.arange(0, 2)[:, None, None, None, None, None]
    p = tl.arange(0, 2)[None, :, None, None, None, None]
    g = tl.arange(0, 4)[None, None, :, None, None, None]
    kq = tl.arange(0, 4)[None, None, None, :, None, None]
    o = tl.arange(0, 2)[None, None, None, None, :, None]
    j = tl.arange(0, 32)[None, None, None, None, None, :]
    k0 = h * 128 + g * 32 + kq * 8
    nn = p * 16 + o * 8 + j // 4
    c = (j % 4) * 2
    sh = 4 * (nn & 1)
    lo = (tl.load(q + (k0 + c) * 16 + nn // 2).to(tl.int32) >> sh) & 15
    hi = (tl.load(q + (k0 + c + 1) * 16 + nn // 2).to(tl.int32) >> sh) & 15
    tl.store(
        d + h * 5120 + (((p * 4 + g) * 4 + kq) * 2 + o) * 32 + j,
        (lo | (hi << 4)).to(tl.int8),
    )
    # the constants: bf16(scale_byte S) and bf16(min_byte M) per group, column
    gg = tl.arange(0, 8)[:, None, None]
    pp = tl.arange(0, 2)[None, :, None]
    i = tl.arange(0, 16)[None, None, :]
    n2 = pp * 16 + i
    s16 = (s + 4608).to(tl.pointer_type(tl.int16), bitcast=True)
    sf = (tl.load(s16 + n2).to(tl.int32) << 16).to(tl.float32, bitcast=True)
    mf = (tl.load(s16 + 32 + n2).to(tl.int32) << 16).to(tl.float32, bitcast=True)
    sc = (tl.load(s + gg * 32 + n2).to(tl.int32) & 255).to(tl.float32) * sf
    mn = (tl.load(s + 256 + gg * 32 + n2).to(tl.int32) & 255).to(tl.float32) * mf
    cst = (d + (gg // 4) * 5120 + 2048).to(tl.pointer_type(tl.int16), bitcast=True) + (
        (gg % 4) * 2 + pp
    ) * 32
    tl.store(cst + i, _bf16_bits(sc))
    tl.store(cst + 16 + i, _bf16_bits(mn))


@triton.jit
def _bf16_bits(x):
    u = x.to(tl.int32, bitcast=True)
    return ((u + (0x7FFF + ((u >> 16) & 1))) >> 16).to(tl.int16)


def q4k_prefill(src, dst):
    """hostops.c q4k_prefill: Q4_K row groups [..., 4, 4736] (uint8, flat) ->
    the fused prefill's layout [..., 4, 5120] in dst (uint8, flat)."""
    n = src.numel() // 4736
    _q4k_prefill[(n,)](
        src.view(torch.int8), dst.view(torch.int8), enable_fp_fusion=False
    )
    return dst
