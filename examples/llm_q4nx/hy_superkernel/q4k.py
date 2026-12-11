# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Q4_K GEMV on FastFlowLM's 32 x 256 blocks, with the arithmetic of mlir-air's
q4k_mvm.cc (the Qwen3.6 / Hy-Memory decode): each group's nibble products
summed in float32, column by column, then w = S s q + M m reduced as two
paths, every float32 term that meets a bf16 scale carried as two bf16 limbs.

The cores read a block as 2368 int16 words, rows in lanes. FastFlowLM's block
keeps two rows of a column in a byte, which a core could only spread over
its lanes by shuffles that do not lower here; `pack_block` rewrites each
block in place, its size unchanged:

  words    0 -  255  [8 groups][32 rows]: scale | min << 8
  words  256 - 2303  [8 groups][8][32 rows]: the nibbles of columns
                     4 j .. 4 j + 3 of the group, column 4 j + s at bit 4 s
  words 2304 - 2367  S bf16 [32], M bf16 [32], as stored
"""

import numpy as np
import triton
import triton.language as tl

BLOCK = 4736  # bytes
WORDS = BLOCK // 2
NIB = tl.constexpr(256)  # the nibbles' first word
SM = tl.constexpr(2304)  # S's first word, M's 32 after


def pack_block(b):
    """FastFlowLM's Q4_K blocks (uint8 [..., 4736]) in the cores' layout,
    a new array of the same shape."""
    b = np.ascontiguousarray(b)
    lead = b.shape[:-1]
    b = b.reshape(-1, BLOCK)
    out = np.empty_like(b)
    o16 = out.view(np.uint16)
    sc = b[:, :256].astype(np.uint16)
    mn = b[:, 256:512].astype(np.uint16)
    o16[:, :256] = sc | (mn << 8)
    q = b[:, 512:4608].reshape(-1, 256, 16)  # [column][row pair]
    rows = np.empty((len(b), 256, 32), np.uint16)
    rows[:, :, 0::2] = q & 15
    rows[:, :, 1::2] = q >> 4
    # [g][j][s][row] -> word [g][j][row] = sum_s nibble << 4 s
    rows = rows.reshape(-1, 8, 8, 4, 32)
    words = rows[:, :, :, 0] | (rows[:, :, :, 1] << 4)
    words |= (rows[:, :, :, 2] << 8) | (rows[:, :, :, 3] << 12)
    o16[:, 256:2304] = words.reshape(-1, 2048)
    out[:, 4608:] = b[:, 4608:]
    return out.reshape(*lead, BLOCK)


@triton.jit
def ones(k, N: tl.constexpr):
    """N lanes of 1.0 (f32) from k, an int the host sets to 1: a - hi with a
    constant 1 is folded to 0 where hi is a's bf16 rounding, a - hi one is
    not."""
    return tl.full([N], k, tl.int32).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _limbs(a, one):
    """a (f32) as hi + lo, two bf16 (as f32); one as `ones` makes it."""
    hi = a.to(tl.bfloat16).to(tl.float32)
    lo = (a - hi * one).to(tl.bfloat16).to(tl.float32)
    return hi, lo


@triton.jit
def _mac_limbs(acc, a, b, one):
    """acc + a b, a f32 and b bf16 (as f32): b times a's low limb, then its
    high one."""
    hi, lo = _limbs(a, one)
    acc = acc + lo * b
    return acc + hi * b


@triton.jit
def q4k_shift_table(tab):
    """q4k_prep's table (256 int16): column c's exponent shift, 512 (c mod
    4). Stores of constants: arange arithmetic does not lower here."""
    for i in range(64):
        for s in tl.static_range(4):
            tl.store(tab + 4 * i + s, s * 512)


@triton.jit
def q4k_prep(xb, xq, sx, tab):
    """What a block's product needs of the 256 x at xb, the same for every
    row block of those columns: x[c] times 2^(-4 (c mod 4)) in xq (a word's
    column s holds its nibble times 2^(4 s)), as bf16 exponents less 4 s;
    x too small for that, below 2^-110, as 0; and each group's sum of x in
    sx (8 f32). tab is q4k_shift_table's."""
    k = tl.arange(0, 256)
    xs = tl.reshape(tl.load(xb + k), [8, 32]).to(tl.float32)
    tl.store(sx + tl.arange(0, 8), tl.sum(xs, axis=1))
    xb16 = tl.load(xb + k).to(tl.int16, bitcast=True)
    sh = tl.load(tab + k)
    ok = (xb16 & 32640) > sh
    tl.store(xq + k, tl.where(ok, xb16 - sh, 0).to(tl.bfloat16, bitcast=True))


@triton.jit
def q4k_zero(acc):
    """Start a row block's acc: 64 f32, the scale path's 32 rows, then the
    min path's."""
    r = tl.arange(0, 32)
    tl.store(acc + r, tl.zeros([32], tl.float32))
    tl.store(acc + 32 + r, tl.zeros([32], tl.float32))


@triton.jit
def q4k_block(xq, w, acc, t, p, sx, one):
    """One block, its x as q4k_prep left it at xq and sx, added to acc.
    w the block's 2368 words; t (32 f32) and p (64 f32) scratch: a group's
    products, the block's two paths; one as `ones` makes it (32 lanes)."""
    r = tl.arange(0, 32)
    tl.store(p + r, tl.zeros([32], tl.float32))
    tl.store(p + 32 + r, tl.zeros([32], tl.float32))
    for g in range(8):
        tl.store(t + r, tl.zeros([32], tl.float32))
        for j in range(8):
            v = tl.load(w + NIB + g * 256 + j * 32 + r)
            tj = tl.load(t + r)
            c = xq + g * 32 + j * 4
            for s in tl.static_range(4):
                # column 4 j + s times 2^(4 s), exactly, as bf16; the top
                # nibble's word converted unsigned
                if s == 3:
                    q = (v & -4096).to(tl.uint16, bitcast=True).to(tl.bfloat16)
                else:
                    q = (v & (15 << (4 * s))).to(tl.bfloat16)
                tj += q.to(tl.float32) * tl.full([32], tl.load(c + s), tl.bfloat16).to(
                    tl.float32
                )
            tl.store(t + r, tj)
        sm = tl.load(w + g * 32 + r)
        sc = (sm & 255).to(tl.bfloat16).to(tl.float32)
        # min << 8 converted unsigned is min times 256, exactly
        mn = (
            (sm & -256).to(tl.uint16, bitcast=True).to(tl.bfloat16)
            * tl.full([32], 0.00390625, tl.bfloat16)
        ).to(tl.float32)
        tl.store(p + r, _mac_limbs(tl.load(p + r), tl.load(t + r), sc, one))
        # the group's sum of x, as two bf16 limbs
        sxg = tl.load(sx + g)
        sxh = sxg.to(tl.bfloat16)
        hi = tl.full([32], sxh, tl.bfloat16).to(tl.float32)
        lo = tl.full([32], (sxg - sxh.to(tl.float32)).to(tl.bfloat16), tl.bfloat16)
        lo = lo.to(tl.float32)
        tl.store(p + 32 + r, (tl.load(p + 32 + r) + mn * lo) + mn * hi)
    S = tl.load(w + SM + r).to(tl.bfloat16, bitcast=True).to(tl.float32)
    M = tl.load(w + SM + 32 + r).to(tl.bfloat16, bitcast=True).to(tl.float32)
    tl.store(acc + r, _mac_limbs(tl.load(acc + r), tl.load(p + r), S, one))
    tl.store(
        acc + 32 + r, _mac_limbs(tl.load(acc + 32 + r), tl.load(p + 32 + r), M, one)
    )


@triton.jit
def q4k_flush(acc, y):
    """The row block, scale path plus min path, as bf16 at y + 32: room for
    a packet header before it, and 64-byte aligned (a vector store that is
    not writes at the address rounded down)."""
    r = tl.arange(0, 32)
    tl.store(y + 32 + r, (tl.load(acc + r) + tl.load(acc + 32 + r)).to(tl.bfloat16))
