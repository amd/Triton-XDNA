# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Q8_0 GEMV for the decode's GEMV array, in units the cores read as int16
words, as they read a Q4_K block (`hy_superkernel.q4k`): one array carries
the dense projections and the routed experts.

A Q8_0 block of the bundle (32 rows x 256 columns) is two units, unit h its
columns 128 h .. 128 h + 127, rows in lanes:

  words    0 -  127  the scales, bf16 [4 groups][32 rows]
  words  128 - 2175  [4 groups][16][32 rows]: columns 2 j and 2 j + 1 of the
                     group, (code of 2 j) + 128 in the low byte, the code of
                     2 j + 1 in the high one

2176 words, padded to a Q4_K block's 2368. A word's low byte converts
unsigned and its high byte signed times 256, both exact in bf16; `q8_prep`
scales the odd columns' x by 2^-8 and keeps -128 times each group's sum of
the even columns' x, which starts the group's sum.
"""

import numpy as np
import triton
import triton.language as tl

from hy_superkernel.q4k import WORDS, _mac_limbs

UW = 2176  # a unit's words in use
Q = tl.constexpr(128)  # the codes' first word


def pack_units(raw, scale=1.0):
    """Q8_0 blocks (uint8 [..., 8704]) -> units, uint8 [..., 2, 4736];
    `scale` times the scales (rounded to bf16)."""
    from ml_dtypes import bfloat16

    b = np.ascontiguousarray(raw).view(np.uint8)
    lead = b.shape[:-1]
    b = b.reshape(-1, 8704)
    out = np.zeros((len(b), 2, 2 * WORDS), np.uint8)
    o16 = out.view(np.uint16)
    sc = b[:, :512].copy().view(bfloat16)
    if scale != 1.0:
        sc = (sc.astype(np.float32) * np.float32(scale)).astype(bfloat16)
    o16[:, :, :128] = sc.view(np.uint16).reshape(-1, 2, 128)
    q = b[:, 512:].view(np.int8).reshape(-1, 2, 4, 16, 2, 32)  # [h][g][j][s][row]
    lo = (q[:, :, :, :, 0].astype(np.int16) + 128).astype(np.uint16)
    hi = q[:, :, :, :, 1].astype(np.uint8).astype(np.uint16) << 8
    o16[:, :, 128:UW] = (lo | hi).reshape(-1, 2, UW - 128)
    return out.reshape(*lead, 2, 2 * WORDS)


@triton.jit
def q8_shift_table(tab):
    """q8_prep's table (256 int16): 0 at the even columns, 8 exponent steps
    at the odd ones."""
    for i in range(128):
        for s in tl.static_range(2):
            tl.store(tab + 2 * i + s, s * 1024)


@triton.jit
def q8_prep(xb, xq, sx, tab):
    """What a column block's two units' products need of the 256 x at xb: x
    in xq, the odd columns' times 2^-8 (0 where x is below 2^-118), and in sx
    (8 f32) -128 times each group's sum of the even columns' x."""
    k = tl.arange(0, 256)
    xb16 = tl.load(xb + k).to(tl.int16, bitcast=True)
    sh = tl.load(tab + k)
    xe = tl.where(sh == 0, xb16, 0).to(tl.bfloat16, bitcast=True)
    xe = (xe * tl.full([256], -128.0, tl.bfloat16)).to(tl.float32)
    tl.store(sx + tl.arange(0, 8), tl.sum(tl.reshape(xe, [8, 32]), axis=1))
    ok = (xb16 & 32640) > sh
    tl.store(xq + k, tl.where(ok, xb16 - sh, 0).to(tl.bfloat16, bitcast=True))


@triton.jit
def q8_unit(xq, w, acc, t, sx, one):
    """acc[32 rows] += the unit w times its 128 x, as q8_prep left them at xq
    and sx; t 32 f32 of scratch; one as `q4k.ones` makes it."""
    r = tl.arange(0, 32)
    for g in range(4):
        tl.store(t + r, tl.full([32], tl.load(sx + g), tl.float32))
        for j in range(8):
            tj = tl.load(t + r)
            for s in tl.static_range(2):
                v = tl.load(w + Q + g * 512 + (2 * j + s) * 32 + r)
                c = xq + g * 32 + (2 * j + s) * 2
                lo = (v & 255).to(tl.bfloat16).to(tl.float32)
                hi = (v & -256).to(tl.bfloat16).to(tl.float32)
                tj += lo * tl.full([32], tl.load(c), tl.bfloat16).to(tl.float32)
                tj += hi * tl.full([32], tl.load(c + 1), tl.bfloat16).to(tl.float32)
            tl.store(t + r, tj)
        sc = tl.load(w + g * 32 + r).to(tl.bfloat16, bitcast=True).to(tl.float32)
        tl.store(acc + r, _mac_limbs(tl.load(acc + r), tl.load(t + r), sc, one))
