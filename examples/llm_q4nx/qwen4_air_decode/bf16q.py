# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The Qwen4 decode's bf16 GEMV units with the arithmetic of mlir-air's
qwen4_35b_a3b_q4nx/kernels/bf16_mvm.cc (bf16_step) and mvm.cc (bf16_step16):
mlir-air's unit q of a 32-row block's column block holds rows 8 q .. 8 q + 7
over its 256 columns, [32 kt][8 r][8 k] (column 8 kt + k), each row's 8
column lanes reduced at the unit's end. A Triton core keeps a row in a lane
and reduces across vectors, so a pair of units (rows 0-15: the router
logits' phase "rt" streams only these; or rows 16-31) is rewritten in place,
size and order unchanged (`pack_rt`; a block's four units as two pairs,
`pack_quad`):

  unit h:  w bf16 [16 kt][8 k][16 rows]  (columns 8 kt + k, kt 16 h ..;
                                          4096 bytes)
           zeros                          (640 bytes)

Per row and column lane k: c_k = sum over the 32 kt of w x in float32, in
order (unit h = 1 continues unit 0's); then acc += ((c0 + c4) + (c2 + c6)) +
((c1 + c5) + (c3 + c7)), bf16_mvm.cc's 8-lane reduce.
"""

import numpy as np
import triton
import triton.language as tl

from . import q8h

UNIT = 4736


def pack_rt(units):
    """mlir-air's bf16 units uint8 [..., 2, 4736], a pair of a column block
    (rows 8 q .. 8 q + 15) -> the cores' pair, a new array of the same
    shape."""
    u = np.ascontiguousarray(units)
    lead = u.shape[:-2]
    u = u.reshape(-1, 2, UNIT)
    n = len(u)
    w = u[:, :, :4096].copy().view(np.uint16).reshape(n, 2, 32, 8, 8)  # [q][kt][r][k]
    w = w.transpose(0, 2, 4, 1, 3).reshape(n, 32, 8, 16)  # [kt][k][row 8 q + r]
    out = np.zeros_like(u)
    for h in range(2):
        out[:, h, :4096] = (
            np.ascontiguousarray(w[:, 16 * h : 16 * h + 16])
            .reshape(n, -1)
            .view(np.uint8)
        )
    return out.reshape(*lead, 2, UNIT)


def pack_quad(units):
    """mlir-air's bf16 units uint8 [..., 4, 4736] (a column block's q = 0 ..
    3: bf16_mvm.cc bf16_step) -> the cores' two pairs (`pack_rt`)."""
    u = np.ascontiguousarray(units)
    return pack_rt(u.reshape(*u.shape[:-2], 2, 2, UNIT)).reshape(u.shape)


@triton.jit
def bf16_unit(xs, w, c):
    """Unit h of a pair (as `pack_rt` lays it; read as int16 words) against
    its 128 columns of x at xs (x + 256 cb + 128 h), into c (8 x 32 f32, the
    column lanes' sums across the pair; q8h.q8h_begin zeroes it). A 64-byte
    read holds the 16 rows of columns k and k + 1 (k even) of a kt: column
    k's sums keep lanes 0-15 of their products, k + 1's lanes 16-31 (a
    vector read at 32 bytes would read the 64 below)."""
    r = tl.arange(0, 32)
    # kt in runs of 4, the sums through c between runs (program memory)
    for kp in range(4):
        for k4 in range(4):
            c0 = tl.load(c + 64 * kp + r)
            c1 = tl.load(c + 64 * kp + 32 + r)
            for j in tl.static_range(4):
                kt = 4 * k4 + j
                wv = (
                    tl.load(w + 128 * kt + 32 * kp + r)
                    .to(tl.bfloat16, bitcast=True)
                    .to(tl.float32)
                )
                x0 = tl.full([32], tl.load(xs + (8 * kt + 2 * kp)), tl.bfloat16)
                x1 = tl.full([32], tl.load(xs + (8 * kt + 2 * kp + 1)), tl.bfloat16)
                c0 = c0 + wv * x0.to(tl.float32)
                c1 = c1 + wv * x1.to(tl.float32)
            tl.store(c + 64 * kp + r, c0)
            tl.store(c + 64 * kp + 32 + r, c1)


@triton.jit
def bf16_end(acc, c, cb, ro):
    """The pair's end, rows ro .. ro + 15 of the block (ro 0 or 16): the
    odd columns' lanes come down by 16 through c, the 8 column lanes reduced
    as bf16_mvm.cc's, into acc lanes 0-15 (ro 0; cb == 0 starts them) or
    lanes 64-79 (ro 16), which are copied to lanes 16-31 (acc 96 f32: a
    vector store at acc + 16 is one of 32 lanes, so rows 16-31 are kept
    apart from the next column block's rows 0-15; acc[32:64] is left zero,
    the flush's empty min path)."""
    r = tl.arange(0, 32)
    a0 = tl.load(c + r) + tl.load(c + 128 + r)
    a1 = tl.load(c + 48 + r) + tl.load(c + 176 + r)
    a2 = tl.load(c + 64 + r) + tl.load(c + 192 + r)
    a3 = tl.load(c + 112 + r) + tl.load(c + 240 + r)
    sum8 = (a0 + a2) + (a1 + a3)
    # rows ro .. ro + 15 summed at acc + 4 ro (lanes 16-31 dropped)
    if cb == 0:
        tl.store(acc + 4 * ro + r, sum8)
    else:
        tl.store(acc + 4 * ro + r, tl.load(acc + 4 * ro + r) + sum8)
    if ro > 0:
        tl.store(acc + 16 + r, tl.load(acc + 64 + r))
        tl.store(acc + 32 + r, tl.zeros([32], tl.float32))


@triton.jit
def bf16_hilo(acc, c):
    """mvm.cc bf16_step16's end (the router logits, after a row block's last
    unit): the 16 sums as bf16 hi / lo pairs, acc[2 r] and acc[2 r + 1],
    which the flush emits as they are; c scratch."""
    r = tl.arange(0, 32)
    for q in range(16):
        a = tl.load(acc + q)
        hb = a.to(tl.bfloat16).to(tl.float32)
        tl.store(c + 2 * q, hb)
        tl.store(c + 2 * q + 1, a - hb)
    tl.store(acc + r, tl.load(c + r))


@triton.jit
def bf16_step16(xs, w, acc, c, cb, h, last, ro):
    """Unit h of a pair of column block cb, rows ro ..: q8h_begin before h
    = 0, bf16_end after h = 1, then (last: after the row block's last unit,
    the router logits) bf16_hilo. mvm.cc bf16_step16 (ro 0) and bf16_mvm.cc
    bf16_step (a block's two pairs)."""
    if h == 0:
        q8h.q8h_begin(c)
    bf16_unit(xs, w, c)
    if h == 1:
        bf16_end(acc, c, cb, ro)
    # (a loop, not an if: a scalar address computed under an scf.if makes
    # triton-shared's pointer analysis give up on the function)
    for _ in range(last):
        bf16_hilo(acc, c)
