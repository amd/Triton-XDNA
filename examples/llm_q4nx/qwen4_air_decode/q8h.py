# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The Qwen4 decode's Q8_0 GEMV units, with the arithmetic of mlir-air's
qwen4_35b_a3b_q4nx/kernels/q8h_mvm.cc (q8h_step). A 32-row block of the
bundle is two 4736-byte units, a column block's h = 0 and h = 1, which the
GEMV array streams one after the other as mlir-air's decode does
(Qwen4Q4nx.q8_units). mlir-air's units hold rows 0-15 and 16-31, a core
reducing each row's 8 column lanes at the end; a Triton core reduces across
vectors instead, so `pack_pair` rewrites a pair in place, size and order
unchanged, to keep a row in a lane:

  unit h:  d bf16 [4 groups][2][32 rows] (groups 4 h .. 4 h + 3: a group's
                                          low bytes, then its high bytes;
                                          256 bytes)
           q int8 [16 kt][8 k][32 rows]  (columns 8 kt + k, kt 16 h ..,
                                          4096 bytes)
           zeros                         (384 bytes)

Per row and column lane k (q8h_mvm.cc): p = sum over a group's 4 kt of q x
in float32; c_k += p d as two bf16 limbs, high then low, group by group; at
the end of the column block, acc += ((c0 + c4) + (c2 + c6)) + ((c1 + c5) +
(c3 + c7)), the order of its 8-lane reduce.
"""

import numpy as np
import triton
import triton.language as tl

UNIT = 4736
QOFF = tl.constexpr(256)  # q's first byte


def pack_pair(units):
    """mlir-air's Q8 units uint8 [..., 2, 4736] (a column block's h = 0, 1)
    -> the cores' pair, a new array of the same shape."""
    u = np.ascontiguousarray(units)
    lead = u.shape[:-2]
    u = u.reshape(-1, 2, UNIT)
    n = len(u)
    d = u[:, :, :256].copy().view(np.uint16).reshape(n, 2, 8, 16)  # [h][g][r]
    d = d.transpose(0, 2, 1, 3).reshape(n, 8, 32)  # [g][32 rows]
    q = u[:, :, 256:4352].view(np.int8).reshape(n, 2, 2, 32, 8, 8)  # [h][hp][kt][r][k]
    q = q.transpose(0, 3, 5, 1, 2, 4).reshape(
        n, 32, 8, 32
    )  # [kt][k][row 16 h + 8 hp + r]
    out = np.zeros_like(u)
    # a pointer cast to read them as bf16 would make the core's scalar reads
    # unstructured: the bytes go as planes the core puts together
    db = d.view(np.uint8).reshape(n, 8, 32, 2).transpose(0, 1, 3, 2)  # [g][lo, hi][32]
    for h in range(2):
        out[:, h, :256] = np.ascontiguousarray(db[:, 4 * h : 4 * h + 4]).reshape(n, -1)
        out[:, h, 256:4352] = (
            np.ascontiguousarray(q[:, 16 * h : 16 * h + 16])
            .reshape(n, -1)
            .view(np.uint8)
        )
    return out.reshape(*lead, 2, UNIT)


@triton.jit
def q8h_begin(c):
    """A column block's pair starts: its column lanes' sums c (8 x 32 f32)
    zero."""
    r = tl.arange(0, 32)
    for k in range(8):
        tl.store(c + 32 * k + r, tl.zeros([32], tl.float32))


@triton.jit
def q8h_unit(xs, w, c, one):
    """A unit (its bytes at w, as `pack_pair` lays them) against its 128
    columns of x at xs (a scalar read whose offset involves the arguments
    does not lower here): its 4 groups into c. one as
    hy_superkernel.q4k.ones makes it (32 lanes)."""
    r = tl.arange(0, 32)
    # bounds known only at run time: unrolled, the code would not fit the
    # program memory
    for g in range(4):
        lo8 = tl.load(w + 64 * g + r).to(tl.int16) & 255
        hi8 = tl.load(w + 64 * g + 32 + r).to(tl.int16)
        s = (hi8 * 256 + lo8).to(tl.bfloat16, bitcast=True).to(tl.float32)
        for k in range(8):
            p = tl.zeros([32], tl.float32)
            for j in tl.static_range(4):
                kt = 4 * g + j
                qv = (
                    tl.load(w + QOFF + 256 * kt + 32 * k + r)
                    .to(tl.int16)
                    .to(tl.bfloat16)
                )
                xv = tl.full([32], tl.load(xs + (8 * kt + k)), tl.bfloat16)
                p = p + qv.to(tl.float32) * xv.to(tl.float32)
            hi = p.to(tl.bfloat16).to(tl.float32)
            lo = (p - hi * one).to(tl.bfloat16).to(tl.float32)
            ck = tl.load(c + 32 * k + r) + hi * s
            tl.store(c + 32 * k + r, ck + lo * s)


@triton.jit
def q8h_end(acc, c, cb):
    """The pair's end: the block's 32 rows into acc (32 f32; cb == 0
    starts it), the 8 column lanes reduced as q8h_mvm.cc's."""
    r = tl.arange(0, 32)
    a0 = tl.load(c + r) + tl.load(c + 128 + r)
    a1 = tl.load(c + 32 + r) + tl.load(c + 160 + r)
    a2 = tl.load(c + 64 + r) + tl.load(c + 192 + r)
    a3 = tl.load(c + 96 + r) + tl.load(c + 224 + r)
    sum8 = (a0 + a2) + (a1 + a3)
    if cb == 0:
        tl.store(acc + r, sum8)
    else:
        tl.store(acc + r, tl.load(acc + r) + sum8)


@triton.jit
def q8h_step(xs, w, acc, c, cb, h, one):
    """Unit h of column block cb against its columns of x at xs (x + 256 cb
    + 128 h): q8h_begin before h = 0, q8h_end after h = 1."""
    if h == 0:
        q8h_begin(c)
    q8h_unit(xs, w, c, one)
    if h == 1:
        q8h_end(acc, c, cb)


@triton.jit
def q8h_flush(acc, y):
    """The row block's 32 rows as bf16 at y + 32 (room for a packet header
    before it; 64-byte aligned), acc + 0 as q4k_flush adds the empty min
    path."""
    r = tl.arange(0, 32)
    tl.store(
        y + 32 + r, (tl.load(acc + r) + tl.zeros([32], tl.float32)).to(tl.bfloat16)
    )


def model(x, pairs):
    """q8h_step over one row block's packed pairs [ncb, 2, 4736] in numpy
    float32, round-to-nearest bf16 limbs: its 32 rows (before the flush)."""
    from ml_dtypes import bfloat16

    f32 = np.float32

    def bf(a):
        return np.asarray(a, f32).astype(bfloat16).astype(f32)

    acc = np.zeros(32, f32)
    for cb, pair in enumerate(pairs):
        C = np.zeros((8, 32), f32)
        for h in range(2):
            u = pair[h]
            d = (
                u[:256]
                .reshape(4, 2, 32)
                .transpose(0, 2, 1)
                .copy()
                .view(bfloat16)
                .astype(f32)
                .reshape(4, 32)
            )
            q = u[256:4352].view(np.int8).astype(f32).reshape(16, 8, 32)
            xx = bf(x[cb * 256 + 128 * h : cb * 256 + 128 * h + 128]).reshape(16, 8)
            for g in range(4):
                for k in range(8):
                    p = np.zeros(32, f32)
                    for j in range(4):
                        p = f32(p + q[4 * g + j, k] * xx[4 * g + j, k])
                    hi = bf(p)
                    lo = bf(f32(p - hi))
                    C[k] = f32(f32(C[k] + hi * d[g]) + lo * d[g])
        A = f32(C[0:4] + C[4:8])
        B = f32(A[0:2] + A[2:4])
        acc = f32(acc + f32(B[0] + B[1]))
    return acc
