# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Shared prefix-sum helpers for the KernelBench cumsum problems.

Sums are accumulated in f32 (f32 vector add is legal on AIE2P). The scan
axis is laid out outermost so every operand is a contiguous slice.
"""

import sys
from pathlib import Path

import torch

sys.path.append(str(Path(__file__).resolve().parent))
from matmul_util import MatmulNPU

# Rows per block in the blocked scan; any power of two dividing K.
BLOCK_ROWS = 64


def blocked_scan(ck, kernel, x, BS, dtype, identity, ew):
    """Inclusive prefix scan of a 2-D tensor along dim 1, blocked.

    With k = b*BS + i stored as [i][b][m]:
      1. sequential scan within blocks, BS-1 rounds;
      2. inclusive scan of the block totals;
      3. apply the exclusive block prefix to every position.

    ``ew(kernel, out, a, b, n)`` performs one elementwise op; ``identity`` is
    the scan identity (1 for product, 0 for sum).
    """
    rows, K = x.shape
    nb = K // BS
    # (row, block, i) -> (i, block, row) as a 2-D transpose, then a swap that
    # moves contiguous rows-long runs. A strided 3-D permute copies element by
    # element: 5x slower here, and 12x for the inverse below.
    st = (
        x.contiguous()
        .t()
        .contiguous()
        .view(nb, BS, rows)
        .transpose(0, 1)
        .contiguous()
        .view(BS, nb * rows)
    )
    per = nb * rows  # elements in one position slice

    # 1. sequential within blocks
    for i in range(1, BS):
        ew(kernel, st[i], st[i], st[i - 1], per)

    # 2. exclusive prefix over block totals
    tot = st[BS - 1].clone().view(nb, rows)
    pre = torch.full((nb, rows), identity, dtype=dtype)
    if nb > 1:
        inc = _hillis(ck, kernel, tot.reshape(-1), nb, rows, dtype, identity, ew)
        pre[1:] = inc.view(nb, rows)[:-1]
    pre = pre.reshape(-1)

    # 3. apply the block prefix
    for i in range(BS):
        ew(kernel, st[i], st[i], pre, per)

    return (
        st.view(BS, nb, rows)
        .transpose(0, 1)
        .contiguous()
        .view(K, rows)
        .t()
        .contiguous()
    )


def _hillis(ck, kernel, buf, n_rows, width, dtype, identity, ew):
    """Hillis-Steele inclusive scan over `n_rows` of `width`, for the block totals."""
    n = n_rows * width
    pad = 1
    while pad * 2 < n_rows:
        pad *= 2
    pad *= width
    cur = torch.full((pad + n,), identity, dtype=dtype)
    cur[pad:] = buf
    nxt = torch.full((pad + n,), identity, dtype=dtype)
    d = 1
    while d < n_rows:
        sh = d * width
        ew(kernel, nxt[pad:], cur[pad:], cur[pad - sh : pad - sh + n], n)
        cur, nxt = nxt, cur
        d *= 2
    return cur[pad:]


class PrefixSumNPU(MatmulNPU):
    """Mixin providing an inclusive prefix sum over dim 1 on the NPU."""

    def _cumsum_matmul(self, x, reverse=False, exclusive=False):
        """Prefix sum along dim 1 of x (B, L) as two matmul passes.

        Rows are cut into blocks of 256. Pass 1 gives each block the sum of
        the blocks before it; pass 2 multiplies each block plus that offset by
        a triangle of ones. Matmul operands carry seven significant bits, so
        the offset is passed as three seven-bit terms.
        """
        Bn, L = x.shape
        b = 256
        nblk = L // b
        M1, M2 = (1 << 25) // L, 65536
        assert (
            L % b == 0 and nblk <= 256 and Bn % M1 == 0 and (Bn * nblk) % M2 == 0
        ), x.shape

        k = torch.arange(L)[:, None]
        c = torch.arange(256)[None, :]
        before = (k >= (c + 1) * b) if reverse else (k < c * b)
        O = self._matmul_rows(
            lambda a, j: a.copy_(x[j * M1 : (j + 1) * M1]),
            Bn // M1,
            M1,
            L,
            (before & (c < nblk)).float(),
        )
        O = O.view(Bn, 256)[:, :nblk].reshape(-1)

        K2 = b + 64
        i = torch.arange(K2)[:, None]
        tri = (i >= c) if reverse else (i <= c)
        if exclusive:
            tri = tri & (i != c)
        offs = (b, b + 16, b + 32)
        U = (tri & (i < b)).float()
        U[list(offs)] = 1
        blocks = x.view(-1, b)

        def fill(a, j):
            s = slice(j * M2, (j + 1) * M2)
            a[:, :b] = blocks[s]
            a[:, b:] = 0
            o = O[s]
            for col in offs:
                mant, e = torch.frexp(o)
                t = torch.ldexp(torch.round(mant * 128) / 128, e)  # seven bits
                a[:, col] = t
                o = o - t

        return self._matmul_rows(fill, blocks.shape[0] // M2, M2, K2, U).view(Bn, L)
