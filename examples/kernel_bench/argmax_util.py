# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Exact argmax/argmin over a dimension, on the NPU.

f32 compare is illegal on AIE2P, but int32 compare, select and max/min
reductions are legal. A float's bits, read as an int32, order like the float
once the 31 low bits of the negatives are flipped: that key is compared
exactly. -0.0 and +0.0 count as equal and NaN as the extreme, as in torch.

The input is read once, in blocks of R = 16 rows (npu_util.rows_reduce_dim1):

1. The extreme of each block, per lane: K / R rows of block extremes.
2. The extreme of those: the lane's extreme.
3. The first block whose extreme equals it. A level stores the row it found
   within its R rows, or 2**30; the level reducing k rows combines R of those
   as `row * S + p`, with S = K // k the rows each covered.
4. That block's R rows, gathered on the host (data movement only), and the
   first of them equal to the extreme.
5. `block * R + row`, in f32 (exact below 2**24).

Steps 2-5 read about 1/R of the input between them. Ties resolve to the lowest
index, as in torch.

A launch's index never enters the arithmetic: on a core, a value computed from
the program id hangs the launch (ERT_CMD_STATE_TIMEOUT).
"""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.backends.amd_triton_npu.config import set_config

sys.path.append(str(Path(__file__).resolve().parent))
from npu_util import (
    block_offsets,
    chunked_apply,
    CachedKernel,
    rows_reduce_dim1,
    EW_BLOCK,
    REDUCE_ROWS,
)

BINARY_F32 = str(Path(__file__).resolve().parent / "solutions" / "_binary_f32.mlir")


@triton.jit
def _key(x, LARGEST: tl.constexpr):
    """int32 whose signed order is the order of the float with bits x.

    -0.0 is +0.0, and a NaN is the extreme sought, as torch's argmax and argmin
    return the first NaN.
    """
    x = tl.where(x == -2147483648, 0, x)
    # Arithmetic shifts are illegal on int32 vectors, so the sign is a compare.
    k = tl.where(x < 0, x ^ 0x7FFFFFFF, x)
    nan = (x & 0x7FFFFFFF) > 0x7F800000
    return tl.where(nan, 2147483647 if LARGEST else -2147483648, k)


@triton.jit
def _rows_extreme(
    X, Y, BLOCK_SIZE: tl.constexpr, R: tl.constexpr, LARGEST: tl.constexpr
):
    """The largest (smallest) of R rows, as the float's bits."""
    pid = tl.program_id(0)
    W: tl.constexpr = BLOCK_SIZE // R
    cols = tl.arange(0, W)
    k = _key(
        tl.load(X + pid * BLOCK_SIZE + tl.arange(0, R)[:, None] * W + cols[None, :]),
        LARGEST,
    )
    if LARGEST:
        m = tl.max(k, axis=0)
    else:
        m = tl.min(k, axis=0)
    # The key undone, up to which zero or NaN. It is also the elementwise op
    # the transform expects after the reduction.
    tl.store(Y + pid * W + cols, tl.where(m < 0, m ^ 0x7FFFFFFF, m))


@triton.jit
def _rows_first_hit(
    X,
    E,
    Y,
    BLOCK_SIZE: tl.constexpr,
    R: tl.constexpr,
    KR: tl.constexpr,
    LARGEST: tl.constexpr,
):
    """The first of R rows whose key equals E's, or 2**30.

    E holds a row per batch; a batch is KR blocks.
    """
    pid = tl.program_id(0)
    W: tl.constexpr = BLOCK_SIZE // R
    cols = tl.arange(0, W)
    rows = tl.arange(0, R)
    x = tl.load(X + pid * BLOCK_SIZE + rows[:, None] * W + cols[None, :])
    e = tl.load(E + (pid // KR) * W + cols)
    hit = tl.where(
        _key(x, LARGEST) == _key(e, LARGEST)[None, :], rows[:, None], 1 << 30
    )
    # A no-op minimum: the elementwise op the transform expects after the reduction.
    tl.store(Y + pid * W + cols, tl.minimum(tl.min(hit, axis=0), 1 << 30))


@triton.jit
def _rows_first(P, Y, BLOCK_SIZE: tl.constexpr, R: tl.constexpr, S: tl.constexpr):
    """The first of R partial results, each covering S, that found a row."""
    pid = tl.program_id(0)
    W: tl.constexpr = BLOCK_SIZE // R
    cols = tl.arange(0, W)
    rows = tl.arange(0, R)
    p = tl.load(P + pid * BLOCK_SIZE + rows[:, None] * W + cols[None, :])
    v = tl.where(p < (1 << 30), rows[:, None] * S + p, 1 << 30)
    tl.store(Y + pid * W + cols, tl.minimum(tl.min(v, axis=0), 1 << 30))


@triton.jit
def _index_f32(A, B, Z, BLOCK_SIZE: tl.constexpr, DOUBLINGS: tl.constexpr):
    """Z = A * 2**DOUBLINGS + B, by doubling A."""
    o = tl.program_id(0) * BLOCK_SIZE + block_offsets(BLOCK_SIZE)
    a = tl.load(A + o)
    for _ in tl.static_range(DOUBLINGS):
        a = a + a
    tl.store(Z + o, a + tl.load(B + o))


class BatchRows:
    """`chunked_apply` input: the row of each batch that a launch covers.

    `rows` is (B, W). A batch is `per` elements of the reduced input, so a
    launch over `chunk` of them covers max(1, chunk // per) batches.
    """

    def __init__(self, rows, per):
        self.rows, self.per = rows, per

    def numel_per(self, chunk):
        return max(1, chunk // self.per) * self.rows.shape[1]

    def fill(self, buf, sl):
        W = self.rows.shape[1]
        b0 = sl.start // self.per
        buf.view(-1, W).copy_(self.rows[b0 : b0 + buf.numel() // W])


def _padded(t, width):
    """(B, N) `t` copied into the first N lanes of a zeroed (B, width)."""
    out = torch.zeros(t.shape[0], width, dtype=t.dtype)
    out[:, : t.shape[1]] = t
    return out


class ArgReduceNPU(torch.nn.Module):
    """argmax/argmin over dim=1 of a 3-D f32 tensor, exact, computed on the NPU."""

    R = 16

    def __init__(self):
        super().__init__()
        self._ck = CachedKernel()

    def _reduce(self, kernel, x, **kw):
        y = rows_reduce_dim1(self._ck, kernel, x, self.R, torch.int32, **kw)
        assert y is not None, f"{tuple(x.shape)} does not fit rows_reduce_dim1"
        return y

    def _first_hit(self, x, ext, largest):
        """(B, N): the first k along x's dim 1 equal to ext."""
        B, K, N = x.shape
        R = self.R
        Np = 1 << (N - 1).bit_length()
        return self._reduce(
            _rows_first,
            x,
            first=(_rows_first_hit, [BatchRows(_padded(ext, Np), K * Np)]),
            level_args=lambda k: (
                {"KR": K // R, "LARGEST": largest} if k == K else {"S": K // k}
            ),
        )

    def forward_arg(self, x, dim, largest=True):
        assert dim == 1 and x.dim() == 3 and x.dtype == torch.float32
        B, K, N = x.shape
        R = self.R
        assert K % R == 0, f"reduction length {K} must be a multiple of {R}"
        bits = x.contiguous().view(torch.int32)
        set_config(transform_tiling_script=REDUCE_ROWS)
        extreme = {"LARGEST": largest}
        blocks = self._reduce(
            _rows_extreme, bits.view(B * K // R, R, N), level_args=lambda k: extreme
        ).view(B, K // R, N)
        if K == R:
            # One block: its extreme is the lane's, and it is the first.
            ext = blocks[:, 0]
            block = torch.zeros(B, N, dtype=torch.int32)
        else:
            ext = self._reduce(_rows_extreme, blocks, level_args=lambda k: extreme)
            block = self._first_hit(blocks, ext, largest)
        rows = bits.view(B, K // R, R, N).gather(
            1, block.to(torch.int64).view(B, 1, 1, N).expand(B, 1, R, N)
        )
        within = self._first_hit(rows.view(B, R, N), ext, largest)
        # block * R + within, below 2**24, so exact in f32.
        set_config(transform_tiling_script=BINARY_F32)
        # One launch over the lanes, padded to whole blocks of the grid.
        Np = 1 << (N - 1).bit_length()
        n = B * Np
        pad = -n % EW_BLOCK
        a, b = (
            F.pad(_padded(t, Np).view(-1).to(torch.float32), (0, pad))
            for t in (block, within)
        )
        idx = chunked_apply(
            self._ck,
            _index_f32,
            torch.empty_like(a),
            [a, b],
            EW_BLOCK,
            n + pad,
            DOUBLINGS=R.bit_length() - 1,
        )
        return idx[:n].view(B, Np)[:, :N].to(torch.int64)
