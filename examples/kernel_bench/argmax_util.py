# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Exact argmax/argmin over a dimension, on the NPU.

f32 compare is illegal on AIE2P; bf16 compare and select are legal. Each float
is mapped to a 32-bit key whose integer order matches float order, and the
argmax is taken lexicographically over its four bytes, most significant
first. A byte is at most 255, so it is exact in bf16.

The index k is split as k = g + 16*p (g < 16, p < 256) so both parts are
exact in bf16; ties resolve to the lowest index. The reduction axis is laid
out outermost, (K, M), so tree levels pair contiguous slices.
"""

import sys
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.backends.amd_triton_npu.config import set_config

sys.path.append(str(Path(__file__).resolve().parent))
from npu_util import (
    block_offsets,
    CachedKernel,
    Repeat,
    chunked_apply,
    run_overlapped,
    BINARY_BF16,
    EW_BLOCK,
    EW_CHUNK,
)

BINARY_F32 = str(Path(__file__).resolve().parent / "solutions" / "_binary_f32.mlir")

# Batches folded into one (K, M) panel. M must be a multiple of EW_BLOCK.
BATCH = 64


@triton.jit
def _max2(A, B, Z, BLOCK_SIZE: tl.constexpr):
    o = tl.program_id(0) * BLOCK_SIZE + block_offsets(BLOCK_SIZE)
    tl.store(Z + o, tl.maximum(tl.load(A + o), tl.load(B + o)))


@triton.jit
def _min2(A, B, Z, BLOCK_SIZE: tl.constexpr):
    # arith.minnumf on bf16 is illegal while maxnumf is legal.
    o = tl.program_id(0) * BLOCK_SIZE + block_offsets(BLOCK_SIZE)
    a = tl.load(A + o)
    b = tl.load(B + o)
    tl.store(Z + o, -tl.maximum(-a, -b))


@triton.jit
def _apply_mask(CUR, ALIVE, Z, BLOCK_SIZE: tl.constexpr):
    """Z = CUR where ALIVE==1, else -BIG. ALIVE is 0.0/1.0."""
    o = tl.program_id(0) * BLOCK_SIZE + block_offsets(BLOCK_SIZE)
    tl.store(Z + o, tl.load(CUR + o) + (tl.load(ALIVE + o) - 1.0) * 1.0e30)


@triton.jit
def _eq(A, R, Z, BLOCK_SIZE: tl.constexpr):
    """Z = 1.0 where A == R else 0.0. Both select arms must stay bf16."""
    o = tl.program_id(0) * BLOCK_SIZE + block_offsets(BLOCK_SIZE)
    a = tl.load(A + o)
    one = a * 0.0 + 1.0
    tl.store(Z + o, tl.where(a == tl.load(R + o), one, a * 0.0))


@triton.jit
def _sel(ALIVE, V, Z, BLOCK_SIZE: tl.constexpr):
    """Z = V where ALIVE==1, else BIG (for a subsequent min)."""
    o = tl.program_id(0) * BLOCK_SIZE + block_offsets(BLOCK_SIZE)
    a = tl.load(ALIVE + o)
    v = tl.load(V + o)
    tl.store(Z + o, tl.where(a == a * 0.0 + 1.0, v, v * 0.0 + 1.0e30))


@triton.jit
def _add_f32(A, B, Z, BLOCK_SIZE: tl.constexpr):
    o = tl.program_id(0) * BLOCK_SIZE + block_offsets(BLOCK_SIZE)
    tl.store(Z + o, tl.load(A + o) + tl.load(B + o))


class ArgReduceNPU(torch.nn.Module):
    """argmax/argmin over dim=1 of a 3-D tensor, exact, computed on the NPU."""

    def __init__(self):
        super().__init__()
        self._ck = CachedKernel()
        self._pv = {}  # cached per-shape index-value panels

    def _ew(self, kernel, out, a, b, n, dtype, chunk=None):
        """Elementwise over n contiguous elements.

        Callers pin `chunk` to limit distinct grids: each (kernel, grid) holds
        its own hw_context and the driver allows about 16.
        """
        chunk = min(EW_CHUNK, n) if chunk is None else chunk
        if chunk == EW_CHUNK:
            return chunked_apply(
                self._ck,
                kernel,
                out[:n],
                [a[:n], b[:n]],
                EW_BLOCK,
                EW_CHUNK,
                in_dtype=dtype,
            )
        grid = (chunk // EW_BLOCK,)

        def job(base):
            s = slice(base, base + chunk)
            return lambda: self._ck(
                kernel, grid, a[s], b[s], out[s], BLOCK_SIZE=EW_BLOCK
            )

        run_overlapped(job(base) for base in range(0, n, chunk))
        return out

    def _ew_row(self, kernel, out, a, row_tile, n):
        """Elementwise where the second operand is a row pre-tiled to one chunk."""
        chunk = row_tile.numel()
        if chunk == EW_CHUNK:
            return chunked_apply(
                self._ck,
                kernel,
                out[:n],
                [a[:n], Repeat(row_tile)],
                EW_BLOCK,
                EW_CHUNK,
                in_dtype=row_tile.dtype,
            )
        grid = (chunk // EW_BLOCK,)

        def job(base):
            s = slice(base, base + chunk)
            return lambda: self._ck(
                kernel, grid, a[s], row_tile, out[s], BLOCK_SIZE=EW_BLOCK
            )

        run_overlapped(job(base) for base in range(0, n, chunk))
        return out

    def _tile(self, row, M, chunk):
        return row.view(1, M).expand(chunk // M, M).reshape(-1).contiguous()

    def _tree(self, kernel, buf, rows, M, dtype):
        """Reduce a (rows, M) panel to (M,) by pairwise halving.

        Returns the intermediate at every power-of-two row count, keyed by row count.
        """
        out = {rows: buf}
        cur = buf
        while rows > 1:
            half = rows // 2
            ln = half * M
            nxt = torch.empty(ln, dtype=dtype)
            # Two chunk sizes only, so each kernel compiles at most two grids.
            chunk = EW_CHUNK if ln % EW_CHUNK == 0 else M
            self._ew(kernel, nxt, cur[:ln], cur[ln : 2 * ln], ln, dtype, chunk=chunk)
            cur = nxt
            rows = half
            out[rows] = cur
        return out

    def _argmax_panel(self, panel, largest, K, M):
        """panel: f32 (K*M,). Returns (M,) f32: index of the max (min if not largest)
        along K, ties to the lowest index."""
        n = K * M
        by = panel.view(torch.uint8).view(n, 4)
        flip = (by[:, 3] >> 7) * 255  # 0xFF where the float is negative
        alive = torch.ones(n, dtype=torch.bfloat16)
        masked = torch.empty(n, dtype=torch.bfloat16)

        # Lexicographic argmax over four 8-bit chunks, most significant first.
        set_config(transform_tiling_script=BINARY_BF16)
        for i in (3, 2, 1, 0):
            chunk = self._key_byte(by, flip, i, largest).to(torch.bfloat16)
            self._ew(_apply_mask, masked, chunk, alive, n, torch.bfloat16)
            mx = self._tree(_max2, masked, K, M, torch.bfloat16)[1]
            tile = self._tile(mx, M, min(EW_CHUNK, n))
            alive = torch.empty(n, dtype=torch.bfloat16)
            self._ew_row(_eq, alive, masked, tile, n)
            del chunk

        # index extraction; all values <= 256, exact in bf16
        set_config(transform_tiling_script=BINARY_BF16)
        pv, gv = self._index_panels(K, M)
        sel = torch.empty(n, dtype=torch.bfloat16)
        self._ew(_sel, sel, alive, pv, n, torch.bfloat16)
        tree = self._tree(_min2, sel, K, M, torch.bfloat16)
        pmin = tree[16]  # (16, M): min p within each group
        pstar = self._tree(_min2, pmin, 16, M, torch.bfloat16)[1]  # (M,)

        # chunk == M keeps the same grid as the tree
        hit = torch.empty(16 * M, dtype=torch.bfloat16)
        self._ew_row(_eq, hit, pmin, pstar, 16 * M)
        sel2 = torch.empty(16 * M, dtype=torch.bfloat16)
        self._ew(_sel, sel2, hit, gv, 16 * M, torch.bfloat16, chunk=M)
        gstar = self._tree(_min2, sel2, 16, M, torch.bfloat16)[1]  # (M,)

        # k = g* + 16*p* in f32; x16 as four doublings (no f32 multiply).
        set_config(transform_tiling_script=BINARY_F32)
        acc = pstar.to(torch.float32)
        for _ in range(4):
            dbl = torch.empty(M, dtype=torch.float32)
            self._ew(_add_f32, dbl, acc, acc, M, torch.float32)
            acc = dbl
        res = torch.empty(M, dtype=torch.float32)
        self._ew(_add_f32, res, acc, gstar.to(torch.float32), M, torch.float32)
        return res

    @staticmethod
    def _key_byte(by, flip, i, largest):
        """Byte i (3 = most significant) of a key whose unsigned order matches float order.

        Negatives map to their complement and non-negatives get the top bit
        set. Argmin uses the complemented key.
        """
        c = by[:, i] ^ (flip | 0x80 if i == 3 else flip)
        return c if largest else c ^ 0xFF

    def _index_panels(self, K, M):
        """(pv, gv): pv[k] = k div 16 over (K, M); gv[g] = g over (16, M). Cached per shape."""
        key = (K, M)
        if key not in self._pv:
            p = (torch.arange(K) // 16).to(torch.bfloat16)
            pv = p.view(K, 1).expand(K, M).reshape(-1).contiguous()
            g = torch.arange(16).to(torch.bfloat16)
            gv = g.view(16, 1).expand(16, M).reshape(-1).contiguous()
            self._pv[key] = (pv, gv)
        return self._pv[key]

    def forward_arg(self, x, dim, largest=True):
        assert dim == 1 and x.dim() == 3
        B, K, N = x.shape
        assert K & (K - 1) == 0, f"reduction length {K} must be a power of two"
        assert B % BATCH == 0, f"batch {B} must be a multiple of {BATCH}"
        # Lanes are padded so M = BATCH * Np is a multiple of EW_BLOCK.
        lane = EW_BLOCK // BATCH
        Np = -(-N // lane) * lane
        assert (BATCH * Np) % EW_BLOCK == 0
        out = torch.empty(B, N, dtype=torch.int64)

        for b0 in range(0, B, BATCH):
            nb = BATCH
            panel = torch.empty((K, nb, Np), dtype=torch.float32)
            panel[:, :, :N] = x[b0 : b0 + nb].permute(1, 0, 2)
            panel[:, :, N:] = -float("inf") if largest else float("inf")
            idx = self._argmax_panel(panel.view(-1), largest, K, nb * Np)
            del panel
            out[b0 : b0 + nb] = idx.view(nb, Np)[:, :N].round().to(torch.int64)
        return out
