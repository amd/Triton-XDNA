# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Shared NPU matmul.

The kernel computes C[BM,BN] = A[BM,K] @ B[K,BN] with full K; the transform
(_matmul_bf16.mlir) tiles K and maps M/N sub-tiles onto the herd. Transposes
are expressed through strides.

Precision: the transform is matmul_transform.generate_matmul_transform with
pack (8, 8, 8), an 8x8x8 contraction, which AIE2P runs as BFP16 (mlir-aie's
AIE2P_BFP16 recipe): the bf16 operands share one exponent per eight values
along K, so a small value beside a large one keeps fewer than bf16's eight
significant bits. Accumulation is f32. Pack (8, 4, 8) selects the exact bf16
recipe (AIE2P_BF16Elem) instead; it meets KernelBench's bf16 tolerance where
BFP16 does not, at about 3x the time (README, Precision).
"""

import sys
from functools import partial
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.backends.amd_triton_npu.config import set_config

sys.path.append(str(Path(__file__).resolve().parent))
from npu_util import (
    CachedKernel,
    run_overlapped,
    reserve_slot,
    release_on_error,
    on_slot,
)

MM_TRANSFORM = str(Path(__file__).resolve().parent / "solutions" / "_matmul_bf16.mlir")
BM = 256
BN = 256


@triton.jit
def _rows_sum(X, Y, BLOCK_SIZE: tl.constexpr, R: tl.constexpr):
    # The trailing add gives the transform a last elementwise op to allocate for.
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE // R)
    x = tl.load(
        X
        + pid * BLOCK_SIZE
        + tl.arange(0, R)[:, None] * (BLOCK_SIZE // R)
        + cols[None, :]
    )
    tl.store(Y + pid * (BLOCK_SIZE // R) + cols, tl.sum(x.to(tl.float32), axis=0) + 0.0)


@triton.jit
def _rows_sumsq(X, Y, BLOCK_SIZE: tl.constexpr, R: tl.constexpr):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE // R)
    x = tl.load(
        X
        + pid * BLOCK_SIZE
        + tl.arange(0, R)[:, None] * (BLOCK_SIZE // R)
        + cols[None, :]
    )
    tl.store(
        Y + pid * (BLOCK_SIZE // R) + cols, tl.sum((x * x).to(tl.float32), axis=0) + 0.0
    )


@triton.jit
def _mm(
    A,
    B,
    C,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    sam: tl.constexpr,
    sak: tl.constexpr,
    sbk: tl.constexpr,
    sbn: tl.constexpr,
    scm: tl.constexpr,
    scn: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a = tl.load(A + offs_m[:, None] * sam + offs_k[None, :] * sak)
    b = tl.load(B + offs_k[:, None] * sbk + offs_n[None, :] * sbn)
    tl.store(C + offs_m[:, None] * scm + offs_n[None, :] * scn, tl.dot(a, b))


class MatmulNPU(torch.nn.Module):
    """A @ B with optional transposes. trans_a: treat A as (K,M); trans_b: B as (N,K)."""

    def __init__(self):
        super().__init__()
        set_config(transform_tiling_script=MM_TRANSFORM)
        self._ck = CachedKernel()

    def _run(self, A, B, trans_a=False, trans_b=False):
        a = A.to(torch.bfloat16).contiguous()
        b = B.to(torch.bfloat16).contiguous()
        # logical (M,K) and (K,N) with strides selecting the transpose view
        if trans_a:
            K, M = a.shape
            sam, sak = a.stride(1), a.stride(0)
        else:
            M, K = a.shape
            sam, sak = a.stride(0), a.stride(1)
        if trans_b:
            N, Kb = b.shape
            sbk, sbn = b.stride(1), b.stride(0)
        else:
            Kb, N = b.shape
            sbk, sbn = b.stride(0), b.stride(1)
        assert M % BM == 0 and N % BN == 0, f"M={M} N={N} not multiples of {BM}/{BN}"
        c = torch.empty((M, N), dtype=torch.float32)
        grid = (M // BM, N // BN)
        self._ck(
            _mm,
            grid,
            a,
            b,
            c,
            M,
            N,
            K,
            sam,
            sak,
            sbk,
            sbn,
            c.stride(0),
            c.stride(1),
            BLOCK_SIZE_M=BM,
            BLOCK_SIZE_N=BN,
            BLOCK_SIZE_K=K,
        )
        return c

    def _run_padded(self, A, B):
        """Matmul for unaligned M/N/K: zero-pad to tile multiples, slice the result."""
        import torch.nn.functional as F

        M, K = A.shape
        N = B.shape[1]
        Mp = -(-M // BM) * BM
        Np = -(-N // BN) * BN
        Kp = max(64, 1 << (K - 1).bit_length())
        a = F.pad(A, (0, Kp - K, 0, Mp - M))
        b = F.pad(B, (0, Np - N, 0, Kp - K))
        c = self._run(a, b)
        return c[:M, :N].contiguous()

    def _run_rowbands(self, A, B, band=1024):
        """Matmul with a large output and a small K, in full-width bands of `band` rows.

        Each band is written straight into the result. Requires M % band == 0
        and N % BN == 0.
        """
        import torch.nn.functional as F

        M, K = A.shape
        N = B.shape[1]
        assert M % band == 0 and N % BN == 0, f"M={M} N={N} band={band}"
        Kp = max(64, 1 << (K - 1).bit_length())
        a = F.pad(A, (0, Kp - K)).to(torch.bfloat16).contiguous()
        b = F.pad(B, (0, 0, 0, Kp - K)).to(torch.bfloat16).contiguous()
        c = torch.empty((M, N), dtype=torch.float32)
        grid = (band // BM, N // BN)

        def one(m0):
            ablk, cblk = a[m0 : m0 + band], c[m0 : m0 + band]
            self._ck(
                _mm,
                grid,
                ablk,
                b,
                cblk,
                band,
                N,
                Kp,
                ablk.stride(0),
                ablk.stride(1),
                b.stride(0),
                b.stride(1),
                cblk.stride(0),
                cblk.stride(1),
                BLOCK_SIZE_M=BM,
                BLOCK_SIZE_N=BN,
                BLOCK_SIZE_K=Kp,
            )

        run_overlapped(partial(one, m0) for m0 in range(0, M, band))
        return c

    def _reduce_sum_dim1(self, x):
        """Sum (Bsz, K, N) over dim 1 as ones(1, K) @ x[b], keeping row 0."""
        Bsz, K, N = x.shape
        Kp = max(64, 1 << (K - 1).bit_length())
        Np = -(-N // BN) * BN
        RM = 128
        g = max(1, min(Bsz, 16384 // Np))
        while Bsz % g:
            g -= 1
        ones = torch.ones((RM, Kp), dtype=torch.bfloat16)
        out = torch.empty((Bsz, N), dtype=torch.float32)
        grid = (1, g * Np // BN)
        kw = dict(BLOCK_SIZE_M=RM, BLOCK_SIZE_N=BN, BLOCK_SIZE_K=Kp)

        def job(i):
            mod = self._ck.module(_mm, grid, **kw)
            slot = reserve_slot(mod)
            with release_on_error(mod, slot):
                if slot is None:
                    bi = torch.empty((Kp, g * Np), dtype=torch.bfloat16)
                else:
                    bi = torch.frombuffer(
                        mod.slot_buffer(slot, 1, Kp * g * Np * 2), dtype=torch.bfloat16
                    ).view(Kp, g * Np)
                bv = bi.view(Kp, g, Np)
                for j in range(g):
                    bv[:K, j, :N] = x[i + j]
                bv[K:] = 0
                bv[:K, :, N:] = 0
                ct = torch.empty((RM, g * Np), dtype=torch.float32)

            def launch():
                self._ck(
                    _mm,
                    grid,
                    ones,
                    bi,
                    ct,
                    RM,
                    g * Np,
                    Kp,
                    ones.stride(0),
                    ones.stride(1),
                    bi.stride(0),
                    bi.stride(1),
                    ct.stride(0),
                    ct.stride(1),
                    **kw,
                )
                out[i : i + g] = ct[0].view(g, Np)[:, :N]

            return on_slot(mod, slot, launch)

        if self._ck.module(_mm, grid, **kw) is None:
            job(0)()
            run_overlapped((job(i) for i in range(g, Bsz, g)), compiled=True)
        else:
            run_overlapped((job(i) for i in range(0, Bsz, g)), compiled=True)
        return out

    def _matvec(self, A, v, band=2048, kchunk=16384):
        """A (M, K) @ v (K,) -> (M,) f32, as a matmul with v zero-padded to one N tile.

        Requires M % band == 0 and K % kchunk == 0.
        """
        M, K = A.shape
        assert M % band == 0 and K % kchunk == 0 and band % BM == 0, f"M={M} K={K}"
        set_config(transform_tiling_script=MM_TRANSFORM)
        nc = K // kchunk
        b = torch.zeros((K, BN), dtype=torch.bfloat16)
        b[:, 0] = v.reshape(K)
        parts = torch.empty((nc, M, BN), dtype=torch.float32)
        grid = (band // BM, 1)
        kw = dict(BLOCK_SIZE_M=BM, BLOCK_SIZE_N=BN, BLOCK_SIZE_K=kchunk)

        def job(m0, i):
            src = A[m0 : m0 + band, i * kchunk : (i + 1) * kchunk]
            mod = self._ck.module(_mm, grid, **kw)
            slot = reserve_slot(mod)
            with release_on_error(mod, slot):
                if slot is None:
                    a = src.to(torch.bfloat16).contiguous()
                else:
                    a = torch.frombuffer(
                        mod.slot_buffer(slot, 0, band * kchunk * 2),
                        dtype=torch.bfloat16,
                    ).view(band, kchunk)
                    a.copy_(src)
                bi, c = b[i * kchunk : (i + 1) * kchunk], parts[i, m0 : m0 + band]

            def launch():
                self._ck(
                    _mm,
                    grid,
                    a,
                    bi,
                    c,
                    band,
                    BN,
                    kchunk,
                    a.stride(0),
                    a.stride(1),
                    bi.stride(0),
                    bi.stride(1),
                    c.stride(0),
                    c.stride(1),
                    **kw,
                )

            return on_slot(mod, slot, launch)

        pieces = [(m0, i) for m0 in range(0, M, band) for i in range(nc)]
        if self._ck.module(_mm, grid, **kw) is None:
            job(*pieces.pop(0))()
        run_overlapped((job(*p) for p in pieces), compiled=True)
        if nc == 1:
            return parts[0, :, 0].contiguous()

        # (ncp, M) partials -> (M // BN, ncp, BN), reduced over the middle axis
        ncp = max(256, nc)
        pp = torch.zeros(ncp, M, dtype=torch.float32)
        pp[:nc] = parts[:, :, 0]
        return self._reduce_sum_dim1(
            pp.view(ncp, M // BN, BN).permute(1, 0, 2).contiguous()
        ).reshape(M)

    def _matmul_rows(self, fill, nbands, M, K, Bm):
        """out[j] = A_j (M, K) @ Bm (K, N) for j < nbands, as (nbands, M, N) f32.

        `fill(a, j)` writes band j of the left operand into the launch buffer.
        """
        set_config(transform_tiling_script=MM_TRANSFORM)
        N = Bm.shape[1]
        assert M % BM == 0 and N % BN == 0 and Bm.shape[0] == K, f"M={M} K={K} N={N}"
        b = Bm.to(torch.bfloat16).contiguous()
        out = torch.empty((nbands, M, N), dtype=torch.float32)
        grid = (M // BM, N // BN)
        kw = dict(BLOCK_SIZE_M=BM, BLOCK_SIZE_N=BN, BLOCK_SIZE_K=K)

        def job(j):
            mod = self._ck.module(_mm, grid, **kw)
            slot = reserve_slot(mod)
            with release_on_error(mod, slot):
                if slot is None:
                    a = torch.empty((M, K), dtype=torch.bfloat16)
                else:
                    a = torch.frombuffer(
                        mod.slot_buffer(slot, 0, M * K * 2), dtype=torch.bfloat16
                    ).view(M, K)
                fill(a, j)
                c = out[j]

            def launch():
                self._ck(
                    _mm,
                    grid,
                    a,
                    b,
                    c,
                    M,
                    N,
                    K,
                    a.stride(0),
                    a.stride(1),
                    b.stride(0),
                    b.stride(1),
                    c.stride(0),
                    c.stride(1),
                    **kw,
                )

            return on_slot(mod, slot, launch)

        bands = list(range(nbands))
        if self._ck.module(_mm, grid, **kw) is None:
            job(bands.pop(0))()
        run_overlapped((job(j) for j in bands), compiled=True)
        return out

    def _sum_rows(self, eck, kernel, ins, n, R=64):
        """Partial sums over `n` elements, R at a time. Returns n // R f32 values.

        `kernel(*ins, Y, BLOCK_SIZE, R)` stores the f32 sum of each R rows.
        """
        from npu_util import chunked_apply, REDUCE_ROWS, EW_STREAM_BLOCK, EW_CHUNK

        part = torch.empty(n // R, dtype=torch.float32)
        set_config(transform_tiling_script=REDUCE_ROWS)
        chunked_apply(
            eck,
            kernel,
            part,
            [t if hasattr(t, "fill") else t.reshape(-1) for t in ins],
            EW_STREAM_BLOCK,
            EW_CHUNK,
            in_dtype=torch.bfloat16,
            out_div=R,
            R=R,
        )
        set_config(transform_tiling_script=MM_TRANSFORM)
        return part

    def _rowsum_rows(self, flat, rows, kernel=_rows_sum, band=1024):
        """Per-row sums over a flat (rows * D,) tensor. `kernel` is `_rows_sum` or `_rows_sumsq`."""
        cks = self.__dict__.setdefault("_rows_cks", {})
        if kernel not in cks:
            from npu_util import CachedKernel

            cks[kernel] = CachedKernel()
        n = flat.numel()
        k = n // rows // 64
        part = self._sum_rows(cks[kernel], kernel, [flat], n)
        return self._matvec(part.view(rows, k), torch.ones(k), band=band, kchunk=k)

    def _loss_mean_rows(self, eck, kernel, a, b):
        """mean(f(a, b)): `_sum_rows`, then the staged sum over its partials."""
        n = a.numel()
        return self._global_sum(self._sum_rows(eck, kernel, [a, b], n).view(1, -1)) / n

    def _global_sum(self, M2d):
        """Sum all elements of a 2D tensor by staged ones-matmul reductions."""
        v = M2d.reshape(-1).contiguous()
        while v.numel() > 1:
            L = v.numel()
            K = 256
            for cand in (4096, 1024):
                if L % cand == 0 and (L // cand >= 256 or L // cand == 1):
                    K = cand
                    break
            if L < 256:
                K = L
            rest = L // K
            N, Bsz = rest, 1
            while N > 4096:
                assert N % 2 == 0, f"cannot batch N={N}"
                N //= 2
                Bsz *= 2
            v = self._reduce_sum_dim1(v.reshape(Bsz, K, N)).reshape(-1)
        return v.reshape(())

    def _run_batched(self, A, B):
        """bmm: A (batch,M,K) @ B (batch,K,N). One cached matmul dispatched per batch."""
        a = A.to(torch.bfloat16).contiguous()
        b = B.to(torch.bfloat16).contiguous()
        Bsz, M, K = a.shape
        N = b.shape[2]
        assert M % BM == 0 and N % BN == 0, f"M={M} N={N} not multiples of {BM}/{BN}"
        c = torch.empty((Bsz, M, N), dtype=torch.float32)
        grid = (M // BM, N // BN)

        def one(i):
            ai, bi, ci = a[i], b[i], c[i]
            self._ck(
                _mm,
                grid,
                ai,
                bi,
                ci,
                M,
                N,
                K,
                ai.stride(0),
                ai.stride(1),
                bi.stride(0),
                bi.stride(1),
                ci.stride(0),
                ci.stride(1),
                BLOCK_SIZE_M=BM,
                BLOCK_SIZE_N=BN,
                BLOCK_SIZE_K=K,
            )

        run_overlapped(partial(one, i) for i in range(Bsz))
        return c
