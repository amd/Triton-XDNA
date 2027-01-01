# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Muse Glimmer's prefill host steps as Triton kernels on triton-cpu, computed as mlir-air's C host steps compute
them (rt_hostops.c and hostops.c, built -march=native: their AVX-512 paths where they have one), as functions over buffers -- a FusedProgram's Buffers (the device's buffers: a launch waits for the
device runs on them and keeps them coherent), tensors or numpy arrays:

  psum_fold        a run-time shape GEMM's K pieces (bf16 C buffers) summed in f32, in piece order
  rms_pack_a       rms(x) * w packed as the GEMM's bfp16 A (its K pieces)
  post_add         x += rms(sum of pieces) * w (or the sum), then rms(x) * wn packed as the next A
  glu_pack         SiLU(gate) * up of the up | gate GEMM's pieces, packed as the down GEMM's A
  q4k_pack_b       Q4_K weights dequantized (as the cores' dq4k_bfp16) and packed as the GEMM's B
  qkv_post_fa      the q | gate | k | v sums: q / k normed, roped, scaled; packed as flash_attn_bfp16's operands
  fa_o_pack        the attention's output gated by sigmoid(gate), packed as the o GEMM's A
  rms              hostops' rms (the embedding's weightless norm)

The arithmetic is the C's, operation by operation: products and sums round one at a time (fp fusion off), sums of
squares in 16 lanes added as the C adds them, bf16 rounding to nearest even on the bits, the exp of hostops' vexp.
"""

import sys
from pathlib import Path

import numpy as np
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fp_superkernel.host import (  # noqa: E402
    Ptr,
    _bf2f,
    _f2bf,
    _inv_rms,
    _lanes_sum,
    _reduce_add16,
    _store_bfp,
    _vexp,
    launch,
)
from gpu_kernels import _q4k_scale_min  # noqa: E402

PAN = 112  # a run-time shape GEMM's C panel width (tn)
GA = 4608  # one 64 x 64 bfp16 tile, bytes
NSRC = 8  # the most K pieces a sum takes
NDST = 4  # the most K pieces of an A
THREADS = 16  # rt_hostops.c PACK_THREADS


def _bufs(bufs, pad):
    """Buffers (Buffers, tensors or numpy arrays) as pointer arguments, padded to `pad` with the first (which the
    kernel does not read past the ones given)."""
    out = [Ptr(b) for b in bufs]
    return out + [out[0]] * (pad - len(out))


_SCRATCH = {}


def _scratch(n):
    """A host scratch array of at least n floats (one a process, reused)."""
    s = _SCRATCH.get("f32")
    if s is None or s.size < n:
        s = _SCRATCH["f32"] = np.empty(n, np.float32)
    return s


def go(kern, grid, *args, **cx):
    if all(g > 0 for g in grid):
        launch(kern, grid, *args, threads=THREADS, **cx)


# --------------------------------------------------------------------------------------------------------------
# shared pieces


@triton.jit
def _src(S0, S1, S2, S3, S4, S5, S6, S7, i: tl.constexpr):
    if i == 0:
        return S0
    elif i == 1:
        return S1
    elif i == 2:
        return S2
    elif i == 3:
        return S3
    elif i == 4:
        return S4
    elif i == 5:
        return S5
    elif i == 6:
        return S6
    else:
        return S7


@triton.jit
def _dst(D0, D1, D2, D3, i: tl.constexpr):
    if i == 0:
        return D0
    elif i == 1:
        return D1
    elif i == 2:
        return D2
    else:
        return D3


@triton.jit
def _grp(G: tl.constexpr):
    """G groups of 8 columns (G / 8 64-column steps): [G, 8] indices, group g (axis 0) element e (axis 1) at
    column g * 8 + e (contiguous, so a load of them is one vector load); and group g's byte offset in the A
    tiles from its first step's (step g // 8 a tile further on, 144 bytes a group within the step).
    """
    gi = tl.arange(0, G)
    return gi[:, None] * 8 + tl.arange(0, 8)[None, :], (gi // 8) * 4608 + 144 * (gi % 8)


@triton.jit
def _a_base(r, KT):
    """rt_hostops.c pack_row's base: row r's first group in the A tiles (KT K steps a row tile)."""
    return (
        (r // 64).to(tl.int64) * KT * 4608
        + (((r % 64) // 16 * 8) * 2 + (r % 16) // 8) * 72
        + (r % 8) * 9
    )


@triton.jit
def _pack_step(D, off, y, live):
    """y [G, 8] f32 (_grp's layout) rounded to bf16 and to bfp16, group g at D + off + _grp's offset g; zeros
    where not live (pack_row's zero groups)."""
    _, goff = _grp(y.shape[0])
    bits = tl.where(live, _f2bf(y).to(tl.int32), 0)
    _store_bfp(D, off + goff, tl.trans(bits), None)


@triton.jit
def _zero_steps(D, off, G: tl.constexpr):
    """_pack_step's zero groups without the arithmetic: G groups of zero records."""
    _, goff = _grp(G)
    tl.store(D + off + goff, tl.zeros((G,), tl.uint8))
    tl.store(
        (D + off + goff + 1).to(tl.pointer_type(tl.int64)), tl.zeros((G,), tl.int64)
    )


@triton.jit
def _sumsq_row(X, N: tl.constexpr):
    """hostops.c sumsq of X [N] (16 lanes, then the lanes in turn)."""
    ln = tl.arange(0, 16)
    acc = tl.zeros((16,), tl.float32)
    for j in range(0, N, 16):
        a = tl.load(X + j + ln)
        acc += a * a
    return _lanes_sum(acc)


# --------------------------------------------------------------------------------------------------------------
# psum_fold


@triton.jit
def _psum_fold(
    A,
    S0,
    S1,
    S2,
    S3,
    S4,
    S5,
    S6,
    S7,
    mp,
    ln_,
    npan,
    N: tl.constexpr,
    INIT: tl.constexpr,
    BL: tl.constexpr,
    NPROG: tl.constexpr,
):
    """rt_hostops.c psum_fold: panels in OpenMP's static order (program pid takes a
    contiguous run of them), each panel's t rows (ln_ elements, a multiple of 16) summed
    into A in unmasked BL-element steps, then 16-element ones; the pointers moved to the
    panel first, so that the steps' offsets are int32 (unmasked int32 steps vectorize
    better than masked int64 ones)."""
    pid = tl.program_id(0)
    per = (npan + NPROG - 1) // NPROG
    main = ln_ // BL * BL
    for p in range(pid * per, tl.minimum(pid * per + per, npan)):
        p0 = p.to(tl.int64) * mp * 112
        a, s0, s1, s2, s3 = A + p0, S0 + p0, S1 + p0, S2 + p0, S3 + p0
        s4, s5, s6, s7 = S4 + p0, S5 + p0, S6 + p0, S7 + p0
        for j0 in range(0, main, BL):
            j = j0 + tl.arange(0, BL)
            _fold_step(a, s0, s1, s2, s3, s4, s5, s6, s7, j, None, N, INIT)
        for j0 in range(main, ln_, 16):
            j = j0 + tl.arange(0, 16)
            _fold_step(a, s0, s1, s2, s3, s4, s5, s6, s7, j, None, N, INIT)


@triton.jit
def _ld(P, live):
    """tl.load(P), masked by live (zeros elsewhere) when live is given."""
    if live is None:
        return tl.load(P)
    else:
        return tl.load(P, mask=live, other=0)


@triton.jit
def _fold_step(
    A, S0, S1, S2, S3, S4, S5, S6, S7, off, live, N: tl.constexpr, INIT: tl.constexpr
):
    """A[off] (= with INIT, else +=) the pieces' bf16 at off, in order (only where live, if given)."""
    if INIT:
        a = _bf2f(_ld(S0 + off, live))
        for i in tl.static_range(1, N):
            a += _bf2f(_ld(_src(S0, S1, S2, S3, S4, S5, S6, S7, i) + off, live))
    else:
        a = _ld(A + off, live)
        for i in tl.static_range(N):
            a += _bf2f(_ld(_src(S0, S1, S2, S3, S4, S5, S6, S7, i) + off, live))
    tl.store(A + off, a, mask=live)


# --------------------------------------------------------------------------------------------------------------
# rms_pack_a


@triton.jit
def _rms_pack_a(
    X,
    ldx,
    t,
    W,
    eps,
    D0,
    D1,
    D2,
    D3,
    KX: tl.constexpr,
    KP: tl.constexpr,
    NP: tl.constexpr,
    G: tl.constexpr,
):
    r = tl.program_id(0)
    xr = X + r.to(tl.int64) * ldx
    if r < t:
        _pack_rms_row(
            xr,
            W,
            _inv_rms(_sumsq_row(xr, KX), eps, KX),
            KX,
            r,
            D0,
            D1,
            D2,
            D3,
            KP,
            NP,
            G,
        )
    else:
        _pack_row(xr, KX, r, D0, D1, D2, D3, KP, NP, False, G)


# --------------------------------------------------------------------------------------------------------------
# post_add


@triton.jit
def _psum_panel(
    ACC,
    S0,
    S1,
    S2,
    S3,
    S4,
    S5,
    S6,
    S7,
    N: tl.constexpr,
    HAS_ACC: tl.constexpr,
    mp,
    r,
    c,
    w,
    Y,
):
    """rt_hostops.c psum_cols of one panel: columns [c, c + w) (c a multiple of PAN, w <= PAN) of row r into
    Y [w]."""
    p0 = ((c // 112).to(tl.int64) * mp + r) * 112
    if w == 112:
        for k in tl.static_range(3):
            js = (128 - (128 >> k)) + tl.arange(
                0, 64 >> k
            )  # [0, 64), [64, 96), [96, 112)
            tl.store(
                Y + js,
                _psum_at(
                    ACC, S0, S1, S2, S3, S4, S5, S6, S7, N, HAS_ACC, p0 + js, None
                ),
            )
    else:
        jw = tl.arange(0, 128)
        live = jw < w
        tl.store(
            Y + jw,
            _psum_at(ACC, S0, S1, S2, S3, S4, S5, S6, S7, N, HAS_ACC, p0 + jw, live),
            mask=live,
        )


@triton.jit
def _psum_at(
    ACC,
    S0,
    S1,
    S2,
    S3,
    S4,
    S5,
    S6,
    S7,
    N: tl.constexpr,
    HAS_ACC: tl.constexpr,
    off,
    live,
):
    """psum_cols' sum at offsets off of the panels: the accumulator (or the first piece), then the pieces in
    order (only where live, if given)."""
    if HAS_ACC:
        o = _ld(ACC + off, live)
        for i in tl.static_range(N):
            o += _bf2f(_ld(_src(S0, S1, S2, S3, S4, S5, S6, S7, i) + off, live))
    else:
        o = _bf2f(_ld(S0 + off, live))
        for i in tl.static_range(1, N):
            o += _bf2f(_ld(_src(S0, S1, S2, S3, S4, S5, S6, S7, i) + off, live))
    return o


@triton.jit
def _pack_rms_row(
    X,
    W,
    inv,
    kx,
    r,
    D0,
    D1,
    D2,
    D3,
    KP: tl.constexpr,
    NP: tl.constexpr,
    G: tl.constexpr,
):
    """rms_row's y = X * inv * W [kx] packed as pack_row packs it, y made as the steps read it (no row of y)."""
    idx, _ = _grp(G)
    base = _a_base(r, KP // 64)
    for i in tl.static_range(NP):
        for s in range(0, KP // 64, G // 8):
            k0 = i * KP + s * 64
            ok = (k0 + idx // 64 * 64) < kx
            y = (
                tl.load(X + k0 + idx, mask=ok, other=0.0)
                * inv
                * tl.load(W + k0 + idx, mask=ok, other=0.0)
            )
            _pack_step(_dst(D0, D1, D2, D3, i), base + s * 4608, y, ok)


@triton.jit
def _pack_row(
    Y,
    kx,
    r,
    D0,
    D1,
    D2,
    D3,
    KP: tl.constexpr,
    NP: tl.constexpr,
    LIVE: tl.constexpr,
    G: tl.constexpr,
):
    """rt_hostops.c pack_row of row Y [kx] (not LIVE: zeros), G / 8 K steps at a time."""
    idx, _ = _grp(G)
    base = _a_base(r, KP // 64)
    for i in tl.static_range(NP):
        for s in range(0, KP // 64, G // 8):
            if LIVE:
                k0 = i * KP + s * 64
                ok = (k0 + idx // 64 * 64) < kx
                y = tl.load(Y + k0 + idx, mask=ok, other=0.0)
                _pack_step(_dst(D0, D1, D2, D3, i), base + s * 4608, y, ok)
            else:
                _zero_steps(_dst(D0, D1, D2, D3, i), base + s * 4608, G)


@triton.jit
def _post_add(
    ACC,
    S0,
    S1,
    S2,
    S3,
    S4,
    S5,
    S6,
    S7,
    mp,
    t,
    nr,
    W,
    eps,
    X,
    ldx,
    WN,
    en,
    D0,
    D1,
    D2,
    D3,
    SCR,
    N: tl.constexpr,
    HAS_ACC: tl.constexpr,
    HAS_W: tl.constexpr,
    HAS_WN: tl.constexpr,
    DD: tl.constexpr,
    KP: tl.constexpr,
    NP: tl.constexpr,
    NPROG: tl.constexpr,
    G: tl.constexpr,
):
    """rt_hostops.c post_add: blocks of 8 rows as OpenMP's static schedule deals them (program pid takes a
    contiguous run), its sums read panel by panel into the program's scratch (the C's yb), then each row's norms.
    """
    pid = tl.program_id(0)
    ln = tl.arange(0, 16)
    nb = (nr + 7) // 8
    per = (nb + NPROG - 1) // NPROG
    for b0 in range(pid * per * 8, tl.minimum(pid * per + per, nb) * 8, 8):
        b1 = tl.minimum(b0 + 8, nr)
        s1 = tl.minimum(b1, t)
        for c in range(0, DD, 112):
            for r in range(b0, s1):
                _psum_panel(
                    ACC,
                    S0,
                    S1,
                    S2,
                    S3,
                    S4,
                    S5,
                    S6,
                    S7,
                    N,
                    HAS_ACC,
                    mp,
                    r,
                    c,
                    tl.minimum(DD - c, 112),
                    SCR + (pid * 8 + r - b0).to(tl.int64) * DD + c,
                )
        for r in range(b0, b1):
            y = SCR + (pid * 8 + r - b0).to(tl.int64) * DD
            xr = X + r.to(tl.int64) * ldx
            if r < t:
                # x += rms(y) * w (or y), the new x's sum of squares (sumsq's 16 lanes) taken as it is stored;
                # then rms(x) * wn packed as it is made
                inv = 1.0
                if HAS_W:
                    inv = _inv_rms(_sumsq_row(y, DD), eps, DD)
                acc = tl.zeros((16,), tl.float32)
                for j in range(0, DD, 16):
                    if HAS_W:
                        nx = tl.load(xr + j + ln) + tl.load(y + j + ln) * inv * tl.load(
                            W + j + ln
                        )
                    else:
                        nx = tl.load(xr + j + ln) + tl.load(y + j + ln)
                    tl.store(xr + j + ln, nx)
                    acc += nx * nx
                if HAS_WN:
                    inv2 = _inv_rms(_lanes_sum(acc), en, DD)
                    _pack_rms_row(xr, WN, inv2, DD, r, D0, D1, D2, D3, KP, NP, G)
            else:
                if HAS_WN:
                    _pack_row(y, DD, r, D0, D1, D2, D3, KP, NP, False, G)


# --------------------------------------------------------------------------------------------------------------
# glu_pack


@triton.jit
def _psum_seg(S0, S1, S2, S3, S4, S5, S6, S7, N: tl.constexpr, p0, Y, k: tl.constexpr):
    """psum_cols (no accumulator) of lanes [128 - 128 >> k, + 64 >> k) of the panel row at p0 into Y: a panel's
    112 as 64 + 32 + 16 unmasked lanes for k = 0, 1, 2."""
    pj = (128 - (128 >> k)) + tl.arange(0, 64 >> k)
    tl.store(
        Y + pj, _psum_at(None, S0, S1, S2, S3, S4, S5, S6, S7, N, False, p0 + pj, None)
    )


@triton.jit
def _glu_pack(
    S0,
    S1,
    S2,
    S3,
    S4,
    S5,
    S6,
    S7,
    mp,
    t,
    D,
    u0,
    u1,
    ic,
    kt,
    ntask,
    SCR,
    N: tl.constexpr,
    UNIT: tl.constexpr,
    PU: tl.constexpr,
):
    """rt_hostops.c glu_pack: a program a task (64 rows, PU units; the launcher's static schedule is the C's
    collapse(2) static); per row each unit's gate and then its up summed (psum_cols, into the task's g and u),
    SiLU(gate) * up into its y, then y's 64-column steps packed."""
    task = tl.program_id(0)
    idx, _ = _grp(8)
    Y = SCR + task.to(tl.int64) * ((PU + 2) * UNIT)
    GB = Y + PU * UNIT
    UB = GB + UNIT
    ln = tl.arange(0, 16)
    rb = task // ntask
    tk = task % ntask
    q0 = u0 + PU * tk
    q1 = tl.minimum(q0 + PU, u1)
    c0 = q0 * UNIT
    c1 = tl.minimum(q1 * UNIT, ic)
    for r in range(rb * 64, tl.minimum(t, rb * 64 + 64)):
        for q in range(q0, q1):
            # a unit is whole panels (UNIT a multiple of PAN)
            for j in range(0, UNIT, 112):
                pg = (((2 * q * UNIT + j) // 112).to(tl.int64) * mp + r) * 112
                for k in tl.static_range(3):
                    _psum_seg(S0, S1, S2, S3, S4, S5, S6, S7, N, pg, GB + j, k)
            for j in range(0, UNIT, 112):
                pu = ((((2 * q + 1) * UNIT + j) // 112).to(tl.int64) * mp + r) * 112
                for k in tl.static_range(3):
                    _psum_seg(S0, S1, S2, S3, S4, S5, S6, S7, N, pu, UB + j, k)
            for j in range(0, UNIT, 16):
                g = tl.load(GB + j + ln)
                tl.store(
                    Y + (q - q0) * UNIT + j + ln,
                    tl.load(UB + j + ln) * (g / (1.0 + _vexp(-g))),
                )
        base = _a_base(r, kt)
        for col in range(c0, c1, 64):
            y = tl.load(Y + (col - c0) + idx)
            _pack_step(D, base + (col // 64).to(tl.int64) * 4608, y, True)


# --------------------------------------------------------------------------------------------------------------
# q4k_pack_b


@triton.jit
def _rint64(y):
    """Round to nearest even in double for |y| < 2^51."""
    return (y + 6755399441055744.0) - 6755399441055744.0


@triton.jit
def _bfp_f32(x):
    """rt_hostops.c bfp_group_f32 of groups x [8, N] f32 (group j in column j): (exponent [N], mantissas [8, N])
    int32. The exponent of the largest |x|; mantissas x 2^(133 - e) rounded to even in double; while one leaves
    [-128, 127], the exponent up by one (twice at most, the third pass kept)."""
    e0 = tl.max((x.to(tl.uint32, bitcast=True) >> 23) & 0xFF, 0).to(tl.int32)
    xd = x.to(tl.float64)
    sc0 = ((1023 + 133 - e0).to(tl.int64) << 52).to(tl.float64, bitcast=True)[None, :]
    m0 = _rint64(xd * sc0)
    out0 = tl.max(((m0 > 127.0) | (m0 < -128.0)).to(tl.int32), 0) > 0
    e1 = e0 + out0.to(tl.int32)
    sc1 = ((1023 + 133 - e1).to(tl.int64) << 52).to(tl.float64, bitcast=True)[None, :]
    m1 = _rint64(xd * sc1)
    out1 = tl.max(((m1 > 127.0) | (m1 < -128.0)).to(tl.int32), 0) > 0
    e2 = e1 + (out0 & out1).to(tl.int32)
    sc2 = ((1023 + 133 - e2).to(tl.int64) << 52).to(tl.float64, bitcast=True)[None, :]
    m2 = _rint64(xd * sc2)
    m = tl.where(out0[None, :], tl.where(out1[None, :], m2, m1), m0)
    return e2, m.to(tl.int32)


@triton.jit
def _store_bfp_em(D, off, e, m, mask):
    """Exponents e [N] and mantissas m [8, N] as 9-byte groups at D + off [N] (an 8-byte store of the mantissas,
    as _store_bfp)."""
    c = tl.arange(0, 8)[:, None]
    m8 = tl.sum((m & 0xFF).to(tl.int64) << (8 * c).to(tl.int64), 0)
    tl.store(D + off, (e & 0xFF).to(tl.uint8), mask=mask)
    tl.store((D + off + 1).to(tl.pointer_type(tl.int64)), m8, mask=mask)


@triton.jit
def _zero(D, n, BL: tl.constexpr):
    j = tl.program_id(0).to(tl.int64) * BL + tl.arange(0, BL)
    tl.store(D + j, tl.zeros((BL,), tl.uint8), mask=j < n)


@triton.jit
def _q4k_pack_b(
    B, ncb, rb0, cb0, nrb, k0, npc, n0, kt, D, n4, TN: tl.constexpr, NCBR: tl.constexpr
):
    """One block of 32 rows (rb, cb): its rows' 256 K dequantized and packed (rt_hostops.c q4k_pack_b, the
    cores' dq4k_bfp16: q * bf16(d * sc) + bf16(-dmin * m)), 8 rows at a time. A row's 144 bytes are llama.cpp's
    Q4_K block: f16 d and dmin, the 12 scale bytes, then the nibbles, columns l and l + 32 of each 64 in a byte.
    """
    rb = rb0 + tl.program_id(0)
    cb = cb0 + tl.program_id(1) // 8
    g = tl.program_id(1) % 8  # (a program per 32 K: the code of one stays small)
    if rb < nrb:
        s = B + (rb.to(tl.int64) * ncb + cb) * 4608
        e8 = tl.arange(0, 8)[:, None]
        gb = TN * 64 * 9 // 8
        for n8 in range(n4):  # (n4 = 4 at run time: loops llc does not unroll whole)
            nn = n8 * 8 + tl.arange(0, 8)[None, :]
            row = s + nn * 144
            dp = row.to(tl.pointer_type(tl.float16))
            sc, mn = _q4k_scale_min(row + 4, g)
            n = rb * 32 + nn - n0
            nlive = (n >= 0) & (n < npc)
            nc = tl.where(nlive, n, 0)
            ss = _bf2f(_f2bf(sc.to(tl.float32) * tl.load(dp).to(tl.float32)))
            mm = _bf2f(_f2bf(-mn.to(tl.float32) * tl.load(dp + 1).to(tl.float32)))
            c0 = mm - 128.0 * ss
            for k8 in range(n4):
                kk = g * 32 + k8 * 8
                qb = tl.load(row + 16 + 32 * (g // 2) + k8 * 8 + e8).to(tl.int32)
                v = (qb >> (4 * (g % 2))) & 15
                w = tl.fma(128.0 + v.to(tl.float32), ss, c0)
                k = cb * 256 + kk - k0
                off = ((nc // TN).to(tl.int64) * kt + k // 64) * gb + (
                    (((nc % TN) // 16 * 8 + (k % 64) // 8) * 2 + (nc % 16) // 8) * 8
                    + nc % 8
                ) * 9
                e, m = _bfp_f32(w)
                _store_bfp_em(
                    D, tl.sum(off, 0), e, m, tl.sum(nlive.to(tl.int32), 0) > 0
                )


# --------------------------------------------------------------------------------------------------------------
# qkv_post_fa


@triton.jit
def _fa_off(r, k1, KN: tl.constexpr, Q: tl.constexpr):
    """rt_hostops.c fa_off: the byte offset of row r's group of columns k1 * 8.. + 8 in a packed operand."""
    rb = r // 8
    if Q:
        j = rb // 4
        i = rb % 4
    else:
        i = rb // 2
        j = rb % 2
    return ((i * KN + k1) * 2 + j) * 72 + (r % 8) * 9


@triton.jit
def _head_pack(
    G,
    dst_row,
    CS,
    SN,
    Wn,
    eps,
    scale,
    P,
    NORM: tl.constexpr,
    ROT: tl.constexpr,
    DH: tl.constexpr,
    live,
):
    """hostops.c head_row's AVX-512 path for one head of the bf16 row G (no bias): rms with Wn if NORM, rotary
    on all DH (half split) if ROT, * scale, to bf16 -- stored at dst_row (if not None) and packed as bfp16 groups
    (16 of 8 columns) at P + 144 g (the FA operand's row). Zeros where not live."""
    ln = tl.arange(0, 16)
    inv = 1.0
    if NORM:
        acc = tl.zeros((16,), tl.float32)
        for j in range(0, DH, 16):
            v = _bf2f(tl.load(G + j + ln, mask=live & (ln >= 0), other=0))
            acc += v * v
        inv = _inv_rms(_reduce_add16(acc), eps, DH)
    idx, goff = _grp(8)
    HR: tl.constexpr = DH // 2
    lm = live & (idx >= 0)
    if ROT:
        a = _bf2f(tl.load(G + idx, mask=lm, other=0))
        b = _bf2f(tl.load(G + HR + idx, mask=lm, other=0))
        if NORM:
            a = a * inv * tl.load(Wn + idx)
            b = b * inv * tl.load(Wn + HR + idx)
        c = tl.load(CS + idx, mask=lm, other=0.0)
        sn = tl.load(SN + idx, mask=lm, other=0.0)
        lo = _f2bf((a * c - b * sn) * scale)
        hi = _f2bf((b * c + a * sn) * scale)
    else:
        a = _bf2f(tl.load(G + idx, mask=lm, other=0))
        b = _bf2f(tl.load(G + HR + idx, mask=lm, other=0))
        if NORM:
            a = a * inv * tl.load(Wn + idx)
            b = b * inv * tl.load(Wn + HR + idx)
        lo = _f2bf(a * scale)
        hi = _f2bf(b * scale)
    lo = tl.where(live, lo, 0)
    hi = tl.where(live, hi, 0)
    if dst_row is not None:
        tl.store(dst_row + idx, lo, mask=live & (idx >= 0))
        tl.store(dst_row + HR + idx, hi, mask=live & (idx >= 0))
    _store_bfp(P, goff, tl.trans(lo.to(tl.int32)), None)
    _store_bfp(P, 8 * 144 + goff, tl.trans(hi.to(tl.int32)), None)


@triton.jit
def _qkv_post_fa(
    ACC,
    S0,
    S1,
    S2,
    S3,
    S4,
    S5,
    S6,
    S7,
    mp,
    r0,
    R,
    t,
    QN,
    KN,
    eps,
    CS,
    SN,
    hr,
    qscale,
    nb,
    QP,
    KVP,
    QG,
    ldq,
    KO,
    VO,
    N: tl.constexpr,
    HAS_ACC: tl.constexpr,
    W: tl.constexpr,
    NQ: tl.constexpr,
    NKV: tl.constexpr,
    KC: tl.constexpr,
    ROPE: tl.constexpr,
):
    r = tl.program_id(0)
    DH: tl.constexpr = 128
    OP: tl.constexpr = 9216
    row = R + r
    b = row // 64
    rr = row % 64
    live = r < t
    g = QG + r.to(tl.int64) * ldq
    ln = tl.arange(0, 16)
    if live:
        # psum_run of the row, panel by panel (whole panels as 64 + 32 + 16 lanes), rounded to bf16
        for c in range(0, W, 112):
            p0 = ((c // 112).to(tl.int64) * mp + r0 + r) * 112
            if W - c >= 112:
                for k in tl.static_range(3):
                    js = (128 - (128 >> k)) + tl.arange(0, 64 >> k)
                    tl.store(
                        g + c + js,
                        _f2bf(
                            _psum_at(
                                ACC,
                                S0,
                                S1,
                                S2,
                                S3,
                                S4,
                                S5,
                                S6,
                                S7,
                                N,
                                HAS_ACC,
                                p0 + js,
                                None,
                            )
                        ),
                    )
            else:
                jw = tl.arange(0, 128)
                lw = jw < W - c
                tl.store(
                    g + c + jw,
                    _f2bf(
                        _psum_at(
                            ACC, S0, S1, S2, S3, S4, S5, S6, S7, N, HAS_ACC, p0 + jw, lw
                        )
                    ),
                    mask=lw,
                )
    cs = CS + r.to(tl.int64) * hr
    sn = SN + r.to(tl.int64) * hr
    for h in range(NQ):
        P = QP + (h * nb + b).to(tl.int64) * OP + _fa_off(rr, 0, 16, True)
        _head_pack(g + h * DH, None, cs, sn, QN, eps, qscale, P, True, ROPE, DH, live)
    for h in range(NKV):
        P = KVP + (h * nb + b).to(tl.int64) * 2 * OP + _fa_off(rr, 0, 16, False)
        _head_pack(
            g + KC + h * DH,
            KO + r.to(tl.int64) * NKV * DH + h * DH,
            cs,
            sn,
            KN,
            eps,
            1.0,
            P,
            True,
            ROPE,
            DH,
            live,
        )
    if live:
        for j in range(0, NKV * DH, 16):
            tl.store(
                VO + r.to(tl.int64) * NKV * DH + j + ln,
                tl.load(g + KC + NKV * DH + j + ln),
            )


@triton.jit
def _v_t_fa(VO, KVP, R, t, nb, NKV: tl.constexpr):
    """rt_hostops.c qkv_post_fa's V^T: 8 rows (keys) a program, each head's columns as groups of 8 keys."""
    r8 = tl.program_id(0) * 8
    h = tl.program_id(1)
    DH: tl.constexpr = 128
    OP: tl.constexpr = 9216
    row = R + r8
    b = row // 64
    k1 = row % 64 // 8
    vd = KVP + ((h * nb + b).to(tl.int64) * 2 + 1) * OP
    i = tl.arange(0, 8)[:, None]  # key: the group's element
    c = tl.arange(0, 8)[None, :]  # column: the group
    for d0 in range(0, DH, 8):
        live = (r8 + i) < t
        v = tl.load(
            VO + (r8 + i).to(tl.int64) * NKV * DH + h * DH + d0 + c,
            mask=live & (c >= 0),
            other=0,
        )
        off = (d0 // 64) * 4608 + _fa_off(d0 % 64, k1, 8, False) + 9 * tl.arange(0, 8)
        _store_bfp(vd, off, v.to(tl.int32), None)


# --------------------------------------------------------------------------------------------------------------
# fa_o_gate_pack


@triton.jit
def _fa_o_gate_pack(
    PA,
    nb,
    R,
    t,
    GT,
    ldg,
    rd,
    D0,
    D1,
    D2,
    D3,
    NQ: tl.constexpr,
    QMAP: tl.constexpr,
    KP: tl.constexpr,
    NP: tl.constexpr,
):
    r = tl.program_id(0)
    DH: tl.constexpr = 128
    NN: tl.constexpr = NQ * DH
    row = R + r
    b = row // 64
    rr = row % 64
    gr = GT + r.to(tl.int64) * ldg
    e8 = tl.arange(0, 8)[None, :]
    k1 = tl.arange(0, 8)
    idx, _ = _grp(8)
    base = _a_base(rd + r, KP // 64)
    for i in tl.static_range(NP):
        for s in range(KP // 64):
            col = i * KP + s * 64
            if col < NN:
                h = col // DH
                hh = col % DH // 64
                op = PA + ((b * NQ + h).to(tl.int64) * 2 + hh) * 4608
                offs = _fa_off(rr, k1, 8, QMAP)
                ex = (
                    tl.load(op + offs).to(tl.uint8, bitcast=True).to(tl.uint32)
                )  # (an int8 or uint8 buffer)
                sc = tl.where(ex > 6, (ex - 6) << 23, 0).to(tl.float32, bitcast=True)[
                    :, None
                ]
                mant = (
                    tl.load(op + offs[:, None] + 1 + e8)
                    .to(tl.int8, bitcast=True)
                    .to(tl.float32)
                )
                o = mant * sc
                gv = _bf2f(tl.load(gr + col + idx))
                sg = _bf2f(_f2bf(1.0 / (1.0 + _vexp(0.0 - gv))))
                y = _bf2f(_f2bf(o * sg))
                _pack_step(_dst(D0, D1, D2, D3, i), base + s * 4608, y, True)
            else:
                _zero_steps(_dst(D0, D1, D2, D3, i), base + s * 4608, 8)


# --------------------------------------------------------------------------------------------------------------
# rms


@triton.jit
def _rms(X, W, eps, Y, N: tl.constexpr, HAS_W: tl.constexpr):
    r = tl.program_id(0)
    ln = tl.arange(0, 16)
    xr = X + r.to(tl.int64) * N
    inv = _inv_rms(_sumsq_row(xr, N), eps, N)
    for j in range(0, N, 16):
        if HAS_W:
            tl.store(
                Y + r.to(tl.int64) * N + j + ln,
                tl.load(xr + j + ln) * inv * tl.load(W + j + ln),
            )
        else:
            tl.store(Y + r.to(tl.int64) * N + j + ln, tl.load(xr + j + ln) * inv)


def rms(x, w, eps):
    """hostops.rms: x [..., n] f32 normed per row (times w if given)."""
    x = np.ascontiguousarray(x, np.float32)
    n = x.shape[-1]
    assert n % 16 == 0, n
    y = np.empty_like(x)
    wp = Ptr(np.ascontiguousarray(w, np.float32)) if w is not None else Ptr(x)
    go(_rms, (x.size // n,), Ptr(x), wp, float(eps), Ptr(y), N=n, HAS_W=w is not None)
    return y


# --------------------------------------------------------------------------------------------------------------
# the host steps (rt_hostops.c's functions, on buffers: FusedProgram Buffers, tensors or numpy arrays)


def _rows(a, itemsize):
    """An array's row stride, in elements."""
    return a.strides[0] // itemsize


def psum_fold(acc, srcs, mp, t, npan, init):
    """rt_hostops.c psum_fold: acc (f32, npan panels of mp x 112) = (init) or += the K pieces' C buffers `srcs`
    (bf16 bits, the same layout) summed in order, rows [0, t) of each panel."""
    go(
        _psum_fold,
        (THREADS,),
        Ptr(acc),
        *_bufs(srcs, NSRC),
        mp,
        t * PAN,
        npan,
        N=len(srcs),
        INIT=bool(init),
        BL=64,
        NPROG=THREADS,
    )


def rms_pack_a(x, t, mp, w, eps, kp, dsts):
    """rt_hostops.c rms_pack_a: rms(x[r]) * w (x f32 [rows, kx], rows [0, t)) packed as the GEMM's bfp16 A of mp
    rows (rows past t zero), in K pieces kp wide (`dsts`, an A buffer each)."""
    go(
        _rms_pack_a,
        (mp,),
        Ptr(x),
        _rows(x, 4),
        t,
        Ptr(w),
        float(eps),
        *_bufs(dsts, NDST),
        KX=x.shape[1],
        KP=kp,
        NP=len(dsts),
        G=8,
    )


def post_add(acc, srcs, mp, t, w, eps, x, wn=None, en=0.0, kp=0, dsts=(), mpa=0):
    """rt_hostops.c post_add: x[r] += rms(y[r]) * w (w None: += y[r]), y the K pieces' sum (acc, f32, or None,
    then the C buffers `srcs`, mp rows a panel), rows [0, t) of x (f32 [rows, d]); with wn, also rms(x[r]) * wn
    packed as the next GEMM's A of mpa rows (rows past t zero) in K pieces kp wide (`dsts`).
    """
    d = x.shape[1]
    nr = mpa if wn is not None else t
    go(
        _post_add,
        (THREADS,),
        Ptr(acc if acc is not None else x),
        *_bufs(srcs, NSRC),
        mp,
        t,
        nr,
        Ptr(w if w is not None else x),
        float(eps),
        Ptr(x),
        _rows(x, 4),
        Ptr(wn if wn is not None else x),
        float(en),
        *_bufs(list(dsts) or [x], NDST),
        Ptr(_scratch(THREADS * 8 * d)),
        N=len(srcs),
        HAS_ACC=acc is not None,
        HAS_W=w is not None,
        HAS_WN=wn is not None,
        DD=d,
        KP=kp,
        NP=max(len(dsts), 1),
        NPROG=THREADS,
        G=8,
    )


def glu_pack(srcs, mp, t, unit, u0, u1, ic, kt, dst):
    """rt_hostops.c glu_pack: units [u0, u1) of the up | gate GEMM's columns (K pieces' C buffers `srcs`) as
    SiLU(gate) * up, packed into the down GEMM's A `dst` (kt K tiles a row tile; intermediate columns below ic),
    rows [0, t)."""
    pu = 1
    while pu * unit % 64:
        pu += 1
    ntask = -(-(u1 - u0) // pu)
    nrb = -(-t // 64)
    go(
        _glu_pack,
        (nrb * ntask,),
        *_bufs(srcs, NSRC),
        mp,
        t,
        Ptr(dst),
        u0,
        u1,
        ic,
        kt,
        ntask,
        Ptr(_scratch(nrb * ntask * (pu + 2) * unit)),
        N=len(srcs),
        UNIT=unit,
        PU=pu,
    )


def q4k_pack_b(blocks, k0, kp, n0, npc, tn, dst):
    """rt_hostops.c q4k_pack_b: Q4_K blocks (uint8 [nrb, ncb, 4608], `model.Weights.blocks`) rows [n0, n0 + npc),
    columns [k0, k0 + kp) dequantized (as the cores' dq4k_bfp16) and packed as the GEMM's bfp16 B `dst`.
    """
    nrb, ncb = blocks.shape[:2]
    kt = kp // 64
    nbytes = npc // tn * kt * (tn * 64 * 9 // 8)
    go(_zero, (-(-nbytes // 1024),), Ptr(dst), nbytes, BL=1024)
    rb0, rb1 = n0 // 32, (n0 + npc + 31) // 32
    cb0, cb1 = k0 // 256, min((k0 + kp) // 256, ncb)
    go(
        _q4k_pack_b,
        (rb1 - rb0, (cb1 - cb0) * 8),
        Ptr(blocks),
        ncb,
        rb0,
        cb0,
        nrb,
        k0,
        npc,
        n0,
        kt,
        Ptr(dst),
        4,
        TN=tn,
        NCBR=1,
    )


def qkv_post_fa(
    acc,
    srcs,
    mp,
    r0,
    R,
    t,
    nq,
    nkv,
    kc,
    qn,
    kn,
    eps,
    cs,
    sn,
    qscale,
    nb,
    qp,
    kvp,
    qg,
    k_out,
    v_out,
):
    """rt_hostops.c qkv_post_fa at head dim 128, without biases, per-head q / k norms, q heads in order: rows
    r0 + r of the K pieces (acc, f32, or None, then `srcs`) summed into qg (bf16 bits [t, w]: q at 0, k at kc, v
    after k), rows R + r of the prompt, r in [0, t); q (rms with qn, rotary with cs / sn [t, 64] unless None,
    * qscale) packed into qp [nq][nb][9216 B], k (rms with kn, rotary) and v to k_out / v_out (bf16 bits
    [t, nkv 128]) and both into kvp [nkv][nb][K | V^T][9216 B]; the rest of the rows' 64-row blocks zero.
    """
    nr = -(-t // 64) * 64
    rope = cs is not None
    go(
        _qkv_post_fa,
        (nr,),
        Ptr(acc if acc is not None else qp),
        *_bufs(srcs, NSRC),
        mp,
        r0,
        R,
        t,
        Ptr(qn),
        Ptr(kn),
        float(eps),
        Ptr(cs if rope else qn),
        Ptr(sn if rope else qn),
        64 if rope else 0,
        float(qscale),
        nb,
        Ptr(qp),
        Ptr(kvp),
        Ptr(qg),
        _rows(qg, 2),
        Ptr(k_out),
        Ptr(v_out),
        N=len(srcs),
        HAS_ACC=acc is not None,
        W=qg.shape[1],
        NQ=nq,
        NKV=nkv,
        KC=kc,
        ROPE=rope,
    )
    go(_v_t_fa, (nr // 8, nkv), Ptr(v_out), Ptr(kvp), R, t, nb, NKV=nkv)


@triton.jit
def _kv_pack_k(KO, KVP, R, t, nb, NKV: tl.constexpr):
    """K rows (bf16 bits, already normed and roped) into the attention's operand, as _qkv_post_fa packs them."""
    r = tl.program_id(0)
    DH: tl.constexpr = 128
    OP: tl.constexpr = 9216
    row = R + r
    for h in range(NKV):
        P = KVP + (h * nb + row // 64).to(tl.int64) * 2 * OP
        P += _fa_off(row % 64, 0, 16, False)
        G = KO + r.to(tl.int64) * NKV * DH + h * DH
        _head_pack(G, None, G, G, G, 1.0, 1.0, P, False, False, DH, r < t)


def kv_pack(k_rows, v_rows, R, t, nb, nkv, kvp):
    """Rows R + r, r in [0, t), of a cache's K and V (bf16 bits [t, nkv 128]) into kvp [nkv][nb][K | V^T][9216
    B], as qkv_post_fa writes the rows it computes: the same operand from the same bf16 values. R is a 64-row
    block's first row; the rest of the last block is zero."""
    nr = -(-t // 64) * 64
    go(_kv_pack_k, (nr,), Ptr(k_rows), Ptr(kvp), R, t, nb, NKV=nkv)
    go(_v_t_fa, (nr // 8, nkv), Ptr(v_rows), Ptr(kvp), R, t, nb, NKV=nkv)


def fa_o_pack(pa, nb, nq, qmap, R, t, gate, rd, kp, dsts):
    """rt_hostops.c fa_o_pack at head dim 128 with an output gate: the attention's output pa ([nb][nq][2][4608
    B]) rows R + r, r in [0, t), each gated as bf16(o bf16(sigmoid(gate))) (gate bf16 bits [t, ldg]), packed as
    the o GEMM's A (row rd + r, K pieces kp wide, `dsts`)."""
    go(
        _fa_o_gate_pack,
        (t,),
        Ptr(pa),
        nb,
        R,
        t,
        Ptr(gate),
        _rows(gate, 2),
        rd,
        *_bufs(dsts, NDST),
        NQ=nq,
        QMAP=bool(qmap),
        KP=kp,
        NP=len(dsts),
    )
