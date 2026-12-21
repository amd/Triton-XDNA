# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The host side of Qwen4's NPU prefill between the device's GEMMs, as Triton
CPU kernels on `fp_superkernel.host`'s launcher: the hyper-connection mixers'
arithmetic (mlir-air's `kernels/q4_host.c` hc_norm_rows, hc_mix_rows), each
fused with the conversion next to it, a row a program."""

import numpy as np
import triton
import triton.language as tl

from fp_superkernel import host as H
from fp_superkernel.host import Ptr, launch


@triton.jit
def _hc_combine(RES, OUT, INJ, HC: tl.constexpr, D: tl.constexpr):
    # a row: res_s += 2 sigmoid(inj_s) out
    r = tl.program_id(0)
    ln = tl.arange(0, 16)
    for s in tl.static_range(HC):
        i = tl.load(INJ + r * HC + s)
        w = 2.0 / (1.0 + tl.exp(-i))
        for j in range(0, D, 16):
            p = RES + r * HC * D + s * D + j + ln
            tl.store(p, tl.load(p) + w * tl.load(OUT + r * D + j + ln))


def hc_combine(res, out, inj):
    """res [t, HC D] += 2 sigmoid(inj [t, HC]) out [t, D], in place."""
    if res.shape[0]:
        launch(_hc_combine, (res.shape[0],), Ptr(res), Ptr(out), Ptr(inj), HC=4,
            D=out.shape[1])  # fmt: skip


@triton.jit
def _route(X, R, TI, TV, n, D: tl.constexpr, E: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BD: tl.constexpr):  # fmt: skip
    # BM rows a program: their logits x R [BM, E], then K times the expert of
    # the largest logit; the weights the softmax over the kept logits (the
    # softmax over all experts, its top K renormalized)
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    live = rows < n
    e = tl.arange(0, E)
    acc = tl.zeros([BM, E], tl.float32)
    for d0 in range(0, D, BD):
        d = d0 + tl.arange(0, BD)
        xv = tl.load(X + rows[:, None] * D + d[None, :], mask=live[:, None], other=0.0)
        acc = tl.dot(xv, tl.load(R + d[:, None] * E + e[None, :]), acc)
    mx = tl.max(acc, 1)
    p = H._vexp(acc - mx[:, None])
    sel = acc
    tot = tl.zeros([BM], tl.float32)
    for k in tl.static_range(K):
        i = tl.argmax(sel, 1)
        hit = e[None, :] == i[:, None]
        v = tl.sum(tl.where(hit, p, 0.0), 1)
        tl.store(TI + rows * K + k, i.to(tl.int64), mask=live)
        tl.store(TV + rows * K + k, v, mask=live)
        tot += v
        sel = tl.where(hit, -float("inf"), sel)
    for k in tl.static_range(K):
        v = tl.load(TV + rows * K + k, mask=live)
        tl.store(TV + rows * K + k, tl.div_rn(v, tot), mask=live)


def route(x, router, k):
    """Each row's k experts (int64 [n, k], by falling logit) and their
    weights (float32 [n, k]): x [n, D] float32, router [D, E] float32."""
    n, d = x.shape
    top_i = np.empty((n, k), np.int64)
    top_v = np.empty((n, k), np.float32)
    if n:
        bm = 16 if n > 512 else 4  # (a short prompt: more programs than threads)
        launch(_route, (-(-n // bm),), Ptr(x), Ptr(router), Ptr(top_i), Ptr(top_v), n,
            D=d, E=router.shape[1], K=k, BM=bm, BD=64)  # fmt: skip
    return top_i, top_v


@triton.jit
def _ple_gate(RES, KEY, VAL, NK, NQ, NC, GATED, HIST, eps, HC: tl.constexpr, D: tl.constexpr):  # fmt: skip
    # a row: per stream s, g = sigmoid(signed sqrt of rms(key_s) nk . rms(res_s)
    # nq / sqrt(D)); gated_s = g value into GATED, rms(gated_s) nc into HIST
    r = tl.program_id(0)
    ln = tl.arange(0, 16)
    n = HC * D
    for s in tl.static_range(HC):
        o = r * n + s * D
        ik = H._inv_rms(H._sumsq(KEY + o, D), eps, D)
        iq = H._inv_rms(H._sumsq(RES + o, D), eps, D)
        acc = tl.zeros((16,), tl.float32)
        for j in range(0, D, 16):
            k = tl.load(KEY + o + j + ln) * ik * tl.load(NK + s * D + j + ln)
            q = tl.load(RES + o + j + ln) * iq * tl.load(NQ + s * D + j + ln)
            acc += k * q
        sc = tl.sum(acc) / tl.sqrt(D * 1.0)
        m = tl.sqrt(tl.maximum(tl.abs(sc), 1e-6))
        g = 1.0 / (1.0 + tl.exp(tl.where(sc < 0, m, -m)))
        ss = tl.zeros((16,), tl.float32)
        for j in range(0, D, 16):
            v = tl.load(VAL + r * D + j + ln) * g
            tl.store(GATED + o + j + ln, v)
            ss += v * v
        iv = H._inv_rms(tl.sum(ss), eps, D)
        for j in range(0, D, 16):
            v = tl.load(GATED + o + j + ln) * iv * tl.load(NC + s * D + j + ln)
            tl.store(HIST + o + j + ln, v)


@triton.jit
def _ple_conv(RES, GATED, HIST, CW, OUT, N: tl.constexpr, TAPS: tl.constexpr, STEP: tl.constexpr):  # fmt: skip
    # a row: out = res + gated + SiLU(sum_k cw[k] hist[r + k STEP]), HIST's
    # row r + (TAPS - 1) STEP this row's own
    r = tl.program_id(0)
    ln = tl.arange(0, 16)
    for j in range(0, N, 16):
        a = tl.zeros((16,), tl.float32)
        for k in tl.static_range(TAPS):
            a += tl.load(CW + k * N + j + ln) * tl.load(
                HIST + (r + k * STEP) * N + j + ln
            )
        y = a * tl.div_rn(1.0, 1.0 + H._vexp(-a))
        y += tl.load(RES + r * N + j + ln) + tl.load(GATED + r * N + j + ln)
        tl.store(OUT + r * N + j + ln, y)


def ple(res, key, val, nk, nq, nc, cw, hist, gated, out, eps, step):
    """The n-gram block's rows (reference.ple): res, key [t, HC D], val
    [t, D] float32; cw [taps, HC D]; hist [(taps - 1) step + t, HC D], its
    first rows the earlier tokens' normalized rows, the rest written here;
    gated [t, HC D] scratch; out [t, HC D]."""
    t, n = res.shape
    hc = 4
    launch(_ple_gate, (t,), Ptr(res), Ptr(key), Ptr(val), Ptr(nk), Ptr(nq), Ptr(nc),
        Ptr(gated), Ptr(hist[hist.shape[0] - t :]), float(eps), HC=hc, D=n // hc)  # fmt: skip
    launch(_ple_conv, (t,), Ptr(res), Ptr(gated), Ptr(hist), Ptr(cw), Ptr(out), N=n,
        TAPS=cw.shape[0], STEP=step)  # fmt: skip


# ---- a group of chunks a launch, the bfp16 tiles written directly ----
#
# A group's A is [M / TM row tiles][K steps][G chunks][tile]: row r of the
# group is row r % 128 of chunk r // 128. A bfp16 record is 8 K of one row, so
# a row's program writes its own records and no bf16 tile is kept between.


@triton.jit
def _row_base(r, KS: tl.constexpr, G: tl.constexpr, TM: tl.constexpr, TK: tl.constexpr):
    """Byte offset of row r's first record of K step 0 (`H._tiles_bfp`'s
    layout); K step s is s G tiles on."""
    rr = r % 128
    b = rr % TM // 8
    tile = 72 * (TM // 8) * (TK // 8)
    return (
        ((rr // TM) * KS * G + r // 128) * tile
        + 72 * (b % 2)
        + 144 * (b // 2) * (TK // 8)
        + 9 * (rr % 8)
    )


@triton.jit
def _row_bfp(A, off, y):
    """y [128] (a row's K step, float32) as its 16 records at A + off."""
    bits = H._f2bf(y).to(tl.int32).reshape(16, 8).permute(1, 0)
    H._store_bfp(A, off + 144 * tl.arange(0, 16), bits, None)


@triton.jit
def _tile_g(X, A, N: tl.constexpr, G: tl.constexpr, TM: tl.constexpr, TK: tl.constexpr):
    r = tl.program_id(0)
    k = tl.arange(0, TK)
    base = _row_base(r, N // TK, G, TM, TK)
    for s in range(N // TK):
        y = tl.load(X + r * N + s * TK + k)
        _row_bfp(A, base + s * G * 72 * (TM // 8) * (TK // 8), y)


def tile_g(x, a, tm, tk):
    """x [t, K] float32 -> a, a group's A (uint8 [M / tm, K / tk, G, tile])."""
    t, n = x.shape
    if t:
        launch(_tile_g, (t,), Ptr(x), Ptr(a), N=n, G=a.shape[2], TM=tm, TK=tk)


@triton.jit
def _hc_norm_g(RES, NORM, INJW, XN, INJ, A, eps, HC: tl.constexpr, D: tl.constexpr,
               INJECT: tl.constexpr, G: tl.constexpr, TM: tl.constexpr, TK: tl.constexpr):  # fmt: skip
    # a row: xn_s = rms(res_s) norm_s for each stream s, into XN (float32)
    # and, as bfp16 records, into the down GEMM's A; inj[k] = inject_k . xn / HC
    r = tl.program_id(0)
    k = tl.arange(0, TK)
    n = HC * D
    step = G * 72 * (TM // 8) * (TK // 8)
    base = _row_base(r, n // TK, G, TM, TK)
    a0 = tl.zeros((TK,), tl.float32)
    a1 = tl.zeros((TK,), tl.float32)
    a2 = tl.zeros((TK,), tl.float32)
    a3 = tl.zeros((TK,), tl.float32)
    for st in tl.static_range(HC):
        inv = H._inv_rms(H._sumsq(RES + r * n + st * D, D), eps, D)
        for s in range(st * D // TK, (st + 1) * D // TK):
            j = s * TK + k
            y = tl.load(RES + r * n + j) * inv * tl.load(NORM + j)
            tl.store(XN + r * n + j, y)
            _row_bfp(A, base + s * step, y)
            if INJECT:
                a0 += y * tl.load(INJW + j)
                a1 += y * tl.load(INJW + n + j)
                a2 += y * tl.load(INJW + 2 * n + j)
                a3 += y * tl.load(INJW + 3 * n + j)
    if INJECT:
        tl.store(INJ + r * HC, tl.sum(a0) / HC)
        tl.store(INJ + r * HC + 1, tl.sum(a1) / HC)
        tl.store(INJ + r * HC + 2, tl.sum(a2) / HC)
        tl.store(INJ + r * HC + 3, tl.sum(a3) / HC)


def hc_norm_g(res, norm, inject, xn, inj, a, eps, tm, tk):
    """res [t, HC D] (float32), a group's rows: xn = rms(res_s) norm_s per
    stream into xn and into a, the down GEMM's A of the group; with inject
    [HC, HC D], inj [t, HC] = inject . xn / HC."""
    t, n = res.shape
    if t:
        iw = xn if inject is None else inject
        launch(_hc_norm_g, (t,), Ptr(res), Ptr(norm), Ptr(iw), Ptr(xn), Ptr(inj), Ptr(a),
            float(eps), HC=4, D=n // 4, INJECT=inject is not None, G=a.shape[2], TM=tm,
            TK=tk)  # fmt: skip


# A dense GEMM's C of a group is bf16 [NC columns][R rounds][G chunks][128
# rows][64] (`pgemm.gemm`): output column j of row r is in panel j // 64, the
# panel of round p // NC and column p % NC.


@triton.jit
def _cp(C, r, p, R: tl.constexpr, NC: tl.constexpr, G: tl.constexpr):
    """Row r's 64 values of panel p in a group's C (uint16 pointer)."""
    return C + ((((p % NC) * R + p // NC) * G + r // 128) * 128 + r % 128) * 64


@triton.jit
def _row_bfp64(A, off, y, h):
    """y [64] (half h of a row's K step) as its 8 records."""
    bits = H._f2bf(y).to(tl.int32).reshape(8, 8).permute(1, 0)
    H._store_bfp(A, off + 144 * (h * 8 + tl.arange(0, 8)), bits, None)


@triton.jit
def _hc_silu_g(C, LO, A, HC: tl.constexpr, N: tl.constexpr, G: tl.constexpr,
               TM: tl.constexpr, TK: tl.constexpr, R: tl.constexpr, NC: tl.constexpr):  # fmt: skip
    r = tl.program_id(0)
    ln = tl.arange(0, 64)
    base = _row_base(r, N // TK, G, TM, TK)
    for p in range(N // 64):
        v = H._bf2f(tl.load(_cp(C, r, p, R, NC, G) + ln)) / HC
        y = v * tl.div_rn(1.0, 1.0 + H._vexp(-v))
        tl.store(LO + r * N + p * 64 + ln, y)
        _row_bfp64(A, base + (p // 2) * G * 72 * (TM // 8) * (TK // 8), y, p % 2)


def hc_silu_g(c, t, lo, a, tm, tk):
    """lo [t, n] = SiLU(c / HC) on a group's rows, also into a, the up GEMM's
    A of the group: c = (the down GEMM's C of the group, its rounds)."""
    if t:
        launch(_hc_silu_g, (t,), Ptr(c[0]), Ptr(lo), Ptr(a), HC=4, N=lo.shape[1],
            G=a.shape[2], TM=tm, TK=tk, R=c[1], NC=8)  # fmt: skip


@triton.jit
def _hc_mix_g(XN, C, X, HC: tl.constexpr, D: tl.constexpr, G: tl.constexpr,
              R: tl.constexpr, NC: tl.constexpr):  # fmt: skip
    r = tl.program_id(0)
    ln = tl.arange(0, 64)
    for j in range(0, D, 64):
        v = tl.zeros((64,), tl.float32)
        for s in tl.static_range(HC):
            g = H._bf2f(tl.load(_cp(C, r, (s * D + j) // 64, R, NC, G) + ln))
            sg = tl.div_rn(1.0, 1.0 + H._vexp(-g))
            v += tl.load(XN + r * HC * D + s * D + j + ln) * sg
        tl.store(X + r * D + j + ln, v / HC)


def hc_mix_g(xn, c, t, x, g):
    """x [t, D] = mean_s xn_s sigmoid(gate_s) on a group's rows: xn [t, HC D]
    float32, c = (the up GEMM's C of the group, its
    rounds), g the group's chunks."""
    if t:
        launch(_hc_mix_g, (t,), Ptr(xn), Ptr(c[0]), Ptr(x), HC=4, D=x.shape[1], G=g,
            R=c[1], NC=8)  # fmt: skip


@triton.jit
def _glu_g(C, A, N: tl.constexpr, G: tl.constexpr, TM: tl.constexpr, TK: tl.constexpr,
           R: tl.constexpr, NC: tl.constexpr):  # fmt: skip
    r = tl.program_id(0)
    ln = tl.arange(0, 64)
    base = _row_base(r, N // TK, G, TM, TK)
    for p in range(N // 64):
        g = H._bf2f(tl.load(_cp(C, r, p, R, NC, G) + ln))
        u = H._bf2f(tl.load(_cp(C, r, p + N // 64, R, NC, G) + ln))
        y = u * g * tl.div_rn(1.0, 1.0 + H._vexp(-g))
        _row_bfp64(A, base + (p // 2) * G * 72 * (TM // 8) * (TK // 8), y, p % 2)


def glu_g(c, t, n, a, tm, tk):
    """a (the down GEMM's A of a group, K = n) = bf16(SiLU(gate) up) on the
    group's rows: c = (the gate | up GEMM's C of the group, its rounds)."""
    if t:
        launch(_glu_g, (t,), Ptr(c[0]), Ptr(a), N=n, G=a.shape[2], TM=tm, TK=tk,
            R=c[1], NC=8)  # fmt: skip


@triton.jit
def _shared_add_g(OUT, X, SG, C, D: tl.constexpr, G: tl.constexpr, R: tl.constexpr,
                  NC: tl.constexpr):  # fmt: skip
    r = tl.program_id(0)
    ln = tl.arange(0, 64)
    acc = tl.zeros((64,), tl.float32)
    for j in range(0, D, 64):
        acc += tl.load(X + r * D + j + ln) * tl.load(SG + j + ln)
    g = 1.0 / (1.0 + tl.exp(-tl.sum(acc)))
    for j in range(0, D, 64):
        p = OUT + r * D + j + ln
        tl.store(
            p, tl.load(p) + g * H._bf2f(tl.load(_cp(C, r, j // 64, R, NC, G) + ln))
        )


def shared_add_g(out, x, sgate, c, t, g):
    """out [t, D] += sigmoid(x . sgate) y on a group's rows: x [t, D]
    float32, c = (the shared expert's down GEMM's C
    of the group, its rounds)."""
    if t:
        launch(_shared_add_g, (t,), Ptr(out), Ptr(x), Ptr(sgate), Ptr(c[0]),
            D=out.shape[1], G=g, R=c[1], NC=8)  # fmt: skip


@triton.jit
def _c_f32(C, OUT, N: tl.constexpr, G: tl.constexpr, R: tl.constexpr, NC: tl.constexpr):
    r = tl.program_id(0)
    ln = tl.arange(0, 64)
    for p in range(N // 64):
        tl.store(
            OUT + r * N + p * 64 + ln, H._bf2f(tl.load(_cp(C, r, p, R, NC, G) + ln))
        )


def c_f32(c, out, g):
    """A group's rows of c = (a dense GEMM's C, its rounds) as float32 into
    out [t, n]."""
    t, n = out.shape
    if t:
        launch(_c_f32, (t,), Ptr(c[0]), Ptr(out), N=n, G=g, R=c[1], NC=8)


@triton.jit
def _c_rows(
    C, OUT, N: tl.constexpr, G: tl.constexpr, R: tl.constexpr, NC: tl.constexpr
):
    r = tl.program_id(0)
    ln = tl.arange(0, 64)
    for p in range(N // 64):
        tl.store(OUT + r * N + p * 64 + ln, tl.load(_cp(C, r, p, R, NC, G) + ln))


def c_rows(c, out, g):
    """A group's rows of c = (a dense GEMM's C, its rounds) as bf16 rows into
    out (uint16 [t, n])."""
    t, n = out.shape
    if t:
        launch(_c_rows, (t,), Ptr(c[0]), Ptr(out), N=n, G=g, R=c[1], NC=8)


# ---- the routed experts' C: [NC columns][R rounds][128 rows][64] a block ----
#
# (as the device's columns send it, `pgemm.xgemm`): output column n of a row
# is in panel n // 64, the panel of round p // NC and column p % NC.


@triton.jit
def _xglu_n(C, COFF, T, IJ, IRS, D, DOFF, DR, DK, KS: tl.constexpr, TM: tl.constexpr,
            TK: tl.constexpr, NC: tl.constexpr, R: tl.constexpr):  # fmt: skip
    # `H._glu_tile_a_n` reading the panels: 8 rows of a block by one K step,
    # bf16(u SiLU(g)), u and g in turns of TK columns
    j, r, s, off = H._job_item(IJ, IRS, DOFF, DR, DK, KS, TM, TK)
    live = (r < tl.load(T + j))[None, :]
    rr = tl.where(r < tl.load(T + j), r, 0)
    cj = (C + tl.load(COFF + j)).to(tl.pointer_type(tl.uint16))
    i = tl.arange(0, 8)[:, None]
    for kb in range(TK // 8):
        pu = 4 * s + kb // 8
        pg = pu + 2
        w = (kb % 8) * 8 + i
        up = cj + (((pu % NC) * R + pu // NC) * 128 + rr[None, :]) * 64 + w
        gp = cj + (((pg % NC) * R + pg // NC) * 128 + rr[None, :]) * 64 + w
        gv = H._bf2f(tl.load(gp))
        sg = tl.div_rn(1.0, 1.0 + H._vexp(-gv))
        y = H._bf2f(tl.load(up)) * gv * sg
        bits = tl.where(live, H._f2bf(y).to(tl.int32), 0)
        H._store_bfp(D, off + 144 * kb, bits, None)


@triton.jit
def _xscatter_n(O, ldo, Y, ROW, E0, EB, EM, EW, N: tl.constexpr, NC: tl.constexpr,
                R: tl.constexpr):  # fmt: skip
    # `H._scatter_add_rows_n` reading the panels: an output row, its entries
    # (block's byte offset, row in the block, weight) in turn: o += w y
    p = tl.program_id(0)
    row = tl.load(ROW + p)
    e0 = tl.load(E0 + p)
    e1 = tl.load(E0 + p + 1)
    ln = tl.arange(0, 64)
    for pn in range(N // 64):
        o = tl.load(O + row * ldo + pn * 64 + ln)
        po = ((pn % NC) * R + pn // NC) * 128 * 64
        for e in range(e0, e1):
            yp = (Y + tl.load(EB + e)).to(tl.pointer_type(tl.uint16))
            o = o + tl.load(EW + e) * H._bf2f(
                tl.load(yp + po + tl.load(EM + e) * 64 + ln)
            )
        tl.store(O + row * ldo + pn * 64 + ln, o)


# ---- few-row experts on the host, from the device's int4 packets ----
#
# An expert costs the device its whole weight stream whatever its rows, so
# the experts of few rows run here beside the device's stream: a program a
# (block, 64-column tile), the tile's K steps in turn, each packet
# dequantized as the core does (w = s q + m) and multiplied by the block's
# rows.


@triton.jit
def _xw(P, x0, x1, RB: tl.constexpr):
    """One packet's products: sum_k w[n, k] x[i, k] for its 64 columns n and
    RB rows, x0 / x1 [RB, 64] the rows' even / odd K of the step."""
    b = tl.load(P + tl.arange(0, 4096)).to(tl.int32).reshape(8, 16, 8, 4)
    b = b.permute(0, 2, 1, 3).reshape(64, 64)  # [n][kb 8 + kp]: K 2 j, 2 j + 1
    n = tl.arange(0, 64)
    g = tl.arange(0, 4)
    p16 = (P + 4096).to(tl.pointer_type(tl.uint16))
    si = g[None, :] * 64 + n[:, None]  # column n's scale of K group g
    sc = H._bf2f(tl.load(p16 + si))
    mn = H._bf2f(tl.load(p16 + 256 + si))
    # w = s q + m: the scale and the minimum once a K group, not a weight
    lo = (b & 15).to(tl.float32).reshape(64, 4, 16)
    hi = (b >> 4).to(tl.float32).reshape(64, 4, 16)
    x0 = x0.reshape(RB, 4, 16)
    x1 = x1.reshape(RB, 4, 16)
    d = tl.sum(
        lo[None, :, :, :] * x0[:, None, :, :] + hi[None, :, :, :] * x1[:, None, :, :], 3
    )
    xs = tl.sum(x0 + x1, 2)
    return tl.sum(d * sc[None, :, :] + mn[None, :, :] * xs[:, None, :], 2)


@triton.jit
def _xcpu_gu(X, ldx, ROWS, T, EOFF, WB, Y, KS: tl.constexpr, NT: tl.constexpr,
             R: tl.constexpr, NC: tl.constexpr, RB: tl.constexpr):  # fmt: skip
    # block j's rows x through tile q of its expert's gate | up: Y [blocks,
    # RB, NT 64] float32
    pid = tl.program_id(0)
    j, q = pid // NT, pid % NT
    i = tl.arange(0, RB)
    live = i < tl.load(T + j)
    rows = tl.load(ROWS + j * RB + i, mask=live, other=0)
    k2 = tl.arange(0, 64) * 2
    w = WB + tl.load(EOFF + j) + q * KS * 5120
    acc = tl.zeros((RB, 64), tl.float32)
    for s in range(KS):
        xp = X + rows[:, None] * ldx + s * 128 + k2[None, :]
        x0 = tl.load(xp, mask=live[:, None], other=0.0)
        x1 = tl.load(xp + 1, mask=live[:, None], other=0.0)
        acc += _xw(w + s * 5120, x0, x1, RB)
    t = (q % R) * NC + q // R  # the tile's place in the matrix
    tl.store(
        Y + (j * RB + i[:, None]) * (NT * 64) + t * 64 + tl.arange(0, 64)[None, :], acc
    )


@triton.jit
def _xcpu_dn(Y, ldy, T, EOFF, WB, C, KS: tl.constexpr, NT: tl.constexpr, RB: tl.constexpr):  # fmt: skip
    # block j's SiLU(gate) up (Y: u and g in turns of 128 columns) through
    # tile q of its expert's down, as bf16 into C [blocks][NT tiles][128
    # rows][64] (the device's layout of a block, `_xscatter_n`'s)
    pid = tl.program_id(0)
    j, q = pid // NT, pid % NT
    i = tl.arange(0, RB)
    live = i < tl.load(T + j)
    k2 = tl.arange(0, 64) * 2
    w = WB + tl.load(EOFF + j) + q * KS * 5120
    acc = tl.zeros((RB, 64), tl.float32)
    for s in range(KS):
        up = Y + (j * RB + i[:, None]) * ldy + 2 * s * 128 + k2[None, :]
        g0 = tl.load(up + 128)
        g1 = tl.load(up + 129)
        x0 = tl.load(up) * g0 * tl.div_rn(1.0, 1.0 + H._vexp(-g0))
        x1 = tl.load(up + 1) * g1 * tl.div_rn(1.0, 1.0 + H._vexp(-g1))
        acc += _xw(w + s * 5120, x0, x1, RB)
    cp = C + j * NT * 128 * 64  # (C a uint16 pointer)
    tl.store(cp + (q * 128 + i[:, None]) * 64 + tl.arange(0, 64)[None, :], H._f2bf(acc),
             mask=live[:, None])  # fmt: skip
