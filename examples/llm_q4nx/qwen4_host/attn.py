# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The prefill's gated attention on the host (mlir-air qwen4_35b_a3b_q4nx/
kernels/attn_host.c attn_prefill) as a Triton CPU kernel, bit for bit the
C's: per query row (token, head) the keys in blocks of AK, a score an fma
chain over the head dim, a running max and sum (glibc expf, sums in order),
the output an fma chain over the block's keys, then sigmoid(gate) * o / sum.
A program is one row; the C's blocks of rows share key loads, not
arithmetic (a row's blocks past its own position add exact zeros)."""

import torch
import triton
import triton.language as tl

from .hc import expf

NQ, NKV, DH, AK = 16, 2, 256, 64
AG = NQ // NKV
NQ_ = tl.constexpr(NQ)
DH_ = tl.constexpr(DH)
AK_ = tl.constexpr(AK)
AG_ = tl.constexpr(AG)


@triton.jit
def _block(
    q,
    qs,
    kt,
    nkt,
    v,
    ldk,
    kvh,
    keys,
    j0,
    nk,
    nv,
    m,
    l,
    o,
    pw,
    jj,
    dd,
    T,
    SPARSE: tl.constexpr,
):
    """One key block of a row: its scores (an fma chain over the head dim,
    the keys in the lanes, from K transposed), the running max / sum (the
    sum in order, through the row's scratch pw), o += p v."""
    live = jj < nk
    acc = tl.zeros([AK_], tl.float32)
    if SPARSE:
        kr = tl.load(keys + j0 + jj, mask=live, other=0)
        for d in range(0, DH_):
            kd = tl.load(
                kt + (kvh * DH_ + d).to(tl.int64) * nkt + kr, mask=live, other=0.0
            )
            acc = tl.fma(tl.load(q + d) * qs, kd, acc)
    else:
        # (K transposed is padded with zero keys to whole blocks: a plain
        # vector load; the keys past nk score 0 and are not used)
        kr = j0 + jj
        kp = kt + (kvh * DH_).to(tl.int64) * nkt + j0 + jj
        for d in range(0, DH_):
            acc = tl.fma(tl.load(q + d) * qs, tl.load(kp + d * nkt), acc)
    if nv <= 0:
        p = tl.zeros([AK_], tl.float32)
    else:
        sc = tl.where(jj < nv, acc, -float("inf"))
        mx = tl.maximum(tl.max(sc), m)
        alpha = expf(m - mx, T)
        p = tl.where(jj < nv, expf(acc - mx, T), 0.0)
        tl.store(pw + jj, p)
        s = 0.0
        for j in range(0, nv):
            s += tl.load(pw + j)
        l = l * alpha + s
        m = mx
        if alpha != 1.0:
            o = o * alpha
    tl.store(pw + jj, p)
    if SPARSE:
        tl.store(pw + AK_ + jj, kr.to(tl.float32, bitcast=True), mask=live)
    for j in range(0, nk):
        if SPARSE:
            r = tl.load(pw + AK_ + j).to(tl.int32, bitcast=True).to(tl.int64)
        else:
            r = (j0 + j).to(tl.int64)
        o = tl.fma(tl.load(pw + j), tl.load(v + r * ldk + kvh * DH_ + dd), o)
    return m, l, o


@triton.jit
def _attn(q, ldq, g, ldg, kt, nkt, v, ldk, P0, td, off, sel, o, ldo, scr, T):
    t = tl.program_id(0)
    h = tl.program_id(1)
    kvh = h // AG_
    dd = tl.arange(0, DH_)
    jj = tl.arange(0, AK_)
    qr = q + t.to(tl.int64) * ldq + h * DH_
    pw = scr + (t * NQ_ + h).to(tl.int64) * 2 * AK_
    m = -1e30
    l = 0.0
    acc = tl.zeros([DH_], tl.float32)
    if t < td:  # every key up to the token's own position
        last = P0 + (t // 16) * 16 + tl.minimum(16, td - (t // 16) * 16) - 1
        for kb in range(0, last + 1, AK_):
            nk = tl.minimum(last + 1 - kb, AK_)
            nv = tl.minimum(P0 + t - kb + 1, nk)
            m, l, acc = _block(
                qr,
                0.0625,
                kt,
                nkt,
                v,
                ldk,
                kvh,
                sel,
                kb,
                nk,
                nv,
                m,
                l,
                acc,
                pw,
                jj,
                dd,
                T,
                False,
            )
    else:
        b0 = tl.load(off + t)
        n = tl.load(off + t + 1) - b0
        for kb in range(0, n, AK_):
            nk = tl.minimum(n - kb, AK_)
            m, l, acc = _block(
                qr,
                0.0625,
                kt,
                nkt,
                v,
                ldk,
                kvh,
                sel + b0,
                kb,
                nk,
                nk,
                m,
                l,
                acc,
                pw,
                jj,
                dd,
                T,
                True,
            )
    gt = tl.load(g + t.to(tl.int64) * ldg + h * DH_ + dd)
    inv = tl.div_rn(1.0, l)
    sg = tl.div_rn(tl.full([DH_], 1.0, tl.float32), 1.0 + expf(0.0 - gt, T))
    tl.store(o + t.to(tl.int64) * ldo + h * DH_ + dd, acc * inv * sg)


def attn_prefill(q, g, k, v, P0, td, off, sel, T):
    """attn_host.c attn_prefill: q, g float32 [L, >= NQ DH] (any row strides),
    k, v float32 [P0 + L, >= NKV DH] (one row stride), off int32 [L + 1], sel
    int32. Returns o float32 [L, NQ DH]. (1 / sqrtf(DH) = 1/16 scales q.)"""
    L = q.shape[0]
    n = k.shape[0]
    np_ = -(-n // AK) * AK
    kt = torch.zeros(NKV * DH, np_, dtype=torch.float32)  # [NKV DH][keys, padded]
    kt[:, :n] = k[:, : NKV * DH].t()
    o = torch.empty(L, NQ * DH, dtype=torch.float32)
    scr = torch.empty(L * NQ * 2 * AK, dtype=torch.float32)
    _attn[(L, NQ)](q, q.stride(0), g, g.stride(0), kt, np_, v, v.stride(0), P0, td, off, sel, o, o.stride(0), scr, T,
                   enable_fp_fusion=False)  # fmt: skip
    return o


@triton.jit
def _idx_select(
    score, lds, P0, off, sel, POOL: tl.constexpr, TOPK: tl.constexpr, NVP: tl.constexpr
):
    t = tl.program_id(0)
    nv = (P0 + t + 1) // POOL
    if nv > TOPK:
        b = tl.arange(0, NVP)
        live = b < nv
        s = tl.load(score + t.to(tl.int64) * lds + b, mask=live, other=-float("inf"))
        # pool b's rank by (score desc, index asc); the TOPK first kept
        si, sj = s[:, None], s[None, :]
        bi, bj = b[:, None], b[None, :]
        before = ((sj > si) | ((sj == si) & (bj < bi))) & (bj < nv)
        keep = (tl.sum(before.to(tl.int32), axis=1) < TOPK) & live
        # kept pools ascending, then the unfinished pool's keys
        slot = tl.sum(((bj < bi) & keep[None, :]).to(tl.int32), axis=1)
        p = sel + tl.load(off + t)
        m = tl.arange(0, POOL)
        tl.store(
            p + slot[:, None] * POOL + m[None, :],
            b[:, None] * POOL + m[None, :],
            mask=keep[:, None],
        )
        n = P0 + t + 1 - nv * POOL
        tl.store(p + TOPK * POOL + m, nv * POOL + m, mask=m < n)


def idx_select(score, P0, L, pool, topk):
    """attn_host.c idx_select: score float32 [L, >= nv] -> off int32 [L + 1],
    sel int32: token t's keys sel[off[t] .. off[t + 1]), the topk pools of
    highest score (ties to the lower pool) ascending, then the unfinished
    pool's keys; none for a token that sees at most topk pools."""
    t = torch.arange(L, dtype=torch.int64)
    nv = (P0 + t + 1) // pool
    n = torch.where(nv > topk, topk * pool + (P0 + t + 1 - nv * pool), 0)
    off = torch.zeros(L + 1, dtype=torch.int32)
    off[1:] = torch.cumsum(n, 0).to(torch.int32)
    sel = torch.zeros(max(int(off[-1]), 1), dtype=torch.int32)
    nvp = triton.next_power_of_2(max(int(nv.max()), 1))
    _idx_select[(L,)](score, score.stride(0), P0, off, sel, pool, topk, nvp)
    return off, sel
