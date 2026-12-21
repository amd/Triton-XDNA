# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The prefill's hyper-connection host ops as Triton CPU kernels, bit for bit
those of mlir-air's host C (qwen4_35b_a3b_q4nx/kernels/q4_host.c, built
-O3 -march=native -ffp-contract=off): every sum in the C's order, every
product unfused, and expf as glibc computes it (its FMA build: the argument
reduced in double, a 32-entry table of 2^(i/32), a degree-3 polynomial).
Run them inside `driver_scope("cpu")`."""

import struct

import numpy as np
import torch
import triton
import triton.language as tl

HC_N, HC_D = 4, 2048
HC_W = HC_N * HC_D
HC_N_ = tl.constexpr(HC_N)
HC_D_ = tl.constexpr(HC_D)
HC_W_ = tl.constexpr(HC_W)


def _u64(d):
    return struct.unpack("<Q", struct.pack("<d", d))[0]


# glibc's __exp2f_data at EXP2F_TABLE_BITS 5: asuint64(2^(i/32)) - (i << 47),
# then the double constants the kernels read (Triton's float constants are
# float32, too narrow for them): 32 InvLn2, the round-to-int shift, the
# polynomial
_N = 32
_TAB = [(_u64(2.0 ** (i / _N)) - (i << 47)) & ((1 << 64) - 1) for i in range(_N)]
_K = [
    float.fromhex("0x1.71547652b82fep+0") * _N,
    float.fromhex("0x1.8p+52"),
    float.fromhex("0x1.c6af84b912394p-5") / _N**3,
    float.fromhex("0x1.ebfce50fac4f3p-3") / _N**2,
    float.fromhex("0x1.62e42ff0c52d6p-1") / _N,
]


def expf_table(device="cpu"):
    """The table and constants `expf` reads: int64 [32 + 5] (the constants'
    bits after the table)."""
    t = np.array(_TAB + [_u64(k) for k in _K], np.uint64).view(np.int64)
    return torch.from_numpy(t.copy()).to(device)


@triton.jit
def expf(x, T):
    """glibc expf of float32 x (its overflow and underflow limits included)."""
    K = T + 32
    xd = x.to(tl.float64)
    z = xd * tl.load(K).to(tl.float64, bitcast=True)
    shift = tl.load(K + 1).to(tl.float64, bitcast=True)
    kd = z + shift
    ki = kd.to(tl.int64, bitcast=True)
    kd = kd - shift
    r = z - kd
    s = (tl.load(T + (ki & 31)) + (ki << 47)).to(tl.float64, bitcast=True)
    c0 = tl.load(K + 2).to(tl.float64, bitcast=True)
    c1 = tl.load(K + 3).to(tl.float64, bitcast=True)
    c2 = tl.load(K + 4).to(tl.float64, bitcast=True)
    zz = tl.fma(r, c0, c1)
    r2 = r * r
    y = tl.fma(r, c2, 1.0)
    y = tl.fma(zz, r2, y)
    y = (y * s).to(tl.float32)
    y = tl.where(x > 88.72283172607421875, float("inf"), y)
    return tl.where(x < -103.97207641601562, 0.0, y)


@triton.jit
def hc_sig(v, T):
    """q4_host.c hc_sig: 1 / (1 + expf(-v))."""
    return tl.div_rn(tl.full(v.shape, 1.0, tl.float32), 1.0 + expf(-v, T))


@triton.jit
def _dot16(a, b, n):
    """q4_host.c hc_dot: 16 lane sums over n (a multiple of 16), then the
    lanes added in order (lane i picked out by a sum with zeros, which is
    exact)."""
    j = tl.arange(0, 16)
    acc = tl.zeros([16], tl.float32)
    for c in range(0, n, 16):
        acc += tl.load(a + c + j) * tl.load(b + c + j)
    s = tl.sum(tl.where(j == 0, acc, 0.0))
    for i in tl.static_range(1, 16):
        s += tl.sum(tl.where(j == i, acc, 0.0))
    return s


@triton.jit
def _hc_norm_rows(
    res, norm, inject, xn, inj, eps, T, HAS_INJ: tl.constexpr, B: tl.constexpr
):
    i = tl.program_id(0)
    r = res + i * HC_W_
    o = xn + i * HC_W_
    d = tl.arange(0, B)
    for s in tl.static_range(HC_N_):
        dot = _dot16(r + s * HC_D_, r + s * HC_D_, HC_D_)
        inv = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(dot, (HC_D_ * 1.0)) + eps))
        for d0 in range(0, HC_D_, B):
            v = tl.load(r + s * HC_D_ + d0 + d) * inv
            tl.store(o + s * HC_D_ + d0 + d, v * tl.load(norm + s * HC_D_ + d0 + d))
    if HAS_INJ:
        for k in tl.static_range(HC_N_):
            tl.store(
                inj + i * HC_N_ + k,
                tl.div_rn(_dot16(o, inject + k * HC_W_, HC_W_), (HC_N_ * 1.0)),
            )


def hc_norm_rows(res, norm, inject, eps, T):
    """xn = rms(res_s) norm_s per stream; with inject, inj[k] = inject_k .
    xn / HC_N (q4_host.c hc_norm_rows). res float32 [L][HC_W]."""
    L = res.shape[0]
    xn = torch.empty_like(res)
    inj = torch.empty(L, HC_N, dtype=torch.float32)
    _hc_norm_rows[(L,)](res, norm, res if inject is None else inject, xn, inj, eps, T,
                        inject is not None, 512, enable_fp_fusion=False)  # fmt: skip
    return xn, inj


@triton.jit
def _hc_combine_rows(res, out, inj, T, B: tl.constexpr):
    i = tl.program_id(0)
    d = tl.arange(0, B)
    for s in tl.static_range(HC_N_):
        w = 2.0 * hc_sig(tl.load(inj + i * HC_N_ + s), T)
        for d0 in range(0, HC_D_, B):
            p = res + i * HC_W_ + s * HC_D_ + d0 + d
            tl.store(p, tl.load(p) + w * tl.load(out + i * HC_D_ + d0 + d))


def hc_combine_rows(res, out, inj, T):
    """res_s += 2 sigmoid(inj_s) out, in place (q4_host.c hc_combine_rows)."""
    _hc_combine_rows[(res.shape[0],)](res, out, inj, T, 512, enable_fp_fusion=False)
    return res


@triton.jit
def hc_exp16(x):
    """q4_host.c hc_exp16: x = n ln2 + r (ln2 in two parts), e^r by its
    degree-6 Taylor polynomial (fma steps), scaled by 2^n."""
    n = _rint(x * 1.44269504)
    r = tl.fma(-n, 0.693145751953125, x)
    r = tl.fma(-n, 1.428606765330187e-6, r)
    p = tl.full(x.shape, 1.0 / 720, tl.float32)
    p = tl.fma(p, r, 1.0 / 120)
    p = tl.fma(p, r, 1.0 / 24)
    p = tl.fma(p, r, 1.0 / 6)
    p = tl.fma(p, r, 0.5)
    p = tl.fma(p, r, 1.0)
    p = tl.fma(p, r, 1.0)
    # scalef by an integral n: 2^n as float bits (n within +-127 here)
    return p * ((n.to(tl.int32) + 127) << 23).to(tl.float32, bitcast=True)


@triton.jit
def _rint(x):
    """Round to nearest, ties to even, of float32 x (|x| < 2^22): the
    1.5 2^23 trick."""
    big = 12582912.0
    return (x + big) - big


@triton.jit
def hc_sig16(x):
    """q4_host.c hc_sig16: 1 / (1 + e^-x), x clamped to +-80."""
    x = tl.minimum(tl.maximum(x, -80.0), 80.0)
    return tl.div_rn(tl.full(x.shape, 1.0, tl.float32), 1.0 + hc_exp16(0.0 - x))


@triton.jit
def _hc_mix_tiles(xn, c, x, gnc, rounds, mg, hr, slot):
    o = tl.program_id(0)
    g = o // 16
    i = o % 16
    lane = tl.arange(0, 64)
    a = xn + o * HC_W_
    for d0 in range(0, HC_D_, 64):
        acc = tl.zeros([64], tl.float32)
        for s in tl.static_range(HC_N_):
            p = (s * HC_D_ + d0) // 64
            r = p // gnc
            tx = p % gnc
            src = (
                c
                + (((tx * rounds + r) * mg + g) * hr + slot).to(tl.int64) * 1024
                + i * 64
            )
            gv = (tl.load(src + lane).to(tl.int32) << 16).to(tl.float32, bitcast=True)
            acc = tl.fma(tl.load(a + s * HC_D_ + d0 + lane), hc_sig16(gv), acc)
        tl.store(x + o * HC_D_ + d0 + lane, acc * (1.0 / HC_N_))


def hc_mix_tiles(xn, c, gnc, rounds, mg, hr, slot, t):
    """x = mean over the streams of xn_s sigmoid(gate_s), the gate read from
    the row-split GEMM's output tiles c (uint16 bf16 bits, [gnc][rounds][mg]
    [hr][16][64]), core row `slot`'s first t rows (q4_host.c hc_mix_tiles)."""
    x = torch.empty(t, HC_D, dtype=torch.float32)
    _hc_mix_tiles[(t,)](xn, c, x, gnc, rounds, mg, hr, slot, enable_fp_fusion=False)
    return x


@triton.jit
def _router_logits(x, wt, out, L, D, E, RB: tl.constexpr):
    # RB rows a program, so that each row of wt read serves all of them
    t = tl.program_id(0) * RB + tl.arange(0, RB)
    e = tl.program_id(1) * 64 + tl.arange(0, 64)
    live = t < L
    acc = tl.zeros([RB, 64], tl.float32)
    for d in range(0, D):
        xv = tl.load(x + t * D + d, mask=live, other=0.0)
        acc = tl.fma(xv[:, None], tl.load(wt + d * E + e)[None, :], acc)
    tl.store(out + t[:, None] * E + e[None, :], acc, mask=live[:, None])


def router_logits(x, wt):
    """out [L][E] = x [L][D] w^T, wt = w transposed [D][E], one fma per d in
    order (q4_host.c router_logits)."""
    L, D = x.shape
    E = wt.shape[1]
    out = torch.empty(L, E, dtype=torch.float32)
    RB = 8
    _router_logits[(triton.cdiv(L, RB), E // 64)](
        x, wt, out, L, D, E, RB, enable_fp_fusion=False
    )
    return out


@triton.jit
def _rs_scatter(out, ldo, n, c, gnc, rounds, hr, cnt, pos, job, coff, mg, r0, w):
    r = tl.program_id(0)
    k = tl.arange(0, 64)
    e0 = tl.load(cnt + r)
    e1 = tl.load(cnt + r + 1)
    for p in range(0, tl.cdiv(n, 64)):
        if p < gnc * rounds:
            rr = p // gnc
            tx = p % gnc
            live = p * 64 + k < n
            op = out + r.to(tl.int64) * ldo + p * 64 + k
            acc = tl.load(op, mask=live, other=0.0)
            for e in range(e0, e1):
                q = tl.load(pos + e)
                j = tl.load(job + q)
                i = (q - tl.load(r0 + j)).to(tl.int32)
                m = tl.load(mg + j)
                ty = i // (16 * m)
                g = (i % (16 * m)) // 16
                ii = i % 16
                src = (
                    c
                    + tl.load(coff + j)
                    + (((tx * rounds + rr) * m + g) * hr + ty).to(tl.int64) * 1024
                    + ii * 64
                )
                y = (tl.load(src + k, mask=live, other=0).to(tl.int32) << 16).to(
                    tl.float32, bitcast=True
                )
                acc = acc + tl.load(w + q) * y
            tl.store(op, acc, mask=live)


def rs_scatter_n(out, c, gnc, rounds, hr, jobs, n):
    """hostops.c rs_scatter_n: out[rows] += w y for each job (coff, mg, rows,
    w) in turn, y the row-split GEMM's tile-ordered output at element coff of
    c (bf16 bits, int16), its first n columns; each output row adds its
    contributions in job order."""
    coff = torch.tensor([j[0] for j in jobs], dtype=torch.int64)
    mg = torch.tensor([j[1] for j in jobs], dtype=torch.int32)
    t = torch.tensor([len(j[2]) for j in jobs], dtype=torch.int64)
    r0 = torch.cumsum(t, 0) - t
    rows = torch.cat([torch.as_tensor(j[2], dtype=torch.int64) for j in jobs])
    w = torch.cat([torch.as_tensor(j[3], dtype=torch.float32) for j in jobs])
    job = torch.repeat_interleave(torch.arange(len(jobs), dtype=torch.int64), t)
    # each output row's contributions, ascending (a stable sort by row)
    pos = torch.sort(rows, stable=True).indices
    cnt = torch.zeros(out.shape[0] + 1, dtype=torch.int64)
    cnt[1:] = torch.cumsum(torch.bincount(rows, minlength=out.shape[0]), 0)
    _rs_scatter[(out.shape[0],)](out, out.stride(0), n, c, gnc, rounds, hr, cnt, pos, job, coff, mg, r0, w,
                                 enable_fp_fusion=False)  # fmt: skip
    return out
