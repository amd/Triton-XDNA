# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The prefill's host math that mlir-air computes in torch (reference.py:
the small products, RMSNorm, RoPE, the router's softmax and top-k, the
shared expert's gating, the n-gram block, the indexer's scores, the head),
as Triton CPU kernels. Not bit for bit torch's (its products are MKL's):
float32, sums in Triton's order. Run inside `driver_scope("cpu")`."""

import math

import torch
import triton
import triton.language as tl

from .hc import hc_sig

# ---- products ----------------------------------------------------------------


@triton.jit
def _mm(
    a, b, c, M, N, K, sa, sb, sc, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr
):
    pm, pn = tl.program_id(0), tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros([BM, BN], tl.float32)
    for k0 in range(0, K, BK):
        km = k0 + rk < K
        x = tl.load(
            a + rm[:, None] * sa + k0 + rk[None, :],
            mask=(rm[:, None] < M) & km[None, :],
            other=0.0,
        )
        w = tl.load(
            b + rn[None, :] * sb + k0 + rk[:, None],
            mask=(rn[None, :] < N) & km[:, None],
            other=0.0,
        )
        acc += tl.dot(x, w)
    tl.store(
        c + rm[:, None] * sc + rn[None, :],
        acc,
        mask=(rm[:, None] < M) & (rn[None, :] < N),
    )


@triton.jit
def _mv(a, b, c, N, K, sb, BN: tl.constexpr, BK: tl.constexpr):
    rn = tl.program_id(0) * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros([BN, BK], tl.float32)
    for k0 in range(0, K, BK):
        km = k0 + rk < K
        x = tl.load(a + k0 + rk, mask=km, other=0.0)
        w = tl.load(
            b + rn[:, None] * sb + k0 + rk[None, :],
            mask=(rn[:, None] < N) & km[None, :],
            other=0.0,
        )
        acc += w * x[None, :]
    tl.store(c + rn, tl.sum(acc, axis=1), mask=rn < N)


def linear(x, w):
    """x [M, K] @ w [N, K]^T, float32 (rows of either may be strided)."""
    x = x if x.stride(-1) == 1 else x.contiguous()
    w = w if w.stride(-1) == 1 else w.contiguous()
    M, K = x.shape
    N = w.shape[0]
    c = torch.empty(M, N, dtype=torch.float32)
    if M == 1:
        _mv[(triton.cdiv(N, 64),)](x, w, c, N, K, w.stride(0), 64, 64)
    else:
        _mm[(triton.cdiv(M, 32), triton.cdiv(N, 32))](
            x, w, c, M, N, K, x.stride(0), w.stride(0), c.stride(0), 32, 32, 64
        )
    return c


# ---- norms and rotary ------------------------------------------------------------


@triton.jit
def _rmsnorm(x, w, y, n, sx, sy, eps, BD: tl.constexpr):
    r = tl.program_id(0)
    d = tl.arange(0, BD)
    m = d < n
    v = tl.load(x + r * sx + d, mask=m, other=0.0)
    inv = 1.0 / tl.sqrt(tl.sum(v * v) / n + eps)
    tl.store(y + r * sy + d, v * inv * tl.load(w + d, mask=m, other=0.0), mask=m)


def rmsnorm(x, w, eps=1e-6):
    """reference.rmsnorm over the last dim (w [dim])."""
    shape = x.shape
    x2 = x.reshape(-1, shape[-1])
    x2 = x2 if x2.stride(-1) == 1 else x2.contiguous()
    y = torch.empty(x2.shape, dtype=torch.float32)
    n = shape[-1]
    _rmsnorm[(x2.shape[0],)](
        x2,
        w.contiguous(),
        y,
        n,
        x2.stride(0),
        y.stride(0),
        eps,
        triton.next_power_of_2(n),
    )
    return y.view(shape)


@triton.jit
def _norm_rope(
    x, w, y, pos, heads, sx, eps, log2_theta, D: tl.constexpr, R: tl.constexpr
):
    """y = rope(rmsnorm(x head)): rotate-half on the first R dims."""
    i = tl.program_id(0)
    t = i // heads
    h = i % heads
    d = tl.arange(0, D)
    xr = x + t * sx + h * D
    v = tl.load(xr + d)
    inv = 1.0 / tl.sqrt(tl.sum(v * v) / D + eps)
    v = v * inv * tl.load(w + d)
    half: tl.constexpr = R // 2
    # each rotated dim's partner (the other half of the first R)
    pd = tl.where(d < half, d + half, tl.where(d < R, d - half, d))
    vp = tl.load(xr + pd) * inv * tl.load(w + pd)
    j = tl.where(d < half, d, d - half)
    f = tl.load(pos + t).to(tl.float32) * tl.exp2(
        -(2.0 * j.to(tl.float32) / R) * log2_theta
    )
    cs, sn = tl.cos(f), tl.sin(f)
    rot = tl.where(d < half, v * cs - vp * sn, v * cs + vp * sn)
    tl.store(y + i * D + d, tl.where(d < R, rot, v))


def norm_rope(x, w, pos, rope_dim, theta, eps=1e-6):
    """reference rope(rmsnorm(x, w), pos) of x [L, heads, D] (any row stride
    over L, heads contiguous)."""
    L, heads, D = x.shape
    if x.stride(2) != 1 or x.stride(1) != D:
        x = x.contiguous()
    y = torch.empty(L, heads, D, dtype=torch.float32)
    _norm_rope[(L * heads,)](x, w.contiguous(), y, pos.to(torch.int32).contiguous(), heads, x.stride(0), eps,
                             math.log2(theta), D, rope_dim)  # fmt: skip
    return y


# ---- the router and the shared expert ------------------------------------------------


@triton.jit
def _route(logits, idx, top, E: tl.constexpr, K: tl.constexpr):
    r = tl.program_id(0)
    e = tl.arange(0, E)
    v = tl.load(logits + r * E + e)
    p = tl.exp(v - tl.max(v))
    p = p / tl.sum(p)
    k = tl.arange(0, K)
    ti = tl.zeros([K], tl.int32)
    tv = tl.zeros([K], tl.float32)
    for i in tl.static_range(K):
        m = tl.max(p)
        a = tl.min(tl.where(p == m, e, E))  # the lowest index of the largest
        ti = tl.where(k == i, a, ti)
        tv = tl.where(k == i, m, tv)
        p = tl.where(e == a, -1.0, p)
    tl.store(idx + r * K + k, ti.to(tl.int64))
    tl.store(top + r * K + k, tv / tl.sum(tv))


def route(logits, k):
    """reference route: softmax, top-k (ties to the lower expert), the top
    weights normalized -> (idx int64 [L, k], top float32 [L, k])."""
    L, E = logits.shape
    idx = torch.empty(L, k, dtype=torch.int64)
    top = torch.empty(L, k, dtype=torch.float32)
    _route[(L,)](logits.contiguous(), idx, top, E, k)
    return idx, top


@triton.jit
def _silu_mul(g, u, y, n, sg, su, BD: tl.constexpr):
    r = tl.program_id(0)
    d = tl.program_id(1) * BD + tl.arange(0, BD)
    m = d < n
    a = tl.load(g + r * sg + d, mask=m, other=0.0)
    b = tl.load(u + r * su + d, mask=m, other=0.0)
    tl.store(y + r * n + d, a / (1.0 + tl.exp(-a)) * b, mask=m)


def silu_mul(g, u):
    """F.silu(g) * u of [L, n] views."""
    L, n = g.shape
    y = torch.empty(L, n, dtype=torch.float32)
    _silu_mul[(L, triton.cdiv(n, 512))](g, u, y, n, g.stride(0), u.stride(0), 512)
    return y


@triton.jit
def _gate_add(out, x, sg, sh, D: tl.constexpr):
    """out += sigmoid(x . sg) sh, a row a program."""
    r = tl.program_id(0)
    d = tl.arange(0, D)
    z = tl.sum(tl.load(x + r * D + d) * tl.load(sg + d))
    tl.store(
        out + r * D + d,
        tl.load(out + r * D + d) + (1.0 / (1.0 + tl.exp(-z))) * tl.load(sh + r * D + d),
    )


def gate_add(out, x, sgate, shared):
    """out + sigmoid(x @ sgate)[:, None] * shared (in place on out)."""
    _gate_add[(out.shape[0],)](
        out, x.contiguous(), sgate.contiguous(), shared.contiguous(), out.shape[1]
    )
    return out


# ---- the n-gram block (reference.ple) -------------------------------------------------


@triton.jit
def _ple_gate(
    key, res, value, nk, nq, nc, gated, nrm, HC: tl.constexpr, D: tl.constexpr, eps
):
    """Row t, stream s: g = sigmoid(sqrt|sc| sign sc), sc = rms(key_s) nk_s .
    rms(res_s) nq_s / sqrt(D); gated_s = value g; nrm_s = rms(gated_s) nc_s."""
    i = tl.program_id(0)
    t = i // HC
    s = i % HC
    d = tl.arange(0, D)
    o = t * HC * D + s * D
    k = tl.load(key + o + d)
    k = k / tl.sqrt(tl.sum(k * k) / D + eps) * tl.load(nk + s * D + d)
    q = tl.load(res + o + d)
    q = q / tl.sqrt(tl.sum(q * q) / D + eps) * tl.load(nq + s * D + d)
    sc = tl.sum(k * q) / tl.sqrt(D * 1.0)
    a = tl.sqrt(tl.maximum(tl.abs(sc), 1e-6))
    a = tl.where(sc > 0, a, tl.where(sc < 0, -a, 0.0))
    g = 1.0 / (1.0 + tl.exp(-a))
    v = tl.load(value + t * D + d) * g
    tl.store(gated + o + d, v)
    tl.store(
        nrm + o + d, v / tl.sqrt(tl.sum(v * v) / D + eps) * tl.load(nc + s * D + d)
    )


@triton.jit
def _ple_conv(
    hist,
    conv,
    res,
    gated,
    out,
    H,
    N,
    TAPS: tl.constexpr,
    NG: tl.constexpr,
    B: tl.constexpr,
):
    """out = res + gated + SiLU(causal conv of hist, dilation NG)."""
    t = tl.program_id(0)
    c = tl.program_id(1) * B + tl.arange(0, B)
    acc = tl.zeros([B], tl.float32)
    for k in tl.static_range(TAPS):
        acc += tl.load(conv + c * TAPS + k) * tl.load(
            hist + (H - (TAPS - 1 - k) * NG + t) * N + c
        )
    o = t * N + c
    tl.store(
        out + o, tl.load(res + o) + tl.load(gated + o) + acc / (1.0 + tl.exp(-acc))
    )


def ple(res, key, value, conv_w, nk, nq, nc, ple_hist, hc, d, taps, ngram, eps=1e-6):
    """reference.ple's body after its products (key [L, HC D], value [L, D]):
    returns (res', the new history)."""
    L = res.shape[0]
    N = hc * d
    gated = torch.empty(L, N, dtype=torch.float32)
    nrm = torch.empty(L, N, dtype=torch.float32)
    _ple_gate[(L * hc,)](
        key.contiguous(),
        res.contiguous(),
        value.contiguous(),
        nk,
        nq,
        nc,
        gated,
        nrm,
        hc,
        d,
        eps,
    )
    H = ple_hist.shape[0]
    hist = torch.cat([ple_hist, nrm])
    out = torch.empty(L, N, dtype=torch.float32)
    _ple_conv[(L, N // 512)](
        hist, conv_w.contiguous(), res.contiguous(), gated, out, H, N, taps, ngram, 512
    )
    return out, hist[-H:].clone()


# ---- the indexer's scores (reference.selection / prefill.sel_keys) ---------------------


@triton.jit
def _pool_mean(raw, out, P: tl.constexpr, D: tl.constexpr):
    b = tl.program_id(0)
    d = tl.arange(0, D)
    acc = tl.zeros([D], tl.float32)
    for i in tl.static_range(P):
        acc += tl.load(raw + (b * P + i) * D + d)
    tl.store(out + b * D + d, acc / P)


def pool_mean(raw, npool, pool):
    D = raw.shape[1]
    out = torch.empty(npool, D, dtype=torch.float32)
    _pool_mean[(npool,)](raw.contiguous(), out, pool, D)
    return out


@triton.jit
def _idx_score(
    iq, pools, out, npool, NH: tl.constexpr, D: tl.constexpr, BP: tl.constexpr
):
    """out[t, b] = sum_h relu(iq[t, h] . pools[b]) / sqrt(D)."""
    t = tl.program_id(0)
    b = tl.program_id(1) * BP + tl.arange(0, BP)
    d = tl.arange(0, D)
    m = b < npool
    pv = tl.load(pools + b[:, None] * D + d[None, :], mask=m[:, None], other=0.0)
    s = tl.zeros([BP], tl.float32)
    for h in tl.static_range(NH):
        q = tl.load(iq + (t * NH + h) * D + d)
        s += tl.maximum(tl.sum(pv * q[None, :], axis=1), 0.0)
    tl.store(out + t * npool + b, s / tl.sqrt(D * 1.0), mask=m)


def idx_score(iq, pools):
    L, NH, D = iq.shape
    npool = pools.shape[0]
    out = torch.empty(L, npool, dtype=torch.float32)
    _idx_score[(L, triton.cdiv(npool, 32))](
        iq.contiguous(), pools.contiguous(), out, npool, NH, D, 32
    )
    return out


# ---- the head mixer (q4_host.c hc_mix_rows) --------------------------------------------


@triton.jit
def _hc_mix_rows(xn, gate, x, T, HC: tl.constexpr, D: tl.constexpr, B: tl.constexpr):
    r = tl.program_id(0)
    d = tl.program_id(1) * B + tl.arange(0, B)
    v = tl.zeros([B], tl.float32)
    for s in tl.static_range(HC):
        v += tl.load(xn + r * HC * D + s * D + d) * hc_sig(
            tl.load(gate + r * HC * D + s * D + d), T
        )
    tl.store(x + r * D + d, v / HC)


def hc_mix_rows(xn, gate, T, hc, d):
    """x = mean over the streams of xn_s sigmoid(gate_s) (q4_host.c hc_mix_rows)."""
    L = xn.shape[0]
    x = torch.empty(L, d, dtype=torch.float32)
    _hc_mix_rows[(L, d // 512)](xn.contiguous(), gate.contiguous(), x, T, hc, d, 512)
    return x
