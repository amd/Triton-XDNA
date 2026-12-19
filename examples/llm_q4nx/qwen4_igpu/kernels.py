# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Qwen4-35B-A3B's operators as Triton kernels on the iGPU.

Weights stay in the bundle's blocks of 32 rows x 256 columns (see mlir-air's
qwen35_0_8b_q4nx/q35_weights.py), uploaded as they are stored:

  Q8NX  8704 B: scale bf16 [8 groups][32 rows], q int8 [256 columns][32 rows]
  Q4K   4736 B: sc, m uint8 [8 groups][32 rows], nibbles [256 columns][16]
        (low nibble: even row), d, dmin bf16 [32 rows];
        w = d sc q + dmin m

A kernel reads a block's bytes from the uint8 tensor and its bf16 scales from
the same storage viewed as int16. Activations and accumulation are float32.
"""

import torch
import triton
import triton.language as tl

RB, CB, G = tl.constexpr(32), tl.constexpr(256), tl.constexpr(32)
Q8_BYTES, Q4K_BYTES = tl.constexpr(8704), tl.constexpr(4736)


@triton.jit
def _bf16(bits):
    """bf16 bit patterns (int16) as float32."""
    return (bits.to(tl.int32) << 16).to(tl.float32, bitcast=True)


@triton.jit
def _block_q8(w8, w16, base, cols, rows):
    """A Q8NX block's values [256 columns, 32 rows] from byte offset base."""
    q = tl.load(w8 + base + 512 + cols[:, None] * RB + rows[None, :]).to(tl.int8)
    s = _bf16(tl.load(w16 + base // 2 + (cols[:, None] // G) * RB + rows[None, :]))
    return q.to(tl.float32) * s


@triton.jit
def _block_q4k(w8, w16, base, cols, rows):
    """A Q4K block's values [256 columns, 32 rows] from byte offset base."""
    g = (cols[:, None] // G) * RB + rows[None, :]
    sc = tl.load(w8 + base + g).to(tl.float32)
    mn = tl.load(w8 + base + 256 + g).to(tl.float32)
    byte = tl.load(w8 + base + 512 + cols[:, None] * 16 + rows[None, :] // 2)
    q = ((byte.to(tl.int32) >> ((rows[None, :] % 2) * 4)) & 15).to(tl.float32)
    d = _bf16(tl.load(w16 + base // 2 + 2304 + rows))
    dm = _bf16(tl.load(w16 + base // 2 + 2336 + rows))
    return d[None, :] * sc * q + dm[None, :] * mn


@triton.jit
def _linear(
    x,
    w8,
    w16,
    y,
    M,
    N,
    nbj,
    b0,
    sx,
    sy,
    Q4K: tl.constexpr,
    BM: tl.constexpr,
):
    """y[m, n] = sum_k x[m, k] w[n, k] for the 32 rows of block row
    b0 + program 0 and BM rows of x; nbj column blocks."""
    rb = tl.program_id(0)
    m0 = tl.program_id(1) * BM
    rows = tl.arange(0, RB)
    cols = tl.arange(0, CB)
    ms = m0 + tl.arange(0, BM)
    NB: tl.constexpr = Q4K_BYTES if Q4K else Q8_BYTES
    acc = tl.zeros((BM, RB), tl.float32)
    for cb in range(nbj):
        base = ((b0 + rb) * nbj + cb).to(tl.int64) * NB
        if Q4K:
            w = _block_q4k(w8, w16, base, cols, rows)
        else:
            w = _block_q8(w8, w16, base, cols, rows)
        xt = tl.load(
            x + ms[:, None] * sx + cb * CB + cols[None, :], mask=ms[:, None] < M
        )
        acc += tl.sum(xt[:, :, None] * w[None, :, :], 1)
    n = rb * RB + rows
    tl.store(
        y + ms[:, None] * sy + n[None, :],
        acc,
        mask=(ms[:, None] < M) & (n[None, :] < N),
    )


class QTensor:
    """A quantized matrix [rows, K] on the device: its blocks as stored."""

    def __init__(self, blocks, rows, K, device="cuda"):
        nbi, nbj, nb = blocks.shape
        assert nb in (Q8_BYTES.value, Q4K_BYTES.value), nb
        self.q4k = nb == Q4K_BYTES.value
        self.rows, self.K, self.nbj = rows, K, nbj
        self.w8 = torch.from_numpy(blocks.reshape(-1).copy()).to(device)
        self.w16 = self.w8.view(torch.int16)

    def __call__(self, x, row0=0, rows=None):
        """x [M, K] float32 -> [M, rows] for rows row0 .. row0 + rows of the
        matrix (row0 and rows multiples of 32)."""
        rows = self.rows if rows is None else rows
        assert row0 % 32 == 0 and x.shape[-1] <= self.nbj * 256
        M = x.shape[0]
        if x.shape[1] < self.nbj * 256:  # K short of whole blocks: zero-pad
            x = torch.nn.functional.pad(x, (0, self.nbj * 256 - x.shape[1]))
        x = x.contiguous()
        y = torch.empty(M, rows, device=x.device, dtype=torch.float32)
        BM = 1 if M == 1 else 4
        grid = (triton.cdiv(rows, 32), triton.cdiv(M, BM))
        _linear[grid](
            x,
            self.w8,
            self.w16,
            y,
            M,
            rows,
            self.nbj,
            row0 // 32,
            x.stride(0),
            y.stride(0),
            Q4K=self.q4k,
            BM=BM,
        )
        return y


# ---- bf16 matrices ----------------------------------------------------------


@triton.jit
def _linear_bf16(
    x, w, y, M, N, K, sx, sw, sy, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr
):
    """y[m, n] = sum_k x[m, k] w[n, k], w bf16 bits (int16) [N, K]."""
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    ms = tl.program_id(1) * BM + tl.arange(0, BM)
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(0, K, BK):
        ks = k0 + tl.arange(0, BK)
        wt = _bf16(
            tl.load(
                w + n[None, :] * sw + ks[:, None],
                mask=(n[None, :] < N) & (ks[:, None] < K),
                other=0,
            )
        )
        xt = tl.load(
            x + ms[:, None] * sx + ks[None, :],
            mask=(ms[:, None] < M) & (ks[None, :] < K),
            other=0.0,
        )
        acc += tl.sum(xt[:, :, None] * wt[None, :, :], 1)
    tl.store(
        y + ms[:, None] * sy + n[None, :],
        acc,
        mask=(ms[:, None] < M) & (n[None, :] < N),
    )


class BTensor:
    """A bf16 matrix [N, K] on the device, as its bit patterns."""

    def __init__(self, a, device="cuda"):
        from ml_dtypes import bfloat16
        import numpy as np

        a = np.ascontiguousarray(np.asarray(a, np.float32).astype(bfloat16))
        self.N, self.K = a.shape
        self.w = torch.from_numpy(a.view(np.int16)).to(device)

    def __call__(self, x):
        x = x.contiguous()
        M = x.shape[0]
        y = torch.empty(M, self.N, device=x.device, dtype=torch.float32)
        BM = 1 if M == 1 else 4
        grid = (triton.cdiv(self.N, 32), triton.cdiv(M, BM))
        _linear_bf16[grid](
            x,
            self.w,
            y,
            M,
            self.N,
            self.K,
            x.stride(0),
            self.w.stride(0),
            y.stride(0),
            BM=BM,
            BN=32,
            BK=128,
        )
        return y


# ---- row-wise ---------------------------------------------------------------


@triton.jit
def _rownorm(
    x,
    w,
    y,
    d,
    nw,
    heads,
    pos,
    inv_theta_log2,
    eps,
    L2: tl.constexpr,
    HAS_W: tl.constexpr,
    ROPE: tl.constexpr,
    BD: tl.constexpr,
):
    """Row r of x [R, d] (contiguous): rms (L2: l2) normalized, times weight
    row r % nw; with ROPE, rotate-half RoPE on its first ROPE dims at position
    pos[r // heads]."""
    r = tl.program_id(0)
    c = tl.arange(0, BD)
    v = tl.load(x + r * d + c, mask=c < d, other=0.0)
    ss = tl.sum(v * v, 0)
    if L2:
        v = v * tl.rsqrt(ss + eps)
    else:
        v = v * tl.rsqrt(ss / d + eps)
    if HAS_W:
        v = v * tl.load(w + (r % nw) * d + c, mask=c < d, other=0.0)
    tl.store(y + r * d + c, v, mask=c < d)
    if ROPE > 0:
        tl.debug_barrier()
        HALF: tl.constexpr = ROPE // 2
        i = tl.arange(0, HALF)
        p = tl.load(pos + r // heads).to(tl.float32)
        inv = tl.exp2(-(2.0 * i.to(tl.float32) / ROPE) * inv_theta_log2)
        f = p * inv
        cs, sn = tl.cos(f), tl.sin(f)
        x1 = tl.load(y + r * d + i)
        x2 = tl.load(y + r * d + HALF + i)
        tl.store(y + r * d + i, x1 * cs - x2 * sn)
        tl.store(y + r * d + HALF + i, x2 * cs + x1 * sn)


def rownorm(x, w=None, eps=1e-6, l2=False, rope=0, pos=None, heads=1, theta=1e7):
    """x [..., d] -> normalized rows (weight w [nw, d] by row % nw), with
    RoPE on the first `rope` dims at pos[row // heads]."""
    import math

    d = x.shape[-1]
    xr = x.reshape(-1, d).contiguous()
    y = torch.empty_like(xr)
    wt = w.reshape(-1, d) if w is not None else xr
    _rownorm[(xr.shape[0],)](
        xr,
        wt,
        y,
        d,
        wt.shape[0],
        heads,
        pos if pos is not None else xr,
        math.log2(theta),
        eps,
        L2=l2,
        HAS_W=w is not None,
        ROPE=rope,
        BD=triton.next_power_of_2(d),
    )
    return y.view(x.shape)


# ---- hyper-connections --------------------------------------------------------


@triton.jit
def _silu_scale(x, y, n, scale, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    v = tl.load(x + i, mask=i < n, other=0.0) * scale
    tl.store(y + i, v / (1.0 + tl.exp(-v)), mask=i < n)


def silu_scale(x, scale=1.0):
    x = x.contiguous()
    y = torch.empty_like(x)
    n = x.numel()
    _silu_scale[(triton.cdiv(n, 1024),)](x, y, n, scale, B=1024)
    return y


@triton.jit
def _hc_out(xn, gate, x, D, HC: tl.constexpr, B: tl.constexpr):
    """x[l, d] = mean_s xn[l, s, d] sigmoid(gate[l, s, d])."""
    l = tl.program_id(0)
    d = tl.program_id(1) * B + tl.arange(0, B)
    acc = tl.zeros((B,), tl.float32)
    for s in tl.static_range(HC):
        o = (l * HC + s) * D + d
        acc += tl.load(xn + o, mask=d < D) * tl.sigmoid(tl.load(gate + o, mask=d < D))
    tl.store(x + l * D + d, acc / HC, mask=d < D)


def hc_out(xn, gate, HC, D):
    L = xn.shape[0]
    x = torch.empty(L, D, device=xn.device, dtype=torch.float32)
    _hc_out[(L, triton.cdiv(D, 1024))](xn, gate, x, D, HC=HC, B=1024)
    return x


@triton.jit
def _combine(res, out, inj, D, HC: tl.constexpr, B: tl.constexpr):
    """res[l, s, d] += 2 sigmoid(inj[l, s]) out[l, d]."""
    l = tl.program_id(0)
    d = tl.program_id(1) * B + tl.arange(0, B)
    o = tl.load(out + l * D + d, mask=d < D)
    for s in tl.static_range(HC):
        a = 2.0 * tl.sigmoid(tl.load(inj + l * HC + s))
        p = res + (l * HC + s) * D + d
        tl.store(p, tl.load(p, mask=d < D) + a * o, mask=d < D)


def combine(res, out, inj, HC, D):
    """In place on res [L, HC * D]."""
    L = res.shape[0]
    _combine[(L, triton.cdiv(D, 1024))](
        res, out.contiguous(), inj.contiguous(), D, HC=HC, B=1024
    )
    return res


# ---- gated deltanet -----------------------------------------------------------


@triton.jit
def _conv_silu(x, state, w, y, L, C, CONV: tl.constexpr, B: tl.constexpr):
    """Causal depthwise conv (CONV = 4 taps) over [state (3 rows); x (L rows)], then
    SiLU: y[t, c] = silu(sum_j w[c, j] hist[t + j, c]). state [CONV - 1, C]
    becomes the last CONV - 1 rows of the history."""
    c = tl.program_id(0) * B + tl.arange(0, B)
    m = c < C
    w0 = tl.load(w + c * CONV + 0, mask=m, other=0.0)
    w1 = tl.load(w + c * CONV + 1, mask=m, other=0.0)
    w2 = tl.load(w + c * CONV + 2, mask=m, other=0.0)
    w3 = tl.load(w + c * CONV + 3, mask=m, other=0.0)
    h0 = tl.load(state + 0 * C + c, mask=m, other=0.0)
    h1 = tl.load(state + 1 * C + c, mask=m, other=0.0)
    h2 = tl.load(state + 2 * C + c, mask=m, other=0.0)
    for t in range(L):
        h3 = tl.load(x + t * C + c, mask=m, other=0.0)
        a = w0 * h0 + w1 * h1 + w2 * h2 + w3 * h3
        tl.store(y + t * C + c, a / (1.0 + tl.exp(-a)), mask=m)
        h0, h1, h2 = h1, h2, h3
    tl.store(state + 0 * C + c, h0, mask=m)
    tl.store(state + 1 * C + c, h1, mask=m)
    tl.store(state + 2 * C + c, h2, mask=m)


def conv_silu(x, state, w):
    """x [L, C], state [3, C] (updated in place), w [C, 4] -> [L, C]."""
    L, C = x.shape
    assert w.shape[1] == 4 and state.shape[0] == 3
    y = torch.empty_like(x)
    _conv_silu[(triton.cdiv(C, 256),)](
        x.contiguous(), state, w.contiguous(), y, L, C, CONV=4, B=256
    )
    return y


@triton.jit
def _gdn_gates(al, be, a, dt, g, beta, n, H: tl.constexpr):
    """g = a softplus(al + dt), beta = sigmoid(be) over [n, H]."""
    i = tl.program_id(0)
    h = tl.arange(0, H)
    u = tl.load(al + i * H + h) + tl.load(dt + h)
    sp = tl.where(u > 20.0, u, tl.log(1.0 + tl.exp(u)))
    tl.store(g + i * H + h, tl.load(a + h) * sp)
    tl.store(beta + i * H + h, tl.sigmoid(tl.load(be + i * H + h)))


def gdn_gates(al, be, a, dt):
    L, H = al.shape
    g, beta = torch.empty_like(al), torch.empty_like(be)
    _gdn_gates[(L,)](al.contiguous(), be.contiguous(), a, dt, g, beta, L, H=H)
    return g, beta


@triton.jit
def _delta_rule(
    q,
    k,
    v,
    g,
    beta,
    S,
    o,
    L,
    NVH: tl.constexpr,
    NK: tl.constexpr,
    DK: tl.constexpr,
    DV: tl.constexpr,
    BV: tl.constexpr,
    qscale,
):
    """The gated delta rule over L tokens for value head h and value columns
    v0 .. v0 + BV. q, k [L, NK, DK] (l2-normed; q times qscale here),
    v [L, NVH, DV], g, beta [L, NVH], S [NVH, DK, DV] in place, o [L, NVH, DV]."""
    h = tl.program_id(0)
    v0 = tl.program_id(1) * BV
    kh = h // (NVH // NK)
    dk = tl.arange(0, DK)
    dv = v0 + tl.arange(0, BV)
    sp = S + h * DK * DV + dk[:, None] * DV + dv[None, :]
    st = tl.load(sp)
    for t in range(L):
        st = st * tl.exp(tl.load(g + t * NVH + h))
        kt = tl.load(k + (t * NK + kh) * DK + dk)
        mem = tl.sum(st * kt[:, None], 0)
        vt = tl.load(v + (t * NVH + h) * DV + dv)
        delta = (vt - mem) * tl.load(beta + t * NVH + h)
        st = st + kt[:, None] * delta[None, :]
        qt = tl.load(q + (t * NK + kh) * DK + dk) * qscale
        tl.store(o + (t * NVH + h) * DV + dv, tl.sum(st * qt[:, None], 0))
    tl.store(sp, st)


def delta_rule(q, k, v, g, beta, S, NVH, NK, DK, DV):
    L = q.shape[0]
    o = torch.empty(L, NVH, DV, device=q.device, dtype=torch.float32)
    BV = 32
    _delta_rule[(NVH, DV // BV)](
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        g,
        beta,
        S,
        o,
        L,
        NVH=NVH,
        NK=NK,
        DK=DK,
        DV=DV,
        BV=BV,
        qscale=DK**-0.5,
    )
    return o


@triton.jit
def _norm_gate(x, w, z, y, d, eps, B: tl.constexpr):
    """y = rms(x row) w sigmoid(z row) for rows of d."""
    r = tl.program_id(0)
    c = tl.arange(0, B)
    v = tl.load(x + r * d + c, mask=c < d, other=0.0)
    v = v * tl.rsqrt(tl.sum(v * v, 0) / d + eps) * tl.load(w + c, mask=c < d, other=0.0)
    tl.store(
        y + r * d + c,
        v * tl.sigmoid(tl.load(z + r * d + c, mask=c < d, other=0.0)),
        mask=c < d,
    )


def norm_gate(x, w, z, eps):
    d = x.shape[-1]
    xr = x.reshape(-1, d).contiguous()
    y = torch.empty_like(xr)
    _norm_gate[(xr.shape[0],)](
        xr, w, z.reshape(-1, d).contiguous(), y, d, eps, B=triton.next_power_of_2(d)
    )
    return y.view(x.shape)


# ---- attention ------------------------------------------------------------------


@triton.jit
def _attention(
    q,
    gate,
    kc,
    vc,
    sel,
    nsel,
    pos,
    o,
    ldsel,
    scale,
    NQ: tl.constexpr,
    NKV: tl.constexpr,
    DH: tl.constexpr,
    BK: tl.constexpr,
    SPARSE: tl.constexpr,
):
    """Query t, head h: softmax(q k^T scale) v over its keys -- with SPARSE
    the nsel[t] rows sel[t, :] of the caches, else rows 0 .. pos[t] -- times
    sigmoid(gate). q, gate [L, NQ, DH]; kc, vc [rows, NKV, DH]."""
    t = tl.program_id(0)
    h = tl.program_id(1)
    kh = h // (NQ // NKV)
    d = tl.arange(0, DH)
    qv = tl.load(q + (t * NQ + h) * DH + d) * scale
    if SPARSE:
        n = tl.load(nsel + t)
    else:
        n = tl.load(pos + t) + 1
    m = tl.full((), -float("inf"), tl.float32)
    l = tl.zeros((), tl.float32)
    acc = tl.zeros((DH,), tl.float32)
    for j0 in range(0, n, BK):
        j = j0 + tl.arange(0, BK)
        jm = j < n
        if SPARSE:
            rows = tl.load(sel + t * ldsel + j, mask=jm, other=0)
        else:
            rows = j
        off = (rows.to(tl.int64)[:, None] * NKV + kh) * DH + d[None, :]
        kt = tl.load(kc + off, mask=jm[:, None], other=0.0)
        s = tl.sum(kt * qv[None, :], 1)
        s = tl.where(jm, s, -float("inf"))
        mn = tl.maximum(m, tl.max(s, 0))
        p = tl.exp(s - mn)
        a = tl.exp(m - mn)
        vt = tl.load(vc + off, mask=jm[:, None], other=0.0)
        acc = acc * a + tl.sum(p[:, None] * vt, 0)
        l = l * a + tl.sum(p, 0)
        m = mn
    out = acc / l * tl.sigmoid(tl.load(gate + (t * NQ + h) * DH + d))
    tl.store(o + (t * NQ + h) * DH + d, out)


def attention(q, gate, kc, vc, pos, sel=None, nsel=None):
    """q, gate [L, NQ, DH]; kc, vc [rows, NKV, DH]; pos [L] int32."""
    L, NQ, DH = q.shape
    NKV = kc.shape[1]
    o = torch.empty_like(q)
    sparse = sel is not None
    _attention[(L, NQ)](
        q.contiguous(),
        gate.contiguous(),
        kc,
        vc,
        sel if sparse else pos,
        nsel if sparse else pos,
        pos,
        o,
        sel.stride(0) if sparse else 0,
        DH**-0.5,
        NQ=NQ,
        NKV=NKV,
        DH=DH,
        BK=32,
        SPARSE=sparse,
    )
    return o


@triton.jit
def _pool_mean(raw, out, P: tl.constexpr, DI: tl.constexpr):
    """out[b] = mean of raw rows P b .. P b + P - 1."""
    b = tl.program_id(0)
    d = tl.arange(0, DI)
    acc = tl.zeros((DI,), tl.float32)
    for r in tl.static_range(P):
        acc += tl.load(raw + (b * P + r) * DI + d)
    tl.store(out + b * DI + d, acc / P)


def pool_mean(raw, P):
    nb, DI = raw.shape[0] // P, raw.shape[1]
    out = torch.empty(nb, DI, device=raw.device, dtype=torch.float32)
    if nb:
        _pool_mean[(nb,)](raw.contiguous(), out, P=P, DI=DI)
    return out


@triton.jit
def _pool_scores(
    iq,
    pools,
    nv,
    score,
    NP,
    scale,
    NH: tl.constexpr,
    DI: tl.constexpr,
    BP: tl.constexpr,
):
    """score[i, b] = sum_h relu(iq[i, h] . pools[b]) scale for b < nv[i],
    -inf for nv[i] <= b < NP."""
    i = tl.program_id(0)
    b = tl.program_id(1) * BP + tl.arange(0, BP)
    n = tl.load(nv + i)
    d = tl.arange(0, DI)
    pt = tl.load(pools + b[:, None] * DI + d[None, :], mask=(b < n)[:, None], other=0.0)
    s = tl.zeros((BP,), tl.float32)
    for h in tl.static_range(NH):
        qh = tl.load(iq + (i * NH + h) * DI + d)
        s += tl.maximum(tl.sum(pt * qh[None, :], 1), 0.0)
    tl.store(score + i * NP + b, tl.where(b < n, s * scale, -float("inf")), mask=b < NP)


@triton.jit
def _select(
    score,
    nv,
    pos,
    sel,
    nsel,
    NP: tl.constexpr,
    TOPK: tl.constexpr,
    P: tl.constexpr,
    ldsel,
):
    """Query i's keys: the P keys of each of its TOPK best pools (ties to the
    lower pool), then those of its unfinished pool (P nv .. pos)."""
    i = tl.program_id(0)
    b = tl.arange(0, NP)
    s = tl.load(score + i * NP + b)
    bits = s.to(tl.int32, bitcast=True).to(tl.int64) & 0xFFFFFFFF
    ordered = tl.where(s < 0, 0xFFFFFFFF - bits, bits + 0x80000000)
    key = ((ordered - 0x80000000) << 32) + (0xFFFFFFFF - b.to(tl.int64))
    key = tl.where(s == -float("inf"), -9223372036854775807, key)
    key = tl.sort(key, descending=True)
    kept = 0xFFFFFFFF - (key & 0xFFFFFFFF)
    rank = tl.arange(0, NP)
    for r in tl.static_range(P):
        tl.store(
            sel + i * ldsel + rank * P + r,
            (kept * P + r).to(tl.int32),
            mask=rank < TOPK,
        )
    v = tl.load(nv + i)
    p = tl.load(pos + i)
    u = tl.arange(0, P)
    tl.store(
        sel + i * ldsel + TOPK * P + u, (v * P + u).to(tl.int32), mask=v * P + u <= p
    )
    tl.store(nsel + i, TOPK * P + (p + 1 - v * P))


def select_keys(iq, pools, nv, pos, topk, P):
    """iq [n, NH, DI], pools [npool, DI], nv / pos [n] int32 -> sel [n,
    topk P + P] int32, nsel [n] int32."""
    import math

    n, NH, DI = iq.shape
    NP = max(triton.next_power_of_2(int(pools.shape[0])), topk)
    score = torch.empty(n, NP, device=iq.device, dtype=torch.float32)
    _pool_scores[(n, triton.cdiv(NP, 64))](
        iq.contiguous(), pools, nv, score, NP, 1.0 / math.sqrt(DI), NH=NH, DI=DI, BP=64
    )
    sel = torch.empty(n, topk * P + P, device=iq.device, dtype=torch.int32)
    nsel = torch.empty(n, device=iq.device, dtype=torch.int32)
    _select[(n,)](
        score,
        nv,
        pos,
        sel,
        nsel,
        NP=NP,
        TOPK=topk,
        P=P,
        ldsel=sel.stride(0),
        num_warps=8,
    )
    return sel, nsel


# ---- mixture of experts -----------------------------------------------------------


@triton.jit
def _route(logits, idx, top, E: tl.constexpr, K: tl.constexpr):
    """Row t: softmax over E logits, the K largest (ties to the lower
    expert), renormalized."""
    t = tl.program_id(0)
    e = tl.arange(0, E)
    z = tl.load(logits + t * E + e)
    p = tl.exp(z - tl.max(z, 0))
    p = p / tl.sum(p, 0)
    k = tl.arange(0, K)
    ids = tl.zeros((K,), tl.int32)
    vals = tl.zeros((K,), tl.float32)
    for j in tl.static_range(K):
        best = tl.argmax(p, 0, tie_break_left=True)
        v = tl.max(p, 0)
        ids = tl.where(k == j, best, ids)
        vals = tl.where(k == j, v, vals)
        p = tl.where(e == best, -1.0, p)
    tl.store(idx + t * K + k, ids)
    tl.store(top + t * K + k, vals / tl.sum(vals, 0))


def route(logits, k):
    L, E = logits.shape
    idx = torch.empty(L, k, device=logits.device, dtype=torch.int32)
    top = torch.empty(L, k, device=logits.device, dtype=torch.float32)
    _route[(L,)](logits.contiguous(), idx, top, E=E, K=k)
    return idx, top


@triton.jit
def _linear_experts(x, w8, w16, y, idx, xrow, N, nbj, nbe, sx, sy, Q4K: tl.constexpr):
    """Slot j: y[j, n] = sum_k x[xrow[j], k] w[n, k] over expert idx[j]'s
    rows (nbe block rows from block row idx[j] nbe)."""
    rb = tl.program_id(0)
    j = tl.program_id(1)
    e = tl.load(idx + j)
    xr = tl.load(xrow + j)
    rows = tl.arange(0, RB)
    cols = tl.arange(0, CB)
    NB: tl.constexpr = Q4K_BYTES if Q4K else Q8_BYTES
    acc = tl.zeros((RB,), tl.float32)
    for cb in range(nbj):
        base = ((e * nbe + rb) * nbj + cb).to(tl.int64) * NB
        if Q4K:
            w = _block_q4k(w8, w16, base, cols, rows)
        else:
            w = _block_q8(w8, w16, base, cols, rows)
        xt = tl.load(x + xr * sx + cb * CB + cols)
        acc += tl.sum(xt[:, None] * w, 0)
    tl.store(y + j * sy + rb * RB + rows, acc)


def linear_experts(qt, x, idx, xrow, rows_per_expert):
    """y [n slots, rows_per_expert]: slot j through expert idx[j] of qt (its
    rows j-th expert-major) on row xrow[j] of x."""
    n = idx.numel()
    y = torch.empty(n, rows_per_expert, device=x.device, dtype=torch.float32)
    x = x.contiguous()
    _linear_experts[(rows_per_expert // 32, n)](
        x,
        qt.w8,
        qt.w16,
        y,
        idx.reshape(-1),
        xrow.reshape(-1),
        rows_per_expert,
        qt.nbj,
        rows_per_expert // 32,
        x.stride(0),
        y.stride(0),
        Q4K=qt.q4k,
    )
    return y


@triton.jit
def _glu(g, u, y, n, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    a = tl.load(g + i, mask=i < n)
    tl.store(y + i, a / (1.0 + tl.exp(-a)) * tl.load(u + i, mask=i < n), mask=i < n)


def glu(g, u):
    g, u = g.contiguous(), u.contiguous()
    y = torch.empty_like(g)
    n = g.numel()
    _glu[(triton.cdiv(n, 1024),)](g, u, y, n, B=1024)
    return y


@triton.jit
def _moe_sum(y, top, shared, sgl, out, D, K: tl.constexpr, B: tl.constexpr):
    """out[t] = sum_j top[t, j] y[t K + j] + sigmoid(sgl[t]) shared[t]."""
    t = tl.program_id(0)
    d = tl.program_id(1) * B + tl.arange(0, B)
    acc = tl.sigmoid(tl.load(sgl + t)) * tl.load(shared + t * D + d, mask=d < D)
    for j in tl.static_range(K):
        acc += tl.load(top + t * K + j) * tl.load(y + (t * K + j) * D + d, mask=d < D)
    tl.store(out + t * D + d, acc, mask=d < D)


def moe_sum(y, top, shared, sgl):
    L, K = top.shape
    D = shared.shape[1]
    out = torch.empty(L, D, device=y.device, dtype=torch.float32)
    _moe_sum[(L, triton.cdiv(D, 1024))](
        y, top, shared.contiguous(), sgl.contiguous(), out, D, K=K, B=1024
    )
    return out


# ---- per-layer embedding (the n-gram block) ----------------------------------


@triton.jit
def _ple_gate(kn, qn, value, gated, D, scale, HC: tl.constexpr, B: tl.constexpr):
    """Stream s of token t: g = sigmoid(sign(sc) sqrt(max(|sc|, 1e-6))),
    sc = kn[t, s] . qn[t, s] scale; gated[t, s] = value[t] g."""
    t = tl.program_id(0)
    s = tl.program_id(1)
    d = tl.arange(0, B)
    m = d < D
    o = (t * HC + s) * D + d
    sc = (
        tl.sum(
            tl.load(kn + o, mask=m, other=0.0) * tl.load(qn + o, mask=m, other=0.0), 0
        )
        * scale
    )
    mag = tl.sqrt(tl.maximum(tl.abs(sc), 1e-6))
    g = tl.sigmoid(tl.where(sc < 0, -mag, tl.where(sc > 0, mag, 0.0)))
    tl.store(gated + o, tl.load(value + t * D + d, mask=m, other=0.0) * g, mask=m)


def ple_gate(kn, qn, value, HC, D):
    import math

    L = value.shape[0]
    gated = torch.empty(L, HC * D, device=value.device, dtype=torch.float32)
    _ple_gate[(L, HC)](
        kn.contiguous(),
        qn.contiguous(),
        value.contiguous(),
        gated,
        D,
        1.0 / math.sqrt(D),
        HC=HC,
        B=triton.next_power_of_2(D),
    )
    return gated


@triton.jit
def _ple_conv(
    hist, w, res, gated, C, H, NG: tl.constexpr, TAPS: tl.constexpr, B: tl.constexpr
):
    """res[t] += gated[t] + silu(sum_k w[:, k] hist[H - (TAPS - 1 - k) NG + t])
    for t < L (hist [H + L, C])."""
    t = tl.program_id(0)
    c = tl.program_id(1) * B + tl.arange(0, B)
    m = c < C
    acc = tl.zeros((B,), tl.float32)
    for k in tl.static_range(TAPS):
        r = H - (TAPS - 1 - k) * NG + t
        acc += tl.load(w + c * TAPS + k, mask=m) * tl.load(hist + r * C + c, mask=m)
    p = res + t * C + c
    tl.store(
        p,
        tl.load(p, mask=m)
        + tl.load(gated + t * C + c, mask=m)
        + acc / (1.0 + tl.exp(-acc)),
        mask=m,
    )


def ple_conv(hist, w, res, gated, H, ng):
    L, C = gated.shape
    _ple_conv[(L, triton.cdiv(C, 1024))](
        hist.contiguous(),
        w.contiguous(),
        res,
        gated,
        C,
        H,
        NG=ng,
        TAPS=w.shape[1],
        B=1024,
    )
    return res


# ---- embedding and the LM head's argmax -----------------------------------------


@triton.jit
def _embed(ids, table, res, D, HC: tl.constexpr, B: tl.constexpr):
    """res[t, s] = table[ids[t]] (bf16) for every stream s."""
    t = tl.program_id(0)
    d = tl.program_id(1) * B + tl.arange(0, B)
    tok = tl.load(ids + t).to(tl.int64)
    v = _bf16(tl.load(table + tok * D + d, mask=d < D))
    for s in tl.static_range(HC):
        tl.store(res + (t * HC + s) * D + d, v, mask=d < D)


def embed(ids, table16, D, HC):
    L = ids.numel()
    res = torch.empty(L, HC * D, device=table16.device, dtype=torch.float32)
    _embed[(L, triton.cdiv(D, 1024))](ids, table16, res, D, HC=HC, B=1024)
    return res


@triton.jit
def _argmax_blocks(x, bv, bi, n, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    v = tl.load(x + i, mask=i < n, other=-float("inf"))
    j = tl.argmax(v, 0, tie_break_left=True)
    tl.store(bv + tl.program_id(0), tl.max(v, 0))
    tl.store(bi + tl.program_id(0), tl.program_id(0) * B + j)


@triton.jit
def _argmax_final(bv, bi, out, nb, B: tl.constexpr):
    i = tl.arange(0, B)
    v = tl.load(bv + i, mask=i < nb, other=-float("inf"))
    j = tl.argmax(v, 0, tie_break_left=True)
    tl.store(out, tl.load(bi + j))


def argmax(x):
    """The first index of x's maximum (x [n] float32), as a device int32."""
    n = x.numel()
    B = 4096
    nb = triton.cdiv(n, B)
    bv = torch.empty(nb, device=x.device, dtype=torch.float32)
    bi = torch.empty(nb, device=x.device, dtype=torch.int32)
    out = torch.empty(1, device=x.device, dtype=torch.int32)
    _argmax_blocks[(nb,)](x, bv, bi, n, B=B)
    _argmax_final[(1,)](bv, bi, out, nb, B=triton.next_power_of_2(nb))
    return out
