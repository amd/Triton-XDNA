# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The prefill's Gated DeltaNet chunk on the host (mlir-air qwen35_0_8b_q4nx/
kernels/q35_host.c gdn_chunk_z at qwen4's head counts, NK 16, NV 32, the
output gate a sigmoid of z) as Triton CPU kernels, bit for bit the C's: the
causal conv1d + SiLU, q / k l2-norms, the gates (glibc expf / log1pf), the
gated delta rule on the float32 state in the C's AVX-512 order (four partial
sums over the state's rows; flush-to-zero and denormals-are-zero, as the C
sets them for it) and the gated RMSNorm. Run inside `driver_scope("cpu")`."""

import torch
import triton
import triton.language as tl

from .hc import expf

NK, NV, DK, TAPS, VB = 16, 32, 128, 4, 32
NC = (2 * NK + NV) * DK
NZ = NV * DK
NK_ = tl.constexpr(NK)
NV_ = tl.constexpr(NV)
DK_ = tl.constexpr(DK)
NC_ = tl.constexpr(NC)
NZ_ = tl.constexpr(NZ)
VB_ = tl.constexpr(VB)


@triton.jit
def _bf2f(b):
    return (b.to(tl.int32) << 16).to(tl.float32, bitcast=True)


@triton.jit
def _rbf(x):
    """float32 -> bf16 (to nearest even, q35_host.c f2bf) -> float32."""
    u = x.to(tl.int32, bitcast=True)
    u = (u + (0x7FFF + ((u >> 16) & 1))) & -65536
    return u.to(tl.float32, bitcast=True)


@triton.jit
def _rint(x):
    big = 12582912.0
    return (x + big) - big


@triton.jit
def vexp(x):
    """q35_host.c vexp: Cody-Waite reduction, degree-6 Taylor, products and
    sums unfused."""
    x = tl.minimum(tl.maximum(x, -87.0), 88.0)
    n = _rint(x * 1.44269504)
    r = x - n * 0.693145752
    r = r - n * 1.42860677e-6
    p = tl.full(x.shape, 1.0 / 720, tl.float32)
    p = p * r + 1.0 / 120
    p = p * r + 1.0 / 24
    p = p * r + 1.0 / 6
    p = p * r + 0.5
    p = p * r + 1.0
    p = p * r + 1.0
    return p * ((n.to(tl.int32) + 127) << 23).to(tl.float32, bitcast=True)


@triton.jit
def sigm(x):
    return tl.div_rn(tl.full(x.shape, 1.0, tl.float32), 1.0 + vexp(0.0 - x))


@triton.jit
def log1pf(y):
    """glibc log1pf (correctly rounded): log1p in double, rounded."""
    yd = y.to(tl.float64)
    big = tl.log(1.0 + yd)
    small = yd - yd * yd * 0.5 + yd * yd * yd * (1.0 / 3.0)
    return tl.where(yd < 1e-6, small, big).to(tl.float32)


@triton.jit
def _conv(lin, ldl, hist, conv, y, r, B: tl.constexpr):
    """y row r = rbf(s SiLU(s)), s = rbf(conv1d of X rows r .. r + 3), X =
    [hist; lin as f32]."""
    cb = tl.arange(0, B)
    for c0 in range(0, NC_, B):
        c = c0 + cb
        s = tl.zeros([B], tl.float32)
        for j in tl.static_range(4):
            q = r + j
            xh = tl.load(hist + q * NC_ + c, mask=(c < NC_) & (q < 3), other=0.0)
            xl = _bf2f(
                tl.load(
                    lin + (q - 3).to(tl.int64) * ldl + c,
                    mask=(c < NC_) & (q >= 3),
                    other=0,
                )
            )
            x = tl.where(q < 3, xh, xl)
            s = s + tl.load(conv + j * NC_ + c) * x
        s = _rbf(s)
        tl.store(y + r.to(tl.int64) * NC_ + c, _rbf(s * sigm(s)))


@triton.jit
def _gdn_prep(lin, ldl, ba, ldb, hist, conv, nega, dtb, y, beta, decay, T):
    r = tl.program_id(0)
    _conv(lin, ldl, hist, conv, y, r, 1024)
    hv = tl.arange(0, NV_)
    bb = _bf2f(tl.load(ba + r * ldb + hv))
    tl.store(beta + r * NV_ + hv, _rbf(sigm(bb)))
    av = _bf2f(tl.load(ba + r * ldb + NV_ + hv)) + tl.load(dtb + hv)
    sp = tl.where(av > 20.0, av, log1pf(expf(av, T)))
    tl.store(decay + r * NV_ + hv, expf(tl.load(nega + hv) * sp, T))
    # q heads, then k heads: l2-norm (each head's sum in order: the heads in
    # the lanes), q scaled by DK^-0.5
    hh = tl.arange(0, 2 * NK_)
    yr = y + r.to(tl.int64) * NC_
    ss = tl.zeros([2 * NK_], tl.float32)
    for k in range(0, DK_):
        e = tl.load(yr + hh * DK_ + k)
        ss += e * e
    inv = tl.div_rn(tl.full([2 * NK_], 1.0, tl.float32), tl.sqrt_rn(ss + 1e-6))
    # (1 / sqrtf(DK) as the C computes it, in float32)
    sc = tl.where(
        hh < NK_, tl.div_rn(1.0, tl.sqrt_rn(tl.full([], DK_ * 1.0, tl.float32))), 1.0
    )
    i = tl.arange(0, DK_)
    p = yr + hh[:, None] * DK_ + i[None, :]
    tl.store(p, _rbf(tl.load(p) * inv[:, None]) * sc[:, None])


@triton.jit
def _ftz(x):
    """Flush-to-zero / denormals-are-zero, sign kept: a zero exponent field
    leaves the sign bit alone."""
    b = x.to(tl.int32, bitcast=True)
    return tl.where((b & 0x7F800000) == 0, b & -0x80000000, b).to(
        tl.float32, bitcast=True
    )


@triton.jit
def _rows4(a):
    """(a0 + a1) + (a2 + a3) of a [4, VB] (rows picked out exactly: the
    other rows -0.0, which keeps a -0.0 row's sign)."""
    j = tl.arange(0, 4)[:, None]
    r0 = tl.sum(tl.where(j == 0, a, -0.0), axis=0)
    r1 = tl.sum(tl.where(j == 1, a, -0.0), axis=0)
    r2 = tl.sum(tl.where(j == 2, a, -0.0), axis=0)
    r3 = tl.sum(tl.where(j == 3, a, -0.0), axis=0)
    return _ftz(_ftz(r0 + r1) + _ftz(r2 + r3))


@triton.jit
def _gdn_scan(y, beta, decay, state, out, t):
    task = tl.program_id(0)
    h = task // (DK_ // VB_)
    c0 = task % (DK_ // VB_) * VB_
    kh = h // (NV_ // NK_)
    j4 = tl.arange(0, 4)
    x = tl.arange(0, VB_)
    S = state + h * DK_ * DK_ + c0
    for r in range(0, t):
        yr = y + r.to(tl.int64) * NC_
        e = _ftz(tl.load(decay + r * NV_ + h))
        bt = _ftz(tl.load(beta + r * NV_ + h))
        # four partial sums over the state's rows (a + j for j < 4), as the C
        ka = tl.zeros([4, VB_], tl.float32)
        for a in range(0, DK_, 4):
            kk = _ftz(tl.load(yr + NK_ * DK_ + kh * DK_ + a + j4))
            sa = tl.load(S + (a + j4)[:, None] * DK_ + x[None, :])
            ka = _ftz(tl.fma(sa, kk[:, None], ka))
        kv = _rows4(ka)
        vv = _ftz(tl.load(yr + 2 * NK_ * DK_ + h * DK_ + c0 + x))
        d = _ftz(_ftz(vv - _ftz(e * kv)) * bt)
        oa = tl.zeros([4, VB_], tl.float32)
        for a in range(0, DK_, 4):
            kk = _ftz(tl.load(yr + NK_ * DK_ + kh * DK_ + a + j4))
            qq = _ftz(tl.load(yr + kh * DK_ + a + j4))
            p = S + (a + j4)[:, None] * DK_ + x[None, :]
            sv = _ftz(tl.fma(tl.load(p), e, _ftz(kk[:, None] * d[None, :])))
            tl.store(p, sv)
            oa = _ftz(tl.fma(qq[:, None], sv, oa))
        tl.store(out + r.to(tl.int64) * NZ_ + h * DK_ + c0 + x, _rows4(oa))


@triton.jit
def _gdn_norm(out, zs, ldz, normw):
    r = tl.program_id(0)
    hv = tl.arange(0, NV_)
    i = tl.arange(0, DK_)
    o = out + r.to(tl.int64) * NZ_
    p = o + hv[:, None] * DK_ + i[None, :]
    tl.store(p, _rbf(tl.load(p)))
    # each head's sum in order, the heads in the lanes
    ss = tl.zeros([NV_], tl.float32)
    for k in range(0, DK_):
        e = tl.load(o + hv * DK_ + k)
        ss += e * e
    inv = tl.div_rn(
        tl.full([NV_], 1.0, tl.float32), tl.sqrt_rn(tl.div_rn(ss, DK_ * 1.0) + 1e-6)
    )
    zi = _bf2f(tl.load(zs + r.to(tl.int64) * ldz + hv[:, None] * DK_ + i[None, :]))
    tl.store(
        p,
        _rbf(_rbf(tl.load(p) * inv[:, None]) * tl.load(normw + i)[None, :]) * sigm(zi),
    )


def gdn_chunk_z(lin, z, ba, hist, conv, nega, dtb, normw, state, T):
    """One chunk of rows (q35_host.c gdn_chunk_z): lin int16 [t, >= NC] (bf16
    q | k | v), z int16 [t, >= NZ] (any row stride), ba int16 [t, 2 NV] (b,
    then a), hist float32 [3, NC] (updated), conv [4, NC], nega / dtb [NV],
    normw [DK], state float32 [NV, DK, DK] (updated). Returns out float32
    [t, NZ], the out projection's input."""
    t = lin.shape[0]
    o = dict(enable_fp_fusion=False)
    y = torch.empty(t, NC, dtype=torch.float32)
    beta = torch.empty(t, NV, dtype=torch.float32)
    decay = torch.empty(t, NV, dtype=torch.float32)
    _gdn_prep[(t,)](
        lin,
        lin.stride(0),
        ba,
        ba.stride(0),
        hist,
        conv,
        nega,
        dtb,
        y,
        beta,
        decay,
        T,
        **o,
    )
    # the raw rows the next chunk's conv reads first
    raw = lin[max(t - 3, 0) :, :NC]
    raw = (raw.to(torch.int32) << 16).view(torch.float32)
    hist.copy_(torch.cat([hist[t:], raw]) if t < 3 else raw)
    out = torch.empty(t, NZ, dtype=torch.float32)
    _gdn_scan[(NV * (DK // VB),)](y, beta, decay, state, out, t, **o)
    _gdn_norm[(t,)](out, z, z.stride(0), normw, **o)
    return out
