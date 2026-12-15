# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""Error bounds for results the NPU computes at its own precision.

The NPU's vector units compute in bf16 and bfp16 only; a matmul runs on
bfp16 operands (bfp16ebs8: per 8 values along K one shared exponent, int8
mantissas). A case states its outputs' bound from its inputs with these
helpers; the bound is a strict one, derived from the encoding, not a fitted
tolerance.
"""

import torch


def bfp16_quantize(x, dim):
    """x as the NPU sees it in bfp16 (groups of 8 along `dim`), value for
    value as the route's host encoder
    (amd_triton_npu/backend/zero_config/host_bfp.py) makes it: x rounded to bf16; per group the largest biased
    exponent emax of the bf16 values; mantissas rint(x 2^(133 - emax)),
    or rint of half that and emax + 1 when one passes 127; groups with
    emax < 8 all zeros."""
    xb = x.to(torch.bfloat16).movedim(dim, -1)
    n = xb.shape[-1]
    pad = (-n) % 8
    xb = torch.nn.functional.pad(xb.float(), (0, pad)).to(torch.bfloat16)
    g = xb.reshape(*xb.shape[:-1], -1, 8)
    bits = g.view(torch.int16).to(torch.int32) & 0xFFFF
    emax = ((bits >> 7) & 0xFF).amax(-1, keepdim=True)
    xf = g.double()
    sc = torch.exp2((133 - emax).double())
    m = torch.round(xf * sc)  # round half to even, as _rint
    up = m.abs().amax(-1, keepdim=True) > 127
    m = torch.where(up, torch.round(xf * sc * 0.5), m)
    e = emax + up.to(torch.int32)
    v = m * torch.exp2((e - 133).double())
    v = torch.where(emax >= 8, v, torch.zeros_like(v))
    v = v.reshape(*xb.shape)[..., :n]
    return v.movedim(-1, dim)


def bfp16_step(x, dim):
    """Per element of x, the largest error bfp16 encoding can make: groups of
    8 along `dim` share the exponent E of their largest magnitude and keep
    int8 mantissas of x * 2^(6 - E), rounded (or of half that when one
    rounds past 127), so the error is at most 2^(E - 6)."""
    x = x.double().movedim(dim, -1)
    n = x.shape[-1]
    pad = (-n) % 8
    xp = torch.nn.functional.pad(x, (0, pad))
    g = xp.reshape(*xp.shape[:-1], -1, 8).abs().amax(-1, keepdim=True)
    e = torch.floor(torch.log2(g.clamp_min(torch.finfo(torch.float64).tiny)))
    step = torch.where(g > 0, torch.exp2(e - 6), torch.zeros_like(g))
    step = step.expand(*step.shape[:-1], 8).reshape(*xp.shape)[..., :n]
    return step.movedim(-1, dim)


# relative rounding of a stored result, by its dtype
ROUND = {
    torch.float32: 2.0**-24,
    torch.bfloat16: 2.0**-8,
    torch.float16: 2.0**-11,
}


def matmul_sigma(a, b):
    """The standard deviation of a @ b's error from the operands' bfp16
    encoding, each element's rounding taken as uniform within half its
    group's spacing: the sum of K such errors spreads as sqrt(K), not K."""
    a, b = a.double(), b.double()
    ha, hb = bfp16_step(a, 1) / 2, bfp16_step(b, 0) / 2
    var = (ha * ha) @ (b * b) / 3 + (a * a) @ (hb * hb) / 3 + (ha * ha) @ (hb * hb) / 9
    return var.sqrt()


def matmul_tol(a, b, out_dtypes=(torch.float32,), ref=None, sigmas=6.0):
    """The tolerance a case judges a matmul by: `sigmas` standard deviations
    of the encoding error (matmul_sigma) plus each rounding of the result on
    its way out. Tight enough to catch a wrong element; matmul_bound is the
    strict bound, which a correct result can never exceed."""
    c = (a.double() @ b.double()).abs() if ref is None else ref.double().abs()
    r = sum(ROUND[dt] for dt in out_dtypes)
    return sigmas * matmul_sigma(a, b) + c * r


def matmul_reference(a, b, out_dtypes=(torch.float32,)):
    """a @ b as the NPU computes it: on the operands' bfp16 values (groups
    along K), exact products, then the result's roundings on its way out.
    Returns (reference, tolerance): what is left is the f32 accumulation's
    order and its effect on each rounding, one unit in the last place of
    each out dtype."""
    c = bfp16_quantize(a, 1) @ bfp16_quantize(b, 0)
    tol = c.abs() * (a.shape[1] * 2.0**-24)
    for dt in out_dtypes:
        c = c.to(dt).double()
        tol = tol + c.abs() * 2 * ROUND[dt]
    return c, tol


def matmul_bound(a, b, out_dtypes=(torch.float32,), ref=None):
    """Bound on |npu(a @ b) - a @ b| elementwise, a [M, K], b [K, N]: the
    operands' bfp16 encoding (groups along K) plus each rounding of the
    result on its way out (out_dtypes, in order)."""
    a, b = a.double(), b.double()
    da, db = bfp16_step(a, 1), bfp16_step(b, 0)
    q = da @ b.abs() + a.abs() @ db + da @ db
    c = (a @ b).abs() if ref is None else ref.double().abs()
    r = 0.0
    for dt in out_dtypes:
        r = r + ROUND[dt]
    return q + (c + q) * r


def attention_reference(q, k, v, sm_scale, causal):
    """Flash attention's forward as the NPU's attention template computes it
    (amd_triton_npu/backend/zero_config/attention_prog.py): q scaled by sm_scale log2(e) in f32, q, k
    and v^T bfp16 (groups of 8 along the head dim, along the keys for v^T);
    per block of 32 keys S = q k^T accumulated in f32 then bf16, the running
    max in bf16, p = 2^(s - m) in bf16, the row sums in f32, o kept in bf16;
    o / l. One head: q, k, v [N, D]. Returns (o f32, M = m + log2(l), and
    attention_bound's error scale e: sum p |v| (ln2 2^-8 sum|q||k| + 2^-8) / l
    -- a score (log2 units) the cores' bfp16 multiply-accumulate sums to
    within about 2^-8 of its terms' magnitude, sum |q| |k| (measured: 2-3
    bf16 steps of s on rows of few keys), then rounds to bf16,
    moves p by ln2 times that, p's own bf16 rounding by 2^-8, and o by that
    of the |v| it averages)."""
    bf = lambda x: x.to(torch.bfloat16).float()  # noqa: E731
    lowest = -3.3895313892515355e38
    N, D = q.shape
    qs = bfp16_quantize(q.float() * (sm_scale * 1.4426950408889634), 1).float()
    kq = bfp16_quantize(k.float(), 1).float()
    vq = bfp16_quantize(v.float().t().contiguous(), 1).float().t()
    o = torch.zeros(N, D)
    w = torch.zeros(N, D)
    m = torch.full((N,), lowest).to(torch.bfloat16).float()
    l = torch.zeros(N)
    rows = torch.arange(N)
    for kb in range(0, N, 32):
        s = bf(qs @ kq[kb : kb + 32].t())
        keys = torch.arange(kb, kb + 32)
        keep = (
            (keys[None, :] <= rows[:, None])
            if causal
            else torch.ones(N, 32, dtype=torch.bool)
        )
        s = torch.where(keep, s, torch.full_like(s, lowest))
        m_new = bf(torch.maximum(m, s.max(1).values))
        c = bf(torch.exp2(bf(m - m_new)))
        p = torch.where(
            keep, bf(torch.exp2(bf(s - m_new[:, None]))), torch.zeros_like(s)
        )
        l = l * c + p.sum(1)
        o = bf(o * c[:, None] + p @ vq[kb : kb + 32])
        sa = qs.abs() @ kq[kb : kb + 32].abs().t()  # sum |q| |k|: the MAC's error scale
        w = (
            w * c[:, None]
            + (p * (0.6931471805599453 * 2.0**-8 * sa + 2.0**-8))
            @ vq[kb : kb + 32].abs()
        )
        m = m_new
    # (and a floor: 2^-10 of the head's largest |v|, where the model's o and
    # e are 0 -- v's group quantized to zeros -- and the cores' are not)
    return (
        bf(o * bf(1.0 / l)[:, None]),
        m + torch.log2(l),
        w / l[:, None] + 2.0**-10 * vq.abs().max(),
    )


def attention_bound(o_model, e):
    """The template's o against the model: 4 bf16 steps of |o| (its own
    roundings) and twice e, attention_reference's error scale (the score and
    p roundings that flip between the cores' and the model's order of
    operations, and the cores' exp2 polynomial)."""
    return 4 * 2.0**-8 * o_model.abs() + 2 * e
