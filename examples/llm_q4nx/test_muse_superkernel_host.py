# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Muse Glimmer's prefill host steps (`muse_superkernel.host`, Triton kernels on triton-cpu) against PyTorch, at
the model's widths, on numpy buffers. No NPU, no weights.

A packed output (the GEMMs' bfp16 A and B, the attention's operands) is decoded -- each group of 8 values an
exponent byte e and 8 int8 mantissas m, the values m * 2^(e - 133) -- and compared with the reference values
before packing: within half a mantissa step of the group's largest value (bfp16's rounding), plus the reference's
own bf16 rounding where it has one.

    pytest test_muse_superkernel_host.py      (or python test_muse_superkernel_host.py)
"""

import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from muse_superkernel import build as B
from muse_superkernel import host as H
from muse_superkernel import model as W

D, I, NQ, NKV, DH = W.D, W.I, W.NQ, W.NKV, W.DH
KP = 3584  # a GEMM's K piece
PAN = H.PAN  # a C panel's columns
GA = 4608  # one 64 x 64 bfp16 tile
EPS = W.EPS


def rng(seed):
    return np.random.default_rng(seed)


def f32(g, *shape, s=1.0):
    """Activations: normal, a few outliers and exact zeros."""
    x = (g.standard_normal(shape) * s).astype(np.float32)
    x.flat[g.random(x.size) < 0.01] *= 50
    x.flat[g.random(x.size) < 0.01] = 0.0
    return x


def bf16_bits(x):
    """float32 -> bf16 bits (round to nearest even), uint16."""
    return (
        torch.from_numpy(np.ascontiguousarray(x, np.float32))
        .to(torch.bfloat16)
        .view(torch.int16)
        .numpy()
        .view(np.uint16)
    )


def bf16_values(bits):
    return (
        torch.from_numpy(np.ascontiguousarray(bits).view(np.int16))
        .view(torch.bfloat16)
        .float()
    )


def rms(x, w=None, eps=EPS):
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return y if w is None else y * w


def rope(x, cs, sn):
    """Rotate-half RoPE of x [t, heads, 128] with cos / sin [t, 64]."""
    x1, x2 = x[..., :64], x[..., 64:]
    c, s = cs[:, None], sn[:, None]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], -1)


# ---- the packed layouts ----


def tile_values(buf, base, cols, rows=64, q=False):
    """A packed bfp16 tile at byte `base` of `buf`: rows x cols values, row r's group of 8 columns c at
    ((i * cols / 8 + c / 8) * 2 + j) * 72 + r % 8 * 9, i = r / 16 and j = r % 16 / 8 (the GEMMs' A and B, the
    attention's K, V^T and output) or, a Q operand (q), i = r / 8 % 4 and j = r / 32."""
    r = np.arange(rows)[:, None]
    kb = np.arange(cols // 8)[None]
    i, j = (r // 8 % 4, r // 32) if q else (r // 16, r % 16 // 8)
    off = base + ((i * (cols // 8) + kb) * 2 + j) * 72 + r % 8 * 9
    grp = buf.view(np.uint8)[off[..., None] + np.arange(9)]  # [rows, cols / 8, 9]
    e = grp[..., 0].astype(np.int32)
    m = grp[..., 1:].view(np.int8).astype(np.float32)
    vals = m * np.exp2((e - 133).astype(np.float32))[..., None]
    return torch.from_numpy(vals.reshape(rows, cols))


def a_values(buf, rows, K):
    """A GEMM's packed A ([rows / 64][K / 64][4608 B]) as values [rows, K]."""
    kt = K // 64
    out = torch.zeros(rows, K)
    for rt in range(rows // 64):
        for s in range(kt):
            out[rt * 64 : (rt + 1) * 64, s * 64 : (s + 1) * 64] = tile_values(
                buf, (rt * kt + s) * GA, 64
            )
    return out


def assert_bfp_close(got, want, extra=0.0):
    """got (decoded bfp16) within a mantissa step of each group's largest |want| (bfp16's rounding, a group rounded
    again at the next exponent when one value rounds past 127) plus a bf16 rounding of each value (the packs round
    to bf16 first) and `extra` of |want|."""
    g = want.reshape(*want.shape[:-1], -1, 8)
    step = (
        g.abs().amax(-1, keepdim=True) / 64
    )  # a mantissa step: the group's largest value / 2^6 at most
    tol = (step + (2.0**-8 + extra) * g.abs()).reshape(want.shape) + 1e-30
    err = (got - want).abs()
    bad = err > tol
    worst = float((err / tol).max())
    assert (
        not bad.any()
    ), f"{int(bad.sum())} of {bad.numel()} values off; worst {worst:.2f}x tol"


def panels(c, mp, npan):
    """C buffers' [npan][mp][112] layout as [mp, npan * 112]."""
    return c.reshape(npan, mp, PAN).transpose(0, 2, 1).reshape(npan * PAN, mp).T


def to_panels(y, mp):
    """[mp, n] -> the C buffers' [n / 112][mp][112] layout, flat."""
    n = y.shape[1]
    return np.ascontiguousarray(
        y.reshape(mp, n // PAN, PAN).transpose(1, 0, 2)
    ).reshape(-1)


# ---- the tests ----


@pytest.mark.parametrize("t", [256, 141, 1])
@pytest.mark.parametrize("n, init", [(2, True), (1, False)])
def test_psum_fold(t, n, init):
    g, mp = rng(0), 256
    npan = -(-D // PAN)
    srcs = [bf16_bits(f32(g, npan * mp * PAN)) for _ in range(n)]
    acc = f32(g, npan * mp * PAN)
    want = torch.from_numpy(acc.copy()).view(npan, mp, PAN)
    s = torch.zeros_like(want) if init else want.clone()
    for x in srcs:
        s = s + bf16_values(x).view(npan, mp, PAN)
    want[:, :t] = s[:, :t]
    H.psum_fold(acc, srcs, mp, t, npan, init)
    torch.testing.assert_close(torch.from_numpy(acc).view(npan, mp, PAN), want)


@pytest.mark.parametrize("t", [256, 141, 1])
def test_rms_pack_a(t):
    g, mp = rng(1), 256
    x = f32(g, t, D)
    w = g.uniform(0.5, 1.5, D).astype(np.float32)
    dst = [np.zeros(mp * KP * 9 // 8, np.uint8) for _ in range(2)]
    H.rms_pack_a(x, t, mp, w, EPS, KP, dst)
    want = torch.zeros(mp, 2 * KP)
    want[:t, :D] = rms(torch.from_numpy(x), torch.from_numpy(w))
    got = torch.cat([a_values(d, mp, KP) for d in dst], 1)
    assert_bfp_close(got, want)


@pytest.mark.parametrize("t", [256, 141])
@pytest.mark.parametrize(
    "has_acc, has_w, has_wn",
    [(True, True, True), (False, True, True), (False, False, False)],
)
def test_post_add(t, has_acc, has_w, has_wn):
    g, mp = rng(2), 256
    npan = -(-D // PAN)
    nk = 1 if has_acc else 2
    ps = [bf16_bits(f32(g, npan * mp * PAN, s=0.1)) for _ in range(nk)]
    acc = f32(g, npan * mp * PAN) if has_acc else None
    w = g.uniform(0.5, 1.5, D).astype(np.float32) if has_w else None
    wn = g.uniform(0.5, 1.5, D).astype(np.float32) if has_wn else None
    x = f32(g, t, D)
    y = sum(bf16_values(p).numpy() for p in ps) + (acc if has_acc else 0)
    y = torch.from_numpy(panels(np.asarray(y, np.float32), mp, npan)[:t, :D].copy())
    want = torch.from_numpy(x.copy()) + (
        rms(y, torch.from_numpy(w), W.POST_EPS) if has_w else y
    )
    dst = [np.zeros(mp * KP * 9 // 8, np.uint8) for _ in range(2)]
    H.post_add(acc, ps, mp, t, w, W.POST_EPS, x, wn, EPS, KP, dst if has_wn else (), mp)
    torch.testing.assert_close(torch.from_numpy(x), want)
    if has_wn:
        nxt = torch.zeros(mp, 2 * KP)
        nxt[:t, :D] = rms(want, torch.from_numpy(wn))
        assert_bfp_close(torch.cat([a_values(d, mp, KP) for d in dst], 1), nxt)


@pytest.mark.parametrize("t", [256, 141])
def test_glu_pack(t):
    g, mp, unit = rng(3), 256, B.GU_UNIT
    units = B.GU_UNITS
    npan = -(-2 * unit * units // PAN)
    gs = [bf16_bits(f32(g, npan * mp * PAN, s=0.5)) for _ in range(2)]
    kt = B.GLU_KT
    per = units // 3
    c = panels(sum(bf16_values(x).numpy() for x in gs).astype(np.float32), mp, npan)
    c = torch.from_numpy(c[:t].copy()).view(
        t, units, 2, unit
    )  # [t][unit][gate | up][unit columns]
    act = (F.silu(c[:, :, 0]) * c[:, :, 1]).reshape(t, units * unit)
    for u0, u1 in ((0, per), (2 * per, units)):
        dst = np.zeros(mp * kt * GA // 64, np.uint8)
        H.glu_pack(gs, mp, t, unit, u0, u1, I, kt, dst)
        got = a_values(dst, mp, kt * 64)
        c0, c1 = u0 * unit, min(u1 * unit, I)
        want = got.clone()
        want[:t, c0:c1] = act[:, c0:c1]
        assert_bfp_close(got[:t, c0:c1], want[:t, c0:c1])


def test_q4k_pack_b():
    g = rng(4)
    nrb, ncb = 8, 6
    blocks = g.integers(0, 256, (nrb, ncb, 32, W.Q4K_ROW), dtype=np.uint8)
    dd = (g.standard_normal((nrb, ncb, 32, 2)) * 0.01).astype(np.float16)
    blocks[..., :4] = dd.view(np.uint8)
    blocks = blocks.reshape(nrb, ncb, W.Q4K_BYTES)
    npc, kp, tn = 224, 1536, PAN
    dst = np.zeros(npc // tn * (kp // 64) * tn * 72, np.uint8)
    H.q4k_pack_b(blocks, 0, kp, 0, npc, tn, dst)
    # the weights: q * bf16(d * sc) + bf16(-dmin * m) per group of 32 columns (the cores' dq4k_bfp16), the 6-bit
    # codes as llama.cpp's get_scale_min_k4 unpacks them
    b = blocks.reshape(nrb, ncb, 32, W.Q4K_ROW).transpose(
        0, 2, 1, 3
    )  # [rb, row, cb, 144]
    q12 = b[..., 4:16].astype(np.int64)
    sc = np.stack(
        [q12[..., j] & 63 for j in range(4)]
        + [(q12[..., j + 4] & 15) | ((q12[..., j - 4] >> 6) << 4) for j in range(4, 8)],
        -1,
    )
    mn = np.stack(
        [q12[..., j + 4] & 63 for j in range(4)]
        + [(q12[..., j + 4] >> 4) | ((q12[..., j] >> 6) << 4) for j in range(4, 8)],
        -1,
    )
    sc = sc.reshape(nrb * 32, ncb * 8).astype(np.float32)
    mn = mn.reshape(nrb * 32, ncb * 8).astype(np.float32)
    qs = b[..., 16:].reshape(nrb, 32, ncb, 4, 32)
    q = np.stack([qs & 15, qs >> 4], 4).reshape(nrb * 32, ncb * 256).astype(np.float32)
    d = b[..., 0:2].copy().view(np.float16).astype(np.float32).reshape(nrb * 32, ncb)
    dmin = b[..., 2:4].copy().view(np.float16).astype(np.float32).reshape(nrb * 32, ncb)
    scale = bf16_values(bf16_bits(np.repeat(d, 8, 1) * sc)).numpy()
    mins = bf16_values(bf16_bits(-np.repeat(dmin, 8, 1) * mn)).numpy()
    wv = torch.from_numpy(q * np.repeat(scale, 32, 1) + np.repeat(mins, 32, 1))[
        :npc, :kp
    ]
    kt = kp // 64
    got = torch.zeros(npc, kp)
    for nt in range(npc // tn):
        for s in range(kt):
            got[nt * tn : (nt + 1) * tn, s * 64 : (s + 1) * 64] = tile_values(
                dst, (nt * kt + s) * tn * 72, 64, rows=tn
            )
    assert_bfp_close(got, wv, extra=2.0**-8)


def test_gguf_blocks_values():
    """`model.q4k_values` (what the GEMMs' weights are checked against) against llama.cpp's own dequantization,
    on random blocks laid out as `Weights.blocks` hands them out."""
    gq = pytest.importorskip("gguf.quants")
    from gguf import GGMLQuantizationType as QT

    g = rng(9)
    nrb, ncb = 3, 2
    rows = g.integers(0, 256, (nrb * 32, ncb, W.Q4K_ROW), dtype=np.uint8)
    dd = (g.standard_normal((nrb * 32, ncb, 2)) * 0.01).astype(np.float16)
    rows[..., :4] = dd.view(np.uint8)
    want = gq.dequantize(rows.reshape(nrb * 32, -1), QT.Q4_K)
    blocks = rows.reshape(nrb, 32, ncb, W.Q4K_ROW).transpose(0, 2, 1, 3)
    got = W.q4k_values(np.ascontiguousarray(blocks).reshape(nrb, ncb, W.Q4K_BYTES))
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("t", [128, 77])
@pytest.mark.parametrize("use_rope, nk", [(True, 2), (False, 1)])
def test_qkv_post_fa(t, use_rope, nk):
    g, mp, R, nb = rng(5), 256, 64, 16
    wq = 2 * NQ * DH + 2 * NKV * DH  # q | gate | k | v
    npan = -(-wq // PAN)
    qn, kn = (g.uniform(0.5, 1.5, DH).astype(np.float32) for _ in range(2))
    ang = g.uniform(0, 6.28, (t, DH // 2))
    cs, sn = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
    acc = f32(g, npan * mp * PAN) if nk == 1 else None
    srcs = [bf16_bits(f32(g, npan * mp * PAN)) for _ in range(nk)]
    qp = np.zeros(NQ * nb * 2 * GA, np.uint8)
    kvp = np.zeros(NKV * nb * 4 * GA, np.uint8)
    qg = np.zeros((t, wq), np.uint16)
    ko, vo = np.zeros((t, NKV * DH), np.uint16), np.zeros((t, NKV * DH), np.uint16)
    qscale = 0.1275
    H.qkv_post_fa(
        acc,
        srcs,
        mp,
        R,
        R,
        t,
        NQ,
        NKV,
        2 * NQ * DH,
        qn,
        kn,
        EPS,
        cs if use_rope else None,
        sn if use_rope else None,
        qscale,
        nb,
        qp,
        kvp,
        qg,
        ko,
        vo,
    )
    s = sum(bf16_values(x).numpy() for x in srcs) + (acc if acc is not None else 0)
    s = torch.from_numpy(
        panels(np.asarray(s, np.float32), mp, npan)[R : R + t, :wq].copy()
    )
    torch.testing.assert_close(bf16_values(qg), s.to(torch.bfloat16).float())
    sq = bf16_values(qg)
    q = rms(sq[:, : NQ * DH].view(t, NQ, DH), torch.from_numpy(qn))
    k = rms(
        sq[:, 2 * NQ * DH : 2 * NQ * DH + NKV * DH].view(t, NKV, DH),
        torch.from_numpy(kn),
    )
    v = sq[:, 2 * NQ * DH + NKV * DH :].view(t, NKV, DH)
    if use_rope:
        q, k = rope(q, torch.from_numpy(cs), torch.from_numpy(sn)), rope(
            k, torch.from_numpy(cs), torch.from_numpy(sn)
        )
    bf = dict(rtol=2.0**-7, atol=1e-6)
    torch.testing.assert_close(bf16_values(ko).view(t, NKV, DH), k, **bf)
    torch.testing.assert_close(bf16_values(vo).view(t, NKV, DH), v)
    # the attention's operands: q * qscale [nq][nb][64 x 128], K and V^T [nkv][nb][K | V^T]
    b0 = R // 64
    for h in range(NQ):
        got = torch.cat(
            [
                tile_values(qp, (h * nb + b0 + i) * 2 * GA, 128, q=True)
                for i in range(-(-t // 64))
            ]
        )[:t]
        assert_bfp_close(got, q[:, h] * qscale, extra=2.0**-7)
    for h in range(NKV):
        got = torch.cat(
            [
                tile_values(kvp, ((h * nb + b0 + i) * 2) * 2 * GA, 128)
                for i in range(-(-t // 64))
            ]
        )[:t]
        assert_bfp_close(got, k[:, h], extra=2.0**-7)
        vt = torch.cat(
            [
                tile_values(kvp, ((h * nb + b0 + i) * 2 + 1) * 2 * GA, 64, rows=128)
                for i in range(-(-t // 64))
            ],
            1,
        )
        # (V^T's groups of 8 share an exponent along the keys; the keys past t are zero)
        want = torch.zeros_like(vt)
        want[:, :t] = v[:, h].T
        assert_bfp_close(vt, want)


@pytest.mark.parametrize("t", [128, 77])
def test_fa_o_pack(t):
    g, R, nb = rng(6), 64, 16
    pa = g.integers(-128, 128, nb * NQ * 2 * GA, dtype=np.int8).view(np.uint8)
    pa.reshape(-1, 9)[:, 0] = g.integers(100, 140, pa.size // 9)
    gate = bf16_bits(f32(g, t, NQ * DH))
    dst = [np.zeros(256 * KP * 9 // 8, np.uint8) for _ in range(2)]
    H.fa_o_pack(pa, nb, NQ, 0, R, t, gate, 0, KP, dst)
    # pa [nb][nq][2][64 x 64 tiles]: rows R + r of head h
    o = torch.zeros(t, NQ * DH)
    for h in range(NQ):
        rows = [
            torch.cat(
                [tile_values(pa, ((b * NQ + h) * 2 + i) * GA, 64) for i in range(2)], 1
            )
            for b in range(R // 64, -(-(R + t) // 64))
        ]
        o[:, h * DH : (h + 1) * DH] = torch.cat(rows)[R % 64 : R % 64 + t]
    sig = torch.sigmoid(bf16_values(gate)).to(torch.bfloat16).float()
    want = (o * sig).to(torch.bfloat16).float()
    got = torch.cat([a_values(d, 256, KP) for d in dst], 1)[:t, : NQ * DH]
    assert_bfp_close(got, want, extra=2.0**-7)


def test_rms():
    g = rng(7)
    x = f32(g, 77, D)
    w = g.uniform(0.5, 1.5, D).astype(np.float32)
    for wv in (None, w):
        want = rms(torch.from_numpy(x), None if wv is None else torch.from_numpy(wv))
        torch.testing.assert_close(torch.from_numpy(H.rms(x, wv, EPS)), want)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
