# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Muse Glimmer's iGPU decode pieces (`muse_superkernel.decode`) against PyTorch: the KV cache the host and the
iGPU share (rows the host writes are the ones the iGPU's attention reads, and the reverse), the output gate, and
one attention layer's path through the cache, at the model's head geometry. Needs an iGPU; no NPU, no weights.

    pytest test_muse_superkernel_decode.py
"""

import sys

import numpy as np
import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("no iGPU", allow_module_level=True)

import gpu_kernels as gk  # noqa: E402
from muse_superkernel import decode as D  # noqa: E402
from muse_superkernel import model as W  # noqa: E402

DQ, DK = D.DQ, D.DK


def bf16_bits(x):
    return (
        torch.as_tensor(x).to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
    )


def test_kv_cache_host_and_igpu_share_rows():
    kv = D.KVCache(3, 64)
    g = torch.Generator().manual_seed(0)
    k, v = torch.randn(5, DK, generator=g), torch.randn(5, DK, generator=g)
    kh, vh = kv.host(1)
    kh[10:15], vh[10:15] = bf16_bits(k), bf16_bits(
        v
    )  # as the prefill's host steps write them
    layer = kv.layer(1)
    kr = layer[kv.geom.region_offset(0, 0) :][: 64 * DK].view(64, DK)
    vr = layer[kv.geom.region_offset(1, 0) :][: 64 * DK].view(64, DK)
    torch.testing.assert_close(kr[10:15].float().cpu(), k.to(torch.bfloat16).float())
    torch.testing.assert_close(vr[10:15].float().cpu(), v.to(torch.bfloat16).float())
    # and what the iGPU appends, the host reads
    q = torch.randn(1, DQ + 2 * DK, device=D.DEV)
    ident = torch.cat([torch.ones(W.DH // 2), torch.zeros(W.DH // 2)]).view(1, -1)
    gk.qkv_post_gqa(q, ident.to(D.DEV), W.NQ, W.NKV, W.DH, kv=(layer, 20, kv.geom))
    torch.cuda.synchronize()
    want_v = q[0, DQ + DK :].to(torch.bfloat16).cpu()
    got_v = torch.from_numpy(vh[20].view(np.int16).copy()).view(torch.bfloat16)
    assert torch.equal(got_v, want_v)


@pytest.mark.parametrize("S", [40, 2100])
def test_gated_attention(S):
    """The output gate taken where the attention stores (one split and several): the ungated result times
    sigmoid(gate), the gate a strided slice of the projection's row as `Decode.step` passes it.
    """
    kv = D.KVCache(1, S + 8)
    kv.gpu.normal_()
    q = torch.randn(1, DQ, device=D.DEV)
    y = torch.randn(1, 2 * DQ + 2 * DK, device=D.DEV)
    gate = y[:, DQ + 2 * DK :]
    plain = gk.attn_decode_gqa(q, kv.layer(0), kv.geom, W.NQ, W.NKV, W.DH, S)
    got = gk.attn_decode_gqa(q, kv.layer(0), kv.geom, W.NQ, W.NKV, W.DH, S, gate=gate)
    torch.testing.assert_close(got, plain * torch.sigmoid(gate))


@pytest.mark.parametrize("full", [False, True])
def test_attention_through_the_cache(full):
    """Rows 0..S-1 of a layer written from the host, then the token at S appended and attended on the iGPU, as
    `Decode.step` does: against PyTorch's attention (GQA, sliding window on a sliding layer).
    """
    S, n = 2100, 2200
    kv = D.KVCache(1, n)
    g = torch.Generator().manual_seed(1)
    k, v = torch.randn(S, DK, generator=g), torch.randn(S, DK, generator=g)
    kh, vh = kv.host(0)
    kh[:S], vh[:S] = bf16_bits(k), bf16_bits(v)
    qkv = torch.randn(1, DQ + 2 * DK, generator=g)
    qn, kn = torch.rand(W.DH, generator=g) + 0.5, torch.rand(W.DH, generator=g) + 0.5
    lut = D._rope_lut(n)[S : S + 1]
    ident = torch.cat([torch.ones(W.DH // 2), torch.zeros(W.DH // 2)]).view(1, -1)
    row = ident if full else lut.cpu()
    q = gk.qkv_post_gqa(
        qkv.to(D.DEV),
        row.to(D.DEV),
        W.NQ,
        W.NKV,
        W.DH,
        eps=W.EPS,
        q_norm=qn.to(D.DEV),
        k_norm=kn.to(D.DEV),
        kv=(kv.layer(0), S, kv.geom),
    )
    lo = 0 if full else S + 1 - W.WINDOW
    got = gk.attn_decode_gqa(q, kv.layer(0), kv.geom, W.NQ, W.NKV, W.DH, S + 1, lo=lo)

    def norm(x, w):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + W.EPS) * w

    def rope(x):
        c, s = row[0, :64], row[0, 64:]
        x1, x2 = x[..., :64], x[..., 64:]
        return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], -1)

    qr = rope(norm(qkv[0, :DQ].view(W.NQ, W.DH), qn))
    kr = rope(norm(qkv[0, DQ : DQ + DK].view(W.NKV, W.DH), kn))
    keys = (
        torch.cat([k.view(S, W.NKV, W.DH), kr.view(1, W.NKV, W.DH)])
        .to(torch.bfloat16)
        .float()
    )
    vals = torch.cat([v.view(S, W.NKV, W.DH), qkv[0, DQ + DK :].view(1, W.NKV, W.DH)])
    vals = vals.to(torch.bfloat16).float()
    keys, vals = keys[lo:].repeat_interleave(W.NQ // W.NKV, 1), vals[
        lo:
    ].repeat_interleave(W.NQ // W.NKV, 1)
    p = torch.einsum("hd,khd->hk", qr, keys).mul(W.DH**-0.5).softmax(-1)
    want = torch.einsum("hk,khd->hd", p, vals).reshape(1, -1)
    torch.testing.assert_close(got.cpu().view(1, -1), want, rtol=2e-3, atol=2e-3)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
