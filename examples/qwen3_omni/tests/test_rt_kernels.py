"""omni_rt kernels vs PyTorch on random data (checkpoint packing, Thinker shapes)."""

import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from omni_rt import kernels as K
from omni_rt.moe import MoE
from omni_rt.weights import _pad

dev = "cuda"
torch.manual_seed(0)


def check(name, got, ref, tol):
    err = ((got.float() - ref.float()).norm() / ref.float().norm()).item()
    print(f"{'PASS' if err <= tol else 'FAIL'}  {name}  rel L2 {err:.2e}")
    assert err <= tol, name


def rand_w4(n, k, e=None):
    shape = (n, k) if e is None else (e, n, k)
    q = torch.randint(-8, 8, shape, device=dev)  # rows padded as the loader does
    nib = (q + 8).to(torch.int32).view(*shape[:-1], k // 8, 8)
    packed = torch.zeros(*shape[:-1], k // 8, dtype=torch.int32, device=dev)
    for i in range(8):
        packed |= nib[..., i] << (4 * i)
    scales = (torch.rand(*shape[:-1], k // 32, device=dev) * 0.02 + 0.002).half()
    w = q.float() * scales.float().repeat_interleave(32, -1)
    return (_pad(packed, 8), _pad(scales, 8)), w


def test_w4_linear():
    for n, k in [(5120, 2048), (2048, 4096)]:
        wq, w = rand_w4(n, k)
        for m in (1, 6, 300):
            x = torch.randn(m, k, device=dev).bfloat16()
            check(
                f"w4_linear {m}x{k}->{n}",
                K.w4_linear(x, wq).float(),
                x.float() @ w.T,
                1e-2,
            )


def test_linear():
    w = (torch.randn(152064, 2048, device=dev) * 0.02).bfloat16()
    x = torch.randn(3, 2048, device=dev).bfloat16()
    ref = x.float() @ w.float().T
    got = K.linear(x, w, out_dtype=torch.float32)
    check("lm_head", got, ref, 1e-2)
    ids = K.argmax(got, torch.empty(3, dtype=torch.int32, device=dev))
    assert torch.equal(ids.long(), got.argmax(1)), "argmax"
    g = (torch.randn(128, 2048, device=dev) * 0.02).half()
    x = torch.randn(40, 2048, device=dev).bfloat16()
    check(
        "router linear",
        K.linear(x, g, out_dtype=torch.float32),
        x.float() @ g.float().T,
        1e-2,
    )


def test_norm_embed():
    h = torch.randn(7, 2048, device=dev)
    d = torch.randn(7, 2048, device=dev).bfloat16()
    w = torch.rand(2048, device=dev)
    out = torch.empty(7, 2048, dtype=torch.bfloat16, device=dev)
    ref_h = h + d.float()
    ref = ref_h * torch.rsqrt(ref_h.pow(2).mean(1, keepdim=True) + 1e-6) * w
    K.add_rmsnorm(h, d, w, 1e-6, out)
    check("add_rmsnorm", out.float(), ref, 1e-2)
    check("add_rmsnorm residual", h, ref_h, 1e-6)
    rows = torch.tensor([6, 2], dtype=torch.int32, device=dev)
    out2 = torch.empty(2, 2048, dtype=torch.bfloat16, device=dev)
    K.add_rmsnorm(h, None, w, 1e-6, out2, rows=rows)
    check("rmsnorm rows", out2.float(), ref[[6, 2]], 1e-2)
    table = torch.randn(1000, 2048, device=dev).half()
    ids = torch.tensor([3, 999, 0], dtype=torch.int32, device=dev)
    e = K.embed(ids, table, torch.empty(3, 2048, device=dev))
    assert torch.equal(e, table[ids.long()].float()), "embed"


def rope_ref(x, pos, cs, hd):
    cos, sin = cs[pos, : hd // 2].float(), cs[pos, hd // 2 :].float()
    cos = torch.cat([cos, cos], -1)[:, None]
    sin = torch.cat([sin, sin], -1)[:, None]
    rot = torch.cat([-x[..., hd // 2 :], x[..., : hd // 2]], -1)
    return x * cos + rot * sin


def test_qk_prep():
    QH, KH, HD, BS, NB = 32, 4, 128, 16, 64
    T = 37
    qkv = torch.randn(T, (QH + 2 * KH) * HD, device=dev).bfloat16()
    qn, kn = torch.rand(HD, device=dev) + 0.5, torch.rand(HD, device=dev) + 0.5
    cs = K.rope_table(HD, 1e6, 4096, dev)
    p = torch.arange(100, 100 + T, device=dev, dtype=torch.int32)
    pos = torch.stack([p, p, p])
    # guard blocks on both sides of the cache proper
    kraw = torch.zeros(NB + 2, BS, KH, HD, dtype=torch.bfloat16, device=dev)
    vraw = torch.zeros_like(kraw)
    kc, vc = kraw[1:-1], vraw[1:-1]
    slots = torch.randperm(NB * BS, device=dev)[:T].int()
    slots[3] = -1
    slots[5] = NB * BS  # out of range: must be refused
    q = torch.empty(T, QH * HD, dtype=torch.bfloat16, device=dev)
    K.qk_prep(qkv, qn, kn, 1e-6, cs, pos, slots, q, kc, vc, QH, KH, [24, 20, 20])
    x = qkv.float().view(T, QH + 2 * KH, HD)

    def norm(t, w):
        return (
            (t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + 1e-6) * w)
            .bfloat16()
            .float()
        )

    qr = rope_ref(norm(x[:, :QH], qn), p.long(), cs, HD)
    kr = rope_ref(norm(x[:, QH : QH + KH], kn), p.long(), cs, HD)
    check("qk_prep q", q.float().view(T, QH, HD), qr, 1e-2)
    ok = (slots >= 0) & (slots < NB * BS)
    sl = slots[ok].long()
    check("qk_prep k", kc.reshape(-1, KH, HD)[sl].float(), kr[ok], 1e-2)
    assert torch.equal(vc.reshape(-1, KH, HD)[sl], qkv.view(T, -1, HD)[ok, QH + KH :])
    assert kraw[0].abs().sum() == 0 and kraw[-1].abs().sum() == 0, "guard k"
    assert vraw[0].abs().sum() == 0 and vraw[-1].abs().sum() == 0, "guard v"
    written = torch.zeros(NB * BS, dtype=torch.bool, device=dev)
    written[sl] = True
    assert kc.reshape(-1, KH, HD)[~written].abs().sum() == 0, "stray k writes"
    print("ok qk_prep guards")


def moe_ref(x, gate, w13, w2, topk, inter):
    logits = x.float() @ gate.float().T
    p = logits.softmax(-1)
    wts, ids = p.topk(topk, -1)
    wts = wts / wts.sum(-1, keepdim=True)
    out = torch.zeros(x.shape[0], x.shape[1], device=dev)
    for t in range(x.shape[0]):
        for j in range(topk):
            e = ids[t, j]
            gu = (x[t].float() @ w13[e].T).bfloat16().float()
            a = (torch.nn.functional.silu(gu[:inter]) * gu[inter:]).bfloat16().float()
            out[t] += wts[t, j] * (a @ w2[e].T).bfloat16().float()
    return out


def test_moe():
    E, H, I, TOPK = 128, 2048, 768, 8
    w13q, w13 = rand_w4(2 * I, H, E)
    w2q, w2 = rand_w4(H, I, E)
    gate = (torch.randn(E, H, device=dev) * 0.05).half()
    moe = MoE(E, TOPK, H, I, True, 300, dev)
    for n in (1, 6, 40, 300):
        x = torch.randn(n, H, device=dev).bfloat16()
        out = torch.empty(n, H, dtype=torch.bfloat16, device=dev)
        moe(x, gate, w13q, w2q, out)
        check(f"moe n={n}", out.float(), moe_ref(x, gate, w13, w2, TOPK, I), 2e-2)


def test_quant_w4():
    """RTN int4 group 32: per-weight error at most half a step (scale = absmax / 7.5;
    the absmax element clamps from 7.5 to 7, plus fp16 rounding of the scale)."""
    n, k = 512, 2048
    w = (torch.randn(n, k, device=dev) * 0.02).bfloat16()
    p, sc = K.quant_w4(w)
    j = torch.arange(8, device=dev, dtype=torch.int32) * 4
    q = ((p[..., None] >> j) & 0xF).float().reshape(n, k) - 8
    step = sc.float().repeat_interleave(32, 1)
    err = ((q * step - w.float()).abs() / step).max().item()
    print(f"{'PASS' if err <= 0.51 else 'FAIL'}  quant_w4 max error {err:.3f} steps")
    assert err <= 0.51
    x = torch.randn(3, k, device=dev).bfloat16()
    check(
        "quant_w4 + w4_linear vs bf16",
        K.w4_linear(x, (p, sc)).float(),
        x.float() @ w.float().T,
        0.12,
    )


def test_moe_bf16():
    """Talker shape: bf16 experts, top-6, H 1024, I 384."""
    E, H, I, TOPK = 128, 1024, 384, 6
    w13 = (torch.randn(E, 2 * I, H, device=dev) * 0.03).bfloat16()
    w2 = (torch.randn(E, H, I, device=dev) * 0.03).bfloat16()
    gate = (torch.randn(E, H, device=dev) * 0.05).bfloat16()
    moe = MoE(E, TOPK, H, I, True, 300, dev)
    for n in (1, 3, 200):
        x = torch.randn(n, H, device=dev).bfloat16()
        out = torch.empty(n, H, dtype=torch.bfloat16, device=dev)
        moe(x, gate, w13, w2, out)
        ref = moe_ref(x, gate, w13.float(), w2.float(), TOPK, I)
        check(f"moe bf16 top6 n={n}", out.float(), ref, 2e-2)


if __name__ == "__main__":
    test_norm_embed()
    test_w4_linear()
    test_linear()
    test_qk_prep()
    test_moe()
    test_moe_bf16()
    test_quant_w4()
