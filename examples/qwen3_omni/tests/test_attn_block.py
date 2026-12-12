"""attn_block_decode: correctness, and it must never write outside the cache.

Reference: vLLM RMSNorm semantics (fp32 norm, bf16 result), interleaved MRoPE
(section [24, 20, 20], bf16 rotation), the current token's k/v used from
registers whether or not they are cached, dense fp32 attention.

Cases: normal slots (incl. segment boundaries and length-1 sequences),
PAD_SLOT_ID (-1) rows, a slot past the end of the cache, positions past the
rotary table, and the Talker's head layout (16 q / 2 kv). The whole cache
buffer plus a guard region on both sides is compared before and after.
Run this before serving any change to attn_block: an unguarded store at
slot -1 can hang the whole machine.
"""

import sys

import common  # noqa: F401  (puts the workload dir on sys.path)
import torch
from omni_igpu.attn_block import attn_block_decode
from omni_igpu.paged_attention import DecodeWorkspace

torch.manual_seed(0)
dev = "cuda"
HD, BS, EPS, SEC, MAXPOS = 128, 16, 1e-6, [24, 20, 20], 4096
cos_sin = torch.randn(MAXPOS, HD, device=dev).bfloat16()
GUARD = 64  # blocks of untouched memory before and after the cache view


def rope_ref(z, pos3):
    d = torch.arange(HD, device=dev)
    index = d % (HD // 2)
    axis = torch.where(
        (index % 3 == 1) & (index <= 3 * SEC[1]),
        1,
        torch.where((index % 3 == 2) & (index <= 3 * SEC[2]), 2, 0),
    )
    pos = pos3.clamp(0, MAXPOS - 1)[axis]
    cos = cos_sin[pos.T, index][:, None, :]
    sin = cos_sin[pos.T, HD // 2 + index][:, None, :]
    partner = z[..., (d + HD // 2) % HD]
    a, b = z * cos, partner * sin
    return torch.where(d < HD // 2, a - b, a + b)


def norm_ref(x, w):
    x = x.float()
    return (
        x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w.float()
    ).bfloat16()


def case(name, qh, kh, ctx, slot_override=None, pos_offset=0):
    n = len(ctx)
    gqa = qh // kh
    nblk = [-(-c // BS) for c in ctx]
    total = sum(nblk)
    big = torch.randn(total + 2 * GUARD, kh, BS, 2 * HD, device=dev).bfloat16()
    raw = big[GUARD : GUARD + total]
    kc, vc = raw.transpose(1, 2).split(HD, dim=-1)
    perm = torch.randperm(total, device=dev, dtype=torch.int32)
    bt = torch.zeros(n, max(nblk), dtype=torch.int32, device=dev)
    off = 0
    for i, b in enumerate(nblk):
        bt[i, :b] = perm[off : off + b]
        off += b
    seq = torch.tensor(ctx, dtype=torch.int32, device=dev)
    slot = torch.stack(
        [bt[i, (c - 1) // BS] * BS + (c - 1) % BS for i, c in enumerate(ctx)]
    ).long()
    if slot_override is not None:
        slot = torch.tensor(
            slot_override(slot.tolist(), total * BS), device=dev, dtype=torch.long
        )
    qkv = torch.randn(n, (qh + 2 * kh) * HD, device=dev).bfloat16()
    pos = torch.stack([seq - 1] * 3).long() + pos_offset
    qw = (1 + 0.1 * torch.randn(HD, device=dev)).bfloat16()
    kw = (1 + 0.1 * torch.randn(HD, device=dev)).bfloat16()
    before = big.clone()

    # reference: current token's k/v are used whether or not they get cached
    q, k, v = qkv.split([qh * HD, kh * HD, kh * HD], -1)
    q = rope_ref(norm_ref(q.view(n, qh, HD), qw), pos)
    k = rope_ref(norm_ref(k.view(n, kh, HD), kw), pos)
    v = v.view(n, kh, HD)
    ref = []
    for i, c in enumerate(ctx):
        blocks = bt[i, : -(-c // BS)].long()
        K = kc[blocks].reshape(-1, kh, HD)[:c].clone()
        V = vc[blocks].reshape(-1, kh, HD)[:c].clone()
        K[c - 1], V[c - 1] = k[i], v[i]
        K = K.float().repeat_interleave(gqa, 1)
        V = V.float().repeat_interleave(gqa, 1)
        s = torch.einsum("hd,thd->ht", q[i].float(), K) * HD**-0.5
        ref.append(torch.einsum("ht,thd->hd", s.softmax(-1), V))
    ref = torch.stack(ref).reshape(n, qh * HD)

    ws = DecodeWorkspace(8, qh, HD, 65536, 512, dev)
    out = torch.empty(n, qh * HD, device=dev, dtype=torch.bfloat16)
    attn_block_decode(
        qkv,
        qw,
        kw,
        EPS,
        cos_sin,
        pos,
        SEC,
        kc,
        vc,
        slot,
        bt,
        seq,
        qh,
        kh,
        HD**-0.5,
        ws,
        out,
        tile=16,
        num_warps=2,
    )
    torch.cuda.synchronize()

    expect = before.clone()
    e_raw = expect[GUARD : GUARD + total]
    ek, ev = e_raw.transpose(1, 2).split(HD, dim=-1)
    for i, s_ in enumerate(slot.tolist()):
        if 0 <= s_ < total * BS:
            ek[s_ // BS, s_ % BS] = k[i]
            ev[s_ // BS, s_ % BS] = v[i]
    guard_ok = torch.equal(big[:GUARD], before[:GUARD]) and torch.equal(
        big[GUARD + total :], before[GUARD + total :]
    )
    cache_ok = torch.equal(big, expect)
    err = (out.float() - ref).abs().max().item()
    return common.check(
        name,
        guard_ok and cache_ok and err < 0.05,
        f"guards intact {guard_ok}, cache as expected {cache_ok}, out max err {err:.4f}",
    )


ok = True
ok &= case("thinker, normal slots", 32, 4, [1, 2, 600, 1024, 1025])
ok &= case(
    "thinker, PAD_SLOT_ID rows", 32, 4, [5, 600, 1025], lambda s, m: [-1, s[1], -1]
)
ok &= case(
    "thinker, slot past cache end", 32, 4, [5, 600], lambda s, m: [m + 3, m + 10**6]
)
ok &= case("thinker, positions past rope table", 32, 4, [5, 600], pos_offset=MAXPOS)
ok &= case("talker layout 16q/2kv", 16, 2, [1, 300, 1200])
ok &= case("talker layout, PAD_SLOT_ID", 16, 2, [300, 1200], lambda s, m: [-1, -1])
sys.exit(0 if ok else 1)
