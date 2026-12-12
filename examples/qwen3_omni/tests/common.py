"""Shared test/bench helpers: vLLM's paged cache layouts and a dense reference.

Shapes default to Qwen3-Omni's Thinker: 32 query heads, 4 kv heads, head_dim
128, block_size 16.
"""

import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

dev = "cuda"
NQ, NKV, HD, BS = 32, 4, 128, 16
GQA = NQ // NKV
SCALE = HD**-0.5


def block_tables(seq_lens, bs=BS):
    """Randomly scattered blocks per sequence -> (block_table, num_blocks)."""
    nblk = [-(-c // bs) for c in seq_lens]
    total = sum(nblk)
    perm = torch.randperm(total, device=dev, dtype=torch.int32)
    bt = torch.zeros(len(seq_lens), max(nblk), dtype=torch.int32, device=dev)
    off = 0
    for i, n in enumerate(nblk):
        bt[i, :n] = perm[off : off + n]
        off += n
    return bt, total


def bf16_cache(num_blocks, nkv=NKV):
    """vLLM's bf16 cache (blocks, nkv, bs, 2*hd) and the K/V views the backend uses."""
    raw = torch.randn(num_blocks, nkv, BS, 2 * HD, device=dev).bfloat16()
    k, v = raw.transpose(1, 2).split(HD, dim=-1)
    return raw, k, v


def int8_cache(num_blocks, nkv=NKV):
    """vLLM's int8_per_token_head cache (blocks, nkv, bs, 2*(hd+4)), fp32 scale
    inline after each slot's hd values; returns raw, k, k_scale, v, v_scale views."""
    raw = torch.randint(
        -127, 128, (num_blocks, nkv, BS, 2 * (HD + 4)), dtype=torch.int8, device=dev
    )
    k, v = raw.transpose(1, 2).split(HD + 4, dim=-1)
    f32 = torch.tensor([], dtype=torch.float32, device=dev).set_(raw.untyped_storage())
    st = raw.stride()
    shape, stride = (num_blocks, BS, nkv), (st[0] // 4, st[2] // 4, st[1] // 4)
    ks = torch.as_strided(f32, shape, stride, HD // 4)
    vs = torch.as_strided(f32, shape, stride, (2 * HD + 4) // 4)
    ks.copy_(torch.rand_like(ks) * 0.02 + 0.005)
    vs.copy_(torch.rand_like(vs) * 0.02 + 0.005)
    return raw, k, ks, v, vs


def dequant(k, ks):
    return k[..., :HD].float() * ks[..., None]


def varlen(q_lens, seq_lens):
    cu = torch.tensor(
        [0] + list(torch.tensor(q_lens).cumsum(0)), dtype=torch.int32, device=dev
    )
    return cu, torch.tensor(seq_lens, dtype=torch.int32, device=dev)


def reference(q, kd, vd, bt, q_lens, seq_lens, gqa=GQA):
    """Dense causal attention in fp32; each sequence's queries are its last q_len positions."""
    out, q0 = [], 0
    nkv = kd.shape[2]
    for i, (ql, sl) in enumerate(zip(q_lens, seq_lens)):
        blocks = bt[i, : -(-sl // BS)].long()
        K = kd[blocks].reshape(-1, nkv, HD)[:sl].float().repeat_interleave(gqa, 1)
        V = vd[blocks].reshape(-1, nkv, HD)[:sl].float().repeat_interleave(gqa, 1)
        s = torch.einsum("qhd,thd->hqt", q[q0 : q0 + ql].float(), K) * SCALE
        pos = torch.arange(sl - ql, sl, device=dev)
        s = s.masked_fill(
            torch.arange(sl, device=dev)[None, None, :] > pos[None, :, None],
            float("-inf"),
        )
        out.append(torch.einsum("hqt,thd->qhd", s.softmax(-1), V))
        q0 += ql
    return torch.cat(out)


def timeit(fn, iters=20, warmup=3):
    """GPU time per call in ms (events). Back-to-back calls: if the host is slower
    than the kernels this measures the host, see bench/launch_overhead.py."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(True), torch.cuda.Event(True)
    a.record()
    for _ in range(iters):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / iters


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    return ok
