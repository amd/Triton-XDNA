"""Thinker end to end on the real checkpoint vs a dense PyTorch reference.

bf16 activations move the logits away from the fp32 reference (rel L2 below 0.1
is accepted), and the runtime's decode and prefill paths differ from each other
by as much. The reference dequantizes the same weights to fp32 and runs plain
causal attention, so it checks paging, kernels and wiring, not the packing
format; the generated text at the end is the check on that.

  python tests/test_thinker.py [--tokens 64]
"""

import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from omni_rt.engine import Engine, Sequence  # noqa: E402
from omni_rt.thinker import Thinker  # noqa: E402
from omni_rt.tokenizer import Tokenizer  # noqa: E402
from omni_rt.weights import Checkpoint  # noqa: E402

F = torch.nn.functional


def deq(w):
    packed, scales = w
    j = torch.arange(8, device=packed.device, dtype=torch.int32) * 4
    q = ((packed[..., None] >> j) & 0xF).float() - 8
    q = q.reshape(*packed.shape[:-1], -1)
    return q * scales.float().repeat_interleave(32, -1)


def rope(x, pos, cs, hd):
    cos, sin = cs[pos, : hd // 2].float(), cs[pos, hd // 2 :].float()
    cos = torch.cat([cos, cos], -1)[:, None]
    sin = torch.cat([sin, sin], -1)[:, None]
    return x * cos + torch.cat([-x[..., hd // 2 :], x[..., : hd // 2]], -1) * sin


def rms(x, w, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


@torch.no_grad()
def reference_logits(m, ids):
    """fp32 forward over the whole sequence; logits of every position."""
    T = len(ids)
    pos = torch.arange(T, device="cuda")
    h = m.embed_w[torch.tensor(ids, device="cuda")].float()
    QH, KH, HD = m.QH, m.KH, m.HD
    mask = torch.ones(T, T, device="cuda", dtype=torch.bool).tril()
    for lw in m.layers:
        x = rms(h, lw["ln1"], m.eps)
        qkv = (x @ deq(lw["qkv"]).T).view(T, QH + 2 * KH, HD)
        q = rope(rms(qkv[:, :QH], lw["qn"], m.eps), pos, m.cos_sin, HD)
        k = rope(rms(qkv[:, QH : QH + KH], lw["kn"], m.eps), pos, m.cos_sin, HD)
        v = qkv[:, QH + KH :]
        k = k.repeat_interleave(QH // KH, 1)
        v = v.repeat_interleave(QH // KH, 1)
        s = torch.einsum("qhd,khd->hqk", q, k) * m.scale
        a = torch.einsum("hqk,khd->qhd", s.masked_fill(~mask, -1e30).softmax(-1), v)
        h = h + a.reshape(T, -1) @ deq(lw["o"]).T
        x = rms(h, lw["ln2"], m.eps)
        p = (x @ lw["gate"].float().T).softmax(-1)
        wts, eids = p.topk(m.moe.topk, -1)
        wts = wts / wts.sum(-1, keepdim=True)
        y = torch.zeros_like(h)
        I = m.moe.I
        for e in eids.unique().tolist():
            t, j = (eids == e).nonzero(as_tuple=True)
            w13 = deq((lw["w13"][0][e], lw["w13"][1][e]))
            w2 = deq((lw["w2"][0][e], lw["w2"][1][e]))
            gu = x[t] @ w13.T
            y.index_add_(
                0, t, wts[t, j, None] * ((F.silu(gu[:, :I]) * gu[:, I:]) @ w2.T)
            )
        h = h + y
    return rms(h, m.norm_w, m.eps) @ m.head.float().T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL_PATH"))
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument(
        "--prompt", default="Give me a short introduction to large language models."
    )
    args = ap.parse_args()

    t0 = time.time()
    ckpt = Checkpoint(args.model)
    m = Thinker(ckpt, max_tokens=1024, max_seqs=8, max_seq_len=8192)
    tok = Tokenizer(args.model)
    torch.cuda.synchronize()
    print(
        f"loaded in {time.time() - t0:.0f} s, "
        f"{torch.cuda.memory_allocated() / 2**30:.1f} GiB"
    )
    cache = m.new_cache(512)
    eng = Engine(m, cache)

    ids = tok.chat(args.prompt)
    seq = Sequence(0)
    first = eng.prefill(seq, ids)
    ours = [m.logits[0].clone()]
    for _ in range(4):
        eng.decode([seq])
        ours.append(m.logits[0].clone())
    ref = reference_logits(m, seq.tokens + [seq.next_token])[len(ids) - 1 :]
    for i, o in enumerate(ours):
        r = ref[i]
        err = ((o - r).norm() / r.norm()).item()
        print(
            f"step {i}: rel L2 {err:.2e}  argmax ours {int(o.argmax())} ref {int(r.argmax())}"
        )
        assert err < 0.1 and int(o.argmax()) == int(r.argmax()), "logits mismatch"
    eng.release(seq)

    seq = Sequence(1)
    torch.cuda.synchronize()
    t0 = time.time()
    eng.prefill(seq, ids)
    torch.cuda.synchronize()
    t1 = time.time()
    out = [seq.next_token]
    for _ in range(args.tokens - 1):
        out += eng.decode([seq])
        if out[-1] in tok.stop_ids:
            break
    torch.cuda.synchronize()
    t2 = time.time()
    print(
        f"prefill {len(ids)} tok {1e3 * (t1 - t0):.0f} ms; "
        f"decode {len(out) - 1} tok {1e3 * (t2 - t1) / max(1, len(out) - 1):.1f} ms/tok"
    )
    print(repr(tok.decode(out)))


if __name__ == "__main__":
    main()
