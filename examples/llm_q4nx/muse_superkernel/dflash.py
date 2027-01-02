# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Muse Glimmer 1.5 30B's speculative decode on the iGPU with Meta's DFlash-2 drafter (the GGUF that
llama.cpp runs, `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`), as llama.cpp's `draft-dflash2` drafts.

The drafter is five bidirectional, sliding-window layers that read the target's hidden rows. After the target
takes a token, its rows after five of its layers go, side by side, through `fc` and a norm, and each drafter
layer keeps their keys and values at the token's position (`inject`). To draft, the drafter takes the last
token and n mask tokens at the next positions, attends over the kept rows and the block itself, and the
target's LM head scores every masked position; a selector walks the top candidates, scoring each against the
token before it (`draft`). Each sublayer's input and output pass through a two-tap convolution along the
block whose weights the layer computes from its input.

The target then takes the last token and the n drafts in one pass (`decode.Decode.verify`), keeps the drafts
up to the first its own choice differs from, and adds its own choice there: its argmax, or, sampling, its sample
at each position in turn (as llama.cpp's server verifies greedy drafts).

    python -m muse_superkernel.dflash check
    python -m muse_superkernel.dflash bench --drafts 3,4,6,7
"""

import sys
import time

import numpy as np
import torch

import gpu_kernels as gk

from . import model as W
from .decode import DEV

REPO = "meta-models/Muse-Glimmer-1.5-30B-GGUF"
REVISION = "916bf4e6737f6e99751310a7d4c569f21da516aa"
FILE = "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"


def _t(a):
    return torch.from_numpy(np.ascontiguousarray(a)).to(DEV)


def _shape(t):
    return tuple(int(v) for v in reversed(t.shape))  # outermost first


def _bf16(t):
    """A GGUF BF16 tensor as a torch bf16 tensor, outermost dimension first."""
    a = np.ascontiguousarray(t.data).view(np.int16).reshape(_shape(t))
    return _t(a).view(torch.bfloat16)


def _f32(t):
    return _t(np.asarray(t.data, np.float32).reshape(_shape(t)))


def _q4k(t):
    """A GGUF Q4_K matrix as a Codec M weight on the iGPU."""
    N, K = _shape(t)
    rows = np.asarray(t.data).reshape(N, K // W.CB, W.Q4K_ROW)
    return gk.q4k_to_codec_m(_t(W.q4k_blocks(rows)), N, K)


def _meta(reader, key):
    return reader.fields[key].contents()


def _conv(h, dyn, base, group):
    """The drafter's two-tap convolution along the block: row t is (base[0] + dyn[t, 0]) * h[t] +
    (base[1] + dyn[t, 1]) * h[t - 1], `dyn` [M, 2, D / group] widened to every lane of its group.
    """
    w = base[None] + dyn.repeat_interleave(group, -1)  # [M, 2, D]
    out = w[:, 0] * h
    out[1:] += w[1:, 1] * h[:-1]
    return out


class Drafter:
    """The drafter on the iGPU beside `dec` (a decode.Decode, whose embedding table and LM head it shares).
    `taps`: the target layers whose output rows it reads, for `dec.verify(..., taps=drafter.taps)`.
    """

    def __init__(self, dec, path=None):
        if path is None:
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(REPO, FILE, revision=REVISION)
        from gguf import GGUFReader

        g = GGUFReader(path)

        def m(key):
            return _meta(g, key)

        self.dec = dec
        self.n_layers = int(m("dflash.block_count"))
        self.nq = int(m("dflash.attention.head_count"))
        self.nkv = int(m("dflash.attention.head_count_kv"))
        self.dh = int(m("dflash.attention.key_length"))
        self.eps = float(m("dflash.attention.layer_norm_rms_epsilon"))
        self.window = int(m("dflash.attention.sliding_window"))
        self.group = int(m("dflash.conv_group_size"))
        self.top_k = int(m("dflash.selector_top_k"))
        self.mask = int(m("tokenizer.ggml.mask_token_id"))
        if float(m("dflash.rope.freq_base")) != W.THETA or self.dh != W.DH:
            raise ValueError("the drafter's RoPE is not the target's")
        # the GGUF numbers the layers' inputs: the target's rows after layer i - 1
        self.taps = tuple(dec.layers.index(i - 1) for i in m("dflash.target_layers"))
        T = {t.name: t for t in g.tensors}

        def q4(n):
            return _q4k(T[n])

        def vec(n):
            return _f32(T[n])

        self.fc = q4("fc.weight")
        self.fc_norm = vec("enc.output_norm.weight")
        self.norm = vec("output_norm.weight")
        self.sel_hidden = _bf16(T["selector_hidden.weight"])  # [rank, D]
        self.pred = _bf16(T["selector_predecessor.weight"])  # [VOCAB, rank]
        self.succ = _bf16(T["selector_successor.weight"])
        self.p = []
        dq, dk = self.nq * self.dh, self.nkv * self.dh
        for i in range(self.n_layers):
            b = f"blk.{i}."
            qkv = [q4(b + f"attn_{n}.weight") for n in ("q", "k", "v")]
            gu = [q4(b + f"ffn_{n}.weight") for n in ("gate", "up")]
            qkv = gk.Q4NXWeight(torch.cat([w.data for w in qkv]), dq + 2 * dk, W.D, "m")
            # the k | v rows of q | k | v, for the injected rows
            off = dq // 32 * (W.D // W.CB) * gk.Q4KM_CHUNK_BYTES
            self.p.append(
                dict(
                    qkv=qkv,
                    kv=gk.Q4NXWeight(qkv.data[off:], 2 * dk, W.D, "m"),
                    o=q4(b + "attn_output.weight"),
                    gu=gk.Q4NXWeight(
                        torch.cat([w.data for w in gu]), 2 * W.I, W.D, "m"
                    ),
                    down=q4(b + "ffn_down.weight"),
                    n_attn=vec(b + "attn_norm.weight"),
                    n_ffn=vec(b + "ffn_norm.weight"),
                    qn=vec(b + "attn_q_norm.weight"),
                    kn=vec(b + "attn_k_norm.weight"),
                    attn_base=vec(b + "attn_conv_base"),  # [side, tap, D]
                    attn_proj=_bf16(
                        T[b + "attn_conv_proj.weight"]
                    ),  # [2 * 2 * groups, D]
                    ffn_base=vec(b + "ffn_conv_base"),
                    ffn_proj=_bf16(T[b + "ffn_conv_proj.weight"]),
                )
            )
        n = dec.max_len
        # the kept rows' keys and values, every layer's [n, nkv * dh], as the attention reads them
        self.k = torch.zeros(self.n_layers, n, dk, dtype=torch.float16, device=DEV)
        self.v = torch.zeros_like(self.k)

    def _qkv(self, h, p, pos, w):
        """q, k, v of rows h [M, D] at positions [pos, pos + M) through `w` (q | k | v or k | v): the head
        norms and RoPE, k and v written to the layer's kept rows."""
        M = h.shape[0]
        y = (
            gk.gemv_rows_q4nx(h, w)
            if M <= gk.gemv_rows_max(DEV)
            else gk.gemm_w4a8(h, w)
        )
        if w is p["kv"]:
            y = torch.cat([torch.zeros(M, self.nq * self.dh, device=DEV), y], 1)
        return gk.qkv_post_gqa(
            y,
            self.dec.lut[pos : pos + M],
            self.nq,
            self.nkv,
            self.dh,
            eps=self.eps,
            q_norm=p["qn"],
            k_norm=p["kn"],
            dense_kv=True,
        )

    def inject(self, rows, pos):
        """The target's rows `rows` [M, len(taps) * D] (`Decode.verify`'s second output) for the tokens at
        positions [pos, pos + M): each layer keeps their keys and values."""
        M = rows.shape[0]
        y = (
            gk.gemv_rows_q4nx(rows, self.fc)
            if M <= gk.gemv_rows_max(DEV)
            else gk.gemm_w4a8(rows, self.fc)
        )
        c = gk.rmsnorm(y, self.fc_norm, self.eps)
        for i, p in enumerate(self.p):
            _, k, v = self._qkv(c, p, pos, p["kv"])
            self.k[i, pos : pos + M] = k
            self.v[i, pos : pos + M] = v

    def logits(self, anchor, pos, n):
        """The drafter's pass over the block [anchor, n masks] at positions [pos, pos + n]: the LM head's
        products [n, VOCAB] at the masked positions, and their hidden rows [n, D]."""
        dec, M = self.dec, n + 1
        ids = [anchor] + [self.mask] * n
        x = _t(dec.w.embed(ids))
        for i, p in enumerate(self.p):
            h = gk.rmsnorm(x, p["n_attn"], self.eps)
            dyn = (h.bfloat16() @ p["attn_proj"].T).float().view(M, 2, 2, -1)
            h = _conv(h, dyn[:, 0], p["attn_base"][0], self.group)
            q, k, v = self._qkv(h, p, pos, p["qkv"])
            # the block's own keys and values sit where its rows will be kept: `inject` overwrites them
            self.k[i, pos : pos + M] = k
            self.v[i, pos : pos + M] = v
            a = gk.attn_prefill_fa(
                q.half(),
                self.k[i, : pos + M],
                self.v[i, : pos + M],
                self.nq,
                self.dh,
                window=self.window,
                n_kv=self.nkv,
                causal=False,
            )
            y = _conv(
                gk.gemv_rows_q4nx(a, p["o"]), dyn[:, 1], p["attn_base"][1], self.group
            )
            x = x + y
            h = gk.rmsnorm(x, p["n_ffn"], self.eps)
            dyn = (h.bfloat16() @ p["ffn_proj"].T).float().view(M, 2, 2, -1)
            h = _conv(h, dyn[:, 0], p["ffn_base"][0], self.group)
            g = gk.gemv_rows_q4nx(h, p["gu"])
            y = gk.gemv_rows_q4nx(g, p["down"], glu_in=True, act="silu")
            x = x + _conv(y, dyn[:, 1], p["ffn_base"][1], self.group)
        h = gk.rmsnorm(x[1:], self.norm, self.eps)
        return gk.gemv_rows_q4nx(h, dec.head.w), h

    def draft(self, anchor, pos, n):
        """n tokens drafted after `anchor`, the token at `pos`: at each masked position the head's top_k
        candidates, scored by their logit and a low-rank term in the token before, walked greedily.
        """
        z, h = self.logits(anchor, pos, n)
        unary, cand = torch.topk(z, self.top_k, -1, sorted=False)  # [n, k]
        gate = (h.bfloat16() @ self.sel_hidden.T).float()  # [n, rank]
        prev = torch.cat(
            [cand.new_full((1, self.top_k), anchor), cand[:-1]]
        )  # each position's predecessors
        P = self.pred[prev].float() * gate[:, None, :]  # [n, k, rank]
        S = self.succ[cand].float()  # [n, k, rank]
        lattice = (P @ S.transpose(1, 2) + unary[:, None, :]).cpu()  # [n, prev, cand]
        cand = cand.cpu()
        out, k = [], 0
        for i in range(n):
            k = int(lattice[i, k].argmax())
            out.append(int(cand[i, k]))
        return out


class Speculative:
    """Speculative decode with the drafter's greedy drafts, as llama.cpp's server verifies them: the target
    samples each position in turn and keeps the draft while its own token is the draft's, then adds its own
    (greedy when `sampling` is None or at temperature 0). The tokens are the target's own samples, so the output
    is distributed as plain sampling's."""

    def __init__(self, dec, drafter, prefill, sampling=None, seed=None):
        from .chat import sample

        self.dec, self.d, self.pf = dec, drafter, prefill
        self.sampling = sampling or dict(temperature=0, top_p=1.0, top_k=0)
        self.gen = None
        if seed is not None:
            self.gen = torch.Generator(device=DEV)
            self.gen.manual_seed(int(seed))
        self._sample = sample

    def sample(self, logits):
        return self._sample(logits, gen=self.gen, **self.sampling)

    def start(self, ids):
        """Prefill the prompt `ids`; returns the first token."""
        self.pf.taps = self.d.taps
        try:
            self.pf.prefill(ids)
        finally:
            self.pf.taps = ()
        rows = self.pf.tapped
        self.d.inject(rows, len(ids) - rows.shape[0])
        self.pos = len(ids)
        return self.sample(self.dec.head.normed(self.pf.normed[-1:]).reshape(-1))

    def generate(self, ids, max_tokens, n, stop=()):
        """Yields (tokens, accepted) per pass: the tokens it produced and how many drafts were kept. At most
        `max_tokens` tokens; a pass drafts no more than the token budget and the cache have room for, and the
        decode stops when the cache is full."""
        if max_tokens <= 0:
            return
        t = self.start(ids)
        yield [t], 0
        done, cap = 1, self.dec.max_len
        while done < max_tokens and t not in stop and self.pos < cap:
            # a pass writes rows [pos, pos + k] and yields up to k + 1 tokens
            k = min(n, max_tokens - done - 1, cap - self.pos - 1)
            drafts = self.d.draft(t, self.pos, k) if k else []
            logits, rows = self.dec.verify([t] + drafts, self.pos, self.d.taps)
            out = []
            for i in range(k + 1):
                out.append(self.sample(logits[i]))
                if i == k or out[-1] != drafts[i] or out[-1] in stop:
                    break
            a = len(out) - 1
            self.d.inject(rows[: a + 1], self.pos)
            self.pos += a + 1
            t = out[-1]
            done += len(out)
            yield out, a


def main():
    """check: the verification pass against decode steps, and the greedy speculative tokens against plain greedy
    decoding. bench: iamsupersocks/strix-halo-llm-bench's DFlash-2 sweep (scripts/sweep_muse_dflash.py: its two
    prompts, 500 tokens sampled at temperature 0.6, top_p 0.95, top_k 64, reasoning low), plain and at each
    --drafts, three runs a prompt: tokens/s after the first token, drafts made and kept.
    """
    import argparse

    from . import decode as D
    from .chat import ChatFormat
    from .igpu_prefill import IgpuPrefill

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "bench"])
    ap.add_argument("--tokens", type=int, default=128, help="check: tokens to compare")
    ap.add_argument("--drafts", default="3", help="drafts a pass; bench: a list")
    args = ap.parse_args()
    w = W.Weights()
    fmt = ChatFormat(w.file)
    dec = D.Decode(w, D.KVCache(W.N_LAYERS, 8192))
    pf = IgpuPrefill(dec)
    dr = Drafter(dec)

    def render(text):
        return fmt.render([{"role": "user", "content": text}], None, "low")

    def plain(ids, n, sampling=None, seed=None):
        """Tokens after `ids` (greedy, else sampled), and the seconds after the first."""
        sp = Speculative(dec, dr, pf, sampling, seed)
        pf.prefill(ids)
        t = sp.sample(dec.head.normed(pf.normed[-1:]).reshape(-1))
        out, t0 = [t], time.perf_counter()
        for i in range(n - 1):
            if t in fmt.stop:
                break
            t = sp.sample(dec.step(t, len(ids) + i))
            out.append(t)
        return out, time.perf_counter() - t0

    if args.cmd == "check":
        ok = True
        ids = render(
            "Write a Python function that parses an ISO 8601 date string into a datetime object "
            "without using any library, with tests."
        )
        toks = plain(ids, 6)[0][:5]
        # verification: five tokens in one pass against five decode steps on the same cache
        pf.prefill(ids)
        pos = len(ids)
        ref = torch.stack([dec.step(t, pos + i) for i, t in enumerate(toks)])
        got, rows = dec.verify(toks, pos, dr.taps)
        cos = torch.nn.functional.cosine_similarity(got, ref, dim=1).min().item()
        same = bool((got.argmax(-1) == ref.argmax(-1)).all())
        print(f"verify 5 rows vs 5 steps: min logits cos {cos:.5f}, argmax same {same}")
        ok &= cos > 0.999 and same and rows.shape == (5, len(dr.taps) * W.D)
        want = plain(ids, args.tokens)[0]
        got = []
        sp = Speculative(dec, dr, pf)
        for out, _ in sp.generate(
            ids, args.tokens, int(args.drafts.split(",")[0]), fmt.stop
        ):
            got += out
        n = next(
            (i for i, (a, b) in enumerate(zip(got, want)) if a != b),
            min(len(got), len(want)),
        )
        print(
            f"speculative vs greedy: first {n} of {len(want)} tokens the same ({len(got)} speculative)"
        )
        ok &= got == want
        print("PASS!" if ok else "failed.")
        return 0 if ok else 1

    prompts = {
        "code": "Write a clean Python function implementing a thread-safe LRU cache with TTL expiration using "
        "only the standard library, plus 3 short unit tests.",
        "fr": "Explique clairement en français (environ 250 mots) pourquoi une pompe à chaleur air-eau perd du "
        "rendement quand la température extérieure descend sous zéro.",
    }
    sampling = dict(temperature=0.6, top_p=0.95, top_k=64)
    tokens = 500
    plain(render(prompts["code"]), 8)  # warm up
    for n in [0] + [int(v) for v in args.drafts.split(",")]:
        for name, text in prompts.items():
            ids = render(text)
            for rep in range(3):
                seed = 1000 * rep + n
                if n == 0:
                    got, ts = plain(ids, tokens, sampling, seed)
                    made = kept = 0
                else:
                    sp = Speculative(dec, dr, pf, sampling, seed)
                    got, made, kept = [], 0, 0
                    for out, a in sp.generate(ids, tokens, n, fmt.stop):
                        if not got:
                            t0 = time.perf_counter()  # after the prefill's token
                        else:
                            made += n
                            kept += a
                        got += out
                    ts = time.perf_counter() - t0
                print(
                    f"[bench] drafts {n} {name} run {rep}: {len(got)} tokens, {(len(got) - 1) / ts:.2f} tokens/s, "
                    f"drafts {made} kept {kept}",
                    flush=True,
                )
    return 0


if __name__ == "__main__":
    sys.exit(main())
