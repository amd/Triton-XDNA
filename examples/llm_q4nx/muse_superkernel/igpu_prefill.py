# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Muse Glimmer 1.5 30B's prefill on the iGPU: every operator a Triton kernel of `gpu_kernels`, on the decode's
Codec M weights (`decode.Decode`), each layer's K and V rows written into the decode's cache as it goes.

A layer, over all the prompt's rows: the GEMMs (bf16 activations times the Q4_K weights decoded to bf16 a tile
at a time, `gemm_w4a8` on Codec M), SiLU(gate) * up in the gate | up GEMM's epilogue; the head norms, RoPE and
the cache append in one launch; the causal flash attention (`attn_prefill_fa`), windowed on a sliding layer; the
post-norms with the residual.

    python -m muse_superkernel.igpu_prefill check --prompt-len 300
    python -m muse_superkernel.igpu_prefill bench --lengths 1024,2048,4096
"""

import sys
import time

import numpy as np
import torch

import gpu_kernels as gk
from dense_kv_layout import K_REGION, V_REGION

from . import model as W
from .decode import DEV, DK, DQ


class IgpuPrefill:
    """prefill(ids, start) -> the hidden rows after the last layer of the tokens `ids` at positions [start,
    start + len(ids)), float32 on the iGPU, their K and V rows written into `dec`'s cache (`dec` a
    decode.Decode, whose weights it runs on), whose rows [0, start) already hold the earlier tokens'. `normed`
    then holds the rows through the final norm, which `dec.head.normed` takes. A prompt runs CHUNK rows at a
    time. With `taps` (indices into `dec.layers`), `tapped` then holds the last TAPPED rows after those layers,
    side by side, as `Decode.verify` gives them (a speculative decode's drafter reads them).
    """

    CHUNK = 4096
    #: the rows `tapped` keeps: the drafter's window
    TAPPED = 2048

    def __init__(self, dec):
        self.dec = dec
        self.taps, self.tapped = (), None

    def prefill(self, ids, start=0):
        dec = self.dec
        if start + len(ids) > dec.max_len:
            raise ValueError(
                f"rows {start}..{start + len(ids)} past the cache's {dec.max_len}"
            )
        self.tapped = None
        for c in range(0, len(ids), self.CHUNK):
            x = self._rows(ids[c : c + self.CHUNK], start + c)
        return x

    def _rows(self, ids, start):
        dec, n = self.dec, len(ids)
        end = start + n
        geom = dec.kv.geom
        x = torch.from_numpy(np.ascontiguousarray(dec.w.embed(ids))).to(DEV)
        x = gk.rmsnorm(x, None, W.EPS)
        h = gk.rmsnorm(x, dec.p[0]["n_in"], W.EPS)
        ident = dec.ident.view(1, -1).expand(n, -1)
        nl = len(dec.layers)
        kept = []
        for j, L in enumerate(dec.layers):
            p = dec.p[j]
            slab = dec.kv.layer(j)
            y = gk.gemm_w4a8(h, p["qkvg"])
            full = W.is_full(L)
            q, k, v = gk.qkv_post_gqa(
                y[:, : DQ + 2 * DK],
                ident if full else dec.lut[start:end],
                W.NQ,
                W.NKV,
                W.DH,
                eps=W.EPS,
                q_norm=p["qn"],
                k_norm=p["kn"],
                kv=(slab, start, geom),
                dense_kv=True,
            )
            if start:
                # the keys and values of every row so far, from the cache
                k, v = (
                    slab[o : o + geom.region_stride].view(-1, DK)[:end]
                    for o in (
                        geom.region_offset(K_REGION, 0),
                        geom.region_offset(V_REGION, 0),
                    )
                )
            a = gk.attn_prefill_fa(
                q, k, v, W.NQ, W.DH, window=None if full else W.WINDOW, n_kv=W.NKV
            )
            y = gk.gemm_w4a8(a * torch.sigmoid(y[:, DQ + 2 * DK :]), p["o"])
            x, h = gk.rmsnorm_residual(
                y, p["n_pa"], W.POST_EPS, x, next_norm=p["n_pf"], next_eps=W.EPS
            )
            d = gk.gemm_w4a8(gk.gemm_w4a8_glu_q8(h, p["gu"], act="silu"), p["down"])
            nxt = dec.p[j + 1]["n_in"] if j + 1 < nl else dec.head.norm
            x, h = gk.rmsnorm_residual(
                d, p["n_po"], W.POST_EPS, x, next_norm=nxt, next_eps=W.EPS
            )
            if j in self.taps:
                kept.append(x[-self.TAPPED :])
        if kept:
            rows = torch.cat(kept, 1)
            if self.tapped is not None:
                rows = torch.cat([self.tapped, rows])[-self.TAPPED :]
            self.tapped = rows
        self.normed = h
        return x

    def logits(self, ids, start=0):
        """The last token's logits [VOCAB] (float32, softcapped, on the iGPU)."""
        self.prefill(ids, start)
        return self.dec.head.normed(self.normed[-1:])


def main():
    """check: a prompt's prefill against the PyTorch reference (the last position's logits, by cosine and next
    token). bench: [bench] lines at --lengths, the prefill's wall time with the iGPU synchronized.
    """
    import argparse

    from . import decode as D

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "bench"])
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--prompt-len", type=int, default=0, help="repeat to N tokens")
    ap.add_argument("--layers", type=int, default=W.N_LAYERS)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--lengths", default="1024,2048,4096", help="bench: prompt lengths")
    args = ap.parse_args()
    w = W.Weights()
    base = w.tokenizer().encode(args.prompt).ids

    def prompt(n):
        return (base * (n // len(base) + 1))[:n]

    if args.cmd == "bench":
        lengths = [int(v) for v in args.lengths.split(",")]
        pf = IgpuPrefill(D.Decode(w, D.KVCache(W.N_LAYERS, max(lengths))))
        for n in lengths:
            ids = prompt(n)
            pf.prefill(ids)
            torch.cuda.synchronize()
            ts = []
            for _ in range(args.runs):
                t0 = time.perf_counter()
                pf.prefill(ids)
                torch.cuda.synchronize()
                ts.append(time.perf_counter() - t0)
            ts.sort()
            mid = ts[len(ts) // 2]
            print(
                f"[bench] {n} tokens: {mid * 1e3:.0f} ms (min {ts[0] * 1e3:.0f}), "
                f"{n / mid:.0f} tokens/s",
                flush=True,
            )
        return 0
    ids = prompt(args.prompt_len) if args.prompt_len else base
    layers = list(range(args.layers))
    pf = IgpuPrefill(D.Decode(w, D.KVCache(W.N_LAYERS, len(ids)), layers))
    t0 = time.perf_counter()
    x = pf.prefill(ids)
    torch.cuda.synchronize()
    print(f"{len(ids)} tokens: {time.perf_counter() - t0:.3f} s")
    # the same prompt continued from the cache: its first two thirds, then the rest
    s = len(ids) * 2 // 3
    pf.prefill(ids[:s])
    y = pf.prefill(ids[s:], start=s)
    cont = float(torch.nn.functional.cosine_similarity(x[-1], y[-1], dim=0))
    print(f"{len(ids)} tokens as {s} + {len(ids) - s}: last row cos {cont:.5f}")

    from .reference import Reference

    ref = Reference(w, layers)
    got = ref.logits(x[-1].float().cpu())
    want = ref.logits(ref.forward(ids)[-1])
    cos = float(torch.nn.functional.cosine_similarity(got, want, dim=0))
    a, b = int(got.argmax()), int(want.argmax())
    print(f"{len(ids)} tokens: logits cos {cos:.5f}; next token {a} vs ref {b}")
    ok = a == b and cos > 0.98 and cont > 0.999
    print("PASS!" if ok else "failed.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
