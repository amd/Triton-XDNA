# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Muse Glimmer 1.5 30B's decode on the iGPU, one token at a time, every operator a Triton kernel
(`gpu_kernels`).

The projections are GEMVs over the model's Q4_K blocks (`model.Weights.blocks`), kept on the iGPU as Codec M (the
same bytes laid out by row): q | k | v | gate as one matrix, the MLP's gate | up as another, and SiLU(gate) * up taken in the down
GEMV's load. A layer:

    h = rms(x) * n_in
    q | k | v | gate = W_qkvg h
    q, k = rms(q) * q_norm, rms(k) * k_norm, roped on a sliding layer; k, v appended to the cache
    a = attention(q, the cache's rows [lo, pos]), lo = pos - WINDOW + 1 on a sliding layer
    x += rms(W_o (a * sigmoid(gate))) * n_post_attn,    the gate taken as the attention stores a
    x += rms(W_down (SiLU(gate) * up)) * n_post_mlp,    gate | up = W_gu (rms(x) * n_pre_mlp)

The K and V caches are `dense_kv_layout`'s slab, in pages the host and the iGPU share (`KVCache`), so that a
prefill elsewhere (the NPU's, whose host steps write the rows) hands its KV to the decode in place.
"""

import numpy as np
import torch

import gpu_kernels as gk
from dense_kv_layout import DenseKVGeometry

from . import model as W

DEV = "cuda"
DQ, DK = W.NQ * W.DH, W.NKV * W.DH


class KVCache:
    """Every layer's K and V, `dense_kv_layout`'s slab (one group of both KV heads: per layer K then V, each
    `[max_len, NKV * DH]` bf16), in pages the host and the iGPU share. `host(j)` is layer j's (K, V) as host
    arrays of bf16 bits, which the prefill's host steps write; `layer(j)` the iGPU's view of the layer.
    """

    def __init__(self, n_layers, max_len):
        from triton.backends.amd_triton_npu import shared

        self.geom = DenseKVGeometry(n_layers, max_len, 1, DK)
        self.buf = shared.empty(
            n_layers, self.geom.lreg, dtype=torch.bfloat16, device="hip:0"
        )
        self.gpu = self.buf.torch()
        rows = self.buf.numpy().view(np.uint16).reshape(n_layers, 2, max_len, DK)
        self.kh, self.vh = rows[:, 0], rows[:, 1]

    def host(self, j):
        return self.kh[j], self.vh[j]

    def layer(self, j):
        return self.gpu[j]


class Head:
    """The final norm and the LM head on the iGPU (Codec M): `logits(x)` of a hidden row after the last layer."""

    def __init__(self, w):
        self.norm = torch.from_numpy(
            np.ascontiguousarray(w.vec("model.norm.weight"), np.float32)
        ).to(DEV)
        blocks = torch.from_numpy(w.blocks("lm_head.weight", W.D)).to(DEV)
        self.w = gk.q4k_to_codec_m(blocks, W.VOCAB, W.D)

    def normed(self, h):
        """The softcapped logits [VOCAB] (float32) of a row h already through the final norm; of rows
        [M, D], [M, VOCAB]."""
        if h.shape[0] > 1:
            z = gk.gemv_rows_q4nx(h, self.w)
        else:
            z = gk.gemv_q4nx(h, self.w).reshape(-1)
        return self.cap(z)

    def cap(self, z):
        """The model's logits from the head's products z."""
        return W.SOFTCAP * torch.tanh(z * (W.OUTPUT_MULTIPLIER / W.SOFTCAP))

    def logits(self, x):
        """The logits of a hidden row x [D] (numpy or torch) after the last layer."""
        x = torch.as_tensor(np.ascontiguousarray(x, np.float32)).reshape(1, W.D)
        return self.normed(gk.rmsnorm(x.to(DEV), self.norm, W.EPS))


def _rope_lut(max_len):
    """[max_len, DH]: cos then sin of each position's angles (the whole head rotated, half-split)."""
    inv = 1.0 / W.THETA ** (np.arange(0, W.DH, 2, dtype=np.float64) / W.DH)
    ang = np.arange(max_len, dtype=np.float64)[:, None] * inv[None]
    lut = np.concatenate([np.cos(ang), np.sin(ang)], 1).astype(np.float32)
    return torch.from_numpy(lut).to(DEV)


class Decode:
    """step(token, pos) -> logits [VOCAB] (float32, softcapped) of the next token, the token at `pos` appended
    to `kv` (a KVCache whose rows [0, pos) are the earlier tokens'); `head.logits(x)` those of a prefill's last
    row. `w` a model.Weights."""

    def __init__(self, w, kv, layers=None):
        self.w, self.kv = w, kv
        self.layers = list(range(W.N_LAYERS)) if layers is None else list(layers)
        self.max_len = kv.geom.attn_maxl
        self.lut = _rope_lut(self.max_len)
        # a full layer's "rotation": cos 1, sin 0
        self.ident = torch.cat([torch.ones(W.DH // 2), torch.zeros(W.DH // 2)]).to(DEV)
        self.load()

    def _blocks(self, L, part, k):
        return torch.from_numpy(self.w.blocks(W.name(L, part), k))

    def _q4(self, blocks, N, K):
        return gk.q4k_to_codec_m(blocks.to(DEV), N, K)

    def _vec(self, t):
        return torch.from_numpy(np.ascontiguousarray(self.w.vec(t), np.float32)).to(DEV)

    def load(self):
        """The layers' projections into the iGPU (Codec M), their norms, the final norm and the LM head."""
        sa, ml = "self_attn.", "mlp."
        self.p = []
        for L in self.layers:
            qkvg = torch.cat(
                [
                    self._blocks(L, sa + f"{n}_proj.weight", W.D)
                    for n in ("q", "k", "v", "gate")
                ]
            )
            gu = torch.cat(
                [self._blocks(L, ml + f"{n}_proj.weight", W.D) for n in ("gate", "up")]
            )
            self.p.append(
                dict(
                    qkvg=self._q4(qkvg, 2 * DQ + 2 * DK, W.D),
                    o=self._q4(self._blocks(L, sa + "o_proj.weight", DQ), W.D, DQ),
                    gu=self._q4(gu, 2 * W.I, W.D),
                    down=self._q4(
                        self._blocks(L, ml + "down_proj.weight", W.I), W.D, W.I
                    ),
                    qn=self._vec(W.name(L, sa + "q_norm.weight")),
                    kn=self._vec(W.name(L, sa + "k_norm.weight")),
                    n_in=self._vec(W.name(L, "input_layernorm.weight")),
                    n_pa=self._vec(W.name(L, "post_attention_layernorm.weight")),
                    n_pf=self._vec(W.name(L, "pre_feedforward_layernorm.weight")),
                    n_po=self._vec(W.name(L, "post_feedforward_layernorm.weight")),
                )
            )
        self.head = Head(self.w)

    def step(self, token, pos):
        if pos >= self.max_len:
            raise ValueError(f"position {pos} past the cache's {self.max_len} rows")
        x = torch.from_numpy(self.w.embed([token])).to(DEV)
        x = gk.rmsnorm(x, None, W.EPS)
        h = gk.rmsnorm(x, self.p[0]["n_in"], W.EPS)
        nl = len(self.layers)
        for j, L in enumerate(self.layers):
            p = self.p[j]
            y = gk.gemv_q4nx(h, p["qkvg"])
            full = W.is_full(L)
            lut = self.ident.view(1, -1) if full else self.lut[pos : pos + 1]
            slab = self.kv.layer(j)
            q = gk.qkv_post_gqa(
                y[:, : DQ + 2 * DK],
                lut,
                W.NQ,
                W.NKV,
                W.DH,
                eps=W.EPS,
                q_norm=p["qn"],
                k_norm=p["kn"],
                kv=(slab, pos, self.kv.geom),
            )
            lo = 0 if full else max(0, pos + 1 - W.WINDOW)
            o = gk.attn_decode_gqa(
                q,
                slab,
                self.kv.geom,
                W.NQ,
                W.NKV,
                W.DH,
                pos + 1,
                lo=lo,
                gate=y[:, DQ + 2 * DK :],
            )
            y = gk.gemv_q4nx(o, p["o"])
            x, h = gk.rmsnorm_residual(
                y, p["n_pa"], W.POST_EPS, x, next_norm=p["n_pf"], next_eps=W.EPS
            )
            g = gk.gemv_q4nx(h, p["gu"])
            d = gk.gemv_q4nx(g, p["down"], glu_in=True, act="silu")
            nxt = self.p[j + 1]["n_in"] if j + 1 < nl else self.head.norm
            x, h = gk.rmsnorm_residual(
                d, p["n_po"], W.POST_EPS, x, next_norm=nxt, next_eps=W.EPS
            )
        return self.head.normed(h)

    def verify(self, tokens, pos, taps=()):
        """The tokens `tokens` at positions [pos, pos + len(tokens)) in one pass, as many decode steps would
        take them (a speculative decode's verification): every layer reads its weights once for all the rows
        (`gemv_rows_q4nx`), each row attending to the cache up to its own. Returns the logits [M, VOCAB] after
        each token, and the hidden rows [M, len(taps) * D] after the layers `taps` (indices into
        `self.layers`), side by side."""
        M = len(tokens)
        if pos + M > self.max_len:
            raise ValueError(f"rows {pos}..{pos + M} past the cache's {self.max_len}")
        x = torch.from_numpy(self.w.embed(tokens)).to(DEV)
        x = gk.rmsnorm(x, None, W.EPS)
        h = gk.rmsnorm(x, self.p[0]["n_in"], W.EPS)
        nl = len(self.layers)
        ident = self.ident.view(1, -1).expand(M, -1)
        kept = []
        for j, L in enumerate(self.layers):
            p = self.p[j]
            y = gk.gemv_rows_q4nx(h, p["qkvg"])
            full = W.is_full(L)
            slab = self.kv.layer(j)
            q = gk.qkv_post_gqa(
                y[:, : DQ + 2 * DK],
                ident if full else self.lut[pos : pos + M],
                W.NQ,
                W.NKV,
                W.DH,
                eps=W.EPS,
                q_norm=p["qn"],
                k_norm=p["kn"],
                kv=(slab, pos, self.kv.geom),
            )
            o = gk.attn_decode_gqa(
                q,
                slab,
                self.kv.geom,
                W.NQ,
                W.NKV,
                W.DH,
                pos + M,
                window=None if full else W.WINDOW,
                gate=y[:, DQ + 2 * DK :],
            )
            y = gk.gemv_rows_q4nx(o, p["o"])
            x, h = gk.rmsnorm_residual(
                y, p["n_pa"], W.POST_EPS, x, next_norm=p["n_pf"], next_eps=W.EPS
            )
            g = gk.gemv_rows_q4nx(h, p["gu"])
            d = gk.gemv_rows_q4nx(g, p["down"], glu_in=True, act="silu")
            nxt = self.p[j + 1]["n_in"] if j + 1 < nl else self.head.norm
            x, h = gk.rmsnorm_residual(
                d, p["n_po"], W.POST_EPS, x, next_norm=nxt, next_eps=W.EPS
            )
            if j in taps:
                kept.append(x)
        # (one row's logits keep their row: Head.normed returns a single row flat)
        logits = self.head.normed(h).reshape(M, -1)
        return logits, torch.cat(kept, 1) if kept else None
