# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""LFM2's prefill on the device `build.py` makes, as mlir-air's fused prefill
runs it (`lfm2.py` `Lfm2Prefill`): its attention layers as `prefill.Prefill`
runs a dense model's, a ShortConv layer's two projections on the GEMM op and
its gating and causal depthwise convolution on the host, which carries the
last two rows of the gated signal across chunks.

The weights are the example's (`lfm2_weights`: the HF checkpoint in Q4_0),
given to the int4 GEMM as q + 8 with min = -8 scale.
"""

from types import SimpleNamespace

import numpy as np

from . import host as H
from .prefill import AM, TK, TM, D, P, Prefill, sync_to

DESC = AM.MODELS["lfm2_1_2b_q4nx"]


def _q4(*raw):
    """Projections' (codes, scales), rows concatenated, as `pack_q4` takes
    them."""
    q = np.concatenate([r[0] for r in raw])
    sc = np.concatenate([r[1] for r in raw]).astype(np.float32)
    return P.pack_q4((q.astype(np.int16) + 8).astype(np.uint8), sc, -8 * sc)


class Lfm2Prefill(Prefill):
    FAMILY = "lfm2"

    def __init__(self, dev_dir, desc=DESC):
        super().__init__(dev_dir, desc)

    def load_weights(self, model=None):
        import lfm2_weights as W

        e, m = self.desc, W.open_weight_source(model)
        self.eps, self.halo = W.RMS_EPS, W.cfg.CONV_HALO
        inv = 1.0 / W.cfg.ROPE_THETA ** (np.arange(0, e.dh, 2) / e.dh)
        self.inv_freq, self.rot, self.rope_scale = {"a": inv}, e.dh, 1.0
        self.attn_layers = set(W.ATTN_LAYERS)
        dq, dk = e.heads * e.dh, e.kv_heads * e.dh
        self.norms, self.taps = [], {}
        for L in range(e.layers):
            nm = dict(zip(("input", "post_attn"), m.layer_rms(L)))
            if L in self.attn_layers:
                qkv = _q4(*(m.proj_raw(L, w) for w in "qkv"))
                self.gemm_site(f"{L}.qkv", e.d, dq + 2 * dk, qkv, 1)
                self.gemm_site(f"{L}.o", dq, e.d, _q4(m.proj_raw(L, "o")), 1)
                nm["q_norm"], nm["k_norm"] = m.layer_qk_norm(L)
            else:
                self.gemm_site(f"{L}.in", e.d, 3 * e.d, _q4(m.proj_raw(L, "cin")), 1)
                self.gemm_site(f"{L}.out", e.d, e.d, _q4(m.proj_raw(L, "o")), 1)
                # [3, d], the oldest position's tap first
                self.taps[L] = np.ascontiguousarray(m.conv_taps(L).T, np.float32)
            for name, rows, k in (
                ("gate", e.inter, e.d),
                ("up", e.inter, e.d),
                ("down", e.d, e.inter),
            ):
                self.gemm_site(f"{L}.{name}", k, rows, _q4(m.proj_raw(L, name)), 1)
            self.norms.append(nm)
        self.final_norm = m.bf16("model.norm.weight")
        self.embed = m.bf16("model.embed_tokens.weight")
        self.bundle = SimpleNamespace(rows=lambda name, ids: self.embed[ids])
        self.lm = D.n_split(e.vocab)
        for i, (n0, n1) in enumerate(self.lm):
            self.gemm_site(f"lm.{i}", e.d, n1 - n0, H.pack_bf16(self.embed[n0:n1]), 0)
        self.attn_setup()
        self.kvb = {L: self.kv_bo() for L in self.attn_layers}
        self.warm("0.up")

    def prefill(self, ids, layer_hook=None):
        self.state = {
            L: np.zeros((self.halo, self.desc.d), np.float32) for L in self.taps
        }
        return super().prefill(ids, layer_hook)

    def _mix_all(self, L, x, chunks):
        if L in self.attn_layers:
            return super()._mix_all(L, x, chunks)
        nm, d = self.norms[L], self.desc.d
        pend = []
        for c, (r0, t) in enumerate(chunks):
            a = self.a_chunk(d, c)
            H.rms_tile(x[r0 : r0 + t], nm["input"], self.eps, a[1], TM, TK)
            sync_to(a[0])
            pend.append(self.gemm_start(f"{L}.in", c))
        taps, out = self.taps[L], []
        for c, (r0, t) in enumerate(chunks):
            bcx = H.bf16_to_f32(self.gemm_wait(pend[c], t), t, 3 * d)
            b, cx, v = bcx[:, :d], bcx[:, d : 2 * d], bcx[:, 2 * d :]
            g = np.concatenate([self.state[L], b * v])
            y = sum(taps[j] * g[j : len(g) - self.halo + j] for j in range(len(taps)))
            self.state[L] = g[-self.halo :]
            a = self.a_chunk(d, c)
            H.tile_a(np.ascontiguousarray(cx * y), a[1], TM, TK)
            sync_to(a[0])
            out.append(self.gemm_start(f"{L}.out", c))
        return out

    def kv_view(self, L):
        if L not in self.attn_layers:
            return None, None
        return super().kv_view(L)

    def conv_state(self, L):
        """ShortConv layer L's carried state, f32 [2, d]."""
        return self.state[L]
