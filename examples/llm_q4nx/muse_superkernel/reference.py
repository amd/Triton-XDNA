# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Muse Glimmer 1.5 30B in PyTorch, float32 on the CPU, from the bundle's dequantized weights: the reference the
NPU prefill is checked against (`prefill.py run`).

`forward(ids)` gives the hidden states after the last layer; `logits(h)` the softcapped logits of a final row.
A layer's weights dequantized to float32 are about 1.8 GB; they are made as a layer is reached and dropped after
it, and the LM head is applied in row slices.
"""

import numpy as np
import torch
import torch.nn.functional as F

from . import model as W

LM_SLICE = 8192  # LM head rows dequantized at a time


def rmsnorm(x, w=None, eps=W.EPS):
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return y if w is None else y * w


def rope(x, pos):
    """Rotate-half RoPE over the whole head of x [L, heads, DH] at positions pos."""
    half = W.DH // 2
    inv = 1.0 / (W.THETA ** (torch.arange(0, W.DH, 2).float() / W.DH))
    f = pos.float()[:, None] * inv[None]
    cos, sin = f.cos()[:, None], f.sin()[:, None]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1)


class Reference:
    def __init__(self, w, layers=None):
        self.w = w
        self.layers = list(range(W.N_LAYERS)) if layers is None else list(layers)

    def _mat(self, layer, part, rows, K):
        return torch.from_numpy(self.w.dequant(W.name(layer, part), rows, K))

    def _vec(self, layer, part):
        return torch.from_numpy(
            np.ascontiguousarray(self.w.vec(W.name(layer, part)), np.float32)
        )

    def attention(self, l, x):
        sa, L = "self_attn.", x.shape[0]
        DQ, DK = W.NQ * W.DH, W.NKV * W.DH
        pos = torch.arange(L)
        q = rmsnorm(
            (x @ self._mat(l, sa + "q_proj.weight", DQ, W.D).T).view(L, W.NQ, W.DH),
            self._vec(l, sa + "q_norm.weight"),
        )
        k = rmsnorm(
            (x @ self._mat(l, sa + "k_proj.weight", DK, W.D).T).view(L, W.NKV, W.DH),
            self._vec(l, sa + "k_norm.weight"),
        )
        v = (x @ self._mat(l, sa + "v_proj.weight", DK, W.D).T).view(L, W.NKV, W.DH)
        if not W.is_full(l):
            q, k = rope(q, pos), rope(k, pos)
        rep = W.NQ // W.NKV
        s = torch.einsum("qhd,khd->hqk", q, k.repeat_interleave(rep, 1)) * W.DH**-0.5
        mask = pos[None] > pos[:, None]  # a key after the query
        if not W.is_full(l):  # a key is kept iff query - key < WINDOW
            mask |= pos[:, None] - pos[None] >= W.WINDOW
        s = s.masked_fill(mask[None], float("-inf"))
        o = torch.einsum(
            "hqk,khd->qhd", s.softmax(-1), v.repeat_interleave(rep, 1)
        ).reshape(L, -1)
        o = o * torch.sigmoid(x @ self._mat(l, sa + "gate_proj.weight", DQ, W.D).T)
        return o @ self._mat(l, sa + "o_proj.weight", W.D, DQ).T

    def mlp(self, l, x):
        m = "mlp."
        gate = x @ self._mat(l, m + "gate_proj.weight", W.I, W.D).T
        up = x @ self._mat(l, m + "up_proj.weight", W.I, W.D).T
        return (F.silu(gate) * up) @ self._mat(l, m + "down_proj.weight", W.D, W.I).T

    @torch.no_grad()
    def forward(self, ids):
        """The hidden states after the last layer, float32 [len(ids), D]."""
        x = rmsnorm(torch.from_numpy(self.w.embed(ids)))
        for l in self.layers:
            n_in, n_pa, n_pf, n_po = (
                self._vec(l, f"{n}.weight")
                for n in (
                    "input_layernorm",
                    "post_attention_layernorm",
                    "pre_feedforward_layernorm",
                    "post_feedforward_layernorm",
                )
            )
            x = x + rmsnorm(self.attention(l, rmsnorm(x, n_in)), n_pa, W.POST_EPS)
            x = x + rmsnorm(self.mlp(l, rmsnorm(x, n_pf)), n_po, W.POST_EPS)
        return x

    @torch.no_grad()
    def logits(self, h):
        """The logits [VOCAB] of a final row h [D]: the final norm, the LM head, the softcap."""
        h = rmsnorm(
            h, torch.from_numpy(np.ascontiguousarray(self.w.final_norm(), np.float32))
        )
        z = torch.cat(
            [
                torch.from_numpy(
                    self.w.dequant("lm_head.weight", min(LM_SLICE, W.VOCAB - r), W.D, r)
                )
                @ h
                for r in range(0, W.VOCAB, LM_SLICE)
            ]
        )
        return W.SOFTCAP * torch.tanh(z * (W.OUTPUT_MULTIPLIER / W.SOFTCAP))
