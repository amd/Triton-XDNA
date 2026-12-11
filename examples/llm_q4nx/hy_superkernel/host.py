# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The decode's host arrays (`layer.decode`'s arguments) from the bundle's
weights, laid out as mlir-air's Hy-Memory decode lays out its own, the
Q4_K blocks packed by q4k.pack_block."""

import numpy as np
import torch
from ml_dtypes import bfloat16

from . import geom as G
from .q4k import pack_block

W, MB = G.W, G.MB


def by_column(t, ncb):
    """A projection's row blocks [rows / 32, ncb, BB] -> [column, row groups /
    4, ncb, 4, BB]: column i takes row groups i, i + 4, ... (attn_layer's)."""
    t = t.reshape(-1, G.NCOL, G.R, ncb, G.BB).transpose(1, 0, 3, 2, 4)
    return np.ascontiguousarray(t)


def words(blocks):
    """Q4_K blocks (bytes, any leading shape) -> the packed blocks as int16
    words, flat."""
    return np.ascontiguousarray(pack_block(blocks)).view(np.int16).reshape(-1)


def layer_arrays(w, layer):
    """A layer's (experts [E, G_EXP, 4, BB] bytes, dense blocks [column,
    group, 4, BB] bytes, its row of M, q_norm, k_norm)."""
    raw = lambda n: np.asarray(w.raw(W.name(layer, n)))  # noqa: E731
    sa = "self_attn."
    kvb = np.concatenate([raw(sa + "k_proj.weight"), raw(sa + "v_proj.weight")])
    wgu, wdn, sgu, sdn, bb, wr = MB.weights(w, layer)
    parts = [
        by_column(kvb, G.NCB_X),
        by_column(raw(sa + "q_proj.weight"), G.NCB_X),
        by_column(raw(sa + "o_proj.weight"), G.NCB_O),
        sgu,
        sdn,
    ]
    wd = np.concatenate([t.reshape(G.NCOL, -1, G.R, G.BB) for t in parts], axis=1)
    we = np.concatenate(
        [wgu.reshape(G.E_N, -1, G.R, G.BB), wdn.reshape(G.E_N, -1, G.R, G.BB)],
        axis=1,
    )
    n1, n2 = w.norms(layer)
    m = np.zeros(G.MROW, bfloat16)
    at = G.D
    for v in (n1, n2, np.asarray(bb).view(bfloat16), wr):
        v = np.asarray(v)
        v = (
            v if v.dtype == bfloat16 else v.astype(np.float32).astype(bfloat16)
        ).ravel()
        m[at : at + v.size] = v
        at += v.size
    assert at == G.MROW, (at, G.MROW)
    qn, kn = (w.vec(layer, f"self_attn.{n}.weight") for n in ("q_norm", "k_norm"))
    return we, wd, m, np.asarray(qn), np.asarray(kn)


def rope_weights(pos, qn, kn):
    """[cos DH / 2 | sin DH / 2 | q_norm DH | k_norm DH] at position pos."""
    dh = G.DH
    inv = 1.0 / (W.THETA ** (np.arange(0, dh, 2) / dh))
    f = pos * inv
    rw = np.zeros(3 * dh, np.float32)
    rw[: dh // 2], rw[dh // 2 : dh] = np.cos(f), np.sin(f)
    rw[dh : 2 * dh], rw[2 * dh :] = qn, kn
    return rw.astype(bfloat16)


def bf16_tensor(a):
    """A torch bf16 tensor of a (anything numpy takes as float32 or bf16)."""
    a = np.asarray(a)
    if a.dtype != bfloat16:
        a = np.asarray(a, np.float32).astype(bfloat16)
    a = np.ascontiguousarray(a)
    return torch.from_numpy(a.view(np.uint16).reshape(-1)).view(torch.bfloat16)


def as_f32(t):
    """A torch bf16 tensor as float32 numpy."""
    return t.view(torch.uint16).numpy().view(bfloat16).astype(np.float32)


class Inputs:
    """`decode`'s arrays for `layers` (consecutive, from layers[0]), a cache
    of `rows` positions: built layer by layer, the experts' words written in
    place."""

    def __init__(self, w, layers, rows):
        nl = len(layers)
        self.layers, self.rows = layers, rows
        bw = G.BW
        self.we = torch.empty(nl * G.E_N * G.G_EXP * G.R * bw, dtype=torch.int16)
        wd, m, self.qkn = [], [], []
        we = self.we.numpy().reshape(nl, -1)
        for i, l in enumerate(layers):
            e, d, row, qn, kn = layer_arrays(w, l)
            we[i] = words(e)
            wd.append(words(d))
            m.append(row)
            self.qkn.append((qn, kn))
        self.wd = torch.from_numpy(np.concatenate(wd))
        self.m = bf16_tensor(np.stack(m))
        self.kv = torch.zeros(nl * 2 * rows * G.DK, dtype=torch.bfloat16)

    def rw(self, pos):
        """RoPE's weights of every layer at pos."""
        return bf16_tensor(np.stack([rope_weights(pos, qn, kn) for qn, kn in self.qkn]))

    def seed(self, i, k, v):
        """Layer i's (of `layers`) cache rows: k, v [n, DK]."""
        c = self.kv.view(len(self.layers), 2, self.rows, G.DK)
        n = len(k)
        c[i, 0, :n] = bf16_tensor(k).view(n, G.DK)
        c[i, 1, :n] = bf16_tensor(v).view(n, G.DK)

    def new_kv(self, i, pos):
        """Layer i's k and v at row pos, float32."""
        c = as_f32(self.kv).reshape(len(self.layers), 2, self.rows, G.DK)
        return c[i, 0, pos], c[i, 1, pos]
