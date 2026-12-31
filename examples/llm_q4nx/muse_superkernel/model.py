# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Muse Glimmer 1.5 30B (text): its configuration and its weights, FastFlowLM's model.q4nx
(FastFlowLM/Muse-Glimmer-1.5-30B-NPU2), read with `q4nx_bundle.Bundle`.

Every projection and the LM head are Q4_K in blocks of 32 rows x 256 columns (4736 bytes: the 8 groups' scales
and mins of each row, a byte each, then the nibbles, two rows a byte, then each row's bf16 d and dmin); the embedding is bf16.
The four norms of a layer hold the (1 + w) of the model's centred RMSNorm, the final norm a plain w. q_norm holds
the qk scale factor and k_norm ones, so that rmsnorm(q) * q_norm is the model's weightless q norm times the scale.
q / k rows are in the rotate-half order. Layer l is a full-attention layer without RoPE when l % 4 == 3, else a
sliding-window layer (WINDOW, RoPE over the whole head).

Per layer: q and gate [NQ * DH, D] (an output gate the width of q), k and v [NKV * DH, D], o [D, NQ * DH], the
MLP's gate and up [I, D] and down [D, I].
"""

import hashlib
import os
from pathlib import Path

import numpy as np

REPO = "FastFlowLM/Muse-Glimmer-1.5-30B-NPU2"
REVISION = "4cbb8276f28bca586d4aec496894b29ec113732c"
SHA256 = "aa8f59f02309e7390ddf394898c7239e69b3392446b4e5ddf5631b840f55c1cd"

N_LAYERS, D, VOCAB = 52, 6656, 202048
NQ, NKV, DH = 32, 2, 128
I = 19968  # the MLP's intermediate
THETA, WINDOW = 5e5, 2048
EPS, POST_EPS = (
    1e-5,
    1e-8,
)  # input / pre-MLP / q / k / embedding / final norms; the post norms
SOFTCAP, OUTPUT_MULTIPLIER = (
    20.0,
    0.19611613513818404,
)  # the logits: cap * tanh(z * mult / cap)

RB, CB, G = 32, 256, 32  # a Q4_K block's rows and columns, a scale group's columns
Q4K_BYTES = 4736


def is_full(layer):
    """Full attention without RoPE (every fourth layer); else a sliding window."""
    return layer % 4 == 3


def bundle_path(source=None):
    """`source` (else $Q4NX_MODEL_SOURCE) when it is model.q4nx or a directory holding it, else REPO's at REVISION
    from the Hub, whose sha256 must be SHA256."""
    source = source or os.environ.get("Q4NX_MODEL_SOURCE")
    if source and os.path.isdir(source):
        source = os.path.join(source, "model.q4nx")
    if source and os.path.isfile(source):
        return Path(source)
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(REPO, "model.q4nx", revision=REVISION))
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    if h.hexdigest() != SHA256:
        raise ValueError(f"{path}: sha256 {h.hexdigest()}, expected {SHA256}")
    return path


def name(layer, part):
    return f"model.layer.{layer}.{part}"


class Weights:
    """The bundle's tensors by name: Q4_K blocks as stored, bf16 tensors as float32."""

    def __init__(self, source=None):
        from q4nx_bundle import Bundle

        self.path = bundle_path(source)
        self.bundle = Bundle(self.path)

    def file(self, fname):
        """A file next to model.q4nx (tokenizer.json), else REPO's."""
        path = self.path.parent / fname
        if not path.is_file():
            from huggingface_hub import hf_hub_download

            path = Path(hf_hub_download(REPO, fname, revision=REVISION))
        return path

    def tokenizer(self):
        from tokenizers import Tokenizer

        return Tokenizer.from_file(str(self.file("tokenizer.json")))

    def blocks(self, tensor, K):
        """The Q4_K blocks of `tensor` of depth K, uint8 [rows / 32, K / 256, 4736]."""
        return self.bundle.raw(tensor, np.uint8).reshape(-1, K // CB, Q4K_BYTES)

    def vec(self, tensor):
        """A bf16 or f32 tensor (the bundle has both) as float32 in its declared shape."""
        dt = self.bundle.hdr[tensor]["dtype"]
        if dt == "BF16":
            return self.bundle.bf16(tensor)
        assert dt == "F32", (tensor, dt)
        return self.bundle.raw(tensor, np.float32).reshape(self.bundle.shape(tensor))

    def embed(self, ids):
        """The embedding rows of `ids` (bf16, exact), float32 [len(ids), D]."""
        t = "model.embed_tokens.weight"
        rows = [self.bundle.raw(t, np.uint16, D, int(i) * D) for i in ids]
        return (np.stack(rows).astype(np.uint32) << 16).view(np.float32)

    def final_norm(self):
        return self.vec("model.norm.weight")

    def dequant(self, tensor, rows, K, r0=0):
        """Rows [r0, r0 + rows) of Q4_K `tensor` of depth K as their values, float32 (d * sc * q + dmin * m,
        exact in float64); r0 a multiple of 32."""
        nbj = K // CB
        nbi = -(-rows // RB)
        b = self.bundle.raw(
            tensor, np.uint8, nbi * nbj * Q4K_BYTES, r0 // RB * nbj * Q4K_BYTES
        )
        b = b.reshape(nbi, nbj, Q4K_BYTES)

        def groups(a):  # [i, j, 8 groups, 32 rows] -> [rows, K / 32]
            a = a.reshape(nbi, nbj, CB // G, RB).transpose(0, 3, 1, 2)
            return a.reshape(nbi * RB, nbj * CB // G).astype(np.float64)

        def per_row(a):  # [i, j, 32 rows] bf16 -> [rows, K / 256]
            a = (a.copy().view(np.uint16).astype(np.uint32) << 16).view(np.float32)
            return (
                a.reshape(nbi, nbj, RB)
                .transpose(0, 2, 1)
                .reshape(nbi * RB, nbj)
                .astype(np.float64)
            )

        sc, m = groups(b[..., :256]), groups(b[..., 256:512])
        qb = b[..., 512:4608].reshape(nbi, nbj, CB, RB // 2)
        q = np.stack(
            [qb & 15, qb >> 4], -1
        )  # [i, j, column, 16, 2]: row 2r + low / high
        q = q.transpose(0, 3, 4, 1, 2).reshape(nbi * RB, nbj * CB)
        d, dm = per_row(b[..., 4608:4672]), per_row(b[..., 4672:4736])
        w = np.repeat(d, CB, 1) * np.repeat(sc, G, 1) * q + np.repeat(
            dm, CB, 1
        ) * np.repeat(m, G, 1)
        return w[:rows].astype(np.float32)
