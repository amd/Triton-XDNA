# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Muse Glimmer 1.5 30B (text): its configuration and its weights. The projections and the LM head are Meta's Q4_K
(meta-models/Muse-Glimmer-1.5-30B-GGUF, the file llama.cpp runs), read with llama.cpp's `gguf` package; the norms,
the bf16 embedding and the tokenizer are FastFlowLM's model.q4nx (FastFlowLM/Muse-Glimmer-1.5-30B-NPU2), read with
`q4nx_bundle.Bundle`.

A Q4_K matrix is handed out as blocks of 32 rows x 256 columns, 4608 bytes: the 32 rows' 144-byte llama.cpp
blocks, one after the other (f16 d and dmin, the 8 groups' 6-bit scales and mins packed in 12 bytes, then 128
bytes of nibbles), so that weight = d * sc * q - dmin * m. q / k rows are in the rotate-half order (the GGUF holds
them interleaved, for llama.cpp's RoPE; `Weights` puts them back).
The four norms of a layer hold the (1 + w) of the model's centred RMSNorm, the final norm a plain w. q_norm holds
the qk scale factor and k_norm ones, so that rmsnorm(q) * q_norm is the model's weightless q norm times the scale.
Layer l is a full-attention layer without RoPE when l % 4 == 3, else a sliding-window layer (WINDOW, RoPE over the
whole head).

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

GGUF_REPO = "meta-models/Muse-Glimmer-1.5-30B-GGUF"
GGUF_REVISION = "916bf4e6737f6e99751310a7d4c569f21da516aa"
GGUF_FILE = "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"

RB, CB, G = 32, 256, 32  # a block's rows and columns, a scale group's columns
Q4K_ROW = 144  # one row's llama.cpp Q4_K block (256 columns)
Q4K_BYTES = RB * Q4K_ROW

#: the bundle's tensor names (`name(layer, part)`) by the GGUF's
_GGUF_NAMES = {
    "self_attn.q_proj.weight": "attn_q",
    "self_attn.k_proj.weight": "attn_k",
    "self_attn.v_proj.weight": "attn_v",
    "self_attn.gate_proj.weight": "attn_gate",
    "self_attn.o_proj.weight": "attn_output",
    "mlp.gate_proj.weight": "ffn_gate",
    "mlp.up_proj.weight": "ffn_up",
    "mlp.down_proj.weight": "ffn_down",
}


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


def repo_file(fname):
    """A file of REPO at the pinned revision (fetched once)."""
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(REPO, fname, revision=REVISION))


def gguf_path():
    """Meta's Q4_K GGUF at the pinned revision (fetched once)."""
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(GGUF_REPO, GGUF_FILE, revision=GGUF_REVISION))


def q4k_blocks(rows):
    """llama.cpp Q4_K blocks by row (uint8 [rows, K / 256, 144], as a GGUF holds a matrix) -> blocks of 32 rows,
    [rows / 32, K / 256, 4608]."""
    nbj = rows.shape[1]
    b = np.asarray(rows).reshape(-1, RB, nbj, Q4K_ROW).transpose(0, 2, 1, 3)
    return np.ascontiguousarray(b).reshape(-1, nbj, Q4K_BYTES)


def q4k_values(blocks):
    """Q4_K blocks [rows / 32, K / 256, 4608] (`Weights.blocks`) as their values [rows, K], float64: d * sc * q -
    dmin * m, from the block layout."""
    nbi, nbj = blocks.shape[:2]
    b = blocks.reshape(nbi, nbj, RB, Q4K_ROW).transpose(0, 2, 1, 3)  # [i, row, j, 144]
    d = b[..., 0:2].copy().view(np.float16)[..., 0].astype(np.float64)
    dmin = b[..., 2:4].copy().view(np.float16)[..., 0].astype(np.float64)
    q = b[..., 4:16].astype(np.int64)
    lo = np.arange(8) < 4
    j = np.arange(8)
    qa, qb, qc = (
        q[..., j],
        q[..., np.minimum(j + 4, 11)],
        q[..., np.where(lo, j, j - 4)],
    )
    sc = np.where(lo, qa & 63, (qb & 15) | ((qc >> 6) << 4))
    mn = np.where(lo, qb & 63, (qb >> 4) | ((qa >> 6) << 4))
    qs = b[..., 16:].reshape(nbi, RB, nbj, 4, 32)
    nib = np.stack([qs & 15, qs >> 4], 4).reshape(nbi, RB, nbj, 8, 32)
    w = d[..., None, None] * sc[..., None] * nib - dmin[..., None, None] * mn[..., None]
    return w.reshape(nbi * RB, nbj * CB)


class Weights:
    """The model's tensors by the bundle's names: the Q4_K matrices from the GGUF (`blocks`, `dequant`), the
    bf16 and f32 tensors from the bundle (`vec`, `embed`)."""

    def __init__(self, source=None):
        from gguf import GGUFReader
        from q4nx_bundle import Bundle

        self.path = bundle_path(source)
        self.bundle = Bundle(self.path)
        self.gguf = {t.name: t for t in GGUFReader(gguf_path()).tensors}

    def file(self, fname):
        """A file next to model.q4nx (tokenizer.json), else REPO's."""
        path = self.path.parent / fname
        return path if path.is_file() else repo_file(fname)

    def tokenizer(self):
        from tokenizers import Tokenizer

        return Tokenizer.from_file(str(self.file("tokenizer.json")))

    def _rows(self, tensor, K):
        """The llama.cpp Q4_K blocks of `tensor` (a bundle name) by row, uint8 [rows, K / 256, 144], q / k rows
        in the rotate-half order."""
        if tensor == "lm_head.weight":
            t = self.gguf["output.weight"]
        else:
            layer, part = tensor.split(".", 3)[2:]
            t = self.gguf[f"blk.{layer}.{_GGUF_NAMES[part]}.weight"]
        if int(t.shape[0]) != K or t.tensor_type.name != "Q4_K":
            raise ValueError(f"{t.name}: {t.tensor_type.name} {list(t.shape)}, K {K}")
        rows = np.asarray(t.data).reshape(int(t.shape[1]), K // CB, Q4K_ROW)
        heads = {"q_proj": NQ, "k_proj": NKV}.get(tensor.split(".")[-2])
        if heads:  # llama.cpp's interleaved pairs back to the two halves
            idx = np.arange(len(rows)).reshape(heads, DH // 2, 2).transpose(0, 2, 1)
            rows = rows[idx.reshape(-1)]
        return rows

    def blocks(self, tensor, K, rows=None):
        """The Q4_K blocks of `tensor` (a bundle name) of depth K, uint8 [rows / 32, K / 256, 4608]: 32 rows'
        llama.cpp blocks each. `rows`: a slice of whole blocks' rows, else all."""
        r = self._rows(tensor, K)
        return q4k_blocks(r if rows is None else r[rows])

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
        """Rows [r0, r0 + rows) of Q4_K `tensor` of depth K as their values, float32 (`q4k_values`); r0 a
        multiple of 32."""
        b = self.blocks(tensor, K, slice(r0, r0 + -(-rows // RB) * RB))
        return q4k_values(b)[:rows].astype(np.float32)
