# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""LFM2's weights as `fd_superkernel` reads a model's: the dims, and a weight
source with the accessors of mlir-air's Q4_0 readers, over the example's
`config` (the HF checkpoint, quantized to Q4_0 on load)."""

import numpy as np
from ml_dtypes import bfloat16

import config as cfg

D, DH = cfg.D, cfg.DH
N_Q_HEADS, N_KV_HEADS = cfg.N_Q_HEADS, cfg.N_KV_HEADS
DQ, DK, INTER = cfg.DQ, cfg.DK, cfg.INTER
RMS_EPS = cfg.RMS_EPS
NUM_LAYERS, VOCAB = cfg.N_LAYERS, cfg.VOCAB
ATTN_LAYERS = cfg.ATTN_LAYERS
CONV_DIM = cfg.CONV_DIM
is_attn_layer = cfg.is_attn_layer


class Source:
    """The checkpoint's tensors by `fd_superkernel`'s names."""

    #: projection -> (rows, columns); `cin` is a ShortConv layer's
    #: in-projection, and its `o` the out-projection.
    _PROJ = dict(
        q=("q", DQ, D), k=("k", DK, D), v=("v", DK, D), o=("o", D, DQ),
        up=("up", INTER, D), gate=("gate", INTER, D), down=("down", D, INTER),
        cin=("cin", 3 * CONV_DIM, D),
    )  # fmt: skip

    def __init__(self, model=None):
        self.hf = cfg._source(model)

    def proj_raw(self, L, nm):
        """Q4_0 codes (int8) and scales of layer `L`'s projection `nm`."""
        return cfg.quantize(self.hf.bf16(cfg.layer_projections(L)[nm]))

    def lm_head_raw(self):
        """Tied: the embedding, in Q4_0."""
        return cfg.quantize(self.hf.bf16("model.embed_tokens.weight"))

    def layer_rms(self, L):
        t = cfg.layer_host_tensors(self.hf, L)
        return t["attn_norm"], t["ffn_norm"]

    def layer_qk_norm(self, L):
        t = cfg.layer_host_tensors(self.hf, L)
        return t["q_norm"], t["k_norm"]

    def conv_taps(self, L):
        """`[CONV_DIM, 3]`, the oldest position's tap first."""
        return cfg.layer_host_tensors(self.hf, L)["taps"]

    def bf16(self, name):
        if name == "model.norm.weight":
            name = "model.embedding_norm.weight"
        return np.asarray(self.hf.bf16(name), np.float32)


def open_weight_source(model=None):
    return Source(model)


_LUT = {}


def rope_w_layer(position, layer_idx, qn, kn):
    """A layer's rope weights at a position: [cos | sin | q_norm | k_norm]."""
    if position not in _LUT:
        inv = 1.0 / (cfg.ROPE_THETA ** (np.arange(0, DH, 2, dtype=np.float64) / DH))
        a = position * inv
        _LUT[position] = np.concatenate([np.cos(a), np.sin(a)])
    return np.concatenate([_LUT[position], qn, kn]).astype(bfloat16)
