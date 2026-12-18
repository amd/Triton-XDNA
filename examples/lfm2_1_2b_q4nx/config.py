# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""LFM2-1.2B dims, the weight loaders, the RoPE table and the gate.

A hybrid: 16 layers, of which 6 are attention (`ATTN_LAYERS`, an irregular
schedule) and 10 are `Lfm2ShortConv`, a gated causal depthwise convolution
over three positions. Both kinds end in the same out-projection and SwiGLU.

The weight source is the Hugging Face checkpoint, quantized on load to Q4_0
(symmetric signed 4-bit, `w = q * scale`, per 32 columns), which is what
mlir-air's `llms/lfm2_1_2b_q4nx` runs. There is no Q4NX bundle. The scales are
rounded to bf16 here, as the device formats store them, so that every engine
of this example multiplies the same weights.
"""

import os
import sys

#: The harness every Q4NX example shares.
_SHARED = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "llm_q4nx"
)

#: This example's model, and the key into llm_q4nx/registry.py.
MODEL_NAME = "lfm2-1.2b"

D = 2048  # model dim
DH = 64  # head dim
N_Q_HEADS = 32
N_KV_HEADS = 8
Q_PER_KV = N_Q_HEADS // N_KV_HEADS
DQ = N_Q_HEADS * DH  # 2048
DK = N_KV_HEADS * DH  # 512
DV = DK
INTER = 8192  # SwiGLU width (not config.intermediate_size, which says 12288)
N_LAYERS = 16
VOCAB = 65536
RMS_EPS = 1e-5
ROPE_THETA = 1000000.0
GLU_ACT = "silu"
TIED_LM_HEAD = True

#: The attention layers; the rest are ShortConv. Not a modulo.
ATTN_LAYERS = (2, 5, 8, 10, 12, 14)
CONV_LAYERS = tuple(i for i in range(N_LAYERS) if i not in ATTN_LAYERS)
#: ShortConv: channels, and taps (the current position and the two before).
CONV_DIM = 2048
CONV_TAPS = 3
#: Rows of the pre-convolution signal a decode step needs from before it.
CONV_HALO = CONV_TAPS - 1

# "The capital of France is", with the tokenizer's BOS.
PROMPT = [1, 1098, 5706, 803, 4481, 856]
EXPECT_FIRST = 5242  # " Paris"
BOS = 1

#: The greedy continuation of `PROMPT`, first token included, of the float32
#: host reference on the Q4_0 weights (`lfm2_prefill.Lfm2Prefill`):
#: " Paris, but the region known for its wine production". Every token is
#: within the top 5 of the unquantized HF checkpoint (`LiquidAI/LFM2-1.2B`),
#: the worst at rank 4: Q4_0 moves this model's near-ties.
EXPECT_IDS = [5242, 521, 1203, 779, 4172, 2538, 875, 1352, 13559, 3893]
#: What the iGPU prefill and decode generate: the same.
EXPECT_IDS_IGPU = EXPECT_IDS
#: What the NPU superkernel decode generates, after the host, the iGPU
#: or the NPU prefill: " Paris, but the region that encompasses Paris is
#: known". Its bf16 arithmetic takes the unquantized checkpoint's own top
#: token at position 5, where the float32 reference on Q4_0 weights takes its
#: second. Within the HF top 5, worst rank 4.
EXPECT_IDS_SUPERKERNEL = [5242, 521, 1203, 779, 4172, 896, 46333, 5242, 856, 2538]
EXPECT_IDS_IGPU_PREFILL = EXPECT_IDS_SUPERKERNEL
EOS_IDS = (7, 2)  # <|im_end|>, <|endoftext|>

MODEL_DEFAULT = os.environ.get("Q4NX_MODEL_SOURCE", "LiquidAI/LFM2-1.2B")

if _SHARED not in sys.path:
    sys.path.insert(0, _SHARED)

import airsrc  # noqa: E402

AIR_PACKAGES = ("lfm2_1_2b_q4nx",)

#: HF names of a layer's Q4_0 projections, `[out, in]`.
ATTN_PROJ = dict(q="self_attn.q_proj", k="self_attn.k_proj", v="self_attn.v_proj",
                 o="self_attn.out_proj")  # fmt: skip
CONV_PROJ = dict(cin="conv.in_proj", o="conv.out_proj")
FFN_PROJ = dict(gate="feed_forward.w1", up="feed_forward.w3", down="feed_forward.w2")


def is_attn_layer(i):
    return i in ATTN_LAYERS


def _source(model=None):
    """mlir-air's safetensors reader over the checkpoint."""
    airsrc.add_air_paths(*AIR_PACKAGES)
    if airsrc.fused_decode_dir() not in sys.path:
        sys.path.insert(0, airsrc.fused_decode_dir())
    from q4_0_codec import HFModel

    return HFModel(model or MODEL_DEFAULT)


def quantize(w):
    """An HF projection `[N, K]` as Q4_0: `(q int8 [N, K], scale float32
    [N, K/32])`, `w ~= q * scale`, the scale rounded to bf16."""
    import numpy as np
    from ml_dtypes import bfloat16
    from q4_0_codec import requant_q4_0

    q, sc = requant_q4_0(np.asarray(w, np.float32))
    return q.view(np.int8), sc.astype(bfloat16).astype(np.float32)


def layer_projections(i):
    """`{key: HF tensor name}` of layer `i`'s Q4_0 projections."""
    names = {**(ATTN_PROJ if is_attn_layer(i) else CONV_PROJ), **FFN_PROJ}
    return {k: f"model.layers.{i}.{v}.weight" for k, v in names.items()}


def layer_host_tensors(hf, i):
    """Layer `i`'s unquantized tensors, float32: the two norms, and the
    per-head q/k norms or the depthwise taps `[CONV_DIM, CONV_TAPS]`, oldest
    position first."""
    import numpy as np

    p = f"model.layers.{i}."
    f = lambda n: np.asarray(hf.bf16(p + n), np.float32)  # noqa: E731
    out = dict(attn_norm=f("operator_norm.weight"), ffn_norm=f("ffn_norm.weight"))
    if is_attn_layer(i):
        out["q_norm"] = f("self_attn.q_layernorm.weight")
        out["k_norm"] = f("self_attn.k_layernorm.weight")
    else:
        out["taps"] = f("conv.conv.weight").reshape(CONV_DIM, CONV_TAPS)
    return out


def load_q4nx(model=None, n_layers=None):
    """Host weights, dequantized from Q4_0, for the reference forward.

    Returns a dict with `layers` (per layer the norms, `q_norm`/`k_norm` or
    `taps`, and each projection as float32 `[K, N]` for `y = x @ W`), `embed`
    (float32 `[VOCAB, D]`, also the LM head) and `final_norm`.
    """
    import numpy as np

    hf = _source(model)
    layers = []
    for i in range(n_layers or N_LAYERS):
        L = layer_host_tensors(hf, i)
        for key, name in layer_projections(i).items():
            q, sc = quantize(hf.bf16(name))
            L[key] = np.ascontiguousarray(
                (q.astype(np.float32) * np.repeat(sc, 32, 1)).T
            )
        layers.append(L)
    return dict(
        layers=layers,
        embed=np.asarray(hf.bf16("model.embed_tokens.weight"), np.float32),
        final_norm=np.asarray(hf.bf16("model.embedding_norm.weight"), np.float32),
    )


def _codec_b(w):
    """An HF projection `[N, K]` as Codec B chunks (uint8) of its Q4_0 codes:
    `u = q + 8` with `min = -8 * scale`, which bf16 holds exactly."""
    import numpy as np
    from proj_qmm_pack import pack_q4k_blocks

    q, sc = quantize(w)
    u = (q + 8).astype(np.uint8)
    return pack_q4k_blocks(u, sc, -8.0 * sc).view(np.uint8).reshape(-1)


def load_q4nx_packed(model=None, n_layers=None):
    """The projections as Codec B chunks, still packed, for the iGPU forward
    (`lfm2_prefill.Lfm2GpuDecode`), with the host tensors it needs.

    Per layer: `gate_up`, `down`, `o` and `qkv` (attention) or `cin`
    (ShortConv) as `(uint8 chunks, N, K)` for y = W x; the norms; `q_norm`,
    `k_norm` or `taps`. `embed` is a bfloat16 torch tensor.
    """
    import numpy as np
    import torch

    hf = _source(model)
    layers = []
    for i in range(n_layers or N_LAYERS):
        L = layer_host_tensors(hf, i)
        c = {k: _codec_b(hf.bf16(n)) for k, n in layer_projections(i).items()}
        if is_attn_layer(i):
            L["qkv"] = (np.concatenate([c["q"], c["k"], c["v"]]), DQ + DK + DV, D)
        else:
            L["cin"] = (c["cin"], 3 * CONV_DIM, D)
        L["o"] = (c["o"], D, DQ)
        L["gate_up"] = (np.concatenate([c["gate"], c["up"]]), 2 * INTER, D)
        L["down"] = (c["down"], D, INTER)
        layers.append(L)
    return dict(
        layers=layers,
        embed=torch.from_numpy(hf.bf16("model.embed_tokens.weight")).bfloat16(),
        final_norm=np.asarray(hf.bf16("model.embedding_norm.weight"), np.float32),
        lm_head=None,
    )


def rope_lut(seq_len, dtype=None):
    """[seq_len, DH] = [cos_0..cos_31, sin_0..sin_31] per position, bf16."""
    import numpy as np
    from ml_dtypes import bfloat16

    inv = 1.0 / (ROPE_THETA ** (np.arange(0, DH, 2, dtype=np.float64) / DH))
    ang = np.outer(np.arange(seq_len, dtype=np.float64), inv)
    return np.concatenate([np.cos(ang), np.sin(ang)], 1).astype(dtype or bfloat16)
