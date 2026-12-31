# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Muse Glimmer's decode as the harness takes it (`registry.ModelSpec.superkernel_decoder`): `decode.Decode` on
the iGPU, its KV cache the one the prefill writes (`muse_prefill.MusePrefill.attach_decoder`).
"""

from . import decode as D
from . import model as W


class SuperkernelDecoder:
    """dispatch(token, pos) -> the next token's logits (float32, on the host). `max_L`: the cache's rows, the
    prompt's and the generated tokens'."""

    def __init__(self, model=None, max_L=4096):
        self.w = W.Weights(model)
        self.kv = D.KVCache(W.N_LAYERS, max_L)
        self.decode = D.Decode(self.w, self.kv)

    def logits(self, x):
        """The logits of a prefill's last hidden row x."""
        return self.decode.head.logits(x).float().cpu()

    def dispatch(self, token, pos):
        return self.decode.step(token, pos).float().cpu()
