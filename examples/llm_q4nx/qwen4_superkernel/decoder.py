# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""`SuperkernelDecoder`: the interface the harness decodes through
(`registry.ModelSpec.superkernel_decoder`: constructor `(model=, max_L=)`,
`dispatch`, `close`).

Qwen4's layers keep more than a KV cache between tokens (Gated DeltaNet
states, conv histories, the n-gram block's history, the indexer's keys), and
the prefill's engine holds all of it. So the decoder runs a token through that
engine, on the devices its placement names; the prefill attaches it. With
`--backend npu` the engine's token is `npu_decode.NpuDecode`'s: the layers
and the LM head as two dispatches, seeded from the engine after the prompt.
"""

from .engine import W


class SuperkernelDecoder:
    def __init__(self, model=None, max_L=None, verbose=True):
        self.model = model
        self.maxL = self.ATTN_MAXL = max_L or 64
        self.engine = None
        # Past the indexer's dense reach the indexer picks each token's keys
        # (in the layer's own state, mid-dispatch), which this decode's
        # device attention cannot follow: mlir-air's decode schedule then
        # (`qwen4_air_decode`), the host answering each attention layer.
        self.long = None
        if self.maxL > W.IDX_POOL * W.IDX_TOPK:
            from qwen4_air_decode.decoder import SuperkernelDecoder as AirDecoder

            self.long = AirDecoder(model=model, max_L=self.maxL, verbose=verbose)

    def attach(self, engine):
        self.engine = engine
        if self.long is not None:
            return
        # the NPU decoder's cache: the positions asked for, in blocks of 16
        engine.decode_rows = max(64, -(-self.maxL // 16) * 16)

    def dispatch(self, tok, pos):
        """The logits [VOCAB] after token `tok` at position `pos`."""
        if self.long is not None:
            return self.long.dispatch(tok, pos)
        if self.engine.pos != pos:
            raise RuntimeError(f"decode at {pos}, the engine is at {self.engine.pos}")
        return self.engine.logits([tok])

    def close(self):
        self.engine = None
        if self.long is not None:
            self.long.close()
