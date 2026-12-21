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
        self.verbose = verbose
        # mlir-air's decode (`use_air_decode`), where the prefill asks for it
        self.long = None

    def past_dense_reach(self):
        """Whether the positions asked for go past the indexer's dense reach,
        where it picks each token's keys (in the layer's own state,
        mid-dispatch), which the NPU decode's device attention cannot follow."""
        return self.maxL > W.IDX_POOL * W.IDX_TOPK

    def use_air_decode(self):
        """Decode as mlir-air's decode schedule (`qwen4_air_decode`): the host
        answers each attention layer with the keys the indexer selects. The
        NPU prefill seeds it."""
        from qwen4_air_decode.decoder import SuperkernelDecoder as AirDecoder

        self.long = AirDecoder(model=self.model, max_L=self.maxL, verbose=self.verbose)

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
