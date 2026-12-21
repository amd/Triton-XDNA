# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Qwen4-35B-A3B's forward with its projections placed per site.

The model is mlir-air's float32 forward (`qwen4_35b_a3b_q4nx/reference.py`,
FastFlowLM's): hyper-connection mixers, Gated DeltaNet and attention layers,
the n-gram block, the indexer and the router run on the host, as they do in
mlir-air's prefill. Its matrix products are the hooks `Reference` exposes for
that prefill, and `Engine` sends each to the backend its placement names. A
token is decoded as a one-row forward on the state the prompt left.
"""

import importlib.util
import os
import sys

import torch

import airsrc

airsrc.register_air_examples()
_Q4 = os.path.join(str(airsrc.air_llms_root()), "qwen4_35b_a3b_q4nx")
if _Q4 not in sys.path:
    sys.path.insert(0, _Q4)

import qwen4_35b_a3b_q4nx_weights as W  # noqa: E402


def _air(name):
    """mlir-air's module `name` of the model's directory, under a name that
    cannot collide with this repository's (`reference`, `prefill`)."""
    spec = importlib.util.spec_from_file_location(
        f"qwen4_air_{name}", os.path.join(_Q4, f"{name}.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = _air("reference")

#: The matrix products of a layer, by the hook that makes them.
SITES = ("hc", "gdn_in", "attn_in", "out", "shared", "experts", "head")


class Engine(R.Reference):
    """`Reference` with each site's products on `placement[site]`: "cpu"
    (float32 on the host, the reference itself) or a backend object with the
    site's hook as a method."""

    def __init__(self, w, placement=None):
        super().__init__(w)
        self.placement = dict.fromkeys(SITES, "cpu")
        self.placement.update(placement or {})
        self.decode_rows = 64  # the NPU decoder's cache (`npu_decoder`)
        for b in self.placement.values():
            if b != "cpu":
                b.ref = self  # for the weights a backend reads off the host

    def _on(self, site):
        b = self.placement[site]
        return None if b == "cpu" else b

    def hc_down(self, key, m, xn):
        b = None if key is None else self._on("hc")  # the head mixer: the host's
        return super().hc_down(key, m, xn) if b is None else b.hc_down(key, m, xn)

    def hc_up(self, key, m, lo):
        b = None if key is None else self._on("hc")
        return super().hc_up(key, m, lo) if b is None else b.hc_up(key, m, lo)

    def gdn_in(self, l, x):
        b = self._on("gdn_in")
        return super().gdn_in(l, x) if b is None else b.gdn_in(l, x, self)

    def attn_in(self, l, x):
        b = self._on("attn_in")
        return super().attn_in(l, x) if b is None else b.attn_in(l, x, self)

    def out_proj(self, l, o):
        b = self._on("out")
        return super().out_proj(l, o) if b is None else b.out_proj(l, o)

    def shared_gu(self, l, x):
        b = self._on("shared")
        return super().shared_gu(l, x) if b is None else b.shared_gu(l, x)

    def shared_down(self, l, h):
        b = self._on("shared")
        return super().shared_down(l, h) if b is None else b.shared_down(l, h)

    def experts(self, l, x, idx, top):
        b = self._on("experts")
        if b is None:
            return super().experts(l, x, idx, top)
        return b.experts(l, x, idx, top)

    def moe(self, l, x):
        """`Reference.moe`, the experts and the shared expert in one call of
        a backend that has both and offers `moe`."""
        b = self._on("experts")
        if b is None or self._on("shared") is not b or not hasattr(b, "moe"):
            return super().moe(l, x)
        idx, top = self.route(l, x)
        gate = torch.sigmoid(x @ self.weights(l)["router"][1])
        return b.moe(l, x, idx, top, gate), (idx, top)

    def fast(self):
        """The forward that keeps the rows on the iGPU (`gpu_decode`), where
        every site is on the one iGPU backend; else None."""
        if not hasattr(self, "_fast"):
            self._fast = None
            bs = list(self.placement.values())
            if all(b is bs[0] for b in bs) and type(bs[0]).__name__ == "GpuBackend":
                from .gpu_decode import GpuDecode

                self._fast = GpuDecode(self, bs[0])
        return self._fast

    def npu_decoder(self):
        """`npu_decode.NpuDecode` (a token's layers and LM head as two
        dispatches of the NPU), where the placement is the NPU's and the
        host's; else None."""
        if not hasattr(self, "_npu"):
            self._npu = None
            bs = [b for b in self.placement.values() if b != "cpu"]
            # Not with host experts (`npu-cpu`): the decoder runs every routed
            # expert on the NPU.
            if bs and all(
                type(b).__name__ == "NpuBackend" and not b.x_rows for b in bs
            ):
                from .npu_decode import NpuDecode

                self._npu = NpuDecode(self, self.decode_rows)
        return self._npu

    def logits(self, ids):
        """The logits [VOCAB] (float32 numpy) after the tokens `ids`."""
        ids = [int(i) for i in ids]
        if self.fast() is not None:
            return self.fast().forward(ids)
        d = self.npu_decoder()
        if d is not None and len(ids) == 1 and self.pos:
            # (a first token has no prompt state to seed the decoder from)
            return d.step(ids[0])
        if d is not None and d.seeded is self.tokens:
            # (the decoder's tokens left the states on the device)
            raise RuntimeError("a prompt after decoded tokens: reset the engine first")
        b = self._on("head")
        if b is None:
            return self.forward(ids).numpy()
        return b.lm_head(self.head(self.forward(ids, lm=False)[-1:])).numpy()
