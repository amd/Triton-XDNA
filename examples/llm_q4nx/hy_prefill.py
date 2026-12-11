# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""`HyMemoryPrefill`: the Hy-Memory-30B-A3B prefill as the harness and
`prefill_cli` run a model's prefill class.

The prompt goes through `hy_superkernel.prefill.HyPrefill` on its device,
built from Triton and cached by `hy_superkernel.prefill.fused_prefill`, with
the experts' weights resident. When the harness hands it the superkernel
decoder (`attach_decoder`, before the prefill), the prompt's K and V go into
the decoder's cache and the first token's logits come from the decoder's LM
head on the prompt's last row, as mlir-air's Hy driver takes them. Without one
(`--prefill-only`) the logits are the CPU's, as mlir-air's prefill.py checks
its own.
"""

import numpy as np
import torch

from hy_superkernel import geom as GE
from hy_superkernel import prefill as HP
from op_timer import OpTimer

W = GE.W


class HyMemoryPrefill:
    """The prefill class `harness.main` and `prefill_cli.main` take."""

    ENGINE = "triton-fused"
    #: Every op on the device; the router, the experts' gathers and their
    #: scatter-add on the host, as Triton CPU kernels. One row, so `--backend`
    #: has one choice.
    PLACEMENT = {"npu": dict(attention="npu", gemm="npu", experts="npu", router="cpu")}
    NPU_OPS = ()
    SAVES_KV_NPZ = False

    def __init__(self, backend="npu", ops=None, n_layers=W.N_LAYERS, max_seq=None,
                 model=None, expect_model=None):  # fmt: skip
        if backend not in self.PLACEMENT:
            raise ValueError(f"backend {backend!r}: the Hy prefill runs on the npu")
        if n_layers != W.N_LAYERS:
            raise ValueError(f"the Hy prefill runs all {W.N_LAYERS} layers")
        self.backend, self.model = backend, model
        self.n_layers, self.max_seq = n_layers, max_seq
        self.enabled = set()
        self.timer = OpTimer(enabled=False)
        built = HP.fused_prefill()
        print(
            f"[triton-fused-prefill] {built['build_dir']} "
            f"({'cached' if built['cached'] else 'built'})",
            flush=True,
        )
        self.build_dir = built["build_dir"]
        self.fingerprint = self.build_dir.rsplit("_", 1)[-1][:12]
        self.pf = self.dec = None
        self.current_context_length = 0

    def load_weights(self, model=None):
        self.w = W.HyMemoryQ4nx(model or self.model)
        self.pf = HP.HyPrefill(self.build_dir, self.w, None, "resident")

    def _device(self, op, backend=None):
        return "npu"

    def make_npu_resident(self):
        """Nothing to convert: the weights are packed for the device."""

    def attach_decoder(self, dec):
        """The decoder the prompt's K and V go into, and whose LM head gives
        the first token's logits."""
        self.dec = dec

    def prefill(self, ids):
        """The prompt's last position's logits [VOCAB] (float32)."""
        ids = [int(t) for t in np.asarray(ids).reshape(-1)]
        n = len(ids)
        self.pf.times = {}
        x = self.pf.prefill(ids)
        if self.timer.enabled:
            self.timer.records += [(k, s * 1e3) for k, s in self.pf.times.items()]
        self.current_context_length = n
        if self.dec is not None:
            self.dec.seed_kv(*self.kv_stack(), n)
            logits = self.dec.head(x[-1], n - 1)
            # its hw context slows the decode's dispatches; prefill() resumes it
            self.pf.suspend()
        else:
            v = x[-1].astype(np.float32)
            v = v / np.sqrt(np.mean(v * v) + W.EPS)
            fn = np.asarray(self.w.final_norm(), np.float32)
            logits = np.asarray(self.w.lm_head, np.float32) @ (v * fn)
        return torch.from_numpy(np.asarray(logits, np.float32))

    def kv_stack(self):
        """The prompt's K and V: bf16 bits (uint16) [N_LAYERS, P, DK] each."""
        k, v = self.pf.kv_rows()
        return np.stack(k), np.stack(v)

    def kv_view(self, L):
        return self.pf.kv_view(L)

    def clear_context(self):
        self.current_context_length = 0
        self.pf.clear_context()

    def suspend(self):
        self.pf.suspend()
