# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Qwen4-35B-A3B's prefill behind the harness's prefill interface
(`qwen4_superkernel.engine`)."""

import numpy as np
import torch

from op_timer import OpTimer
from qwen4_superkernel import engine as E

W = E.W


class Qwen4Prefill:
    """The prefill class `harness.main` and `prefill_cli.main` take."""

    ENGINE = "triton"
    #: Where each site's matrix products run. Everything else of the model
    #: (mixers, recurrence, attention, indexer, router, n-gram block) is on
    #: the host.
    PLACEMENT = {
        "cpu": dict.fromkeys(E.SITES, "cpu"),
        "npu": dict.fromkeys(E.SITES, "npu"),
        # as npu, but the routed experts of one or two rows on the host
        # (Triton CPU kernels) beside the NPU's stream of the busier ones
        "npu-cpu": dict.fromkeys(E.SITES, "npu"),
        "gpu": dict.fromkeys(E.SITES, "gpu"),
        # the dense sites on the NPU, the routed experts on the iGPU
        "hetero": dict(dict.fromkeys(E.SITES, "npu"), experts="gpu", head="gpu"),
    }
    NPU_OPS = ()
    SAVES_KV_NPZ = False

    def __init__(self, backend="cpu", ops=None, n_layers=W.N_LAYERS, max_seq=None,
                 model=None, expect_model=None):  # fmt: skip
        if backend not in self.PLACEMENT:
            raise ValueError(f"backend {backend!r}: one of {tuple(self.PLACEMENT)}")
        if n_layers != W.N_LAYERS:
            raise ValueError(f"the Qwen4 prefill runs all {W.N_LAYERS} layers")
        self.backend, self.model = backend, model
        self.n_layers, self.max_seq = n_layers, max_seq
        self.enabled = set()
        self.timer = OpTimer(enabled=False)
        self.fingerprint = W.REVISION[:12]
        self.engine = self.dec = None
        self.current_context_length = 0

    def load_weights(self, model=None):
        self.w = W.Qwen4Q4nx(model or self.model)
        self.engine = self._engine()
        if self.dec is not None:
            self.dec.attach(self.engine)
            self._ready()

    def _engine(self):
        """The engine of the backend: on the NPU the fused prefill
        (`npu_prefill.NpuEngine`), else the placement's."""
        if self.backend in ("npu", "npu-cpu"):
            from qwen4_superkernel.npu import NpuBackend
            from qwen4_superkernel.npu_prefill import NpuEngine

            hx = self.backend == "npu-cpu"
            eng = NpuEngine(self.w, NpuBackend(self.w, host_experts=hx))
            eng.b.load_all(eng.layers)
            return eng
        return E.Engine(self.w, self._backends())

    def _ready(self):
        """The NPU decoder's devices built and their weights resident, ahead
        of the first token (a minute, the first time)."""
        d = self.engine.npu_decoder()
        if d is not None:
            d.build()
            d.lm_head(np.zeros(W.D, np.float32))

    def _backends(self):
        """The placement with each device's name replaced by its backend."""
        row, made = self.PLACEMENT[self.backend], {}
        if "npu" in row.values():
            from qwen4_superkernel.npu import NpuBackend

            made["npu"] = NpuBackend(self.w)
        if "gpu" in row.values():
            from qwen4_superkernel.igpu import GpuBackend

            made["gpu"] = GpuBackend(self.w)
        return {site: made.get(dev, dev) for site, dev in row.items()}

    def _device(self, op, backend=None):
        return self.PLACEMENT[backend or self.backend].get(op, "cpu")

    def make_npu_resident(self):
        """Nothing to convert: each backend packs its own weights."""

    def attach_decoder(self, dec):
        self.dec = dec
        if self.engine is not None:
            dec.attach(self.engine)
            self._ready()

    def prefill(self, ids):
        """The prompt's last position's logits [VOCAB] (float32)."""
        ids = [int(t) for t in np.asarray(ids).reshape(-1)]
        self.engine.reset()
        logits = self.engine.logits(ids)
        self.current_context_length = len(ids)
        return torch.from_numpy(np.asarray(logits, np.float32))

    def kv_view(self, L):
        return self.engine.kv[L]

    def clear_context(self):
        self.current_context_length = 0
        self.engine.reset()

    def suspend(self):
        pass
