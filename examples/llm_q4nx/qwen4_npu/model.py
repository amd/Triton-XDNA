# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Qwen4-35B-A3B with its GEMMs on the NPU: qwen4_igpu's model on the CPU
(Triton's cpu backend, every operator its Triton kernel), its dense Q8
projections and routed experts on the device of `prefill.py`.

The LM head and the GDN layers' alpha and beta projections (32 rows) stay on
the CPU: a prompt needs the LM head on its last row only.
"""

import numpy as np
import torch
from triton.backends.amd_triton_npu.driver_scope import driver_scope

from qwen4_igpu import kernels as K
from qwen4_igpu.model import Igpu

from . import prefill as PF


class _Site:
    """A dense projection on the NPU, called as qwen4_igpu's QTensor is."""

    def __init__(self, g, site):
        self.g, self.site = g, site

    def __call__(self, x):
        y = self.g.linear(self.site, np.ascontiguousarray(x.numpy(), np.float32))
        return torch.from_numpy(y)


class NpuModel(Igpu):
    """forward(ids) as qwen4_igpu's, on the CPU and the NPU device in
    `dev_dir`; call it inside `driver_scope("cpu")` (see `run`)."""

    def __init__(self, w, W, dev_dir, layers=None, maxl=4096, resident=True):
        """resident: every layer's experts converted for the device at load
        (22.6 GB of packets), else a layer's at a time as it runs."""
        self.g = PF.Gemms(dev_dir)
        lays = list(range(W.N_LAYERS)) if layers is None else list(layers)
        self.experts = PF.Experts(
            self.g, w, min(maxl, self.g.max_len), lays if resident else None
        )
        super().__init__(w, W, layers, maxl, device="cpu")

    def _q(self, name, rows, Kd):
        if name == "lm_head.weight" or rows < 256 or self.w.kind(name) != "q8":
            return super()._q(name, rows, Kd)
        self.g.q8_site(name, self.w, [name], Kd)
        return _Site(self.g, name)

    def _experts(self, l):
        return {}

    def routed(self, l, x, idx, top):
        y = self.experts(
            l, np.ascontiguousarray(x.numpy(), np.float32), idx.numpy().astype(np.int64)
        )
        return torch.from_numpy(y)

    def run(self, ids, collect=None, lm=True):
        with driver_scope("cpu"):
            return self.forward(ids, collect, lm)
