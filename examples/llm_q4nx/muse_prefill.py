# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Muse Glimmer 1.5 30B's prefill as `harness.main` and `prefill_cli.main` take it: `muse_superkernel.prefill`
on the NPU, its devices built on first use and cached (`muse_superkernel.build.fused_prefill`).

The prompt's K and V rows go to the decoder's cache when one is attached (the harness's superkernel decode,
`muse_superkernel.decoder`), and the first token's logits come from its LM head; without one, from an LM head
of the prefill's own on the iGPU.

`--prefill-engine igpu --decode gpu` takes `MuseIgpuPrefill`: the prompt on the iGPU
(`muse_superkernel.igpu_prefill`), and the decode from the cache it leaves there.
"""

import time

import numpy as np

from muse_superkernel import build as B
from muse_superkernel import decode as D
from muse_superkernel import model as W
from muse_superkernel import prefill as P
from muse_superkernel.igpu_prefill import IgpuPrefill
from op_timer import OpTimer


class MusePrefill:
    ENGINE = "triton-fused"
    #: the GEMMs and the attention on the NPU, the steps between them on the host
    PLACEMENT = {"npu": {"matmul": "npu"}}
    NPU_OPS = ()
    SAVES_KV_NPZ = False

    def __init__(
        self,
        backend="npu",
        ops=None,
        n_layers=W.N_LAYERS,
        max_seq=None,
        model=None,
        expect_model=None,
    ):
        if backend not in self.PLACEMENT:
            raise ValueError(f"backend {backend!r}: one of {tuple(self.PLACEMENT)}")
        if n_layers != W.N_LAYERS:
            raise ValueError(f"the Muse prefill runs all {W.N_LAYERS} layers")
        self.backend, self.model = backend, model
        self.enabled = set()
        self.timer = OpTimer(enabled=False)
        self.fingerprint = W.REVISION[:12]
        self.pf = self.dec = self.head = None

    def load_weights(self, model=None):
        self.w = W.Weights(model or self.model)
        built = B.fused_prefill()
        print(
            f"[triton-fused-prefill] {built['build_dir']} "
            f"({'cached' if built['cached'] else 'built'})",
            flush=True,
        )
        kv = self.dec.kv if self.dec is not None else None
        self.pf = P.Prefill(built["build_dir"], self.w, kv=kv)

    def _device(self, op, backend=None):
        return self.PLACEMENT[backend or self.backend].get(op, "cpu")

    def make_npu_resident(self):
        """Nothing to convert: the prefill packs its own weights."""

    def attach_decoder(self, dec):
        self.dec = dec
        if self.pf is not None:
            self.pf.kv = dec.kv

    def clear_context(self):
        """Nothing kept between prompts."""

    def prefill(self, ids):
        """The prompt's last position's logits [VOCAB] (float32, on the host)."""
        x = self.pf.prefill(ids)
        if self.dec is not None:
            return self.dec.logits(x[-1])
        if self.head is None:
            self.head = D.Head(self.w)
        return self.head.logits(x[-1]).float().cpu()


class MuseGpuDecode:
    """Greedy decode on the iGPU (`muse_superkernel.decode.Decode`), a token a call, from the cache the iGPU
    prefill wrote."""

    def __init__(self, prefiller):
        self.pf = prefiller

    def generate(self, first, n, eos=()):
        dec, pos = self.pf.dec, self.pf.current_context_length
        out = [first]
        t0 = time.time()
        while len(out) < n and out[-1] not in eos:
            out.append(int(dec.step(out[-1], pos).argmax()))
            pos += 1
        dt, k = time.time() - t0, len(out) - 1
        print(
            f"[e2e] decode {k} tokens in {dt:.2f}s"
            + (f" ({1e3 * dt / k:.2f} ms/token)" if k else ""),
            flush=True,
        )
        return out


class MuseIgpuPrefill:
    """The prefill class `harness.main` takes for `--prefill-engine igpu`."""

    ENGINE = "igpu"
    PLACEMENT = {"npu": {"matmul": "gpu"}}
    NPU_OPS = ()
    SAVES_KV_NPZ = False

    def __init__(
        self,
        backend="npu",
        ops=None,
        n_layers=W.N_LAYERS,
        max_seq=None,
        model=None,
        expect_model=None,
    ):
        if n_layers not in (None, W.N_LAYERS):
            raise ValueError(f"the Muse prefill runs all {W.N_LAYERS} layers")
        self.backend, self.model = backend, model
        self.max_seq = max_seq or 8192
        self.enabled = set()
        self.timer = OpTimer(enabled=False)
        self.fingerprint = W.REVISION[:12]
        self.current_context_length = 0
        self.dec = self.pf = None

    def load_weights(self, model=None):
        w = W.Weights(model or self.model)
        self.dec = D.Decode(w, D.KVCache(W.N_LAYERS, self.max_seq))
        self.pf = IgpuPrefill(self.dec)
        self._gpu_decoder = MuseGpuDecode(self)

    @property
    def gpu_decoder(self):
        """The decoder continuing from this prefill's cache."""
        return self._gpu_decoder

    def _device(self, op, backend=None):
        return "gpu"

    def make_npu_resident(self):
        """Nothing to convert: the weights are on the iGPU."""

    def prefill(self, ids):
        """The prompt's last position's logits [VOCAB] (float32, on the host)."""
        ids = [int(t) for t in np.asarray(ids).reshape(-1)]
        logits = self.pf.logits(ids)
        self.current_context_length = len(ids)
        return logits.float().cpu()

    def clear_context(self):
        self.current_context_length = 0


#: `--prefill-engine igpu` (harness.igpu_prefill_cls)
MusePrefill.IGPU_PREFILL = MuseIgpuPrefill
