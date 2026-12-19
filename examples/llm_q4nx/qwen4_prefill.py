# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Qwen4-35B-A3B's prefill behind the harness's prefill interface
(`qwen4_superkernel.engine`)."""

import time

import numpy as np
import torch

from op_timer import OpTimer
from qwen4_superkernel import engine as E

W = E.W


class Qwen4GpuDecode:
    """Greedy decode on the iGPU, a token a call, on the prefill's model."""

    def __init__(self, model):
        self.m = model

    def generate(self, first, n, eos=()):
        from qwen4_igpu import kernels as K

        out = [first]
        t0 = time.time()
        while len(out) < n and out[-1] not in eos:
            out.append(int(K.argmax(self.m.forward([out[-1]])).item()))
        dt, k = time.time() - t0, len(out) - 1
        print(
            f"[e2e] decode {k} tokens in {dt:.2f}s"
            + (f" ({1e3 * dt / k:.2f} ms/token)" if k else ""),
            flush=True,
        )
        return out


class Qwen4IgpuPrefill:
    """The prefill class `harness.main` takes for `--prefill-engine igpu`."""

    ENGINE = "igpu"
    PLACEMENT = {"npu": dict(attention="gpu", gemm="gpu", experts="gpu", router="gpu")}
    NPU_OPS = ()
    SAVES_KV_NPZ = False

    def __init__(self, backend="npu", ops=None, n_layers=None, max_seq=None,model=None, expect_model=None):  # fmt: skip
        self.W = W
        if n_layers not in (None, self.W.N_LAYERS):
            raise ValueError(f"the qwen4 prefill runs all {self.W.N_LAYERS} layers")
        self.backend, self.model = backend, model
        self.n_layers = self.W.N_LAYERS
        self.max_seq = max_seq or 8192
        self.enabled = set()
        self.timer = OpTimer(enabled=False)
        self.m = None
        self._kv_sink = None
        self.current_context_length = 0

    def load_weights(self, model=None):
        from qwen4_igpu.model import Igpu

        w = self.W.Qwen4Q4nx(model or self.model)
        self.m = Igpu(w, self.W, maxl=self.max_seq)
        self._gpu_decoder = Qwen4GpuDecode(self.m)

    @property
    def gpu_decoder(self):
        """The decoder continuing from this prefill's state on the device."""
        return self._gpu_decoder

    def _device(self, op, backend=None):
        return "gpu"

    def make_npu_resident(self):
        """Nothing to convert: the weights are on the iGPU."""

    def prefill(self, ids):
        """The prompt's last position's logits [VOCAB] (float32, on the host)."""
        ids = [int(t) for t in np.asarray(ids).reshape(-1)]
        self.m.reset()
        logits = self.m.forward(ids)
        self.current_context_length = len(ids)
        return logits.cpu()

    def clear_context(self):
        self.current_context_length = 0
        self.m.reset()


#: `--prefill-engine igpu` takes this class (harness.igpu_prefill_cls).
Qwen4IgpuPrefill.IGPU_PREFILL = Qwen4IgpuPrefill


def fused_handoff(m):
    """The prompt's state on qwen4_npu's model `m`, in `Reference.handoff`'s
    form: per attention layer its K and V rows [n, DK] and raw indexer keys,
    per GDN layer its conv history and state, the tokens and the n-gram
    block's history."""
    att = [l for l in m.layers if W.is_attention(l)]
    gdn = [l for l in m.layers if not W.is_attention(l)]
    n = m.pos
    f = lambda t: t.detach().float().cpu().numpy()  # noqa: E731
    return (
        [
            (
                f(m.state[l]["kc"][:n]).reshape(n, -1),
                f(m.state[l]["vc"][:n]).reshape(n, -1),
            )
            for l in att
        ],
        [f(m.state[l]["conv"]) for l in gdn],
        [f(m.state[l]["S"]) for l in gdn],
        list(m.tokens),
        f(m.ple_hist),
        [f(m.state[l]["raw"][:n]) for l in att],
    )


def seed_engine(e, state):
    """The engine `e` (a `Reference`) at the end of a prompt whose state
    `state` is, in `Reference.handoff`'s form: what its next token's forward,
    or the NPU decoder's `seed`, continues from."""
    kvs, convs, states, tokens, ple_hist, raws = state
    att = [l for l in e.layers if W.is_attention(l)]
    gdn = [l for l in e.layers if not W.is_attention(l)]
    n = len(tokens)
    f = lambda a: torch.from_numpy(np.ascontiguousarray(a, np.float32))  # noqa: E731
    e.reset()
    e.pos, e.tokens = n, list(tokens)
    for l, (k, v), raw in zip(att, kvs, raws):
        e.kv[l] = (f(k).reshape(n, W.NKV, W.DH), f(v).reshape(n, W.NKV, W.DH))
        e.idx_raw[l] = f(raw)
    for l, c, st in zip(gdn, convs, states):
        e.conv[l], e.state[l] = f(c), f(st)
    e.ple_hist = f(ple_hist)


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
    #: `--prefill-engine igpu` (harness.igpu_prefill_cls)
    IGPU_PREFILL = Qwen4IgpuPrefill

    def __init__(self, backend="cpu", ops=None, n_layers=W.N_LAYERS, max_seq=None,model=None, expect_model=None):  # fmt: skip
        if backend not in self.PLACEMENT:
            raise ValueError(f"backend {backend!r}: one of {tuple(self.PLACEMENT)}")
        if n_layers != W.N_LAYERS:
            raise ValueError(f"the Qwen4 prefill runs all {W.N_LAYERS} layers")
        self.backend, self.model = backend, model
        self.n_layers, self.max_seq = n_layers, max_seq
        self.enabled = set()
        self.timer = OpTimer(enabled=False)
        self.fingerprint = W.REVISION[:12]
        self.engine = self.dec = self.fused = None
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
        if self.backend == "npu":
            # the prompt on qwen4_npu's fused prefill device; the engine
            # (the decoder's state and LM head) seeded from it
            from qwen4_npu import prefill as PF
            from qwen4_npu.model import NpuModel
            from qwen4_superkernel.npu import NpuBackend
            from qwen4_superkernel.npu_prefill import NpuEngine

            built = PF.fused_prefill()
            print(
                f"[triton-fused-prefill] {built['build_dir']} "
                f"({'cached' if built['cached'] else 'built'})",
                flush=True,
            )
            maxl = min(self.max_seq or PF.MAX_LEN, PF.MAX_LEN)
            self.fused = NpuModel(self.w, W, built["build_dir"], maxl=maxl)
            return NpuEngine(self.w, NpuBackend(self.w))
        if self.backend == "npu-cpu":
            from qwen4_superkernel.npu import NpuBackend
            from qwen4_superkernel.npu_prefill import NpuEngine

            eng = NpuEngine(self.w, NpuBackend(self.w, host_experts=True))
            eng.b.load_all(eng.layers)
            return eng
        return E.Engine(self.w, self._backends())

    def _ready(self):
        """The NPU decoder's devices built and their weights resident, ahead
        of the first token (a minute, the first time)."""
        if getattr(self.dec, "long", None) is not None:
            return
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
        long = getattr(self.dec, "long", None)
        if long is not None and self.fused is None:
            raise RuntimeError(
                f"past position {W.IDX_POOL * W.IDX_TOPK} the decode is "
                "mlir-air's schedule, which takes the prompt's state from the "
                "NPU prefill: --backend npu"
            )
        if self.fused is not None:
            self.fused.reset()
            res = self.fused.run(ids, lm=False)
            state = fused_handoff(self.fused)
            last = res[-1:].detach().float().cpu()
            if long is not None:
                # mlir-air's decode: its head mixer and LM head, as its driver
                long.seed(*state)
                logits = long.head(long.head_mix(last.numpy().reshape(W.HC, W.D)))
            else:
                seed_engine(self.engine, state)
                logits = self.engine.b.lm_head(self.engine.head(last)).numpy()
        else:
            logits = self.engine.logits(ids)
        self.current_context_length = len(ids)
        return torch.from_numpy(np.asarray(logits, np.float32))

    def kv_view(self, L):
        return self.engine.kv[L]

    def clear_context(self):
        self.current_context_length = 0
        self.engine.reset()
        if self.fused is not None:
            self.fused.reset()

    def suspend(self):
        pass
