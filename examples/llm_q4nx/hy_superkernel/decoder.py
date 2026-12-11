# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""`SuperkernelDecoder`: the Hy-Memory decode as mlir-air's `load` builds it,
behind the interface of the other models' superkernel decoders (constructor
`(model=, max_L=)`, `seed_kv`, `dispatch`, `close`; see
`registry.ModelSpec.superkernel_decoder`).

The 48 layers (`layer.decode`, 12 waves of 4 layers a launch) and the LM head
(`lm_head.lm_head`) are each a full ELF whose buffers stay on the device, the
KV cache with them. Their hw_contexts take turns without an xclbin switch.
"""

import contextlib
import os

import numpy as np
import torch
from ml_dtypes import bfloat16

from . import geom as G
from . import lm_head as LH
from .host import Inputs, as_f32, bf16_tensor
from .layer import decode

W = G.W
PW = 4  # layers a wave
_SK = os.path.join(os.path.dirname(os.path.dirname(__file__)), "gemma4_superkernel")
PROJ = os.path.join(_SK, "proj_aie2p.mlir")
ATTN = os.path.join(_SK, "attn_aie2p.mlir")


@contextlib.contextmanager
def _npu():
    """How the decode's kernels are built and run: full ELFs, no bf16
    emulation, on the NPU driver."""
    from triton.backends.amd_triton_npu.config import config_context
    from triton.backends.amd_triton_npu.driver_scope import driver_scope

    with config_context(bf16_emulation=False, output_format="elf"):
        with driver_scope("npu"):
            yield


class SuperkernelDecoder:
    """The decode and the LM head for sequences of up to `max_L` tokens (the
    cache in blocks of 16 positions). Built, and their buffers made resident,
    on construction."""

    def __init__(self, model=None, max_L=None, verbose=True):
        self.w = w = W.HyMemoryQ4nx(model)
        self.nl = nl = W.N_LAYERS
        self.rows = rows = (max(max_L or 64, 1) + 15) // 16 * 16
        self.maxL = self.ATTN_MAXL = rows
        self._kv_dirty = False
        inp = self.inp = Inputs(w, list(range(nl)), rows)
        fnw = bf16_tensor(np.asarray(w.final_norm()).astype(bfloat16))
        wl = torch.from_numpy(
            LH.pack_weights(w.raw("lm_head.weight")).view(np.int8).reshape(-1)
        )
        y = torch.zeros(LH.NCOL * LH.NRD * LH.NROW * LH.RB, dtype=torch.bfloat16)
        nw = nl // PW
        xs = torch.zeros((nw + 1) * PW * G.D, dtype=torch.bfloat16)
        # x in at [0][PW - 1], the last layer's out at [nw][PW - 1]
        self.x_in, self.x_out = (PW - 1) * G.D, (nw * PW + PW - 1) * G.D
        self.xl = torch.zeros(G.D, dtype=torch.bfloat16)
        # built on an empty cache at position 0, as mlir-air's load; the
        # first launch runs them once
        args = (inp.we, xs, inp.wd, inp.m, inp.rw(0), inp.kv, 0)
        dkw = dict(NW=nw, PW=PW, KVROWS=rows, S=PROJ, SM=ATTN)
        with _npu():
            self.dec = decode[(1,)](*args, **dkw).run.launch.resident(*args)
            inp.we = inp.wd = None
            self.lm = LH.lm_head[(1,)](self.xl, fnw, wl, y, 0, S=PROJ)
            self.lm = self.lm.run.launch.resident(self.xl, fnw, wl, y, 0)
        if verbose:
            print(f"[hy-superkernel] decode built for {rows} positions", flush=True)

    def seed_kv(self, fk, fv, P):
        """Positions 0..P-1 of the cache from a prefill: `fk[j]`, `fv[j]`
        layer j's K and V rows [P, DK], bf16 (or its bits as uint16). They
        go to the device with the next dispatch."""
        if P > self.rows:
            raise ValueError(f"{P} positions do not fit a {self.rows}-row cache")
        kv = self.dec.tensors[5].view(self.nl, 2, self.rows, G.DK)
        for j in range(self.nl):
            for h, r in enumerate((fk[j], fv[j])):
                bits = np.ascontiguousarray(r[:P]).view(np.uint16)
                kv[j, h, :P] = torch.from_numpy(bits).view(torch.bfloat16)
        self._kv_dirty = True

    def head(self, x, p):
        """The logits [VOCAB] (float32) of the hidden state x at position p:
        a bf16 tensor [D], or float32 rounded to bf16."""
        if not isinstance(x, torch.Tensor):
            x = bf16_tensor(np.asarray(x, np.float32))
        self.lm.tensors[0].copy_(x)
        with _npu():
            self.lm.run(p, to=[0], back=[3])
        return LH.unpack_logits(as_f32(self.lm.tensors[3]))

    def dispatch(self, tok, p):
        """Token `tok` at position `p` through the 48 layers, its K and V
        appended at row p; returns the logits [VOCAB] (float32)."""
        if not 0 <= p < self.rows:
            raise ValueError(f"position {p} is outside [0, {self.rows - 1}]")
        x = bf16_tensor(np.asarray(self.w.embed([tok]), np.float32)[0])
        dec = self.dec
        dec.tensors[1][self.x_in : self.x_in + G.D] = x
        dec.tensors[4].copy_(self.inp.rw(p))
        # buffers: WE, X, WD, M, RW, KV
        with _npu():
            dec.run(p, to=[1, 4, 5] if self._kv_dirty else [1, 4], back=[1])
        self._kv_dirty = False
        self.xl.copy_(dec.tensors[1][self.x_out : self.x_out + G.D])
        return self.head(self.xl, p)

    def close(self):
        self.dec = self.lm = None
