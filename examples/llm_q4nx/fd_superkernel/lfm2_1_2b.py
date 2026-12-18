# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""LFM2-1.2B's superkernel decode: the registry's entry for it.

Its waves are of two kinds: an attention layer (arm 1), as the other models'
here, and a ShortConv layer (arm 2), whose first phase is the in-projection
and whose mixer is the conv core (`wave.conv_core`). So the decoder keeps a
KV slab for each attention layer and a state slab for each ShortConv layer,
and a prefill seeds both (`seed`).
"""

import os
import time

import numpy as np
import torch
from ml_dtypes import bfloat16
from q4_blocks import bf, bf_tensor

from . import select

select("lfm2-1.2b")

from .decoder import SCRIPTS, _bf16_view  # noqa: E402
from .decoder import SuperkernelDecoder as _Decoder  # noqa: E402


class SuperkernelDecoder(_Decoder):
    """`layers` and `lm` are for stage tests: the model's layers to run as
    the dispatch's waves (all of them), and whether the LM head follows
    (without it, `dispatch_x` returns the last layer's output)."""

    CS = 5  # the ShortConv state's buffer argument

    def __init__(self, model=None, max_L=None, verbose=True, layers=None, lm=True):
        from . import geom as G
        from . import pack as K
        from .wave import slab_offsets

        qw = G.W
        self.qw, self.G = qw, G
        self.maxL = self.ATTN_MAXL = max(128, 1 << ((max_L or 1) - 1).bit_length())
        D, CD = qw.D, G.CD
        t0 = time.time()
        model = model or os.environ.get("Q4NX_MODEL_SOURCE") or G.S["default_source"]
        m = qw.open_weight_source(model)
        self.layers = list(range(G.NDEC)) if layers is None else list(layers)
        nl, NL = len(self.layers), (G.NL if lm else 0)
        self.nl, self.lm = nl, lm
        attn = [qw.is_attn_layer(L) for L in self.layers]
        self.arms = tuple(1 if a else 2 for a in attn) + (0,) * NL
        W = [
            K.pack_wave(K.phase_mats(m, L), arm)
            for L, arm in zip(self.layers, self.arms)
        ]
        if lm:
            head = K.lm_q4(m, G.VOCAB)
            W += [K.pack_wave([K.lm_mats(head, c)], 0) for c in range(NL)]
        rms = []
        for L in self.layers:
            rms += list(m.layer_rms(L))
        # the final norm as an LM wave's first D
        rms += [m.bf16("model.norm.weight"), np.zeros(D, np.float32)]
        self.embed = np.asarray(m.bf16("model.embed_tokens.weight"), bfloat16)
        # the waves with attention and their qk-norms; the ShortConv waves
        self.attn = [i for i in range(nl) if attn[i]]
        self.conv = [i for i in range(nl) if not attn[i]]
        self.rw = {i: m.layer_qk_norm(self.layers[i]) for i in self.attn}
        self.RS = self.maxL * G.GW
        # a slab per layer of its kind, then a scratch one the other waves
        # append to
        na, nc = len(self.attn), len(self.conv)
        kvapp = [na] * (nl + NL)
        cvs = [nc] * (nl + NL)
        for s, i in enumerate(self.attn):
            kvapp[i] = s
        for s, i in enumerate(self.conv):
            cvs[i] = s
        cs = np.zeros((nc + 1, 6, CD), np.float32)
        for s, i in enumerate(self.conv):
            cs[s, 3:] = m.conv_taps(self.layers[i]).T
        self.args = [
            bf_tensor(np.zeros(D + NL * G.LM_ROWS)),  # XL
            bf_tensor(np.concatenate(rms)),  # RMS
            torch.from_numpy(np.concatenate(W)),  # W
            bf_tensor(np.zeros(nl * G.ROPE_W)),  # ROPE
            bf_tensor(np.zeros((na + 1) * 2 * G.NGRP * self.RS)),  # KV
        ]
        self.wx = dict(CS=bf_tensor(cs.reshape(-1)))
        self.kw = dict(
            ARMS=self.arms,
            SLABS=slab_offsets(self.arms),
            KVAPP=tuple(kvapp),
            CVS=tuple(cvs),
            NDEC=nl,
            NW=nl + NL,
            S=os.path.join(SCRIPTS, "proj_aie2p.mlir"),
            SM=os.path.join(SCRIPTS, "attn_aie2p.mlir"),
            MAXL=self.maxL,
        )
        self.res = None
        # build (or take the cached build), and put the weights on the device,
        # now rather than in the first token; a seed replaces what this writes
        self.dispatch_x(np.zeros(D, bfloat16), 0)
        if verbose:
            print(
                f"[superkernel] model packed in {time.time() - t0:.0f} s, "
                f"KV for {self.maxL} positions"
            )

    def _buf(self, i):
        if self.res is not None:
            return self.res.tensors[i]
        return self.wx["CS"] if i == self.CS else self.args[i]

    def seed(self, k, v, s, P):
        """A prefill's state for positions [0, P): roped K and raw V, [6, P,
        DK] by attention layer, and the ShortConv layers' [10, 2, CD], the
        signal of positions P - 2 and P - 1."""
        from lfm2_prefill import ATTN_SLOT, CONV_SLOT

        G, RS, NG, CD = self.G, self.RS, self.G.NGRP, self.G.CD
        if P >= self.maxL:
            raise ValueError(f"P={P} does not fit a KV cache of {self.maxL}")
        a = _bf16_view(self._buf(self.KV))
        a[:] = 0
        for slot, i in enumerate(self.attn):
            src = ATTN_SLOT[self.layers[i]]
            for g in range(NG):
                cols = slice(g * G.GW, (g + 1) * G.GW)
                for r, rows in ((g, k[src]), (NG + g, v[src])):
                    o = (slot * 2 * NG + r) * RS
                    rows = np.asarray(rows[:P, cols], np.float32)
                    a[o : o + P * G.GW] = bf(rows).reshape(-1).astype(bfloat16)
        c = _bf16_view(self._buf(self.CS)).reshape(-1, 6, CD)
        for slot, i in enumerate(self.conv):
            st = np.asarray(s[CONV_SLOT[self.layers[i]]], np.float32)
            c[slot, :3] = 0
            c[slot, (P - 2) % 3] = bf(st[0]).astype(bfloat16)
            c[slot, (P - 1) % 3] = bf(st[1]).astype(bfloat16)
        if self.res is not None:
            from triton.backends.amd_triton_npu.npu_runner import sync_to

            sync_to(self.res.bos[self.KV])
            sync_to(self.res.bos[self.CS])

    def seed_kv(self, fk, fv, P):
        raise TypeError("LFM2's decoder takes a ShortConv state too: use seed()")

    def dispatch_x(self, x, p):
        """The waves on x [D] at position `p`. Returns the logits [VOCAB], or
        without the LM head the last layer's output [D]."""
        qw, G = self.qw, self.G
        if not 0 <= p < self.maxL:
            raise ValueError(f"position {p} is outside [0, {self.maxL - 1}]")
        _bf16_view(self._buf(self.XL))[: qw.D] = x
        rope = _bf16_view(self._buf(self.ROPE))
        for i in self.attn:
            w = qw.rope_w_layer(p, self.layers[i], *self.rw[i])
            rope[i * G.ROPE_W : (i + 1) * G.ROPE_W] = w
        if self.res is None:
            self._first(p)
        else:
            self.res.run(p, to=(self.XL, self.ROPE), back=(self.XL,))
        out = self._buf(self.XL)
        out = out[qw.D : qw.D + G.VOCAB] if self.lm else out[: qw.D]
        return out.to(torch.float32).numpy()

    def dispatch(self, tok, p):
        """Token `tok` at position `p`: appends its state and returns the
        logits [VOCAB]."""
        return self.dispatch_x(self.embed[tok], p)
