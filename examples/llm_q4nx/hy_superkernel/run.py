# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The Hy-Memory decode as mlir-air's `load` builds it: the 48 layers
(`layer.decode`, 12 waves of 4 layers a launch) and the LM head
(`lm_head.lm_head`), each a full ELF whose buffers stay on the device, the
KV cache with them. Their hw_contexts take turns without an xclbin switch.

    with HyDecoder(w, rows) as dec:
        for pos, tok in enumerate(ids):
            nxt = dec.step(tok, pos)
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


class HyDecoder:
    """The decode and the LM head for a cache of `rows` positions (a multiple
    of 16). Built, and their buffers made resident, on entering the context;
    `step` then runs one token through the layers and the head."""

    def __init__(self, w, rows):
        assert rows % 16 == 0, rows
        self.w, self.rows = w, rows
        self.nl = W.N_LAYERS
        self._stack = contextlib.ExitStack()
        self._kv_dirty = False

    def __enter__(self):
        from triton.backends.amd_triton_npu.config import config_context
        from triton.backends.amd_triton_npu.driver_scope import driver_scope

        w, nl, rows = self.w, self.nl, self.rows
        self._stack.enter_context(
            config_context(bf16_emulation=False, output_format="elf")
        )
        self._stack.enter_context(driver_scope("npu"))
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
        self.dec = decode[(1,)](*args, **dkw).run.launch.resident(*args)
        inp.we = inp.wd = None
        self.lm = LH.lm_head[(1,)](self.xl, fnw, wl, y, 0, S=PROJ).run.launch.resident(
            self.xl, fnw, wl, y, 0
        )
        return self

    def __exit__(self, *exc):
        self._stack.close()
        return False

    def seed_kv(self, k, v, n):
        """Positions 0..n-1 of the cache from a prefill: `k[j]`, `v[j]` the
        layer's rows as bf16 bits (uint16, n x DK). They go to the device
        with the next step."""
        kv = self.dec.tensors[5].view(self.nl, 2, self.rows, G.DK)
        for j in range(self.nl):
            for h, r in enumerate((k[j], v[j])):
                kv[j, h, :n] = torch.from_numpy(np.ascontiguousarray(r)).view(
                    torch.bfloat16
                )
        self._kv_dirty = True

    def head(self, x, pos):
        """The greedy token after the hidden state x (bf16, D) at pos."""
        self.lm.tensors[0].copy_(x)
        self.lm.run(pos, to=[0], back=[3])
        return int(np.argmax(LH.unpack_logits(as_f32(self.lm.tensors[3]))))

    def step(self, tok, pos, head=True):
        """Token `tok` at position `pos` through the 48 layers (its K and V
        into the cache), then the LM head: the greedy next token, or None
        with head=False (a prompt token whose successor is known)."""
        x = bf16_tensor(np.asarray(self.w.embed([tok]), np.float32)[0])
        dec = self.dec
        dec.tensors[1][self.x_in : self.x_in + G.D] = x
        dec.tensors[4].copy_(self.inp.rw(pos))
        # buffers: WE, X, WD, M, RW, KV
        dec.run(pos, to=[1, 4, 5] if self._kv_dirty else [1, 4], back=[1])
        self._kv_dirty = False
        if not head:
            return None
        self.xl.copy_(dec.tensors[1][self.x_out : self.x_out + G.D])
        return self.head(self.xl, pos)


def main(doc=None):
    """The example's driver, as mlir-air's hy_memory_30b_a3b_q4nx_inference.py:
    with --fused-dir, the prompt through the prefill (`prefill.HyPrefill`), its
    K and V into the decode's cache and the LM head on its last row for the
    first token; otherwise the prompt a token at a time through the decode.
    Then --gen greedy tokens, each checked against mlir-air's CPU reference
    given the same tokens before it (unless --no-ref)."""
    import argparse
    import json
    import sys
    import time

    ap = argparse.ArgumentParser(
        description=doc, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--prompt", default="The capital of France")
    ap.add_argument(
        "--prompt-len", type=int, default=0, help="repeat the prompt to N tokens"
    )
    ap.add_argument(
        "--fused-dir",
        help="prefill on this build (python -m hy_superkernel.prefill build)",
    )
    ap.add_argument(
        "--warm", action="store_true", help="prefill once untimed before timing"
    )
    ap.add_argument("--gen", type=int, default=8, help="tokens to generate")
    ap.add_argument("--maxl", type=int, default=64, help="context the build holds")
    ap.add_argument("--no-ref", action="store_true", help="skip the CPU reference")
    a = ap.parse_args()
    w = W.HyMemoryQ4nx()
    tok = w.tokenizer()
    ids = tok.encode(a.prompt).ids
    if a.prompt_len:
        ids = (ids * (a.prompt_len // len(ids) + 1))[: a.prompt_len]
    n = len(ids)
    rows = (a.maxl + 15) // 16 * 16
    if n + a.gen > rows:
        ap.error(f"{n} prompt tokens and {a.gen} more exceed --maxl {a.maxl}")
    pf = None
    if a.fused_dir:
        from .prefill import HyPrefill

        manifest = os.path.join(a.fused_dir, "manifest.json")
        if not os.path.isfile(manifest):
            sys.exit(f"{a.fused_dir}: no prefill build (hy_superkernel.prefill build)")
        with open(manifest) as f:
            if n <= json.load(f)["max_len"]:
                pf = HyPrefill(a.fused_dir, w, None, "resident")
    ref = None
    if not a.no_ref:
        from reference import Reference

        # before the NPU's arrays are made
        ref = Reference(w)
    toks, ok, times = list(ids), True, []

    def check(i, nxt, new):
        nonlocal ok
        if ref is not None:
            want = int(ref.forward(new).argmax())
            ok &= nxt == want
            print(f"L={i + 1}: next {nxt} (reference {want})", flush=True)

    t0 = time.time()
    with HyDecoder(w, rows) as dec:
        print(f"compiled and loaded in {time.time() - t0:.0f}s", flush=True)
        first, t_prefill = 0, 0.0
        if pf is not None:
            if a.warm:
                pf.prefill(ids)
            t1 = time.perf_counter()
            x = pf.prefill(ids)
            dec.seed_kv(*pf.kv_rows(), n)
            nxt = dec.head(bf16_tensor(x[-1]), n - 1)
            t_prefill = time.perf_counter() - t1
            # its hw context slows the decode's dispatches; prefill() resumes it
            pf.suspend()
            first = n
            print(f"prefill of {n} tokens: {t_prefill:.3f}s")
            check(n - 1, nxt, ids)
            if a.gen > 0:
                toks.append(nxt)
        for i in range(first, n + a.gen - 1):
            t1 = time.perf_counter()
            nxt = dec.step(toks[i], i)
            times.append(time.perf_counter() - t1)
            check(i, nxt, toks[i : i + 1])
            if i + 1 >= n:
                toks.append(nxt)
    print(repr(a.prompt), "->", repr(tok.decode(toks[n:])))
    n_prompt = n - first
    print(f"Time to first token (TTFT): {t_prefill + sum(times[:n_prompt]):.3f}s")
    if len(times) > n_prompt:
        gen = np.median(times[n_prompt:]) * 1e3
        print(f"Decode: median {gen:.2f} ms ({1e3 / gen:.2f} tok/s)")
    if ref is None:
        print("PASS! (no reference)")
        return 0
    print("PASS!" if ok else "failed.")
    return 0 if ok else 1
