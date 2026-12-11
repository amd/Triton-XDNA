#!/usr/bin/env python3
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Standalone check of the Hy-Memory decode superkernel
(`hy_superkernel.layer.decode`) against mlir-air's CPU reference: layers
--first to --first + --count - 1 at the last position of a short prompt, the
earlier positions' K and V in the cache, the input the reference's hidden
state there. --per-wave layers run a wave.

Every layer's output and this token's k and v must agree with the
reference's (cosine > 0.999, relative L2 < 0.06, mlir-air's bound).

Not an example: `scripts/run_tests.py` runs every *.py directly under an
example directory, and `llm_q4nx` is excluded from the sweep as a library.
"""

import argparse
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from hy_superkernel import geom as G  # noqa: E402
from hy_superkernel.host import Inputs, as_f32, bf16_tensor  # noqa: E402
from hy_superkernel.layer import decode  # noqa: E402

W = G.W
TOL = 0.06


def compare(got, want):
    got, want = np.asarray(got, np.float64), np.asarray(want, np.float64)
    cos = got @ want / (np.linalg.norm(got) * np.linalg.norm(want))
    l2 = np.linalg.norm(got - want) / np.linalg.norm(want)
    return cos, l2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", type=int, default=1)
    ap.add_argument("--count", type=int, default=1)
    ap.add_argument("--per-wave", type=int, default=1)
    ap.add_argument("--tokens", default="628,6801,279,9391")
    a = ap.parse_args()
    if a.count % a.per_wave:
        ap.error("--count must be a multiple of --per-wave")
    import reference as REF

    from triton.backends.amd_triton_npu.config import config_context
    from triton.backends.amd_triton_npu.driver_scope import driver_scope

    ids = [int(v) for v in a.tokens.split(",")]
    L, pos = len(ids), len(ids) - 1
    layers = list(range(a.first, a.first + a.count))
    w = W.HyMemoryQ4nx()
    ref = REF.Reference(w, layers=list(range(a.first + a.count)))
    collect = {}
    ref.forward(ids, collect=collect, lm=False)
    x = (
        collect[a.first - 1]["out"][-1]
        if a.first
        else REF.t(np.asarray(w.embed(ids[-1:]), np.float32))[0]
    )
    rows = (L + 15) // 16 * 16
    inp = Inputs(w, layers, rows)
    for i, l in enumerate(layers):
        k, v = ref.kv[l]
        inp.seed(
            i, k[:pos].reshape(pos, G.DK).numpy(), v[:pos].reshape(pos, G.DK).numpy()
        )
    nw, pw = a.count // a.per_wave, a.per_wave
    xs = torch.zeros((nw + 1) * pw * G.D, dtype=torch.bfloat16)
    xs[(pw - 1) * G.D : pw * G.D] = bf16_tensor(x.numpy())
    sk = os.path.join(HERE, "gemma4_superkernel")
    # full ELFs, as mlir-air builds its decode: the layers' and the LM
    # head's hw_contexts then take turns without an xclbin switch
    with config_context(bf16_emulation=False, output_format="elf"), driver_scope("npu"):
        decode[(1,)](
            inp.we,
            xs,
            inp.wd,
            inp.m,
            inp.rw(pos),
            inp.kv,
            pos,
            NW=nw,
            PW=pw,
            KVROWS=rows,
            S=os.path.join(sk, "proj_aie2p.mlir"),
            SM=os.path.join(sk, "attn_aie2p.mlir"),
        )
    out = as_f32(xs).reshape(nw + 1, pw, G.D)[1:].reshape(-1, G.D)
    ok = True
    for i, l in enumerate(layers):
        k1, v1 = inp.new_kv(i, pos)
        rk, rv = ref.kv[l]
        for name, got, want in (
            ("new k", k1, rk[-1].reshape(-1).numpy()),
            ("new v", v1, rv[-1].reshape(-1).numpy()),
            ("out", out[i], collect[l]["out"][-1].numpy()),
        ):
            c, l2 = compare(got, want)
            print(f"layer {l} {name}: cos {c:.6f} rel L2 {l2:.2e}")
            ok &= c > 0.999 and l2 < TOL
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
