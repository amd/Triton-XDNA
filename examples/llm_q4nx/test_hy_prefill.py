#!/usr/bin/env python3
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""`hy_superkernel.prefill.HyPrefill` on a prompt against mlir-air's CPU
reference, as mlir-air's prefill.py checks its own: the logits of the
prompt's last position (the residual's last row through the final norm and
the LM head on the CPU), by cosine and next token. Then the prompt's time,
--runs times.

Not an example: `scripts/run_tests.py` runs every *.py directly under an
example directory, and `llm_q4nx` is excluded from the sweep as a library.

    python test_hy_prefill.py [DEVICE] [--prompt-len N] [--layers N] [--runs R]

DEVICE defaults to the cached build (`hy_superkernel.prefill.fused_prefill`).
"""

import argparse
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from hy_superkernel import geom as GE  # noqa: E402
from hy_superkernel import prefill as HP  # noqa: E402

W = GE.W


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "device", nargs="?", help="a build of `hy_superkernel.prefill build`"
    )
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--prompt-len", type=int, default=0, help="repeat to N tokens")
    ap.add_argument("--layers", type=int, default=W.N_LAYERS)
    ap.add_argument("--resident", action="store_true")
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--no-ref", action="store_true")
    a = ap.parse_args()
    import reference as R

    w = W.HyMemoryQ4nx()
    ids = w.tokenizer().encode(a.prompt).ids
    if a.prompt_len:
        ids = (ids * (a.prompt_len // len(ids) + 1))[: a.prompt_len]
    layers = list(range(a.layers))
    device = a.device or HP.fused_prefill()["build_dir"]
    t0 = time.perf_counter()
    pf = HP.HyPrefill(device, w, layers, "resident" if a.resident else "stream")
    print(f"load {time.perf_counter() - t0:.1f} s", flush=True)
    for _ in range(a.runs):
        pf.times = {}
        t0 = time.perf_counter()
        x = pf.prefill(ids)
        dt = time.perf_counter() - t0
        tms = {k: round(v, 3) for k, v in sorted(pf.times.items())}
        print(f"{len(ids)} tokens x {a.layers} layers: {dt:.3f} s; {tms}", flush=True)
    del pf
    if a.no_ref:
        return 0
    fn = torch.from_numpy(np.asarray(w.final_norm(), np.float32))
    head = torch.from_numpy(w.lm_head)
    got = R.rmsnorm(torch.from_numpy(x[-1]), fn) @ head.T
    ref = R.Reference(w, layers)
    want = R.rmsnorm(ref.forward(ids, lm=False)[-1], fn) @ head.T
    cos = torch.nn.functional.cosine_similarity(got, want, dim=0)
    g, r = int(got.argmax()), int(want.argmax())
    print(f"{len(ids)} tokens: logits cos {cos:.5f}; next token {g} vs ref {r}")
    ok = g == r and cos > 0.98
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
