#!/usr/bin/env python3
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""`hy_superkernel.prefill.route`, the Hy-Memory prefill's router as a Triton
CPU kernel, against mlir-air's (transformers' HYV3TopKRouter in torch), on
rows h = bf16(rms(x) * w) of a prompt's token embeddings for several MoE
layers: the experts each row picks, as a set, and their weights where the
sets agree. No NPU.

Not an example: `scripts/run_tests.py` runs every *.py directly under an
example directory, and `llm_q4nx` is excluded from the sweep as a library.

    python test_hy_router.py
"""

import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from fp_superkernel import host as H  # noqa: E402
from hy_superkernel import geom as GE  # noqa: E402
from hy_superkernel import prefill as HP  # noqa: E402

W = GE.W
LAYERS = (1, 2, 12, 24, 36, 47)


def torch_route(h, router, bias):
    """mlir-air's router (hy_memory_30b_a3b_q4nx/prefill.py)."""
    s = torch.sigmoid(torch.from_numpy(h) @ torch.from_numpy(router))
    _, ti = torch.topk(s + torch.from_numpy(bias), W.TOP_K, -1)
    tv = s.gather(1, ti)
    tv = tv / (tv.sum(-1, keepdim=True) + 1e-20) * W.ROUTER_SCALE
    return ti.numpy(), tv.numpy()


PROMPT = (
    "Mixture-of-experts models route each token to a few experts; the router "
    "scores every expert with a sigmoid and keeps the largest after a bias. "
) * 4


def main():
    w = W.HyMemoryQ4nx()
    ids = w.tokenizer().encode(PROMPT).ids
    x = np.asarray(w.embed(ids), np.float32)
    ok = True
    for L in LAYERS:
        _, n2 = w.norms(L)
        h = H.round_bf16(H.rms(x, np.asarray(n2, np.float32), W.EPS))
        r, b = w.router(L)
        router = np.ascontiguousarray(r.T, np.float32)
        bias = np.ascontiguousarray(b, np.float32)
        n = len(h)
        ti = np.zeros((n, W.TOP_K + 1), np.int64)
        tv = np.zeros((n, W.TOP_K + 1), np.float32)
        HP.route(h, router, bias, ti, tv)
        wi, wv = torch_route(h, router, bias)
        same = [set(ti[i, : W.TOP_K]) == set(wi[i]) for i in range(n)]
        agree = float(np.mean(same))
        err = 0.0
        for i in np.nonzero(same)[0]:
            got = dict(zip(ti[i, : W.TOP_K], tv[i, : W.TOP_K]))
            want = dict(zip(wi[i], wv[i]))
            err = max(err, max(abs(got[e] - want[e]) / abs(want[e]) for e in want))
        good = agree >= 0.999 and err < 1e-5
        ok &= good
        print(
            f"  {'ok  ' if good else 'FAIL'} layer {L}: {n} rows, "
            f"same experts {agree:.4f}, weights max rel err {err:.2e}"
        )
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
