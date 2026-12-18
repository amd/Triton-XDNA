# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""LFM2's NPU prefill (`fp_superkernel.lfm2`) against the float32 host
reference (`lfm2_prefill.Lfm2Prefill`) on the same Q4_0 weights.

    python test_lfm2_prefill.py                      # the default prompt
    python test_lfm2_prefill.py --prompt-len 300     # seeded random tokens

Passes when the last position's logits have cosine at least `--cos` with the
reference's and the same argmax, and the state a decode is seeded with (an
attention layer's roped K and V, a ShortConv layer's carried rows) has cosine
at least `--state-cos`. A random prompt longer than one 128-token chunk
exercises the state carried across chunks.
"""

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "lfm2_1_2b_q4nx"))

import config  # noqa: E402
from lfm2_prefill import Lfm2NpuPrefill, Lfm2Prefill  # noqa: E402


def _cos(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--prompt-len", type=int, default=0)
    ap.add_argument("--cos", type=float, default=0.99)
    ap.add_argument("--state-cos", type=float, default=0.999)
    args = ap.parse_args()
    ids = list(config.PROMPT)
    if args.prompt_len:
        rng = np.random.default_rng(0)
        ids = [1] + rng.integers(10, 60000, args.prompt_len - 1).tolist()
    out = []
    for cls in (Lfm2NpuPrefill, Lfm2Prefill):
        m = cls()
        m.load_weights()
        out.append((m.prefill(ids).numpy(), m.state()))
        m.suspend()
    (lg, st), (ref, rst) = out
    c = _cos(lg, ref)
    sc = [_cos(a, b) for a, b in zip(st, rst)]
    ok = c >= args.cos and lg.argmax() == ref.argmax() and min(sc) >= args.state_cos
    print(
        f"[lfm2-prefill] P={len(ids)} logits cosine {c:.5f}, argmax "
        f"{lg.argmax()} (reference {ref.argmax()}), K / V / ShortConv state "
        f"cosine {sc[0]:.5f} / {sc[1]:.5f} / {sc[2]:.5f} -- "
        f"{'PASS' if ok else 'FAIL'}"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
