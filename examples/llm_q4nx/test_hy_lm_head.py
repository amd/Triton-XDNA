#!/usr/bin/env python3
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Standalone check of the Hy-Memory LM head superkernel
(`hy_superkernel.lm_head`) against the host, as mlir-air's `lm_head.py`
checks its own: a token's embedding normed and projected, its logits against
the dequantized weights' (cosine > 0.9999, relative L2 < 0.015, the same
top token).

Not an example: `scripts/run_tests.py` runs every *.py directly under an
example directory, and `llm_q4nx` is excluded from the sweep as a library.
"""

import argparse
import os
import sys

import numpy as np
import torch
from ml_dtypes import bfloat16

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from hy_superkernel import geom as G  # noqa: E402
from hy_superkernel import lm_head as LH  # noqa: E402
from hy_superkernel.host import as_f32, bf16_tensor  # noqa: E402

W = G.W
TOL = 0.015


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--token", type=int, default=9625)
    a = ap.parse_args()
    from triton.backends.amd_triton_npu.config import config_context
    from triton.backends.amd_triton_npu.driver_scope import driver_scope

    w = W.HyMemoryQ4nx()
    x = w.embed([a.token])[0].astype(bfloat16)
    nw = np.asarray(w.final_norm()).astype(bfloat16)
    wl = torch.from_numpy(
        LH.pack_weights(w.raw("lm_head.weight")).view(np.int8).reshape(-1)
    )
    y = torch.zeros(LH.NCOL * LH.NRD * LH.NROW * LH.RB, dtype=torch.bfloat16)
    sk = os.path.join(HERE, "gemma4_superkernel")
    # full ELFs, as mlir-air builds its decode: the layers' and the LM
    # head's hw_contexts then take turns without an xclbin switch
    with config_context(bf16_emulation=False, output_format="elf"), driver_scope("npu"):
        LH.lm_head[(1,)](
            bf16_tensor(x),
            bf16_tensor(nw),
            wl,
            y,
            0,
            S=os.path.join(sk, "proj_aie2p.mlir"),
        )
    got = LH.unpack_logits(as_f32(y)).astype(np.float64)
    xf = x.astype(np.float32)
    xn = xf / np.sqrt(np.mean(xf * xf) + W.EPS) * nw.astype(np.float32)
    want = (w.lm_head @ xn.astype(bfloat16).astype(np.float32)).astype(np.float64)
    cos = got @ want / (np.linalg.norm(got) * np.linalg.norm(want))
    l2 = np.linalg.norm(got - want) / np.linalg.norm(want)
    print(f"logits: cos {cos:.6f} rel L2 {l2:.2e}")
    print(
        "top5 dev", np.argsort(-got)[:5].tolist(), "ref", np.argsort(-want)[:5].tolist()
    )
    ok = cos > 0.9999 and l2 < TOL and np.argmax(got) == np.argmax(want)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
