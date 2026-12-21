#!/usr/bin/env python3
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Qwen4-35B-A3B's LM head (mlir-air's shared decode LM head:
`hy_superkernel.lm_head` at Qwen4's dim, vocabulary and epsilon) against the
host, as mlir-air's `lm_head.py` checks its own: a token's embedding as the
head mixer's x, its input made as the decoder makes it
(`qwen4_host.decode.lm_inputs`: x as bf16, rms(x) as the norm weight, the
model having no final norm), its logits against the dequantized weights'
(cosine > 0.9999, relative L2 < 0.015, the same top token).

Not an example: `scripts/run_tests.py` runs every *.py directly under an
example directory, and `llm_q4nx` is excluded from the sweep as a library.
"""

import argparse
import os
import sys

import numpy as np
import torch
from ml_dtypes import bfloat16

EX = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, EX)
from hy_superkernel import lm_head as LH  # noqa: E402
from qwen4_host import decode as HD  # noqa: E402
from qwen4_air_decode import weights as WT  # noqa: E402

TOL = 0.015


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--token", type=int, default=9338)
    a = ap.parse_args()
    from triton.backends.amd_triton_npu.config import config_context
    from triton.backends.amd_triton_npu.driver_scope import driver_scope

    Q, W = WT.decode_modules()
    w = W.Qwen4Q4nx()
    x = np.asarray(w.embed([a.token])[0], np.float32)
    with driver_scope("cpu"):
        xb, nw = HD.lm_inputs(torch.from_numpy(x), W.EPS)
    wl = torch.from_numpy(
        LH.pack_weights(w.raw("lm_head.weight"), W.VOCAB, W.D).view(np.int8).reshape(-1)
    )
    nrd = LH.rounds(W.VOCAB)
    y = torch.zeros(LH.NCOL * nrd * LH.NROW * LH.RB, dtype=torch.bfloat16)
    S = os.path.join(EX, "gemma4_superkernel", "proj_aie2p.mlir")
    # a full ELF, as the decoder builds it
    with config_context(bf16_emulation=False, output_format="elf"), driver_scope("npu"):
        LH.lm_head[(1,)](xb, nw, wl, y, 0, S=S, D=W.D, NRD=nrd, EPS=1e-6, RM="downward")
    got = LH.unpack_logits(y.view(torch.int16).numpy().view(np.uint16), W.VOCAB)
    got = (got.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    # x normed by its own rms is x again: the logits of bf16(x)
    want = np.asarray(w.lm_head, np.float64) @ x.astype(bfloat16).astype(np.float64)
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
