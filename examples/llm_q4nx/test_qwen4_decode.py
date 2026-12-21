#!/usr/bin/env python3
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The Qwen4-35B-A3B decode superkernel (`qwen4_air_decode.decoder`)
against mlir-air's CPU reference: the reference runs the prompt but its last
token, its state seeds the decoder (`SuperkernelDecoder.seed`, the format of
the reference's `handoff`), then both run the last token through the 40
layers, the host answering the attention layers.

Every layer's output streams must agree with the reference's to a cosine of
0.99, mlir-air's bound for this model's NPU decode (its inference.py
--min-cos); the next token must be the reference's, or one the reference
leads by at most NEAR_TIE logits (mlir-air's same_token).

Not an example: `scripts/run_tests.py` runs every *.py directly under an
example directory, and `llm_q4nx` is excluded from the sweep as a library.

    python test_qwen4_decode.py [--tokens 760,6511,314,9338,369]
"""

import argparse
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import airsrc  # noqa: E402

sys.path.insert(0, str(airsrc.air_llms_root() / "qwen4_35b_a3b_q4nx"))

COS = 0.99
NEAR_TIE = 0.2


def cos(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--tokens", default="760,6511,314,9338,369"
    )  # "The capital of France is"
    a = ap.parse_args()
    ids = [int(v) for v in a.tokens.split(",")]
    import reference as REF

    from qwen4_air_decode import decode as DC
    from qwen4_air_decode.decoder import SuperkernelDecoder
    from triton.backends.amd_triton_npu.npu_runner import sync_from

    dec = SuperkernelDecoder(max_L=len(ids) + 16)
    W, pw = dec.W, DC.PW
    ref = REF.Reference(dec.w)
    with torch.no_grad():
        ref.forward(ids[:-1], lm=False)
        dec.seed(*ref.handoff())
        collect = {}
        rlog = ref.forward(ids[-1:], collect=collect)
    rlog = np.asarray(rlog, np.float32).reshape(-1)
    logits = dec.dispatch(ids[-1], len(ids) - 1)
    # every layer's output streams (dispatch syncs only the two it reads)
    sync_from(dec.dec.bos[1])
    got = dec.xmap[1:, :, :, : W.D].numpy()
    ok = True
    worst = (2.0, -1)
    for lyr in dec.layers:
        want = np.asarray(collect[lyr]["out"][-1], np.float32).reshape(W.HC, W.D)
        c = cos(got[lyr // pw, lyr % pw], want)
        worst = min(worst, (c, lyr))
        if c < COS:
            print(f"layer {lyr}: cos {c:.6f} < {COS}")
            ok = False
    print(
        f"layers: cos min {worst[0]:.6f} (layer {worst[1]}); logits cos {cos(logits, rlog):.6f}"
    )
    nxt, rnxt = int(np.argmax(logits)), int(np.argmax(rlog))
    lead = float(rlog[rnxt] - rlog[nxt])
    print(f"next token {nxt}, the reference's {rnxt} (its lead {lead:.4f})")
    ok &= nxt == rnxt or lead <= NEAR_TIE
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
