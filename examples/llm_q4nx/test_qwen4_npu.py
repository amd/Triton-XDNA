# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Qwen4-35B-A3B's NPU prefill (qwen4_npu/: the GEMMs on the NPU, the rest
Triton on the CPU) against mlir-air's CPU reference on the same layers: each
layer's streams and the logits over a prompt. The device's GEMMs take bfp16
activations and return bf16, so the bar is a cosine, not equality."""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import airsrc  # noqa: E402

sys.path.insert(0, str(airsrc.air_llms_root() / "qwen4_35b_a3b_q4nx"))
import qwen4_35b_a3b_q4nx_weights as W  # noqa: E402

#: the bar per layer's streams and for the logits: mlir-air's qwen4 verify
#: holds its NPU layers to the same (inference.py --verify)
COS = 0.99


def cos(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="0,1,2,3", help="comma-separated, or 'all'")
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument(
        "--prompt-len",
        type=int,
        default=0,
        help="the prompt repeated to this many tokens",
    )
    a = ap.parse_args()
    import reference as R
    from qwen4_npu import prefill as PF
    from qwen4_npu.model import NpuModel

    layers = (
        list(range(W.N_LAYERS))
        if a.layers == "all"
        else [int(x) for x in a.layers.split(",")]
    )
    w = W.Qwen4Q4nx()
    ids = w.tokenizer().encode(a.prompt).ids
    if a.prompt_len:
        ids = (ids * (a.prompt_len // len(ids) + 1))[: a.prompt_len]
    built = PF.fused_prefill()
    print(
        f"device {built['build_dir']} ({'cached' if built['cached'] else 'built'})",
        flush=True,
    )
    m = NpuModel(w, W, built["build_dir"], layers, maxl=len(ids) + 16)
    cn, cr = {}, {}
    ln = m.run(ids, cn).numpy()
    lr = R.Reference(w, layers).forward(ids, cr).numpy()
    ok = True
    for l in layers:
        c = cos(cn[l]["out"], cr[l]["out"])
        ok &= c >= COS
        same = np.array_equal(
            np.sort(cn[l]["route"][0].numpy(), 1), np.sort(cr[l]["route"][0].numpy(), 1)
        )
        print(f"layer {l}: streams cos {c:.6f}, same experts {same}")
    c = cos(ln, lr)
    ok &= c >= COS
    nn, nr = int(ln.argmax()), int(lr.argmax())
    if a.layers == "all":
        ok &= nn == nr
    print(f"logits cos {c:.6f}, next {nn} vs reference {nr}")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
