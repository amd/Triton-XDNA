# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Qwen4-35B-A3B's iGPU kernels (qwen4_igpu/) against the bundle's dequantized
weights and mlir-air's CPU reference."""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import airsrc  # noqa: E402

sys.path.insert(0, str(airsrc.air_llms_root() / "qwen4_35b_a3b_q4nx"))
import qwen4_35b_a3b_q4nx_weights as W  # noqa: E402
from qwen4_igpu import kernels as K  # noqa: E402


def rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def test_linear(w):
    ok = True
    rng = np.random.default_rng(0)
    cases = [
        ("model.layer.0.hc_attn.down.weight", W.HC_RANK, W.HCD, 0, None),
        ("model.layer.0.linear_attn.qkv_proj.weight", W.QKV, W.D, 0, None),
        ("model.layer.0.mlp.gate_exps_proj.weight", None, W.D, 7 * W.I_EXP, W.I_EXP),
        ("model.layer.0.mlp.down_exps_proj.weight", None, W.I_EXP, 9 * W.D, W.D),
    ]
    for name, rows, Kd, r0, n in cases:
        nbi, nbj, _ = w.shape(name)
        rows = rows or nbi * 32
        qt = K.QTensor(w.blocks(name, rows, Kd), rows, Kd)
        n = n or rows
        ref_w = w.dequant_rows(name, r0, r0 + n, Kd)
        for M in (1, 5):
            x = rng.standard_normal((M, Kd)).astype(np.float32)
            got = qt(torch.from_numpy(x).cuda(), r0, n).cpu().numpy()
            e = rel(got, x @ ref_w.T)
            good = e < 1e-5
            ok &= good
            print(
                f"linear {name.split('layer.0.')[1]} {w.kind(name)} rows {r0}+{n} M={M}: rel {e:.2e} {'ok' if good else 'BAD'}"
            )
    return ok


def cos(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30))


def test_model(
    w,
    layers=(0, 1, 2, 3),
    prompt="The capital of France is",
    steps=3,
    prompt_len=0,
    device="cuda",
):
    """The model on `layers` against reference.py on the same layers: each
    layer's streams over a prompt and then decode steps, and the logits."""
    import reference as R
    from qwen4_igpu.model import Igpu

    ids = w.tokenizer().encode(prompt).ids
    if prompt_len:  # a long prompt: the text repeated, past the indexer's dense range
        ids = (ids * (prompt_len // len(ids) + 1))[:prompt_len]
    ref = R.Reference(w, list(layers))
    gpu = Igpu(w, W, list(layers), maxl=len(ids) + steps + 16, device=device)
    ok = True
    toks = list(ids)
    for step in range(steps + 1):
        cr, cg = {}, {}
        lr = ref.forward(toks, cr)
        lg = gpu.forward(toks, cg).cpu().numpy()
        worst = min(cos(cg[l]["out"].cpu(), cr[l]["out"]) for l in layers)
        same_route = all(
            np.array_equal(
                np.sort(cg[l]["route"][0].cpu().numpy(), 1),
                np.sort(cr[l]["route"][0].numpy(), 1),
            )
            for l in layers
        )
        lc = cos(lg, lr.numpy())
        nxt_g, nxt_r = int(lg.argmax()), int(lr.argmax())
        good = worst > 0.9999 and lc > 0.9999 and nxt_g == nxt_r
        ok &= good
        print(
            f"model step {step} ({len(toks)} tokens): worst layer cos {worst:.7f}, logits cos {lc:.7f}, "
            f"same experts {same_route}, next {nxt_g} vs {nxt_r} {'ok' if good else 'BAD'}"
        )
        toks = [nxt_r]
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--layers", default="0,1,2,3", help="comma-separated, or 'all'")
    ap.add_argument("--prompt-len", type=int, default=0)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument(
        "--device", default="cuda", help="cuda (the iGPU) or cpu (Triton's CPU backend)"
    )
    a = ap.parse_args()
    w = W.Qwen4Q4nx()
    ok = True
    for name, fn in [("linear", test_linear), ("model", test_model)]:
        if a.only and a.only != name:
            continue
        if name == "model":
            layers = (
                range(W.N_LAYERS)
                if a.layers == "all"
                else [int(x) for x in a.layers.split(",")]
            )
            if a.device == "cpu":
                from triton.backends.amd_triton_npu.driver_scope import driver_scope

                with driver_scope("cpu"):
                    ok &= fn(
                        w,
                        tuple(layers),
                        steps=a.steps,
                        prompt_len=a.prompt_len,
                        device="cpu",
                    )
            else:
                ok &= fn(w, tuple(layers), steps=a.steps, prompt_len=a.prompt_len)
        else:
            ok &= fn(w)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
