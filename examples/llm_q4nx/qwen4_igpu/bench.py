# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Wall-clock prefill and decode of the iGPU model (synchronized per call)."""

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import airsrc  # noqa: E402

sys.path.insert(0, str(airsrc.air_llms_root() / "qwen4_35b_a3b_q4nx"))
import qwen4_35b_a3b_q4nx_weights as W  # noqa: E402
from qwen4_igpu.model import Igpu  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt-len", type=int, default=128)
    ap.add_argument("--steps", type=int, default=16)
    a = ap.parse_args()
    w = W.Qwen4Q4nx()
    t0 = time.time()
    m = Igpu(w, W, maxl=a.prompt_len + a.steps + 8)
    torch.cuda.synchronize()
    print(
        f"load {time.time() - t0:.1f} s, device memory {torch.cuda.memory_allocated() / 2**30:.1f} GiB"
    )
    ids = (w.tokenizer().encode("The capital of France is").ids * a.prompt_len)[
        : a.prompt_len
    ]
    for rep in range(2):
        m.reset()
        torch.cuda.synchronize()
        t0 = time.time()
        logits = m.forward(ids)
        nxt = int(logits.argmax())
        torch.cuda.synchronize()
        tp = time.time() - t0
        ts = []
        for _ in range(a.steps):
            t1 = time.time()
            nxt = int(m.forward([nxt]).argmax())
            ts.append(time.time() - t1)
        ts.sort()
        print(
            f"run {rep}: prefill {a.prompt_len} tokens {tp * 1e3:.0f} ms; decode median {ts[len(ts) // 2] * 1e3:.1f} ms/token (min {ts[0] * 1e3:.1f})"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
