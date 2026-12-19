# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Wall-clock prefill, and a decode step a call (each GEMM its own dispatch),
of the NPU model."""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import airsrc  # noqa: E402

sys.path.insert(0, str(airsrc.air_llms_root() / "qwen4_35b_a3b_q4nx"))
import qwen4_35b_a3b_q4nx_weights as W  # noqa: E402
from qwen4_npu import prefill as PF  # noqa: E402
from qwen4_npu.model import NpuModel  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt-len", type=int, default=128)
    ap.add_argument("--steps", type=int, default=4)
    a = ap.parse_args()
    w = W.Qwen4Q4nx()
    t0 = time.time()
    m = NpuModel(w, W, PF.fused_prefill()["build_dir"], maxl=a.prompt_len + a.steps + 8)
    print(f"load {time.time() - t0:.1f} s", flush=True)
    ids = (w.tokenizer().encode("The capital of France is").ids * a.prompt_len)[
        : a.prompt_len
    ]
    for rep in range(2):
        m.reset()
        t0 = time.time()
        nxt = int(m.run(ids).argmax())
        tp = time.time() - t0
        ts = []
        for _ in range(a.steps):
            t1 = time.time()
            nxt = int(m.run([nxt]).argmax())
            ts.append(time.time() - t1)
        ts.sort()
        print(
            f"run {rep}: prefill {a.prompt_len} tokens {tp * 1e3:.0f} ms; decode median {ts[len(ts) // 2] * 1e3:.0f} ms/token",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
