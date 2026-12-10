#!/usr/bin/env python
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Time the stock KernelBench reference on the CPU.

Same problem file, seeded draw and timing loop as run_kbench.py.

    python cpu_reference.py --tsv cpu.tsv 1_Square_matrix_multiplication_
    python cpu_reference.py --tsv cpu.tsv --all
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.append(str(Path(__file__).resolve().parent))
import gate
import run_kbench


def time_problem(stem):
    prob_path = run_kbench._stem_to_problem(stem)
    if prob_path is None:
        return {"stem": stem, "cpu_ms": "", "detail": "problem file not found"}
    stem = prob_path.stem
    try:
        prob = run_kbench._load_module(prob_path, f"kb_{stem}")
        init_inputs = prob.get_init_inputs()
        torch.manual_seed(gate.SEEDS[0])
        model = prob.Model(*init_inputs)
        inputs = prob.get_inputs()
    except Exception as e:
        return {"stem": stem, "cpu_ms": "", "detail": f"{type(e).__name__}: {e}"}

    try:
        with torch.no_grad():
            avg, mn = run_kbench._timed(lambda: model(*inputs))
    except Exception as e:
        return {"stem": stem, "cpu_ms": "", "detail": f"{type(e).__name__}: {e}"}
    return {
        "stem": stem,
        "cpu_ms": f"{avg*1e3:.4f}",
        "detail": f"min={mn*1e3:.4f}ms threads={torch.get_num_threads()}",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("problems", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--tsv")
    args = ap.parse_args()

    stems = (
        sorted(p.stem for p in (run_kbench.KBENCH_ROOT / run_kbench.LEVEL).glob("*.py"))
        if args.all
        else args.problems
    )
    if not stems:
        ap.error("pass problem stems or --all")

    tsv = None
    if args.tsv:
        fresh = not Path(args.tsv).exists()
        tsv = open(args.tsv, "a", buffering=1)
        if fresh:
            tsv.write("stem\tcpu_ms\tdetail\n")
    for stem in stems:
        r = time_problem(stem)
        print(f"{r['stem']:<55} {r['cpu_ms']:>10}  {r['detail']}", flush=True)
        if tsv:
            tsv.write(f"{r['stem']}\t{r['cpu_ms']}\t{r['detail']}\n")
    if tsv:
        tsv.close()


if __name__ == "__main__":
    main()
