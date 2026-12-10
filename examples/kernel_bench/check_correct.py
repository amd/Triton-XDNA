# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Correctness-only check: run_kbench's gate on one seed, no timing.

Exits non-zero unless every problem given is graded correct.
"""

import sys

from run_kbench import CORRECT, SEEDS, run_problem


def check(stem):
    r = run_problem(stem, seeds=SEEDS[:1], timed=False)
    print(
        f"[{r['status']:>17}] {r['stem']}  kb_bf16={r.get('kb_bf16', '')}  {r['detail']}"
    )
    return r["status"] in CORRECT


if __name__ == "__main__":
    sys.exit(0 if all([check(s) for s in sys.argv[1:]]) else 1)
