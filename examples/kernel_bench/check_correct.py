# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Correctness-only check: one seed, one forward, no timing. Same gate as run_kbench.py.

Exits non-zero unless every problem given is ``correct``.
"""

import sys
from pathlib import Path

import torch

sys.path.append(str(Path(__file__).resolve().parent.parent))
sys.path.append(str(Path(__file__).resolve().parent))
import benchmark
import gate
from run_kbench import _load_module, _stem_to_problem, SOLUTIONS_DIR, _draw, SEEDS


def check(stem):
    p = _stem_to_problem(stem)
    if p is None:
        print(f"[  no-problem] {stem}")
        return
    stem = p.stem
    prob = _load_module(p, f"kb_{stem}")
    init_inputs = prob.get_init_inputs()
    ref_model, inputs, ref_out = _draw(prob, init_inputs, SEEDS[0])
    atol, rtol, note = gate.derive_tolerance(ref_model, inputs, ref_out)
    vacuous = gate.degenerate_passes(ref_out, atol, rtol)
    constrained = gate.constrained_fraction(ref_out, atol, rtol)
    sol_path = SOLUTIONS_DIR / f"{stem}.py"
    if not sol_path.exists():
        print(f"[    unsolved] {stem}")
        return
    benchmark.select_npu_backend()
    gate.install_dispatch_counter()
    sol = _load_module(sol_path, f"sol_{stem}")
    m = sol.ModelNew(*init_inputs)
    if hasattr(m, "load_reference"):
        m.load_reference(ref_model)
    sol_inputs = [x.clone() if torch.is_tensor(x) else x for x in inputs]
    gate.reset_dispatches()
    out = m(*sol_inputs)
    n = gate.dispatches()
    ok, why = gate.compare(out, ref_out, atol, rtol)
    if not ok:
        print(f"[       wrong] {stem}  {why}  [tol {note}]")
        return
    if n == 0:
        print(f"[      no-npu] {stem}  matched without dispatching to the NPU")
    elif vacuous:
        print(f"[vacuous-gate] {stem}  all-zeros also passes at atol={atol:.2e}")
    elif constrained < gate.MIN_CONSTRAINED:
        print(
            f"[   weak-gate] {stem}  only {constrained*100:.2f}% of output "
            f"elements constrained at atol={atol:.2e}"
        )
    else:
        print(f"[     correct] {stem}  disp={n} con={constrained*100:.1f}% tol={note}")
        return True


if __name__ == "__main__":
    # Non-zero when any problem is not verified correct.
    sys.exit(0 if all([check(s) for s in sys.argv[1:]]) else 1)
