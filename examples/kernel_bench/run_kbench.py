# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench NPU harness.

Runs the reference `Model` from a KernelBench problem on the CPU, runs
`solutions/<stem>.py` (`ModelNew`) on the NPU, gates correctness (gate.py)
and times the NPU forward.

    python run_kbench.py 19_ReLU
    python run_kbench.py --all
"""

import argparse
import importlib.util
import os
import sys
import time
import traceback
from pathlib import Path


import numpy as np
import torch


def _retain_large_blocks():
    """Raise glibc's mmap threshold so large outputs are reused across iterations.

    cpu_reference.py imports this module so both timings see the same setting.
    """
    import ctypes

    try:
        libc = ctypes.CDLL("libc.so.6")
    except OSError:
        return  # not glibc; nothing to tune
    M_TRIM_THRESHOLD, M_MMAP_THRESHOLD = -1, -3
    libc.mallopt(M_MMAP_THRESHOLD, 512 * 1024 * 1024)
    libc.mallopt(M_TRIM_THRESHOLD, 512 * 1024 * 1024)


_retain_large_blocks()

sys.path.append(str(Path(__file__).resolve().parent.parent))
sys.path.append(str(Path(__file__).resolve().parent))
import benchmark
import gate

# Outputs are not staged to the device. Valid because every kernel here
# stores its whole output.
from triton.backends.amd_triton_npu.config import npu_config  # noqa: E402

npu_config.skip_write_only_upload = True

# Checkout of https://github.com/ScalingIntelligence/KernelBench.
KBENCH_ROOT = Path(os.environ.get("KBENCH_ROOT", "/tmp/KernelBench/KernelBench"))
LEVEL = "level1"
HERE = Path(__file__).resolve().parent
SOLUTIONS_DIR = HERE / "solutions"

# Tolerances are derived per problem; see gate.py.
SEEDS = gate.SEEDS
REPEATS = 3


def _load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _stem_to_problem(stem):
    """Map a bare stem (e.g. '19_ReLU') to its level1 file path."""
    direct = KBENCH_ROOT / LEVEL / f"{stem}.py"
    if direct.exists():
        return direct
    # allow passing just the numeric id
    for p in (KBENCH_ROOT / LEVEL).glob(f"{stem}_*.py"):
        return p
    for p in (KBENCH_ROOT / LEVEL).glob(f"{stem}*.py"):
        return p
    return None


def _timed(fn, repeats=REPEATS):
    # one warmup (JIT + XRT setup) outside the measured window
    fn()
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.mean(ts)), float(np.min(ts))


def _draw(prob, init_inputs, seed):
    """Build a reference model and an input draw at an explicit seed."""
    torch.manual_seed(seed)
    ref_model = prob.Model(*init_inputs)
    inputs = prob.get_inputs()
    with torch.no_grad():
        ref_out = ref_model(*inputs)
    return ref_model, inputs, ref_out


# Statuses that grade a problem correct (README: Correctness gate).
CORRECT = ("correct", "correct-f64ref", "correct-underflow")

# TSV columns, in order.
COLUMNS = (
    "stem",
    "status",
    "runtime_ms",
    "dispatches",
    "atol",
    "rtol",
    "constrained",
    "kb_bf16",
    "detail",
)


def run_problem(stem, verbose=False, seeds=SEEDS, timed=True):
    """Returns a dict: {stem, status, runtime_ms, detail, ...gate fields}.

    `seeds` are the input draws graded; `timed=False` skips the timing.
    ``kb_bf16`` is KernelBench's own bf16 verdict over the same draws
    (gate.kernelbench_bf16): pass, fail, or n/a.
    """
    prob_path = _stem_to_problem(stem)
    if prob_path is None:
        return {
            "stem": stem,
            "status": "no-problem",
            "runtime_ms": "",
            "detail": "problem file not found",
        }
    stem = prob_path.stem

    try:
        prob = _load_module(prob_path, f"kb_{stem}")
        init_inputs = prob.get_init_inputs()
        ref_model, inputs, ref_out = _draw(prob, init_inputs, seeds[0])
    except Exception as e:
        return {
            "stem": stem,
            "status": "ref-crash",
            "runtime_ms": "",
            "detail": f"{type(e).__name__}: {e}",
        }

    sol_path = SOLUTIONS_DIR / f"{stem}.py"
    if not sol_path.exists():
        return {
            "stem": stem,
            "status": "unsolved",
            "runtime_ms": "",
            "detail": "no solution file",
        }

    # Tolerance is derived from the reference alone, before the solution loads.
    atol, rtol, tol_note = gate.derive_tolerance(ref_model, inputs, ref_out)
    vacuous = gate.degenerate_passes(ref_out, atol, rtol)
    constrained = gate.constrained_fraction(ref_out, atol, rtol)
    # If the f32 reference is unsound, grade against an f64 recomputation and
    # report a distinct status.
    ref_ok, ref_why = gate.reference_soundness(
        ref_model, inputs, ref_out, atol, rtol, stem
    )
    # Said in the result's detail when the f32 reference could not be checked.
    unchecked = f"{ref_why}; " if ref_ok and ref_why else ""
    f64_ref = False
    if not ref_ok:
        n_out = ref_out.numel()
        del ref_out
        alt = gate.f64_reference(ref_model, inputs, n_out, stem)
        if alt is None:
            ref_model, inputs, ref_out = _draw(prob, init_inputs, seeds[0])
            return {
                "stem": stem,
                "status": "ref-unsound",
                "runtime_ms": "",
                "detail": f"{ref_why}; f64 fallback did not fit in memory",
                "atol": atol,
                "rtol": rtol,
                "constrained": f"{constrained:.4f}",
            }
        ref_out = alt.float()
        del alt
        atol, rtol, tol_note = gate.derive_tolerance_f64(ref_out)
        vacuous = gate.degenerate_passes(ref_out, atol, rtol)
        constrained = gate.constrained_fraction(ref_out, atol, rtol)
        f64_ref = True
    underflow = False
    if not f64_ref and constrained < gate.MIN_CONSTRAINED:
        # A mostly-underflowed output: grade against f64 at the format's
        # resolution rather than at an atol scaled to the output's maximum.
        alt = gate.f64_reference(ref_model, inputs, ref_out.numel(), stem)
        if alt is not None and gate.mostly_underflow(alt):
            ref_out = alt.float()
            atol, rtol, tol_note = gate.derive_tolerance_underflow(rtol)
            vacuous = gate.degenerate_passes(ref_out, atol, rtol)
            constrained = gate.constrained_fraction_underflow(alt, atol, rtol)
            f64_ref = underflow = True
        del alt

    benchmark.select_npu_backend()
    gate.install_dispatch_counter()
    try:
        sol = _load_module(sol_path, f"sol_{stem}")
        new_model = sol.ModelNew(*init_inputs)
    except Exception as e:
        if verbose:
            traceback.print_exc()
        return {
            "stem": stem,
            "status": "sol-crash",
            "runtime_ms": "",
            "detail": f"{type(e).__name__}: {e}",
            "atol": atol,
            "rtol": rtol,
        }

    # Replay several draws against the one compiled solution.
    gate.reset_dispatches()
    sol_inputs = None
    kb = []
    for seed in seeds:
        try:
            if seed != seeds[0]:
                ref_model, inputs, ref_out = _draw(prob, init_inputs, seed)
                if f64_ref:
                    alt = gate.f64_reference(ref_model, inputs, ref_out.numel(), stem)
                    if alt is None:
                        return {
                            "stem": stem,
                            "status": "ref-unsound",
                            "runtime_ms": "",
                            "detail": f"f64 fallback did not fit at seed {seed}",
                            "atol": atol,
                            "rtol": rtol,
                        }
                    ref_out = alt.float()
                    del alt
            # Learnable parameters are random in Model.__init__, so ModelNew
            # copies them from the reference via load_reference.
            if hasattr(new_model, "load_reference"):
                new_model.load_reference(ref_model)
            # clone so the solution can't mutate the reference's buffers.
            sol_inputs = [x.clone() if torch.is_tensor(x) else x for x in inputs]
            out = new_model(*sol_inputs)
        except Exception as e:
            if verbose:
                traceback.print_exc()
            return {
                "stem": stem,
                "status": "sol-crash",
                "runtime_ms": "",
                "detail": f"seed {seed}: {type(e).__name__}: {e}",
                "atol": atol,
                "rtol": rtol,
            }
        ok, why = gate.compare(out, ref_out, atol, rtol)
        del out
        if ok:
            try:
                kb.append(gate.kernelbench_bf16(ref_model, inputs, new_model))
            except Exception as e:  # reported in kb_bf16, not a crash of the run
                if verbose:
                    traceback.print_exc()
                kb.append(f"error ({type(e).__name__})")
        if not ok:
            return {
                "stem": stem,
                "status": "wrong",
                "runtime_ms": "",
                "detail": f"seed {seed}: {why} [tol {tol_note}]",
                "atol": atol,
                "rtol": rtol,
                "dispatches": gate.dispatches(),
                "constrained": f"{constrained:.4f}",
            }

    errors = [v for v in kb if isinstance(v, str)]
    if errors:
        kb_bf16 = errors[0]
    elif None in kb:
        kb_bf16 = "n/a"
    else:
        kb_bf16 = "pass" if all(kb) else "fail"
    n_disp = gate.dispatches()
    if n_disp == 0:
        return {
            "stem": stem,
            "status": "no-npu",
            "runtime_ms": "",
            "detail": "matched the reference without dispatching to the NPU",
            "atol": atol,
            "rtol": rtol,
            "dispatches": 0,
        }
    if vacuous:
        return {
            "stem": stem,
            "status": "vacuous-gate",
            "runtime_ms": "",
            "detail": f"all-zeros also passes at atol={atol:.2e} rtol={rtol:.2e}; "
            f"gate proves nothing",
            "atol": atol,
            "rtol": rtol,
            "dispatches": n_disp,
            "constrained": f"{constrained:.4f}",
        }
    if constrained < gate.MIN_CONSTRAINED:
        return {
            "stem": stem,
            "status": "weak-gate",
            "runtime_ms": "",
            "detail": f"only {constrained*100:.2f}% of output elements are "
            f"constrained at atol={atol:.2e}; the rest are "
            f"indistinguishable from not-computed",
            "atol": atol,
            "rtol": rtol,
            "dispatches": n_disp,
            "constrained": f"{constrained:.4f}",
        }

    try:
        avg, mn = _timed(lambda: new_model(*sol_inputs)) if timed else (None, None)
    except Exception as e:
        return {
            "stem": stem,
            "status": "correct-notime",
            "runtime_ms": "",
            "detail": f"timing failed: {type(e).__name__}: {e}",
            "atol": atol,
            "rtol": rtol,
            "dispatches": n_disp,
        }

    if underflow:
        status = "correct-underflow"
        graded = "graded against f64, the output is mostly below the f32 min normal; "
    elif f64_ref:
        status = "correct-f64ref"
        graded = "graded against f64, the f32 reference is unsound; "
    else:
        status, graded = "correct", ""
    timing = f"min={mn*1e3:.4f}ms " if timed else ""
    return {
        "stem": stem,
        "status": status,
        "runtime_ms": f"{avg*1e3:.4f}" if timed else "",
        "kb_bf16": kb_bf16,
        "detail": (
            graded
            + unchecked
            + timing
            + f"disp={n_disp} con={constrained*100:.1f}% tol={tol_note}"
        ),
        "atol": atol,
        "rtol": rtol,
        "dispatches": n_disp,
        "constrained": f"{constrained:.4f}",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("problems", nargs="*", help="problem stems, e.g. 19_ReLU or 19")
    ap.add_argument("--all", action="store_true", help="run all problems in the level")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--tsv", help="append per-problem results to this TSV")
    args = ap.parse_args()

    if args.all:
        stems = sorted(p.stem for p in (KBENCH_ROOT / LEVEL).glob("*.py"))
    else:
        stems = args.problems
    if not stems:
        ap.error("pass problem stems or --all")

    tsv = None
    if args.tsv:
        fresh = not Path(args.tsv).exists()
        tsv = open(args.tsv, "a", buffering=1)
        if fresh:
            tsv.write("\t".join(COLUMNS) + "\n")

    results = []
    for stem in stems:
        r = run_problem(stem, verbose=args.verbose)
        results.append(r)
        print(
            f"[{r['status']:>14}] {r['stem']:<45} "
            f"{r['runtime_ms']:>10}  kb_bf16={r.get('kb_bf16', '')}  {r['detail']}",
            flush=True,
        )
        if tsv:
            tsv.write("\t".join(str(r.get(k, "")) for k in COLUMNS) + "\n")
    if tsv:
        tsv.close()

    by_status = {}
    for r in results:
        by_status.setdefault(r["status"], []).append(r["stem"])
    n_correct = sum(len(by_status.get(c, [])) for c in CORRECT)
    print(f"\n{n_correct}/{len(results)} correct")
    for status in sorted(by_status):
        if status not in CORRECT:
            print(f"  {status:>14}: {len(by_status[status])}")


if __name__ == "__main__":
    main()
