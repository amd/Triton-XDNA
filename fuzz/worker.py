# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""Run one case on one backend, in this process, and write a JSON result.

fuzz.run starts one worker per (case, backend) so that a compiler crash, a
segfault or a hung NPU costs one case, not the run. Run it directly to replay
a case:

    python -m fuzz.worker --case 'tutorials/01-vector-add[n=7,float32]' \\
        --backend npu --workdir /tmp/replay

The cpu backend writes its outputs to <workdir>/cpu_outputs.pt; a later npu
worker on the same workdir compares against them (the triton-cpu oracle).
"""

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import torch


def _select(backend):
    import triton

    if backend == "npu":
        from triton.backends.amd_triton_npu.driver import NPUDriver

        triton.runtime.driver.set_active(NPUDriver())
    elif backend == "cpu":
        triton.runtime.driver.set_active_to_cpu()
    else:
        raise ValueError(backend)


def _error(e):
    import subprocess

    err = {
        "type": f"{type(e).__module__}.{type(e).__qualname__}",
        "message": str(e)[-8000:],
        "traceback": traceback.format_exc()[-16000:],
    }
    if isinstance(e, subprocess.CalledProcessError):
        cmd = e.cmd if isinstance(e.cmd, str) else " ".join(map(str, e.cmd))
        err["cmd"] = cmd[:2000]
        err["returncode"] = e.returncode
        for stream in ("stderr", "output"):
            v = getattr(e, stream, None)
            if v:
                v = v.decode(errors="replace") if isinstance(v, bytes) else v
                err[stream] = v[-8000:]
    return err


def _fresh_inputs(case, seed):
    g = torch.Generator().manual_seed(seed)
    return case.make_inputs(g)


def _clone(t):
    return {k: v.clone() for k, v in t.items()}


def _prefilled(case, base):
    from .oracle import sentinel_fill

    t = _clone(base)
    for name in case.prefill:
        sentinel_fill(t[name])
    return t


def _guarded(case, base, guard=4096):
    """Like _prefilled, but each prefilled output is a view into a larger
    buffer with ``guard`` sentinel elements on either side."""
    from .oracle import sentinel_fill

    t = _clone(base)
    bufs = {}
    for name in case.prefill:
        ref = t[name]
        big = torch.empty(ref.numel() + 2 * guard, dtype=ref.dtype)
        sentinel_fill(big)
        t[name] = big[guard : guard + ref.numel()].view(ref.shape)
        bufs[name] = big
    return t, bufs


def _guard_intact(bufs, t, guard=4096):
    from .oracle import bit_equal, sentinel_fill

    broken = {}
    for name, big in bufs.items():
        want = torch.empty(guard, dtype=big.dtype)
        sentinel_fill(want)
        n = t[name].numel()
        lo, hi = big[:guard], big[guard + n :]
        if not (bit_equal(lo, want) and bit_equal(hi, want)):
            broken[name] = {
                "below": int((lo.contiguous().view(-1) != want).sum()),
                "above": int((hi.contiguous().view(-1) != want).sum()),
            }
    return broken


def run(case, backend, seed, workdir):
    if backend != "npu":
        return _run(case, backend, seed, workdir)
    from triton.backends.amd_triton_npu.zero_config import route

    route.RECORD = True
    res = _run(case, backend, seed, workdir)
    # every launch's route, the metamorphic reruns' included
    res["routes"] = list(route.ROUTES)
    return res


def _run(case, backend, seed, workdir):
    from .oracle import bit_equal, compare_all, compare_bf16, compare_npu

    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    res = {"case": case.id, "backend": backend, "seed": seed, "phase": "setup"}
    try:
        _select(backend)
        if backend == "npu":
            from triton.backends.amd_triton_npu.config import npu_config

            npu_config.air_project_path = str(workdir / "air_project")

        res["phase"] = "inputs"
        base = _fresh_inputs(case, seed)
        res["phase"] = "reference"
        refs = case.reference(_clone(base))

        res["phase"] = "launch"
        t = _prefilled(case, base)
        t0 = time.perf_counter()
        case.launch(t)
        res["first_launch_s"] = time.perf_counter() - t0
        outs = {k: t[k] for k in case.outputs}

        res["phase"] = "compare"
        ok, per = compare_all(outs, refs, case)
        res["vs_reference"] = {"ok": ok, "outputs": per}
        if backend == "npu":
            # (what the zero-config route did with the first launch)
            from triton.backends.amd_triton_npu.zero_config import route

            res["routes"] = list(route.ROUTES)
        # (the NPU's precision model judges what an NPU route computed; a
        # call the router left on the host is judged as on the host)
        npu_ran = (
            backend != "npu"
            or not res.get("routes")
            or any(r["route"] not in ("host", "note") for r in res.get("routes") or [])
        )
        if backend != "cpu" and case.npu_reference is not None and npu_ran:
            # the NPU is judged at its own precision; the kernel's own check
            # stays on record in vs_reference
            ok, per = compare_npu(outs, case, _clone(base))
            res["vs_npu_reference"] = {"ok": ok, "outputs": per}
        elif backend == "npu" and any(
            r["route"] in ("gemm", "stream", "direct", "launch", "wide", "attention")
            for r in res["routes"]
        ):
            # elementwise / reductions at bf16 precision,
            # around what the kernel itself computes: triton-cpu's result
            # when there is one (the reference may compute an output another
            # way -- a sum that cancels -- and differ from the kernel by more
            # than that; triton-cpu is judged against it at the kernel's own
            # tolerance), else the reference
            # A kernel whose result depends on its programs' order (05 bwd's
            # lock-ordered fp16 partial sums) has no one result to center on:
            # it is judged at its own tolerance, as on the host.
            cpu_path = workdir / "cpu_outputs.pt"
            if not case.deterministic:
                res["bf16_center"] = "none (nondeterministic kernel: its own tolerance)"
            else:
                bf16_center = torch.load(cpu_path) if cpu_path.exists() else refs
                res["bf16_center"] = "cpu" if cpu_path.exists() else "reference"
                ok, per = compare_bf16(outs, bf16_center, case)
                res["vs_bf16_bound"] = {"ok": ok, "outputs": per}

        if backend == "cpu":
            torch.save(outs, workdir / "cpu_outputs.pt")
            res["status"] = "PASS" if ok else "WRONG"
            return res

        cpu_path = workdir / "cpu_outputs.pt"
        if cpu_path.exists():
            cpu = torch.load(cpu_path)
            c_ok, c_per = compare_all(outs, cpu, case)
            res["vs_cpu"] = {"ok": c_ok, "outputs": c_per}

        if not ok:
            res["status"] = "WRONG"
            torch.save(outs, workdir / "npu_outputs.pt")
            return res

        # Metamorphic checks, only on a result that is otherwise right.
        res["phase"] = "rerun"
        t2 = _prefilled(case, base)
        t0 = time.perf_counter()
        case.launch(t2)
        res["second_launch_s"] = time.perf_counter() - t0
        if case.deterministic:
            diff = [k for k in case.outputs if not bit_equal(outs[k], t2[k])]
            if diff:
                res["status"] = "NONDETERMINISTIC"
                res["nondeterministic_outputs"] = diff
                return res

        res["phase"] = "guard"
        t3, bufs = _guarded(case, base)
        case.launch(t3)
        broken = _guard_intact(bufs, t3)
        if broken:
            res["status"] = "OOB_WRITE"
            res["guard"] = broken
            return res
        g_outs = {k: t3[k] for k in case.outputs}
        if "vs_npu_reference" in res:
            g_ok, g_per = compare_npu(g_outs, case, _clone(base))
        elif "vs_bf16_bound" in res:
            g_ok, g_per = compare_bf16(g_outs, bf16_center, case)
        else:
            g_ok, g_per = compare_all(g_outs, refs, case)
        if not g_ok:
            # The guard held, but the outputs at a non-zero storage offset are
            # wrong: the offset of a view was not honoured.
            res["status"] = "VIEW_WRONG"
            res["guard_vs_reference"] = g_per
            return res

        res["status"] = "PASS"
        return res
    except BaseException as e:  # noqa: B902 -- classify everything
        res["status"] = "ERROR"
        res["error"] = _error(e)
        return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    ap.add_argument("--backend", choices=("npu", "cpu"), required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--out", help="result JSON (default <workdir>/<backend>.json)")
    args = ap.parse_args()

    # Select the NPU before the corpus is imported: the tutorials query the
    # active driver at import time (03's get_autotune_config), as they would
    # for a user running them on the NPU.
    _select("npu")
    from .case import all_cases

    cases = all_cases()
    if args.case not in cases:
        print(f"unknown case {args.case!r}", file=sys.stderr)
        sys.exit(2)
    res = run(cases[args.case], args.backend, args.seed, args.workdir)
    out = Path(args.out or os.path.join(args.workdir, f"{args.backend}.json"))
    out.write_text(json.dumps(res, indent=1))
    print(f"{args.backend}: {res['status']}  ({res['phase']})")
    if res["status"] == "ERROR":
        print(res["error"]["traceback"], file=sys.stderr)


if __name__ == "__main__":
    main()
