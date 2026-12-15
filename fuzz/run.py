# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""Run fuzz cases, one subprocess per (case, backend), and summarize.

    python -m fuzz.run --list
    python -m fuzz.run -k 01-vector-add -k 02-fused-softmax --out fuzz/results/x
    python -m fuzz.run --out fuzz/results/x --resume

Each case gets <out>/cases/<slug>/ holding the triton-cpu and NPU results,
the worker logs and the NPU air_project. Results are appended to
<out>/results.jsonl as they finish; <out>/summary.md is rewritten at the end
(or by `python -m fuzz.triage <out>`).
"""

import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from . import triage

REPO = Path(__file__).resolve().parents[1]


def slug(case_id):
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", case_id).strip("_")[:100]
    return f"{s}-{hashlib.sha1(case_id.encode()).hexdigest()[:8]}"


# Compile-time tools the worker spawns, by the name they run under.
_TOOLS = re.compile(
    r"\b(aircc|aiecc|air-opt|aie-opt|aie-translate|triton-shared-opt|"
    r"llc|opt|clang\+\+|clang|ld\.lld|g\+\+|bootgen|xclbinutil)\b"
)


def _busy_tool(pgid):
    """Name of a compile tool still alive in process group pgid, if any."""
    try:
        ps = subprocess.check_output(["ps", "-eo", "pgid=,pid=,args="], text=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    for line in ps.splitlines():
        parts = line.split(None, 2)
        if len(parts) < 3 or parts[0] != str(pgid) or parts[1] == str(pgid):
            continue
        m = _TOOLS.search(os.path.basename(parts[2].split()[0]))
        if m:
            return m.group(1)
    return None


def _worker(case_id, backend, seed, workdir, timeout, env):
    log = workdir / f"{backend}.log"
    res_path = workdir / f"{backend}.json"
    if res_path.exists():
        res_path.unlink()
    cmd = [sys.executable, "-m", "fuzz.worker", "--case", case_id]
    cmd += ["--backend", backend, "--seed", str(seed), "--workdir", str(workdir)]
    t0 = time.perf_counter()
    with open(log, "w") as f:
        p = subprocess.Popen(
            cmd,
            stdout=f,
            stderr=subprocess.STDOUT,
            cwd=REPO,
            env=env,
            start_new_session=True,
        )
        timed_out = None
        try:
            rc = p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            # Record what was running before killing it: a compiler still
            # working is a compile-time blowup, not a hung device.
            timed_out = _busy_tool(p.pid) or "device"
            os.killpg(p.pid, signal.SIGKILL)
            rc = p.wait()
    wall = time.perf_counter() - t0
    res = json.loads(res_path.read_text()) if res_path.exists() else None
    return res, log.read_text(errors="replace"), rc, timed_out, wall


def _max_err(npu):
    if not npu or "vs_reference" not in npu:
        return None
    bad = {k: v for k, v in npu["vs_reference"]["outputs"].items() if not v["ok"]}
    if not bad:
        return None
    return "; ".join(
        f"{k}: max_abs {v.get('max_abs', 0):.3g} max_rel {v.get('max_rel', 0):.3g} "
        f"bad {v.get('n_bad', '?')}/{v.get('n', '?')}"
        + (
            f" unwritten {v['n_unwritten_or_nan']}"
            if v.get("n_unwritten_or_nan")
            else ""
        )
        for k, v in bad.items()
    )


BACKEND = "npu"
# Per-case limit in seconds; overrides Case.timeout_s when set.
TIMEOUT = None


def run_case(case, seed, out, env, use_cpu):
    workdir = out / "cases" / slug(case.id)
    workdir.mkdir(parents=True, exist_ok=True)
    row = {
        "case": case.id,
        "seed": seed,
        "workdir": str(workdir.relative_to(out)),
        "backend": BACKEND,
    }
    if use_cpu and case.cpu_oracle:
        cpu, _, rc, to, wall = _worker(
            case.id, "cpu", seed, workdir, TIMEOUT or 600, env
        )
        row["cpu_status"] = ("TIMEOUT" if to else None) or (
            cpu["status"] if cpu else f"CRASH({rc})"
        )
        row["cpu_s"] = round(wall, 1)
    else:
        row["cpu_status"] = "skipped"
    npu, log, rc, to, wall = _worker(
        case.id, BACKEND, seed, workdir, TIMEOUT or case.timeout_s, env
    )
    cat, stage, sig = triage.classify(case.expect, npu, log, rc, to, workdir)
    row.update(category=cat, stage=stage, signature=sig, npu_s=round(wall, 1))
    row.update(expect=case.expect, returncode=rc, timed_out=to)
    if npu:
        row["phase"] = npu.get("phase")
        if npu.get("first_launch_s") is not None:
            row["first_launch_s"] = round(npu["first_launch_s"], 2)
        if npu.get("second_launch_s") is not None:
            row["second_launch_s"] = round(npu["second_launch_s"], 3)
        if npu.get("vs_cpu"):
            row["npu_matches_cpu"] = npu["vs_cpu"]["ok"]
        if npu.get("routes") is not None:
            row["routes"] = sorted({x["route"] for x in npu["routes"]})
            why = [x["why"] for x in npu["routes"] if x["route"] == "host"]
            if why:
                row["host_why"] = why[0][:300]
    me = _max_err(npu)
    if me:
        row["max_err"] = me
    return row


def _probe(out, env):
    from .probe import PROBE_ID

    workdir = out / "probe"
    workdir.mkdir(parents=True, exist_ok=True)
    # The probe checks the device with the configuration CI uses, whatever
    # an experiment sets for the cases.
    env = {k: v for k, v in env.items() if k != "AIR_TRANSFORM_TILING_SCRIPT"}
    res, log, rc, to, _ = _worker(PROBE_ID, "npu", 0, workdir, 300, env)
    return (res or {}).get("status") == "PASS", log


def _git(*args, cwd=REPO):
    try:
        return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()
    except Exception:
        return "?"


def _versions():
    from importlib.metadata import PackageNotFoundError, version

    v = {}
    for pkg in ("triton-xdna", "mlir-air", "mlir-aie", "llvm-aie", "torch"):
        try:
            v[pkg] = version(pkg)
        except PackageNotFoundError:
            pass
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-k", action="append", default=[], help="substring of case id")
    ap.add_argument(
        "-x", action="append", default=[], help="skip cases whose id contains this"
    )
    ap.add_argument("--out", help="run directory (default fuzz/results/<time>)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-cpu", action="store_true", help="skip the triton-cpu oracle")
    ap.add_argument(
        "--resume", action="store_true", help="skip cases already in results.jsonl"
    )
    ap.add_argument(
        "--keep-cache", action="store_true", help="use the user's Triton cache"
    )
    ap.add_argument("--list", action="store_true")
    ap.add_argument(
        "--gate",
        action="store_true",
        help="exit 1 unless every case passes with every launch on the NPU (for CI)",
    )
    ap.add_argument(
        "--timeout",
        type=float,
        default=300,
        help="seconds per case and backend, overriding the case's own limit (0: use the case's)",
    )
    args = ap.parse_args()
    global TIMEOUT
    TIMEOUT = args.timeout or None

    from .worker import _select

    _select("npu")
    from .case import all_cases

    cases = {
        k: c
        for k, c in all_cases().items()
        if not k.startswith("probe/")
        and (not args.k or any(p in k for p in args.k))
        and not any(p in k for p in args.x)
    }
    if args.list:
        for k in cases:
            print(k)
        print(f"{len(cases)} case(s)", file=sys.stderr)
        return

    out = Path(
        args.out or REPO / "fuzz" / "results" / datetime.now().strftime("%Y%m%d-%H%M%S")
    )
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    if not args.keep_cache:
        # A cold cache per run: a stale cached binary must not hide a bug.
        env["TRITON_CACHE_DIR"] = str(out / "triton_cache")

    meta = {
        "started": datetime.now().isoformat(timespec="seconds"),
        "triton-xdna commit": _git("rev-parse", "--short", "HEAD")
        + (" (dirty)" if _git("status", "--porcelain", "--untracked-files=no") else ""),
        "triton commit": _git(
            "rev-parse", "--short=12", "HEAD", cwd=REPO / "third_party" / "triton"
        ),
        "seed": args.seed,
        "triton-cpu oracle": not args.no_cpu,
        **_versions(),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))

    done = set()
    results = out / "results.jsonl"
    if args.resume and results.exists():
        done = {
            json.loads(l)["case"] for l in results.read_text().splitlines() if l.strip()
        }

    ok, log = _probe(out, env)
    if not ok:
        print("device probe failed before the first case; not running.\n" + log[-3000:])
        sys.exit(3)

    todo = [c for k, c in cases.items() if k not in done]
    print(f"{len(todo)} case(s) -> {out}")
    for i, case in enumerate(todo, 1):
        row = run_case(case, args.seed, out, env, not args.no_cpu)
        with open(results, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(
            f"[{i}/{len(todo)}] {row['category']:<17} {row['npu_s']:>7.1f}s  {case.id}"
            + (f"   ({row['signature'][:110]})" if row["category"] != "PASS" else ""),
            flush=True,
        )
        if row["category"] == "HANG":
            ok, log = _probe(out, env)
            if not ok:
                print(
                    "device probe failed after a hang; stopping. Reset the NPU, then --resume."
                )
                break
    print(triage.summarize(out))
    if args.gate:
        bad = []
        for line in open(results):
            row = json.loads(line)
            if row["category"] != "PASS":
                bad.append(f"{row['case']}: {row['category']}")
            elif "host" in (row.get("routes") or []):
                bad.append(
                    f"{row['case']}: on the host: {row.get('host_why', '')[:200]}"
                )
        if bad:
            print("gate failed:\n  " + "\n  ".join(bad))
            sys.exit(1)


if __name__ == "__main__":
    main()
