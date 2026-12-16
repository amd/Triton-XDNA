# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""Classify worker results, compute failure signatures, write the summary.

python -m fuzz.triage <run-dir>      # rewrite <run-dir>/summary.md
"""

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

# Categories, worst first. The first three are silent: the user gets a wrong
# answer and no error.
SILENT = ("WRONG", "NONDETERMINISTIC", "OOB_WRITE", "VIEW_WRONG")
ORDER = SILENT + (
    "HANG",
    "CRASH",
    "COMPILE_TIMEOUT",
    "COMPILE_ERROR",
    "RUNTIME_ERROR",
    "REJECT_UNEXPECTED",
    "HARNESS_ERROR",
    "REJECT_CLEAN",
    "PASS",
)

# aircc runs these tools; the first that names itself in the log is the one
# that failed. Order matters: an MLIR pass failure inside aircc mentions the
# pipeline, a Peano failure names the binary.
_AIRCC_SUBSTAGES = [
    (
        re.compile(r"pass pipeline failed: builtin\.module\((?:func\.func\()?([\w-]+)"),
        None,
    ),
    (
        re.compile(r"\b(llc|opt|clang\+\+|clang|ld\.lld)\b.*(?:error|failed)", re.I),
        "peano",
    ),
    (re.compile(r"aie-translate|bootgen|xclbinutil", re.I), "aie-package"),
]

_REJECT_TYPES = ("NotImplementedError",)


def _norm(line):
    line = re.sub(r"loc\([^)]*\)\s*:?\s*", "", line)
    line = re.sub(r"/[\w./+-]+", "<path>", line)
    line = re.sub(r"%[\w#]+", "%v", line)
    line = re.sub(r"0x[0-9a-fA-F]+", "<hex>", line)
    line = re.sub(r"\d+", "N", line)
    return re.sub(r"\s+", " ", line).strip()[:240]


def _first_error_line(text):
    for line in text.splitlines():
        if re.search(r"\berror\b\s*:", line, re.I):
            return line
    return None


def _stage(err, log, workdir=None):
    """Which part of the compile or launch failed, from the traceback first
    (the driver function names are stable) and the tool output second."""
    cmd = err.get("cmd", "")
    etype = err.get("type", "")
    msg = err.get("message", "")
    tb = err.get("traceback", "")
    if "triton-shared-opt" in cmd or "_ttir_to_ttsharedir" in tb:
        return "ttshared"
    if "aircc" in cmd:
        for rx, name in _AIRCC_SUBSTAGES:
            m = rx.search(log)
            if m:
                return f"aircc:{name or m.group(1)}"
        return "aircc"
    if "_ttshared_to_air" in tb:
        if "Unable to parse module assembly" in msg:
            # The triton-shared output uses something AIR's context does not
            # register.
            return "air-import"
        if "transform failed" in msg:
            auto = (
                workdir
                and (Path(workdir) / "air_project" / "auto_transform.mlir").exists()
            )
            return "air-transform:" + ("auto-matmul" if auto else "default")
        return "air-passes"
    if re.search(r"\bg\+\+|\bgcc\b|\bc\+\+\b", cmd):
        return "launcher-build"
    if "llc" in cmd:
        return "llc"
    if "CompilationError" in etype:
        return "frontend"
    if "KeyError" in etype and "Keyword argument" in msg:
        return "launch-options"
    if "_launch_with_session" in tb or re.search(r"xrt|ert_", msg, re.I):
        return "runtime"
    return "other"


def classify(case_expect, npu, log, returncode, timed_out, workdir=None):
    """Return (category, stage, signature) for one NPU worker outcome."""
    if timed_out and timed_out != "device":
        return "COMPILE_TIMEOUT", timed_out, f"COMPILE_TIMEOUT in {timed_out}"
    if timed_out:
        return "HANG", "-", "HANG"
    if npu is None:
        sig = f"exit {returncode}"
        line = _first_error_line(log or "")
        if line:
            sig += ": " + _norm(line)
        return "CRASH", "-", sig
    status = npu["status"]
    if status == "PASS":
        return "PASS", "-", "PASS"
    if status != "ERROR":
        where = ""
        if status == "WRONG":
            sev = sorted(
                {
                    v.get("severity", "?")
                    for v in npu["vs_reference"]["outputs"].values()
                    if not v["ok"]
                }
            )
            where = " " + ",".join(sev)
        return status, "-", status + where
    err = npu["error"]
    if npu["phase"] in ("setup", "inputs", "reference", "compare"):
        return (
            "HARNESS_ERROR",
            npu["phase"],
            _norm(
                err["type"] + ": " + err["message"].splitlines()[0]
                if err["message"]
                else err["type"]
            ),
        )
    short = err["type"].rsplit(".", 1)[-1]
    if short in _REJECT_TYPES:
        cat = "REJECT_CLEAN" if case_expect == "reject" else "REJECT_UNEXPECTED"
        return cat, "frontend", _norm(f"{short}: {err['message'].splitlines()[0]}")
    stage = _stage(err, log or "", workdir)
    runtime_phase = npu["phase"] in ("rerun", "guard")
    line = _first_error_line(log or "") or _first_error_line(err.get("message", ""))
    if not line:
        msg_lines = [l for l in err.get("message", "").splitlines() if l.strip()]
        line = f"{short}: {msg_lines[-1] if msg_lines else ''}"
    cat = "RUNTIME_ERROR" if (stage == "runtime" or runtime_phase) else "COMPILE_ERROR"
    return cat, stage, f"{stage}: {_norm(line)}"


def _family(case_id):
    return case_id.split("[", 1)[0]


def reclassify(row, run_dir):
    """Recompute a row's classification from the files the workers left, so
    the rules here can change without rerunning the hardware."""
    wd = Path(run_dir) / row["workdir"]
    be = row.get("backend", "npu")
    npu_json = wd / f"{be}.json"
    npu = json.loads(npu_json.read_text()) if npu_json.exists() else None
    log = (
        (wd / f"{be}.log").read_text(errors="replace")
        if (wd / f"{be}.log").exists()
        else ""
    )
    cat, stage, sig = classify(
        row.get("expect", "pass"),
        npu,
        log,
        row.get("returncode"),
        # Rows from before timed_out was recorded only kept the category.
        row.get("timed_out", "device" if row.get("category") == "HANG" else None),
        wd,
    )
    row.update(category=cat, stage=stage, signature=sig)
    return row


def summarize(run_dir):
    run_dir = Path(run_dir)
    rows = [
        json.loads(l)
        for l in (run_dir / "results.jsonl").read_text().splitlines()
        if l.strip()
    ]
    rows = [reclassify(r, run_dir) for r in rows]
    meta = (
        json.loads((run_dir / "meta.json").read_text())
        if (run_dir / "meta.json").exists()
        else {}
    )
    out = ["# Fuzz run summary", ""]
    for k, v in meta.items():
        out.append(f"- **{k}**: {v}")
    out.append("")

    cats = Counter(r["category"] for r in rows)
    out += ["## Outcomes", "", "| category | cases |", "|---|---|"]
    for c in ORDER:
        if cats.get(c):
            out.append(f"| {c} | {cats[c]} |")
    out.append(f"| **total** | {len(rows)} |")
    out.append("")

    fams = defaultdict(Counter)
    for r in rows:
        fams[_family(r["case"])][r["category"]] += 1
    out += [
        "## By kernel",
        "",
        "| kernel | pass | total | outcomes |",
        "|---|---|---|---|",
    ]
    for f in sorted(fams):
        c = fams[f]
        detail = ", ".join(f"{k} {c[k]}" for k in ORDER if c.get(k) and k != "PASS")
        out.append(f"| {f} | {c.get('PASS', 0)} | {sum(c.values())} | {detail} |")
    out.append("")

    sigs = defaultdict(list)
    for r in rows:
        if r["category"] != "PASS":
            sigs[(r["category"], r["signature"])].append(r)
    out += ["## Failure signatures", ""]
    ranked = sorted(sigs.items(), key=lambda kv: (ORDER.index(kv[0][0]), -len(kv[1])))
    for i, ((cat, sig), rs) in enumerate(ranked, 1):
        out.append(f"### S{i}. {cat} -- {len(rs)} case(s)")
        out.append("")
        out.append(f"`{sig}`")
        out.append("")
        for r in rs:
            extra = ""
            if r.get("max_err"):
                extra = f" -- {r['max_err']}"
            cpu = r.get("cpu_status")
            if cpu and cpu != "PASS":
                extra += f" (triton-cpu: {cpu})"
            out.append(f"- `{r['case']}`{extra}")
        out.append("")

    cpu_bad = [r for r in rows if r.get("cpu_status") not in (None, "PASS", "skipped")]
    if cpu_bad:
        out += ["## triton-cpu oracle disagreements", ""]
        out.append(
            "Cases where triton-cpu itself fails the reference: a kernel, "
            "tolerance or harness problem rather than a Triton-XDNA one."
        )
        out.append("")
        for r in cpu_bad:
            out.append(f"- `{r['case']}`: {r['cpu_status']}")
        out.append("")
    (run_dir / "summary.md").write_text("\n".join(out))
    return "\n".join(out)


if __name__ == "__main__":
    print(summarize(sys.argv[1]))
