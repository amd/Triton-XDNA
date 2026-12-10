#!/bin/bash
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Run a KernelBench level one problem per process.
#
# Usage:  ./sweep.sh <out.tsv> [per-problem-timeout-seconds] [problem ...]
# With no explicit problems, sweeps every problem in $KBENCH_ROOT/level1.
set -u

OUT="${1:?usage: sweep.sh <out.tsv> [timeout_s] [problem ...]}"
TMO="${2:-1800}"
shift 2 2>/dev/null || shift 1
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KB="${KBENCH_ROOT:-/tmp/KernelBench/KernelBench}"

if [[ $# -gt 0 ]]; then
    PROBLEMS=("$@")
else
    mapfile -t PROBLEMS < <(ls "$KB/level1"/*.py | xargs -n1 basename | sed 's/\.py$//' | sort -t_ -k1 -n)
fi

# Resumable: problems already recorded in the TSV are skipped.
if [[ -s "$OUT" ]]; then
    echo "resuming: $(($(wc -l < "$OUT") - 1)) problems already recorded in $OUT"
else
    # Same columns as run_kbench.COLUMNS.
    printf 'stem\tstatus\truntime_ms\tdispatches\tatol\trtol\tconstrained\tkb_bf16\tdetail\n' > "$OUT"
fi

for p in "${PROBLEMS[@]}"; do
    if cut -f1 "$OUT" | grep -qxF "$p"; then
        continue
    fi
    line=$(timeout "$TMO" python "$HERE/run_kbench.py" "$p" --tsv /dev/stdout 2>/dev/null \
           | grep -P '^\S+\t' | grep -v '^stem\t' | tail -1; exit "${PIPESTATUS[0]}")
    rc=$?
    if [[ -z "$line" ]]; then
        if [[ $rc -eq 124 ]]; then
            line=$(printf '%s\ttimeout\t\t\t\t\t\t\texceeded %ss' "$p" "$TMO")
        else
            line=$(printf '%s\tharness-crash\t\t\t\t\t\t\tno result row (rc=%s)' "$p" "$rc")
        fi
    fi
    printf '%s\n' "$line" >> "$OUT"
    printf '%s\n' "$line" | cut -c1-160
done

echo "=== summary ==="
tail -n +2 "$OUT" | cut -f2 | sort | uniq -c | sort -rn
