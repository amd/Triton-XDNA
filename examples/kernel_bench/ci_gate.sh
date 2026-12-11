#!/bin/bash
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# CI gate: fetch KernelBench at the revision the solutions target, run the
# whole of Level 1 (sweep.sh) and fail unless every problem is graded correct.
#
# Usage:  ./ci_gate.sh [workdir]
set -euo pipefail

# The KernelBench revision the solutions and the README's results are for.
KBENCH_REVISION=423217d9fda91e0c2d67e4a43bf62f96f6d104f1

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="${1:-$(mktemp -d)}"
mkdir -p "$WORK"

rm -rf "$WORK/KernelBench"
git init -q "$WORK/KernelBench"
git -C "$WORK/KernelBench" fetch -q --depth 1 \
    https://github.com/ScalingIntelligence/KernelBench.git "$KBENCH_REVISION"
git -C "$WORK/KernelBench" checkout -q FETCH_HEAD
export KBENCH_ROOT="$WORK/KernelBench/KernelBench"

TSV="$WORK/kernel_bench.tsv"
rm -f "$TSV"
"$HERE/sweep.sh" "$TSV" 900

# The statuses of run_kbench.CORRECT.
# correct-f64ref: graded against f64 because the f32 reference is unsound.
# correct-underflow: graded against f64 because the output is mostly below the
# f32 min normal. Both are full gates (gate.py); anything else fails.
bad=$(tail -n +2 "$TSV" | awk -F'\t' '$2 !~ /^(correct|correct-f64ref|correct-underflow)$/')
n=$(($(wc -l < "$TSV") - 1))
want=$(ls "$KBENCH_ROOT/level1"/*.py | wc -l)
if [[ "$n" -ne "$want" || "$n" -eq 0 ]]; then
    echo "❌ KernelBench Level 1: $n results for $want problems"
    exit 1
fi
if [[ -n "$bad" ]]; then
    echo "❌ KernelBench Level 1: problems not graded correct:"
    printf '%s\n' "$bad" | cut -c1-300
    exit 1
fi
echo "🎉 KernelBench Level 1: all $n problems correct"
