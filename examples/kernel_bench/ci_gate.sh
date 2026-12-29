#!/bin/bash
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# CI gate: fetch KernelBench at the revision the solutions target, run Level 1
# (sweep.sh) and fail unless every problem it runs is graded correct.
#
# Usage:  ./ci_gate.sh [workdir] [pr|nightly]
#
# nightly (the default) runs all of Level 1. pr runs PR_PROBLEMS: one or two
# problems of each kind, picked among the faster ones of that kind.
set -euo pipefail

# By kind: matmul (plain, large K, irregular shapes, 3D), elementwise (scalar
# multiply, tanh-GELU), softmax, the losses (log-softmax and a reduction to a
# scalar), LayerNorm, sum and argmax reductions, pooling, convolutions (2D, 3D,
# grouped strided transposed 3D) and attention.
PR_PROBLEMS=(
    1_Square_matrix_multiplication_
    6_Matmul_with_large_K_dimension_
    8_Matmul_with_irregular_shapes_
    10_3D_tensor_matrix_multiplication
    5_Matrix_scalar_multiplication
    88_MinGPTNewGelu
    23_Softmax
    95_CrossEntropyLoss
    98_KLDivLoss
    40_LayerNorm
    47_Sum_reduction_over_a_dimension
    51_Argmax_over_a_dimension
    44_Average_Pooling_1D
    50_conv_standard_2D__square_input__square_kernel
    54_conv_standard_3D__square_input__square_kernel
    72_conv_transposed_3D_asymmetric_input_asymmetric_kernel___strided_padded_grouped_
    97_ScaledDotProductAttention
)

# The KernelBench revision the solutions and the README's results are for.
KBENCH_REVISION=423217d9fda91e0c2d67e4a43bf62f96f6d104f1

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="${1:-$(mktemp -d)}"
SCOPE="${2:-nightly}"
mkdir -p "$WORK"
case "$SCOPE" in
    pr) PROBLEMS=("${PR_PROBLEMS[@]}") ;;
    nightly) PROBLEMS=() ;;
    *) echo "usage: $0 [workdir] [pr|nightly]" >&2; exit 2 ;;
esac

rm -rf "$WORK/KernelBench"
git init -q "$WORK/KernelBench"
git -C "$WORK/KernelBench" fetch -q --depth 1 \
    https://github.com/ScalingIntelligence/KernelBench.git "$KBENCH_REVISION"
git -C "$WORK/KernelBench" checkout -q FETCH_HEAD
export KBENCH_ROOT="$WORK/KernelBench/KernelBench"

# A renamed problem would otherwise run as a missing file and be reported as a
# crash, which says nothing about why.
for p in "${PROBLEMS[@]}"; do
    [[ -f "$KBENCH_ROOT/level1/$p.py" ]] || { echo "❌ no Level 1 problem $p"; exit 1; }
done

TSV="$WORK/kernel_bench.tsv"
rm -f "$TSV"
"$HERE/sweep.sh" "$TSV" 900 "${PROBLEMS[@]}"

# The statuses of run_kbench.CORRECT.
# correct-f64ref: graded against f64 because the f32 reference is unsound.
# correct-underflow: graded against f64 because the output is mostly below the
# f32 min normal. Both are full gates (gate.py); anything else fails.
bad=$(tail -n +2 "$TSV" | awk -F'\t' '$2 !~ /^(correct|correct-f64ref|correct-underflow)$/')
n=$(($(wc -l < "$TSV") - 1))
if [[ "$SCOPE" = pr ]]; then
    want=${#PR_PROBLEMS[@]}
else
    want=$(ls "$KBENCH_ROOT/level1"/*.py | wc -l)
fi
if [[ "$n" -ne "$want" || "$n" -eq 0 ]]; then
    echo "❌ KernelBench Level 1: $n results for $want problems"
    exit 1
fi
if [[ -n "$bad" ]]; then
    echo "❌ KernelBench Level 1: problems not graded correct:"
    printf '%s\n' "$bad" | cut -c1-300
    exit 1
fi
echo "🎉 KernelBench Level 1 ($SCOPE): all $n problems correct"
