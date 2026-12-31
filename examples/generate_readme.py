#!/usr/bin/env python3

# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Generates an operator dashboard for Triton-XDNA examples.
#
# Device support is determined by the presence of transform files:
#   transform_aie2.mlir  → AIE2 (NPU1) supported
#   transform_aie2p.mlir → AIE2P (NPU2) supported
#
# Usage:
#   python3 examples/generate_readme.py
#   python3 examples/generate_readme.py --output _site/index.md --base-url URL
#   python3 examples/generate_readme.py --verify

import argparse
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent

# ── Example registry ──────────────────────────────────────────────────
# Category, human-readable name, directory path (relative to examples/),
# and datatypes are manually maintained here.  When adding a new example,
# add an entry to this list.

EXAMPLES = [
    {
        "category": "Matrix",
        "name": "Matrix Multiplication (BF16)",
        "path": "matmul_bf16_m64_n64_k64",
        "datatypes": "bf16",
    },
    {
        "category": "Matrix",
        "name": "Padded Matrix Multiplication (F32, A Transposed)",
        "path": "matmul_f32_m64_n32_k16_padded_atransposed",
        "datatypes": "f32 (bf16 emulation)",
    },
    {
        "category": "Matrix",
        "name": "Matrix Multiplication (INT8)",
        "path": "matmul_i8_m64_n64_k64",
        "datatypes": "i8",
    },
    {
        "category": "Matrix",
        "name": "Matrix Multiplication (INT8, Large Tile)",
        "path": "matmul_i8_m128_n64_k64",
        "datatypes": "i8",
    },
    {
        "category": "Matrix",
        "name": "Matrix Multiplication (BF16, K Loop)",
        "path": "matmul_bf16_k_loop",
        "datatypes": "bf16",
    },
    {
        "category": "Matrix",
        "name": "Matrix Multiplication (BF16, Elementwise Epilogue)",
        "path": "matmul_bf16_epilogue",
        "datatypes": "bf16",
    },
    {
        "category": "Matrix",
        "name": "Matrix Multiplication (Autotune)",
        "path": "autotune-matmul",
        "datatypes": "bf16",
    },
    {
        "category": "Element-wise",
        "name": "ReLU",
        "path": "relu",
        "datatypes": "bf16",
    },
    {
        "category": "Element-wise",
        "name": "Sigmoid",
        "path": "sigmoid",
        "datatypes": "bf16",
    },
    {
        "category": "Element-wise",
        "name": "SiLU",
        "path": "silu",
        "datatypes": "bf16",
    },
    {
        "category": "Element-wise",
        "name": "GELU",
        "path": "gelu",
        "datatypes": "bf16",
    },
    {
        "category": "Element-wise",
        "name": "Erf / exact GELU",
        "path": "erf",
        "datatypes": "bf16",
    },
    {
        "category": "Element-wise",
        "name": "Leaky ReLU",
        "path": "leaky_relu",
        "datatypes": "bf16",
    },
    {
        "category": "Element-wise",
        "name": "SwiGLU",
        "path": "swiglu",
        "datatypes": "bf16",
    },
    {
        "category": "Element-wise",
        "name": "AXPY",
        "path": "axpy",
        "datatypes": "bf16",
    },
    {
        "category": "Element-wise",
        "name": "Vector Add",
        "path": "vec-add",
        "datatypes": "bf16",
    },
    {
        "category": "Normalization",
        "name": "RMS Normalization",
        "path": "rms_norm",
        "datatypes": "bf16",
    },
    {
        "category": "Normalization",
        "name": "Weighted RMS Normalization",
        "path": "weighted_rms_norm",
        "datatypes": "bf16",
    },
    {
        "category": "Normalization",
        "name": "Softmax",
        "path": "test_softmax",
        "datatypes": "bf16",
    },
    {
        "category": "Normalization",
        "name": "Layer Normalization",
        "path": "test_layernorm",
        "datatypes": "f32",
    },
    {
        "category": "Pooling",
        "name": "Average Pool",
        "path": "average_pool",
        "datatypes": "bf16",
    },
    {
        "category": "Special",
        "name": "2D Block Load",
        "path": "load_2d_block",
        "datatypes": "f32",
    },
    {
        "category": "Special",
        "name": "Multi-Driver",
        "path": "multi_drivers",
        "datatypes": "bf16",
    },
    {
        "kind": "model",
        "name": "GPT-2",
        "path": "gpt2",
        "datatypes": "bf16",
        "description": (
            "End-to-end GPT-2 inference (all four sizes: small/medium/large/xl) "
            "composed from Triton kernels, running across iGPU and NPU."
        ),
    },
    {
        "kind": "feature",
        "name": "Zero-Copy iGPU/NPU Buffers",
        "path": "zero_copy",
        "datatypes": "f32",
        "description": (
            "Buffers the iGPU and the NPU can both address, so a tensor handed "
            "from one to the other never moves -- with a benchmark of the "
            "hand-off with and without copies, under both NPU runtimes."
        ),
    },
    {
        "kind": "model",
        "name": "Qwen2.5",
        "path": "qwen2_5",
        "datatypes": "bf16",
        "description": (
            "End-to-end Qwen2.5-Instruct inference (0.5B/1.5B) composed from "
            "Triton kernels, with KV-cached autoregressive generation running "
            "across iGPU and NPU."
        ),
    },
    {
        "kind": "model",
        "name": "Llama-3.2-1B (Q4NX)",
        "path": "llama32_1b_q4nx",
        "datatypes": "bf16 prefill, q4nx decode",
        "description": (
            "End-to-end Llama-3.2-1B on the NPU: a Triton prefill built from "
            "this repo's kernels, and a decode that runs every layer and the "
            "LM head in one Triton superkernel dispatch a token (mlir-air's "
            "fused Q4NX decode with --decode npu)."
        ),
    },
    {
        "kind": "model",
        "name": "Llama-3.2-3B (Q4NX)",
        "path": "llama32_3b_q4nx",
        "datatypes": "bf16 prefill, q4nx decode",
        "description": (
            "The Llama-3.2-3B configuration of the same Triton prefill and "
            "superkernel decode, sharing the llm_q4nx harness."
        ),
    },
    {
        "kind": "model",
        "name": "Llama-3.1-8B (Q4NX)",
        "path": "llama31_8b_q4nx",
        "datatypes": "bf16 prefill, q4nx decode",
        "description": (
            "The Llama-3.1-8B configuration of the same split. The same block "
            "as the 1B -- SwiGLU, one norm pair, no qk-norm -- but 32 layers "
            "of 4096 against the 1B's 16 of 2048, and an untied LM head."
        ),
    },
    {
        "kind": "model",
        "name": "Qwen3-4B (Q4NX)",
        "path": "qwen3_4b_q4nx",
        "datatypes": "bf16 prefill, q4nx decode",
        "description": (
            "Qwen3-4B on the same Triton prefill and superkernel decode, and the "
            "first Q4NX model here that is not Llama-shaped: each head is "
            "RMS-normalized between the QKV projection and RoPE."
        ),
    },
    {
        "kind": "model",
        "name": "Qwen3-8B (Q4NX)",
        "path": "qwen3_8b_q4nx",
        "datatypes": "bf16 prefill, q4nx decode",
        "description": (
            "Qwen3-4B's block at 4096, reusing its forward unchanged. What it "
            "adds is size: an untied LM head, and a decode whose weights no "
            "longer fit one buffer."
        ),
    },
    {
        "kind": "model",
        "name": "Qwen2.5-7B (Q4NX)",
        "path": "qwen25_7b_q4nx",
        "datatypes": "bf16 prefill, q4nx decode",
        "description": (
            "Llama-shaped but for a bias on the q, k and v projections, which "
            "nothing else here has. Its weights are not a bundle either: an "
            "upstream checkpoint is quantized on load."
        ),
    },
    {
        "kind": "model",
        "name": "Qwen2.5-3B (Q4NX)",
        "path": "qwen25_3b_q4nx",
        "datatypes": "bf16 prefill, q4nx decode",
        "description": (
            "Qwen2.5-7B's block at 2048, on the same biased-QKV forward. The "
            "only model here whose mlir-air decode (--decode npu) runs with "
            "the dual-channel weight feed off."
        ),
    },
    {
        "kind": "model",
        "name": "Phi-4-mini (Q4NX)",
        "path": "phi4_mini_q4nx",
        "datatypes": "bf16 prefill, q4nx decode",
        "description": (
            "Llama-shaped but for the rotation: RoPE covers 96 of each head's "
            "128 lanes, on frequencies read from a LongRoPE table in the "
            "bundle. The first model here whose delta is in the operator."
        ),
    },
    {
        "kind": "model",
        "name": "Gemma3-4B (Q4NX)",
        "path": "gemma3_4b_q4nx",
        "datatypes": "bf16 prefill, q4nx decode",
        "description": (
            "Gemma3-4B on the same prefill and decode, and the furthest from the Llama "
            "block: a four-norm sandwich, two RoPE thetas chosen per layer, a "
            "1024-token sliding window, and a GELU-tanh GLU."
        ),
    },
    {
        "kind": "model",
        "name": "Gemma4-E2B (Q4NX)",
        "path": "gemma4_e2b_q4nx",
        "datatypes": "bf16 prefill, q4nx decode",
        "description": (
            "Gemma3's block plus per-layer embeddings, layers that differ in "
            "shape from each other, and twenty that carry no KV cache of "
            "their own. Its decode is one Triton superkernel dispatch a token, "
            "or with --decode npu mlir-air's per-layer-embedding engine rather "
            "than the shared one."
        ),
    },
    {
        "kind": "model",
        "name": "Gemma4-E4B (Q4NX)",
        "path": "gemma4_e4b_q4nx",
        "datatypes": "bf16 prefill, q4nx decode",
        "description": (
            "Gemma4-E2B's architecture at D 2560 and 42 layers, with two KV "
            "heads. mlir-air's fused NPU prefill, and the superkernel decode "
            "or mlir-air's per-layer-embedding one."
        ),
    },
    {
        "kind": "model",
        "name": "Gemma4-E2B flash (image)",
        "path": "gemma4_e2b_flash",
        "datatypes": "bf16 vision + prefill, q4nx decode",
        "description": (
            "An image turn on Gemma4-E2B: the vision tower encodes the "
            "image's patches into soft tokens that take the place of the "
            "image placeholders in the prompt. The tower, the prefill and "
            "the decode each run on the NPU or the iGPU."
        ),
    },
    {
        "kind": "model",
        "name": "Gemma4-E4B flash (image)",
        "path": "gemma4_e4b_flash",
        "datatypes": "bf16 vision + prefill, q4nx decode",
        "description": (
            "Gemma4-E2B flash's image turn on the Gemma4-E4B checkpoint, "
            "whose soft tokens are projected to D 2560."
        ),
    },
    {
        "kind": "model",
        "name": "Hy-Memory-30B-A3B",
        "path": "hy_memory_30b_a3b_q4nx",
        "datatypes": "q4_k prefill and decode",
        "description": (
            "A mixture-of-experts model (48 layers, 128 experts, 8 a token), "
            "as Triton superkernels: the superkernel prefill with the experts' "
            "GEMMs on runs of expert blocks, then the decode's 48 layers in one "
            "dispatch with the router fetching each token's experts on the "
            "device; run through the shared Q4NX harness and gated on mlir-air's "
            "CPU reference's greedy continuation."
        ),
    },
    {
        "kind": "model",
        "name": "Muse Glimmer 1.5 30B",
        "path": "muse_glimmer15_30b_q4nx",
        "datatypes": "bfp16 prefill (q4_k weights), q4_k decode",
        "description": (
            "The prefill on the NPU as Triton superkernels -- mlir-air's "
            "run-time shape bfp16 GEMMs and flash attention, their cores "
            "calling mlir-air's generated microkernels (air.extern) -- with "
            "the host steps on triton-cpu; the decode on the iGPU, from the "
            "KV cache the prefill writes in pages the host and the iGPU "
            "share. The prefill can run on the iGPU instead (bf16 GEMMs on "
            "the Q4_K weights, flash attention). Run through the shared Q4NX "
            "harness and gated on a PyTorch reference's greedy continuation."
        ),
    },
    {
        "kind": "benchmark",
        "name": "KernelBench Level 1",
        "path": "kernel_bench",
        "datatypes": "f32, bf16",
        "description": (
            "All 100 problems of KernelBench Level 1 as Triton kernels on the "
            "NPU, each graded against its reference model; CI requires all "
            "100 correct."
        ),
    },
    {
        "kind": "model",
        "name": "Qwen3-Omni-30B-A3B (iGPU + NPU)",
        "path": "qwen3_omni",
        "datatypes": "W4A16 + bf16 on the iGPU, bfp16 / bf16 on the NPU",
        "description": (
            "Text, image and audio in, text and streaming speech out, in one "
            "process: the Thinker, Talker and encoders on the iGPU; the vision "
            "encoder's GEMMs (one bfp16 superkernel) and Code2Wav's "
            "convolutions on the NPU, sharing memory with the iGPU."
        ),
    },
]

# Directories under examples/ that are not examples. Keep in step with
# DEFAULT_SKIPPED_EXAMPLES in scripts/run_tests.py, which already excludes
# llm_q4nx for the same reason: it is the harness the *_q4nx examples share,
# its files are libraries, and the two with a __main__ are build steps.
VERIFY_IGNORE = {"__pycache__", "llm_q4nx"}


def get_device_support(example_dir):
    """Check which device targets have transform files.

    Returns (has_aie2, has_aie2p) as booleans.
    """
    has_aie2 = (example_dir / "transform_aie2.mlir").exists()
    has_aie2p = (example_dir / "transform_aie2p.mlir").exists()
    return has_aie2, has_aie2p


def generate_kind_table(kind, base_url=""):
    """Generate markdown table rows for one non-operator section."""
    rows = []
    for ex in EXAMPLES:
        if ex.get("kind") != kind:
            continue
        path = ex["path"]
        link = f"{base_url}{path}/"
        row = (
            f'| [{ex["name"]}]({link}) '
            f'| {ex["description"]} '
            f'| {ex["datatypes"]} '
            f"| [{path}/]({link}) |"
        )
        rows.append(row)
    return rows


def generate_dashboard_table(base_url=""):
    """Generate markdown table rows for the operator dashboard."""
    rows = []
    for ex in EXAMPLES:
        if ex.get("kind"):
            continue
        example_dir = SCRIPT_DIR / ex["path"]
        if example_dir.is_dir():
            aie2, aie2p = get_device_support(example_dir)
        else:
            aie2, aie2p = False, False

        path = ex["path"]
        link = f"{base_url}{path}/"
        aie2_cell = "\u2705" if aie2 else "\u2014"
        aie2p_cell = "\u2705" if aie2p else "\u2014"
        row = (
            f'| {ex["category"]} '
            f'| [{ex["name"]}]({link}) '
            f'| {ex["datatypes"]} '
            f"| {aie2_cell} "
            f"| {aie2p_cell} "
            f"| [{path}/]({link}) |"
        )
        rows.append(row)
    return rows


def generate_readme(base_url=""):
    """Generate the full dashboard markdown content."""
    table_rows = generate_dashboard_table(base_url=base_url)
    table_body = "\n".join(table_rows)
    model_body = "\n".join(generate_kind_table("model", base_url=base_url))
    feature_body = "\n".join(generate_kind_table("feature", base_url=base_url))
    benchmark_body = "\n".join(generate_kind_table("benchmark", base_url=base_url))

    return f"""\
<!-- This file is auto-generated by generate_readme.py. Do not edit manually. -->

# Triton-XDNA Examples

These examples demonstrate how to write \
[Triton](https://github.com/triton-lang/triton) kernels that compile and \
run on AMD XDNA\u2122 NPUs via the \
[MLIR-AIR](https://github.com/Xilinx/mlir-air) compilation flow.

## End-to-End Models

Complete models\u2014not just single operators\u2014built by composing Triton \
kernels and running across the iGPU and NPU.

| Model | Description | Datatype(s) | Example |
|:------|:------------|:------------|:--------|
{model_body}

## Operator Dashboard

| Category | Operation | Datatype(s) | AIE2 | AIE2P | Example |
|:---------|:----------|:------------|:----:|:-----:|:--------|
{table_body}

### Legend

- \u2705 Transform file available (device target supported)
- \u2014 Not yet available

**AIE2** = AMD Ryzen\u2122 AI (Phoenix, NPU1) &nbsp;&nbsp; \
**AIE2P** = AMD Ryzen\u2122 AI (Strix, NPU2)

## Runtime Features

Backend capabilities rather than single operators, demonstrated end to end.

| Feature | Description | Datatype(s) | Example |
|:--------|:------------|:------------|:--------|
{feature_body}

## Benchmark Suites

Published operator suites, every problem run on the NPU and checked against \
the suite's reference.

| Suite | Description | Datatype(s) | Example |
|:------|:------------|:------------|:--------|
{benchmark_body}

## Running Examples

Make sure XRT is sourced and a virtual environment with `triton-xdna` \
is active (see top-level [README](../README.md)):

```bash
source /opt/xilinx/xrt/setup.sh

# Run an example on AIE2 (NPU1):
cd matmul_bf16_m64_n64_k64
AIR_TRANSFORM_TILING_SCRIPT=transform_aie2.mlir python matmul_bf16_m64_n64_k64.py

# Run on AIE2P (NPU2):
AIR_TRANSFORM_TILING_SCRIPT=transform_aie2p.mlir python matmul_bf16_m64_n64_k64.py
```

## Running All Tests

```bash
python scripts/run_tests.py --device aie2 --verbose
python scripts/run_tests.py --device aie2p --verbose
```
"""


def verify_registry():
    """Check for example directories not listed in the EXAMPLES registry.

    Returns True if all directories are accounted for, False otherwise.
    """
    registered = {ex["path"] for ex in EXAMPLES}
    missing = []
    for entry in sorted(SCRIPT_DIR.iterdir()):
        if not entry.is_dir():
            continue
        if entry.name in VERIFY_IGNORE:
            continue
        # Skip build artifact directories
        if entry.name == "air_project":
            continue
        if entry.name not in registered:
            missing.append(entry.name)

    if missing:
        for name in missing:
            print(f"WARNING: {name}/ is not in the EXAMPLES registry")
        return False
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate the Triton-XDNA examples operator dashboard."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=SCRIPT_DIR / "README.md",
        help="Output file path (default: examples/README.md)",
    )
    parser.add_argument(
        "--base-url",
        default="",
        help="Base URL prefix for example links (default: relative links)",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify all example directories are in the registry (exit 1 if not)",
    )
    args = parser.parse_args()

    if args.verify:
        if not verify_registry():
            print("Registry verification failed.")
            sys.exit(1)
        print("Registry verification passed.")

    content = generate_readme(base_url=args.base_url)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Explicit encoding: the dashboard is full of status emoji, and the
    # platform default (cp1252 on Windows) cannot represent them.
    args.output.write_text(content, encoding="utf-8")
    print(f"Generated {args.output}")
