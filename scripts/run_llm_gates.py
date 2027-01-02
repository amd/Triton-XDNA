#!/usr/bin/env python3
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Run the Q4NX LLM gates on the NPU.

Each model runs every prefill/decode placement that
examples/llm_q4nx/registry.py says it supports. `--scope nightly` runs that for
every model; `--scope pr` runs a subset on two models that together still
reach every placement once, without the cases that need Gemma4-E2B's
triton-fused prefill or LM head built.

A model's cases run back to back after its own decode build: the decode
artifacts live in one directory per decode engine, stamped with the model they
were built for, so the next model's build replaces them.

Exit 77 from an example is a skip (the environment cannot run it), as in
run_tests.py. Exit status is 1 if anything failed.

    python scripts/run_llm_gates.py --scope pr
    python scripts/run_llm_gates.py --scope nightly -m qwen3_4b_q4nx
"""

import argparse
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
EXAMPLES = REPO / "examples"
SHARED = EXAMPLES / "llm_q4nx"

# Directory name -> registry name, in the order the models run. Most of what a
# model adds fails into fluent wrong text rather than an error, which is why
# the gates compare token ids against recorded ones.
MODELS = {
    "llama32_1b_q4nx": "llama-3.2-1b",
    "llama32_3b_q4nx": "llama-3.2-3b",
    # Declines (exit 77) on a host too small for its bf16 weights.
    "llama31_8b_q4nx": "llama-3.1-8b",
    # Per-head qk-norm and a decoupled q dim.
    "qwen3_4b_q4nx": "qwen3-4b",
    # Untied LM head; its own decode core stack and weight split.
    "qwen3_8b_q4nx": "qwen3-8b",
    # Biased projections; the only decode env with W_DUAL_CHAN=0.
    "qwen25_3b_q4nx": "qwen2.5-3b",
    # Quantizes an upstream checkpoint on load. Declines (exit 77) on a host
    # too small for its bf16 weights.
    "qwen25_7b_q4nx": "qwen2.5-7b",
    # Partial rotation (96 of 128 lanes) on LongRoPE frequencies.
    "phi4_mini_q4nx": "phi4-mini",
    # Norm sandwich, dual-theta RoPE, GELU GLU, sliding window in the decode.
    "gemma3_4b_q4nx": "gemma3-4b",
    # Per-layer embeddings and class map, KV sharing, the PLE decode engine.
    "gemma4_e2b_q4nx": "gemma4-e2b",
    # E2B's architecture at larger dims: two KV heads, one per attention CU.
    "gemma4_e4b_q4nx": "gemma4-e4b",
    # Mixture of experts; its decode is the superkernel only, run by the
    # harness itself (driver_api "superkernel").
    "hy_memory_30b_a3b_q4nx": "hy-memory-30b-a3b",
    # Mixture of experts with hyper-connections and Gated DeltaNet layers; no
    # mlir-air decode, and its placements are `--backend` rows.
    "qwen4_35b_a3b_q4nx": "qwen4-35b-a3b",
    # Its decode is on the iGPU, from the KV cache the NPU prefill writes in
    # pages the host and the iGPU share. Nightly only: its reference checks are
    # slow.
    "muse_glimmer15_30b_q4nx": "muse-glimmer15-30b",
}

# The dense models `--prefill-engine triton-fused` runs (fp_superkernel), by
# example directory (examples/llm_q4nx/harness.py's TRITON_FUSED_DENSE lists
# them by mlir-air's model keys).
TRITON_FUSED_DENSE = (
    "llama32_1b_q4nx",
    "llama32_3b_q4nx",
    "llama31_8b_q4nx",
    "phi4_mini_q4nx",
    "qwen3_4b_q4nx",
    "qwen3_8b_q4nx",
    "gemma3_4b_q4nx",
    "qwen25_3b_q4nx",
    "qwen25_7b_q4nx",
)

# The models whose default prefill is triton-fused (harness.py's
# TRITON_FUSED_DENSE and TRITON_FUSED_GEMMA4). Each also gates mlir-air's
# fused prefill, explicitly, as `air-fused`.
TRITON_FUSED_DEFAULT = TRITON_FUSED_DENSE + ("gemma4_e2b_q4nx",)

# On PRs: Llama-3.2-1B takes the KV handoffs, the full-ELF decode and the
# triton-fused prefill, Gemma4-E2B the other model family and the hetero
# prefill, Qwen2.5-3B the split-score attention (no weights). Gemma4-E2B's
# default and npu cases, which build its triton-fused prefill, and its
# triton-fused-lm-head are left to the nightly: they are its slow cases.
# Case names are those in `plan`.
PR_CASES = {
    "llama32_1b_q4nx": {
        "default",
        "npu",
        "triton",
        "triton-gpu",
        "igpu-gpu",
        "igpu-npu",
        "zero-copy",
        "dense-decode-vs-prefill",
        "elf",
        "superkernel",
        "air-fused",
    },
    "gemma4_e2b_q4nx": {
        "triton",
        "air-fused",
        "triton-fused-gemm",
        "triton-fused-attention",
        "hetero",
        "triton-gpu",
        "igpu-gpu",
        "decode-vs-prefill",
        "superkernel",
    },
    "qwen25_3b_q4nx": {"triton-fused-attention"},
}

# Greedy tokens to generate: at least as many as any recorded continuation.
MAX_TOKENS = "10"
TIMEOUT = 1200

HIDE_IGPU = {
    "CUDA_VISIBLE_DEVICES": "",
    "HIP_VISIBLE_DEVICES": "",
    "ROCR_VISIBLE_DEVICES": "",
}
SHOW_IGPU = {"HSA_OVERRIDE_GFX_VERSION": "11.5.1"}


@dataclass
class Case:
    name: str
    # What to run, relative to `cwd`.
    cmd: list
    cwd: Path
    env: dict = field(default_factory=dict)
    # Needs the model's NPU decode built.
    npu_decode: bool = False
    # Needs it built as mlir-air's full ELF (DECODE_ELF=1).
    elf: bool = False
    # Check that the KV cache reached the NPU decode in place.
    zero_copy: bool = False


def has_fused_prefill(model):
    import triton.language as tl

    try:
        tl.extra.npu.PrefillConfig(model)
    except tl.extra.npu.PrefillConfigError:
        return False
    return True


def plan(ex, spec, fused):
    """Every case `spec` supports, for example directory `ex`."""
    d = EXAMPLES / ex
    entry = [sys.executable, f"{ex}_inference.py"]
    gen = ["--max-tokens", MAX_TOKENS, "--greedy"]
    npu = ["--decode", "npu"]
    # The decode the harness picks by default: the superkernel where the model
    # has one, except under the HSA runtime, which drives mlir-air's.
    sk_default = (
        bool(spec.superkernel_decoder)
        and os.environ.get("AMD_TRITON_NPU_RUNTIME") != "hsa"
    )
    # A decode on the iGPU needs it visible.
    default_env = SHOW_IGPU if ex == "muse_glimmer15_30b_q4nx" else HIDE_IGPU
    cases = [
        # The defaults: the triton-fused prefill where the model has it
        # (mlir-air's fused prefill for the other fused models), and the
        # default decode, gated on the recorded continuation.
        Case("default", entry + gen, d, default_env, npu_decode=not sk_default),
    ]
    # A model with an mlir-air decode as well as the superkernel one.
    both = bool(spec.superkernel_decoder) and spec.driver_api != "superkernel"
    if both:
        # The default prefill again, and mlir-air's NPU decode.
        cases.append(Case("npu", entry + npu + gen, d, HIDE_IGPU, npu_decode=True))
    if fused:
        cases.append(
            Case(
                "triton",
                entry + ["--prefill-engine", "triton"] + npu + gen,
                d,
                HIDE_IGPU,
                npu_decode=True,
            )
        )
    if spec.supports_igpu and spec.driver_api == "superkernel":
        # A model the harness decodes itself has no Triton prefill engine nor
        # mlir-air decode: its iGPU path is the prompt and the decode both on
        # the iGPU.
        cases.append(
            Case(
                "igpu-gpu",
                entry + ["--prefill-engine", "igpu", "--decode", "gpu"] + gen,
                d,
                SHOW_IGPU,
            )
        )
    elif spec.supports_igpu:
        cases += [
            # RoPE and attention of the Triton prefill on the iGPU.
            Case(
                "hetero",
                entry
                + ["--prefill-engine", "triton", "--backend", "hetero"]
                + npu
                + gen,
                d,
                SHOW_IGPU,
                npu_decode=True,
            ),
            Case(
                "triton-gpu",
                entry + ["--prefill-engine", "triton", "--decode", "gpu"] + gen,
                d,
                SHOW_IGPU,
            ),
            Case(
                "igpu-gpu",
                entry + ["--prefill-engine", "igpu", "--decode", "gpu"] + gen,
                d,
                SHOW_IGPU,
            ),
            Case(
                "igpu-npu",
                entry + ["--prefill-engine", "igpu"] + npu + gen,
                d,
                SHOW_IGPU,
                npu_decode=True,
                zero_copy=spec.supports_xrt_zero_copy,
            ),
        ]
    if spec.supports_xrt_zero_copy:
        # The default run again, with the iGPU visible so the prefill writes
        # the decode's KV cache into pages XRT and HIP share.
        cases.append(
            Case(
                "zero-copy",
                entry + npu + gen,
                d,
                SHOW_IGPU,
                npu_decode=True,
                zero_copy=True,
            )
        )
    if ex in TRITON_FUSED_DEFAULT:
        # mlir-air's own fused prefill, which the default (triton-fused)
        # replaces, then its NPU decode.
        cases.append(
            Case(
                "air-fused",
                entry + ["--prefill-engine", "air-fused"] + npu + gen,
                d,
                HIDE_IGPU,
                npu_decode=True,
            )
        )
    if ex == "qwen25_3b_q4nx":
        # The fused prefill's attention with split scores, Qwen2.5's, alone
        # against numpy: large, nearly equal scores over several K blocks.
        cases.append(
            Case(
                "triton-fused-attention",
                [sys.executable, "test_fp_attention_split.py"],
                SHARED,
                HIDE_IGPU,
            )
        )
    if ex == "llama32_1b_q4nx":
        # Each iGPU decode step against a prefill re-run over the growing
        # prefix, after both the host and the iGPU prefill.
        cases.append(
            Case(
                "dense-decode-vs-prefill",
                [sys.executable, "test_dense_decode_vs_prefill.py", "--example", ex],
                SHARED,
                SHOW_IGPU,
            )
        )
    if ex == "gemma4_e2b_q4nx":
        # The default prefill's GEMMs, attention and LM head, each alone
        # against a reference, packed and dispatched by mlir-air's runtime.
        cases += [
            Case(name, [sys.executable, test], SHARED, HIDE_IGPU)
            for name, test in (
                ("triton-fused-gemm", "test_gemma4_gemm.py"),
                ("triton-fused-attention", "test_gemma4_attention.py"),
                ("triton-fused-lm-head", "test_gemma4_lm_gemv.py"),
            )
        ]
        # Each decode against a prefill re-run over the growing prefix, and
        # mlir-air's NPU decode from the prefill's slab against its own
        # `seed_kv`. Needs the iGPU for its other rows.
        cases.append(
            Case(
                "decode-vs-prefill",
                [
                    sys.executable,
                    "test_decode_vs_prefill.py",
                    "--npu-decode",
                    "--prefill-engine",
                    "air-fused",
                ],
                SHARED,
                SHOW_IGPU,
                npu_decode=True,
            )
        )
    if ex == "hy_memory_30b_a3b_q4nx":
        # The decode's Q4_K GEMV (bit for bit), its LM head, a layer and a
        # wave of four against the CPU reference; the prefill's router against
        # mlir-air's, and its logits against the reference.
        cases += [
            Case(name, [sys.executable, *test], SHARED, HIDE_IGPU)
            for name, test in (
                ("hy-q4k-gemv", ["test_hy_q4k.py"]),
                ("hy-lm-head", ["test_hy_lm_head.py"]),
                ("hy-decode-layer", ["test_hy_decode.py"]),
                (
                    "hy-decode-wave",
                    ["test_hy_decode.py", "--per-wave", "4", "--count", "4"],
                ),
                ("hy-router", ["test_hy_router.py"]),
                ("hy-prefill", ["test_hy_prefill.py", "--prompt-len", "300"]),
            )
        ]
    if ex == "qwen4_35b_a3b_q4nx":
        # The prefill's host ops bit for bit against mlir-air's host C; the
        # NPU prefill against the CPU reference; the LM head against the
        # dequantized weights; past the dense reach, the decode (mlir-air's
        # schedule), every layer and the next token, against the CPU
        # reference.
        cases += [
            Case(name, [sys.executable, *test], SHARED, HIDE_IGPU)
            for name, test in (
                ("qwen4-host", ["test_qwen4_host.py"]),
                ("qwen4-prefill", ["test_qwen4_npu.py"]),
                ("qwen4-lm-head", ["test_qwen4_lm_head.py"]),
                ("qwen4-decode", ["test_qwen4_decode.py"]),
            )
        ]
        # the iGPU path's kernels, against the dequantized weights and the
        # CPU reference
        cases.append(
            Case(
                "qwen4-igpu", [sys.executable, "test_qwen4_igpu.py"], SHARED, SHOW_IGPU
            )
        )
    if ex == "muse_glimmer15_30b_q4nx":
        # The host steps and the decode's cache and attention against PyTorch;
        # a 300-token prompt's prefill against the PyTorch reference; the
        # server's chat handling; the speculative decode.
        cases += [
            Case(
                "muse-host",
                [sys.executable, "test_muse_superkernel_host.py"],
                SHARED,
                HIDE_IGPU,
            ),
            Case(
                "muse-decode",
                [sys.executable, "test_muse_superkernel_decode.py"],
                SHARED,
                SHOW_IGPU,
            ),
            Case(
                "muse-prefill",
                [
                    sys.executable,
                    "-m",
                    "muse_superkernel.prefill",
                    "check",
                    "--prompt-len",
                    "300",
                ],
                SHARED,
                SHOW_IGPU,
            ),
            Case(
                "muse-igpu-prefill",
                [
                    sys.executable,
                    "-m",
                    "muse_superkernel.igpu_prefill",
                    "check",
                    "--prompt-len",
                    "300",
                ],
                SHARED,
                SHOW_IGPU,
            ),
            # the chat template, tool calls and sampling the server uses
            Case(
                "muse-chat",
                [sys.executable, "test_muse_chat.py"],
                SHARED,
                SHOW_IGPU,
            ),
            # DFlash-2: the verification's rows against as many decode steps,
            # and greedy speculative decoding against greedy decoding
            Case(
                "muse-dflash",
                [
                    sys.executable,
                    "-m",
                    "muse_superkernel.dflash",
                    "check",
                    "--tokens",
                    "96",
                ],
                SHARED,
                SHOW_IGPU,
            ),
        ]
    if both:
        # The Triton prefill and this repo's superkernel decode, gated on the
        # same continuation. Triton builds the decode: no mlir-air build.
        cases.append(
            Case(
                "superkernel",
                entry + ["--prefill-engine", "triton", "--decode", "superkernel"] + gen,
                d,
                HIDE_IGPU,
            )
        )
    if spec.engine == "fused_decode":
        # mlir-air's full-ELF decode under XRT, which only the shared decode
        # engine builds.
        cases.append(
            Case(
                "elf",
                entry + npu + gen,
                d,
                {**HIDE_IGPU, "DECODE_ELF": "1"},
                npu_decode=True,
                elf=True,
            )
        )
    return cases


class Report:
    def __init__(self):
        self.passed = self.failed = self.skipped = 0
        self.failures = []

    def ok(self, what):
        print(f"   ✅ PASS: {what}", flush=True)
        self.passed += 1

    def skip(self, what, why):
        print(f"   ⏭️  SKIP: {what} -- {why}", flush=True)
        self.skipped += 1

    def fail(self, what, why):
        print(f"   ❌ FAIL: {what} ({why})", flush=True)
        self.failed += 1
        self.failures.append(what)


def run(cmd, cwd, env, capture=False):
    full_env = {**os.environ, **env}
    try:
        p = subprocess.run(
            cmd,
            cwd=cwd,
            env=full_env,
            timeout=TIMEOUT,
            text=True,
            stdout=subprocess.PIPE if capture else None,
            stderr=subprocess.STDOUT if capture else None,
        )
    except subprocess.TimeoutExpired:
        return None, ""
    if capture:
        print(p.stdout, end="", flush=True)
    return p.returncode, p.stdout if capture else ""


def build_decode(ex, elf, report):
    """`make compile-decode` for one model, as the xclbin templates or as the
    full ELF (which also builds the templates). Returns whether it succeeded."""
    what = f"{ex}: decode build ({'elf' if elf else 'xclbin'})"
    print(f"📁 {what}", flush=True)
    env = {**HIDE_IGPU, "DECODE_ELF": "1"} if elf else HIDE_IGPU
    rc, _ = run(["make", "compile-decode"], EXAMPLES / ex, env)
    if rc == 0:
        report.ok(what)
        return True
    report.fail(what, "timeout" if rc is None else f"exit code {rc}")
    return False


def run_case(ex, case, report):
    what = f"{ex}: {case.name} ({' '.join(case.cmd[1:])})"
    print(f"📁 {what}", flush=True)
    start = time.time()
    rc, out = run(case.cmd, case.cwd, case.env, capture=case.zero_copy)
    took = f"{time.time() - start:.0f}s"
    if rc is None:
        report.fail(what, f"timeout after {TIMEOUT}s")
    elif rc == 77:
        report.skip(what, "declined (exit 77)")
    elif rc != 0:
        report.fail(what, f"exit code {rc}, {took}")
    elif not case.zero_copy:
        report.ok(f"{what} [{took}]")
    elif "KV handed over in place" in out and "copied once" not in out:
        report.ok(f"{what}, KV handed over in place [{took}]")
    elif "XRT zero-copy unavailable" in out:
        report.skip(what, "no shared pages here")
    else:
        # Gated green, but the zero-copy path silently stopped running.
        report.fail(what, "neither handed the KV over in place nor said why not")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scope", choices=("pr", "nightly"), default="pr")
    ap.add_argument(
        "-m",
        "--model",
        action="append",
        choices=list(MODELS),
        help="only these example directories (repeatable)",
    )
    ap.add_argument(
        "--list", action="store_true", help="print the cases instead of running them"
    )
    args = ap.parse_args()

    sys.path.insert(0, str(SHARED))
    import registry

    report = Report()
    models = args.model or (list(MODELS) if args.scope == "nightly" else list(PR_CASES))
    for ex in models:
        name = MODELS[ex]
        spec = registry.spec(name)
        cases = plan(ex, spec, has_fused_prefill(name))
        if args.scope == "pr":
            cases = [c for c in cases if c.name in PR_CASES.get(ex, ())]
        print(f"\n========== {ex} ({len(cases)} cases) ==========", flush=True)
        if args.list:
            for c in cases:
                decode = (
                    ("elf-decode" if c.elf else "npu-decode") if c.npu_decode else ""
                )
                print(f"  {c.name:24} {decode:11} {' '.join(c.cmd[1:])}")
            continue

        built = {}
        for case in cases:
            if case.npu_decode and case.elf not in built:
                built[case.elf] = build_decode(ex, case.elf, report)
            if case.npu_decode and not built[case.elf]:
                report.skip(f"{ex}: {case.name}", "its decode build failed")
                continue
            run_case(ex, case, report)

    if args.list:
        return 0
    print("\n" + "-" * 50)
    print(f"LLM gate results ({args.scope}):")
    print(f"  ✅ Passed:  {report.passed}")
    print(f"  ❌ Failed:  {report.failed}")
    print(f"  ⏭️  Skipped: {report.skipped}")
    print(f"  📊 Total:   {report.passed + report.failed + report.skipped}")
    for what in report.failures:
        print(f"     ❌ {what}")
    return 1 if report.failed else 0


if __name__ == "__main__":
    sys.exit(main())
