# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""End to end: a Triton prefill feeding mlir-air's Q4NX fused decode.

    python llama31_8b_q4nx_inference.py --prefill-engine triton --backend npu --max-tokens 20
    python llama31_8b_q4nx_inference.py --prefill-only     # no decode build needed

The prefill is this repo's -- Triton kernels on XDNA (prefill.py, and
../llm_q4nx/npu_kernels.py). The decode is mlir-air's fused Q4NX decode, run
unmodified: the shared harness writes the KV handoff npz that its `generate()`
already loads, and neutralizes only the step that would have produced it.

Llama-3.1-8B is architecturally the 1B -- SwiGLU, one norm pair per block, no
qk-norm -- so it shares the 1B's forward as well as the harness. Everything
8B-specific is in `config.py`: 32 layers of 4096, 128-wide heads, its own
weight bundle, and -- unlike both siblings -- an untied LM head and its own
gate prompt.

Prerequisites for generation (not for --prefill-only): mlir-air's sources,
whose driver runs either decode (`make run` fetches them), and for mlir-air's
decode (--decode npu) its build; the default superkernel decode needs no build:

    make air-src
    make compile-decode     # --decode npu only
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config  # noqa: E402

sys.path.insert(0, config._SHARED)

import harness  # noqa: E402
import registry  # noqa: E402

SKIP_EXIT_CODE = harness.SKIP_EXIT_CODE


def main(argv=None):
    from llama_prefill import LlamaPrefill

    return harness.main(
        registry.spec(config.MODEL_NAME),
        config,
        LlamaPrefill,
        doc=__doc__,
        argv=argv,
    )


if __name__ == "__main__":
    from llama_prefill import LlamaPrefill

    raise SystemExit(
        harness.run(registry.spec(config.MODEL_NAME), config, LlamaPrefill, doc=__doc__)
    )
