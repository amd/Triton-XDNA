# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""End to end: Hy-Memory-30B-A3B's prefill and decode as Triton superkernels.

    python hy_memory_30b_a3b_q4nx_inference.py --max-tokens 20 --greedy
    python hy_memory_30b_a3b_q4nx_inference.py --prefill-only

A mixture-of-experts model: 48 layers, 128 experts, 8 a token. The prefill
(`../llm_q4nx/hy_prefill.py`) runs on `hy_superkernel.prefill`'s device, the
experts' GEMMs on runs of expert blocks and the router on the CPU, both from
Triton; the device is built on first use and cached. The decode
(`hy_superkernel.decoder`) is the 48 layers in one dispatch, 12 waves of 4
layers a launch, with the router choosing and fetching each token's experts on
the device, and the LM head in a second.

mlir-air's driver for this model has no `generate()` and there is no mlir-air
decode to build, so the harness decodes it itself (`ModelSpec.driver_api`
"superkernel"): the decoder is built first, the prefill writes the prompt's K
and V into its cache and takes the first token from its LM head, as mlir-air's
driver does, and then the decoder goes on a token at a time. Greedy only.

Prerequisite: mlir-air's sources, for the weight loader and the reference
(`make run` fetches them, or `make air-src`).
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
    from hy_prefill import HyMemoryPrefill

    return harness.main(
        registry.spec(config.MODEL_NAME),
        config,
        HyMemoryPrefill,
        doc=__doc__,
        argv=argv,
    )


if __name__ == "__main__":
    from hy_prefill import HyMemoryPrefill

    raise SystemExit(
        harness.run(
            registry.spec(config.MODEL_NAME), config, HyMemoryPrefill, doc=__doc__
        )
    )
