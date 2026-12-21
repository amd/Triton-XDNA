# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""End to end: Qwen4-35B-A3B's prefill and decode through the Q4NX harness.

    python qwen4_35b_a3b_q4nx_inference.py --max-tokens 10 --greedy
    python qwen4_35b_a3b_q4nx_inference.py --prefill-only

A mixture-of-experts model with hyper-connections: 40 layers (30 Gated
DeltaNet, 10 attention), 256 experts, 8 a token. By default the prompt runs on
the NPU's fused prefill (`../llm_q4nx/qwen4_npu`) and the decode on the NPU in
one dispatch a token (`../llm_q4nx/qwen4_superkernel/npu_decode.py`; past the
indexer's dense reach, mlir-air's decode schedule, `../llm_q4nx/
qwen4_air_decode`). `--prefill-engine igpu --decode gpu` runs both on the
iGPU (`../llm_q4nx/qwen4_igpu`). The other `--backend` placements run
mlir-air's float32 forward on the host with its matrix products placed
(`../llm_q4nx/qwen4_prefill.py`, `PLACEMENT`).

mlir-air's driver for this model has no `generate()`, so the harness decodes
it itself (`ModelSpec.driver_api` "superkernel"): a token at a time on the
state the prompt left. Greedy only.

Prerequisite: mlir-air's sources, for the weight loader and the forward
(`make run` fetches them, or `make air-src`), and the model bundle with its
n-gram table (44 GB, from the Hub or `QWEN4_FLM_DIR`).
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
    from qwen4_prefill import Qwen4Prefill

    return harness.main(
        registry.spec(config.MODEL_NAME),
        config,
        Qwen4Prefill,
        doc=__doc__,
        argv=argv,
    )


if __name__ == "__main__":
    from qwen4_prefill import Qwen4Prefill

    raise SystemExit(
        harness.run(registry.spec(config.MODEL_NAME), config, Qwen4Prefill, doc=__doc__)
    )
