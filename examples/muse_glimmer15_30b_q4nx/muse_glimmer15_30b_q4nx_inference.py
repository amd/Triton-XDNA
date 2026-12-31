# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""End to end: Muse Glimmer 1.5 30B's prefill and decode through the Q4NX harness.

    python muse_glimmer15_30b_q4nx_inference.py --max-tokens 10 --greedy
    python muse_glimmer15_30b_q4nx_inference.py --prefill-only

The prompt runs on the NPU (`../llm_q4nx/muse_superkernel/prefill.py`: the GEMMs and the flash attention as
Triton superkernels, built on first use and cached; the steps between them Triton kernels on triton-cpu), and
the decode on the iGPU (`../llm_q4nx/muse_superkernel/decode.py`), from the KV cache the prefill wrote in pages
the host and the iGPU share. Greedy only.

The weights are FastFlowLM/Muse-Glimmer-1.5-30B-NPU2's model.q4nx (from the Hub, or `Q4NX_MODEL_SOURCE`).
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
    from muse_prefill import MusePrefill

    return harness.main(
        registry.spec(config.MODEL_NAME), config, MusePrefill, doc=__doc__, argv=argv
    )


if __name__ == "__main__":
    from muse_prefill import MusePrefill

    raise SystemExit(
        harness.run(registry.spec(config.MODEL_NAME), config, MusePrefill, doc=__doc__)
    )
