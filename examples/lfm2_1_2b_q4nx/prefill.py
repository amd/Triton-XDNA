# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Run the LFM2-1.2B prefill on its own.

    python prefill.py [--mode npu|igpu]

The driver with `--prefill-only`. The gate is the first generated token: 5242
(" Paris") for the canonical prompt. The default engine is the NPU's
(`fp_superkernel.lfm2`, its device built on first use and cached);
`--prefill-engine triton --backend cpu` is the float32 host reference.
"""

import sys

from lfm2_1_2b_q4nx_inference import main

if __name__ == "__main__":
    raise SystemExit(main(["--prefill-only"] + sys.argv[1:]))
