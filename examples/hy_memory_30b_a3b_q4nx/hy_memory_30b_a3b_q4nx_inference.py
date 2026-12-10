#!/usr/bin/env python3
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Hy-Memory-30B-A3B on the NPU: the 48 MoE layers and the LM head as
Triton superkernels (`../llm_q4nx/hy_superkernel`), greedy decoding of a
prompt, each step checked against mlir-air's CPU reference. See
`hy_superkernel/run.py`.

    python hy_memory_30b_a3b_q4nx_inference.py --prompt "The capital of France"
"""

import os
import sys

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "llm_q4nx")
)

from hy_superkernel.run import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(__doc__))
