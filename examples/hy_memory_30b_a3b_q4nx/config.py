# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Hy-Memory-30B-A3B: the gate's prompt and continuation, and the weights.

The dims, the q4nx weight loader and the CPU reference are mlir-air's
(llms/hy_memory_30b_a3b_q4nx); the prefill and the decode are this repo's
superkernels (`../llm_q4nx/hy_superkernel`, `../llm_q4nx/hy_prefill.py`).
This module only locates the shared harness and records the gate.
"""

import os
import sys

#: The harness every Q4NX example shares.
_SHARED = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "llm_q4nx"
)

#: This example's model, and the key into llm_q4nx/registry.py.
MODEL_NAME = "hy-memory-30b-a3b"

N_LAYERS = 48  # mixture-of-experts layers: 128 experts, 8 a token

PROMPT = [628, 6801, 279, 9391, 316]  # "The capital of France is"
EXPECT_FIRST = 13847  # " Paris"
#: The tokenizer's BOS; it adds none to the prompt.
BOS = 120000

#: The greedy continuation of `PROMPT`, the first token included, as mlir-air's
#: CPU reference (hy_memory_30b_a3b_q4nx/reference.py) generates it:
#: " Paris.\n\nThe capital of France is Paris."
EXPECT_IDS = [13847, 13, 286, 628, 6801, 279, 9391, 316, 13847, 13]

MODEL_DEFAULT = os.environ.get("Q4NX_MODEL_SOURCE", "FastFlowLM/Hy-Memory-30B-A3B-NPU2")


if _SHARED not in sys.path:
    sys.path.insert(0, _SHARED)
