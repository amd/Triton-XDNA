# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Qwen4-35B-A3B on the Q4NX harness, following mlir-air's
`llms/qwen4_35b_a3b_q4nx`.

This module only locates the shared harness and records the gate.
"""

import os
import sys

#: The harness every Q4NX example shares.
_SHARED = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "llm_q4nx"
)

#: This example's model, and the key into llm_q4nx/registry.py.
MODEL_NAME = "qwen4-35b-a3b"

N_LAYERS = 40  # 30 Gated DeltaNet and 10 attention; 256 experts, 8 a token

PROMPT = [760, 6511, 314, 9338, 369]  # "The capital of France is"
EXPECT_FIRST = 11751  # " Paris"
#: The tokenizer adds no BOS to the prompt.
BOS = None

#: The greedy continuation of `PROMPT`, the first token included, as mlir-air's
#: float32 CPU reference (qwen4_35b_a3b_q4nx/reference.py) generates it:
#: " Paris. The capital of France is not Lyon."
EXPECT_IDS = [11751, 13, 561, 6511, 314, 9338, 369, 524, 53347, 13]

#: The same from the iGPU's prefill and decode (`--prefill-engine igpu
#: --decode gpu`, qwen4_igpu): the reference's continuation.
EXPECT_IDS_IGPU = EXPECT_IDS

MODEL_DEFAULT = os.environ.get("Q4NX_MODEL_SOURCE", "FastFlowLM/Qwen4-35B-A3B-NPU2")
