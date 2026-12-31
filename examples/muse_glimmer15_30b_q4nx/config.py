# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Muse Glimmer 1.5 30B on the Q4NX harness: the prefill on the NPU, the decode on the iGPU
(`../llm_q4nx/muse_superkernel`).

This module only locates the shared harness and records the gate.
"""

import os

#: The harness every Q4NX example shares.
_SHARED = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "llm_q4nx"
)

MODEL_NAME = "muse-glimmer15-30b"
N_LAYERS = 52
PROMPT = [200000, 954, 7963, 323, 11698, 373]  # "The capital of France is", BOS first
EXPECT_FIRST = 13796  # " Paris"
BOS = None
#: The PyTorch reference's 10-token greedy continuation (`muse_superkernel/reference.py`).
EXPECT_IDS = [13796, 26, 589, 7963, 323, 11698, 373, 13796, 26, 589]
#: The same after the iGPU prefill and with the iGPU decode (`--prefill-engine igpu --decode gpu`).
EXPECT_IDS_IGPU = EXPECT_IDS

MODEL_DEFAULT = os.environ.get(
    "Q4NX_MODEL_SOURCE", "FastFlowLM/Muse-Glimmer-1.5-30B-NPU2"
)
