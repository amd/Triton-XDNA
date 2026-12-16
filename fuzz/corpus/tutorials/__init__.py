# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""Corpus A: the upstream Triton tutorials, kernels unmodified.

The kernels come from the generated _upstream_*.py modules. The host code in
each t*.py file follows the tutorial's own wrapper; where that wrapper reads
GPU-only properties (occupancy, register counts) the case says what it
substitutes.
"""

from . import (
    t01_vector_add,
    t02_fused_softmax,
    t03_matmul,
    t05_layer_norm,
    t06_attention,
)  # noqa
