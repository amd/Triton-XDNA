# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 3_Batched_matrix_multiplication (NPU). bmm over batch."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from matmul_util import MatmulNPU


class ModelNew(MatmulNPU):
    def forward(self, A, B):
        return self._run_batched(A, B)
