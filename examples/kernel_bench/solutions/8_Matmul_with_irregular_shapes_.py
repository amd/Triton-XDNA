# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 8_Matmul_with_irregular_shapes (NPU). C = A @ B.
Zero-pad the unaligned shapes to tile multiples, matmul on the NPU, slice back."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from matmul_util import MatmulNPU


class ModelNew(MatmulNPU):
    def forward(self, A, B):
        return self._run_padded(A, B)
