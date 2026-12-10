# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 16_Matmul_with_transposed_A (NPU). C = A.T @ B.
A is stored (K, M); materialize A.T contiguous on the host, matmul on the NPU."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from matmul_util import MatmulNPU


class ModelNew(MatmulNPU):
    def forward(self, A, B):
        return self._run(A.t().contiguous(), B)
