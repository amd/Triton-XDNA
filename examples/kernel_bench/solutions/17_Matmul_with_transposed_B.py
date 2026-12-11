# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 17_Matmul_with_transposed_B (NPU). C = A @ B.T.
B is stored (N, K); materialize B.T contiguous on the host, matmul on the NPU."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from matmul_util import MatmulNPU


class ModelNew(MatmulNPU):
    def forward(self, A, B):
        return self._run(A, B.t().contiguous())
