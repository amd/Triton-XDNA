# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 10_3D_tensor_matrix_multiplication (NPU).
(N,M,K) @ (K,L) -> (N,M,L); collapse the leading dims into one 2D matmul (view)."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from matmul_util import MatmulNPU


class ModelNew(MatmulNPU):
    def forward(self, A, B):
        N, M, K = A.shape
        L = B.shape[1]
        c = self._run(A.reshape(N * M, K), B)
        return c.reshape(N, M, L)
