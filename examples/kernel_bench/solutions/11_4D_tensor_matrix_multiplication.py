# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 11_4D_tensor_matrix_multiplication (NPU).
einsum bijl,lk->bijk = reshape (b*i*j, l) @ (l, k), dispatched in row bands."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from matmul_util import MatmulNPU


class ModelNew(MatmulNPU):
    def forward(self, A, B):
        b, i, j, l = A.shape
        k = B.shape[1]
        c = self._run_rowbands(A.reshape(b * i * j, l), B, band=65536)
        return c.reshape(b, i, j, k)
