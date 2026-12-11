# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 4_Matrix_vector_multiplication (NPU).

The vector is padded with zero columns to one N tile, so this is an ordinary
NPU matmul whose result keeps column 0.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from matmul_util import MatmulNPU


class ModelNew(MatmulNPU):
    def forward(self, A, Bvec):
        return self._matvec(A, Bvec).reshape(-1, 1)
