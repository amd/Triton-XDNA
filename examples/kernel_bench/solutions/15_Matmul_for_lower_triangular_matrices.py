# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 15_Matmul_for_lower_triangular (NPU). tril(A@B).
Matmul on the NPU, then an elementwise multiply on the NPU by a host-built
lower-triangular 0/1 mask."""

import sys
from pathlib import Path
import torch, triton, triton.language as tl
from triton.backends.amd_triton_npu.config import set_config

sys.path.append(str(Path(__file__).resolve().parent.parent))
from matmul_util import MatmulNPU
from npu_util import (
    CachedKernel,
    chunked_apply,
    BINARY_BF16,
    EW_BLOCK,
    EW_CHUNK,
    block_offsets,
)


@triton.jit
def _mul(X, Y, Z, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + block_offsets(BLOCK_SIZE)
    tl.store(Z + offs, tl.load(X + offs) * tl.load(Y + offs))


class ModelNew(MatmulNPU):
    UPPER = False

    def __init__(self):
        super().__init__()
        self._mck = CachedKernel()

    def forward(self, A, B):
        N = A.shape[0]
        c = self._run(A, B)
        ones = torch.ones(N, N)
        mask = (
            (torch.triu(ones) if self.UPPER else torch.tril(ones))
            .to(torch.bfloat16)
            .view(-1)
        )
        set_config(transform_tiling_script=BINARY_BF16)
        cf = c.to(torch.bfloat16).view(-1)
        z = torch.empty_like(cf)
        chunked_apply(self._mck, _mul, z, [cf, mask], EW_BLOCK, EW_CHUNK)
        return z.view(N, N)
