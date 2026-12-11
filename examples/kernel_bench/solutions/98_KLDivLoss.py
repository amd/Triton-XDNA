# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelBench level1 / 98_KLDivLoss (NPU).

sum(tgt * log(tgt/pred))/B. One fused NPU kernel forms the ratio and its
exp-free log as a 6-term atanh series, then a staged ones-matmul global sum runs
on the NPU; only the final divide by B is on the host.
"""

import sys
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.backends.amd_triton_npu.config import set_config

sys.path.append(str(Path(__file__).resolve().parent.parent))
from matmul_util import MatmulNPU, MM_TRANSFORM
from npu_util import (
    block_offsets,
    CachedKernel,
    chunked_apply,
    scratch,
    BINARY_BF16,
    EW_BLOCK,
    EW_CHUNK,
)


@triton.jit
def _kl(P, T, Y, BLOCK_SIZE: tl.constexpr):
    # tgt*log(tgt/pred) with log(r) = 2*atanh(t), t = (tgt-pred)/(tgt+pred),
    # atanh by Horner in t^2: one reciprocal, no divide and no exp.
    o = tl.program_id(0) * BLOCK_SIZE + block_offsets(BLOCK_SIZE)
    p = tl.load(P + o).to(tl.float32)
    tg = tl.load(T + o).to(tl.float32)
    t = (tg - p) * (1.0 / (tg + p))
    t2 = t * t
    acc = t2 * 0.0 + (1.0 / 11.0)
    acc = (1.0 / 9.0) + t2 * acc
    acc = (1.0 / 7.0) + t2 * acc
    acc = (1.0 / 5.0) + t2 * acc
    acc = (1.0 / 3.0) + t2 * acc
    acc = t + t * (t2 * acc)
    tl.store(Y + o, (tg * 2.0 * acc).to(tl.bfloat16))


class ModelNew(MatmulNPU):
    def __init__(self):
        super().__init__()
        self._klck = CachedKernel()

    def forward(self, pred, tgt):
        B = pred.shape[0]
        n = pred.numel()
        pb, tb = pred.reshape(-1), tgt.reshape(-1)  # cast as each stage streams them

        set_config(transform_tiling_script=BINARY_BF16)
        w = scratch(self, "kl", n, torch.bfloat16)
        chunked_apply(
            self._klck, _kl, w, [pb, tb], EW_BLOCK, EW_CHUNK, in_dtype=torch.bfloat16
        )
        set_config(transform_tiling_script=MM_TRANSFORM)
        return self._global_sum(w.view(B, -1)) / B
