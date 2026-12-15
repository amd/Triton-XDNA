# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""Tutorial 06: fused attention, forward. Host side is the tutorial's
_attention.forward on a non-CUDA target: raw tensors for the descriptors
(the kernel makes its own with tl.make_tensor_descriptor), and an allocator
for their scratch on the host rather than "cuda".

Two kinds of case, as for 03: fixed (_attn_fwd.fn with one of the tutorial's
configs, num_stages=1 as its HIP configs) and autotune (_attn_fwd as the
tutorial calls it)."""

import torch
import triton

from ...case import Case, Tol, register
from . import _upstream_06 as up

# The tutorial's test_op checks the forward output with atol=1e-2, rtol=0.
TOL = Tol(1e-2, 0.0)


def _alloc(size, align, _):
    return torch.empty(size, dtype=torch.int8)


def _case(Z, H, N_CTX, HEAD_DIM, causal, config):
    sm_scale = 0.5
    dtype = torch.float16

    def make_inputs(g):
        # test_op: normal(0, 0.5)
        shape = (Z, H, N_CTX, HEAD_DIM)
        q = (torch.randn(shape, generator=g) * 0.5).to(dtype)
        k = (torch.randn(shape, generator=g) * 0.5).to(dtype)
        v = (torch.randn(shape, generator=g) * 0.5).to(dtype)
        o = torch.empty_like(q)
        M = torch.empty((Z, H, N_CTX), dtype=torch.float32)
        return {"q": q, "k": k, "v": v, "o": o, "M": M}

    def launch(t):
        q, k, v, o, M = t["q"], t["k"], t["v"], t["o"], t["M"]
        stage = 3 if causal else 1
        triton.set_allocator(_alloc)

        def grid(META):
            return (
                triton.cdiv(q.shape[2], META["BLOCK_M"]),
                q.shape[0] * q.shape[1],
                1,
            )

        args = (sm_scale, M, q.shape[0], q.shape[1], q, k, v, o)
        kw = dict(
            N_CTX=q.shape[2],
            HEAD_DIM=HEAD_DIM,
            FP8_OUTPUT=False,
            STAGE=stage,
            warp_specialize=False,
            IS_HOPPER=False,
        )
        if config == "autotune":
            up._attn_fwd[grid](*args, **kw)
        else:
            bm, bn = config
            up._attn_fwd.fn[grid](
                *args, **kw, BLOCK_M=bm, BLOCK_N=bn, num_stages=1, num_warps=4
            )

    def reference(t):
        # test_op's reference: the scores in f32, softmax in f32 then half
        q, k, v = t["q"].float(), t["k"].float(), t["v"].float()
        p = torch.matmul(q, k.transpose(2, 3)) * sm_scale
        if causal:
            mask = torch.tril(torch.ones((N_CTX, N_CTX), dtype=torch.bool))
            p[:, :, ~mask] = float("-inf")
        p = torch.softmax(p, dim=-1).half().float()
        return {"o": torch.matmul(p, v).half()}

    def npu_reference(t):
        # the NPU's attention template at its own precision: bfp16 q, k, v and a bf16 softmax, per head
        from ...npu_precision import attention_bound, attention_reference

        q, k, v = t["q"], t["k"], t["v"]
        o, w = torch.empty(q.shape), torch.empty(q.shape)
        for z in range(Z):
            for h in range(H):
                o[z, h], _, w[z, h] = attention_reference(
                    q[z, h], k[z, h], v[z, h], sm_scale, causal
                )
        return {"o": (o, attention_bound(o, w))}

    cfg = "autotune" if config == "autotune" else f"{config[0]}x{config[1]}"
    return Case(
        id=f"tutorials/06-fused-attention[fwd,{Z}x{H}x{N_CTX}x{HEAD_DIM},"
        f"{'causal' if causal else 'full'},{cfg}]",
        make_inputs=make_inputs,
        launch=launch,
        reference=reference,
        npu_reference=npu_reference,
        outputs=("o",),
        tol={"o": TOL},
        cpu_oracle=config != "autotune",
        timeout_s=3600 if config == "autotune" else 900,
        tags=("tutorial", "attention", "dot", "k-loop", "descriptor")
        + (("autotune",) if config == "autotune" else ()),
    )


CASES = register(
    # test_op's smallest shapes, both masks, the smallest config the
    # tutorial's autotune space holds and its pytest config
    [_case(1, 2, 128, 64, c, (64, 32)) for c in (False, True)]
    + [_case(1, 2, 128, 64, c, (128, 64)) for c in (False, True)]
    + [_case(1, 2, 1024, 64, c, (64, 32)) for c in (False, True)]
    + [_case(1, 2, 128, 128, False, (64, 32))]
    + [_case(1, 2, 1024, 64, True, "autotune")]
)
