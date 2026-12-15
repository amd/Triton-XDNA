# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""Tutorial 05: layer norm. Host side is the tutorial's LayerNorm function.

Three kinds of case:

* fwd: _layer_norm_fwd_fused as LayerNorm.forward launches it;
* bwd: LayerNorm.backward, i.e. _layer_norm_bwd_dx_fused (an atomic_cas
  spin lock around a read-modify-write of shared partial sums) followed by
  _layer_norm_bwd_dwdb;
* dwdb: _layer_norm_bwd_dwdb alone, the lock-free half of bwd, so a bwd
  failure can be pinned on one kernel or the other.
"""

import torch
import triton

from ...case import Case, Tol, register
from . import _upstream_05 as up

EPS = 1e-5
# The tutorial's check for y, dx, dw, db: allclose(atol=1e-2, rtol=0).
TOL = Tol(1e-2, 0.0)
# The tutorial does not check mean and rstd. They are fp32 reductions of the
# input; this allows float32 summation-order differences over N terms.
STAT_TOL = Tol(1e-4, 1e-4)


def _stats(x):
    xf = x.float()
    mean = xf.mean(dim=1)
    rstd = 1 / torch.sqrt(xf.var(dim=1, unbiased=False) + EPS)
    return mean, rstd


def _fwd_inputs(M, N, dtype, g):
    w = torch.rand(N, generator=g).to(dtype)
    b = torch.rand(N, generator=g).to(dtype)
    x = (-2.3 + 0.5 * torch.randn(M, N, generator=g)).to(dtype)
    return x, w, b


def _fwd_launch_params(x):
    N = x.shape[-1]
    MAX_FUSED_SIZE = 65536 // x.element_size()
    BLOCK_SIZE = min(MAX_FUSED_SIZE, triton.next_power_of_2(N))
    if N > BLOCK_SIZE:
        raise RuntimeError("This layer norm doesn't support feature dim >= 64KB.")
    num_warps = min(max(BLOCK_SIZE // 256, 1), 8)
    return BLOCK_SIZE, num_warps


def _group_size_m(N):
    GROUP_SIZE_M = 64
    if N <= 8192:
        GROUP_SIZE_M = 96
    if N <= 4096:
        GROUP_SIZE_M = 128
    if N <= 1024:
        GROUP_SIZE_M = 256
    return GROUP_SIZE_M


def _dt(dtype):
    return str(dtype).replace("torch.", "")


def _fwd_case(M, N, dtype):
    def make_inputs(g):
        x, w, b = _fwd_inputs(M, N, dtype, g)
        return {
            "x": x,
            "weight": w,
            "bias": b,
            "y": torch.empty_like(x),
            "mean": torch.empty(M, dtype=torch.float32),
            "rstd": torch.empty(M, dtype=torch.float32),
        }

    def launch(t):
        x_arg = t["x"].reshape(-1, t["x"].shape[-1])
        M, N = x_arg.shape
        BLOCK_SIZE, num_warps = _fwd_launch_params(t["x"])
        up._layer_norm_fwd_fused[(M,)](
            x_arg,
            t["y"],
            t["weight"],
            t["bias"],
            t["mean"],
            t["rstd"],
            x_arg.stride(0),
            N,
            EPS,
            BLOCK_SIZE=BLOCK_SIZE,
            num_warps=num_warps,
            num_ctas=1,
        )

    def reference(t):
        x, w, b = t["x"], t["weight"], t["bias"]
        y = torch.nn.functional.layer_norm(
            x.float(), (N,), w.float(), b.float(), EPS
        ).to(dtype)
        mean, rstd = _stats(x)
        return {"y": y, "mean": mean, "rstd": rstd}

    return Case(
        id=f"tutorials/05-layer-norm[fwd,{M}x{N},{_dt(dtype)}]",
        make_inputs=make_inputs,
        launch=launch,
        reference=reference,
        outputs=("y", "mean", "rstd"),
        tol={"y": TOL, "mean": STAT_TOL, "rstd": STAT_TOL},
        tags=("tutorial", "reduction", "mask", "k-loop", "runtime-float-arg"),
    )


def _bwd_inputs(M, N, dtype, g):
    x, w, b = _fwd_inputs(M, N, dtype, g)
    dy = (0.1 * torch.randn(M, N, generator=g)).to(dtype)
    mean, rstd = _stats(x)
    return x, w, b, dy, mean, rstd


def _bwd_reference(t, N, dtype):
    x = t["x"].float().requires_grad_(True)
    w = t["weight"].float().requires_grad_(True)
    b = t["bias"].float().requires_grad_(True)
    y = torch.nn.functional.layer_norm(x, (N,), w, b, EPS)
    y.backward(t["dy"].float())
    return {"dx": x.grad.to(dtype), "dw": w.grad.to(dtype), "db": b.grad.to(dtype)}


def _bwd_case(M, N, dtype):
    G = _group_size_m(N)

    def make_inputs(g):
        x, w, b, dy, mean, rstd = _bwd_inputs(M, N, dtype, g)
        return {
            "x": x,
            "weight": w,
            "bias": b,
            "dy": dy,
            "mean": mean,
            "rstd": rstd,
            "locks": torch.zeros(2 * G, dtype=torch.int32),
            "_dw": torch.zeros((G, N), dtype=dtype),
            "_db": torch.zeros((G, N), dtype=dtype),
            "dx": torch.empty_like(x),
            "dw": torch.empty(N, dtype=dtype),
            "db": torch.empty(N, dtype=dtype),
        }

    def launch(t):
        x = t["x"]
        BLOCK_SIZE, num_warps = _fwd_launch_params(x)
        x_arg = x.reshape(-1, x.shape[-1])
        M, N = x_arg.shape
        up._layer_norm_bwd_dx_fused[(M,)](
            t["dx"],
            t["dy"],
            t["_dw"],
            t["_db"],
            x,
            t["weight"],
            t["mean"],
            t["rstd"],
            t["locks"],
            x_arg.stride(0),
            N,
            BLOCK_SIZE_N=BLOCK_SIZE,
            GROUP_SIZE_M=G,
            num_warps=num_warps,
        )
        grid = lambda meta: (triton.cdiv(N, meta["BLOCK_SIZE_N"]),)
        up._layer_norm_bwd_dwdb[grid](
            t["_dw"],
            t["_db"],
            t["dw"],
            t["db"],
            min(G, M),
            N,
            BLOCK_SIZE_M=32,
            BLOCK_SIZE_N=128,
            num_ctas=1,
        )

    return Case(
        id=f"tutorials/05-layer-norm[bwd,{M}x{N},{_dt(dtype)}]",
        make_inputs=make_inputs,
        launch=launch,
        reference=lambda t: _bwd_reference(t, N, dtype),
        outputs=("dx", "dw", "db"),
        tol={"dx": TOL, "dw": TOL, "db": TOL},
        # dw/db are summed in the input dtype in whatever order the programs
        # take the lock.
        deterministic=False,
        tags=("tutorial", "reduction", "atomic", "spin-lock", "multi-kernel"),
    )


def _dwdb_case(G, N, dtype):
    def make_inputs(g):
        return {
            "_dw": torch.randn(G, N, generator=g).to(dtype),
            "_db": torch.randn(G, N, generator=g).to(dtype),
            "dw": torch.empty(N, dtype=dtype),
            "db": torch.empty(N, dtype=dtype),
        }

    def launch(t):
        grid = lambda meta: (triton.cdiv(N, meta["BLOCK_SIZE_N"]),)
        up._layer_norm_bwd_dwdb[grid](
            t["_dw"],
            t["_db"],
            t["dw"],
            t["db"],
            G,
            N,
            BLOCK_SIZE_M=32,
            BLOCK_SIZE_N=128,
            num_ctas=1,
        )

    def reference(t):
        return {
            "dw": t["_dw"].float().sum(0).to(dtype),
            "db": t["_db"].float().sum(0).to(dtype),
        }

    return Case(
        id=f"tutorials/05-layer-norm[dwdb,{G}x{N},{_dt(dtype)}]",
        make_inputs=make_inputs,
        launch=launch,
        reference=reference,
        outputs=("dw", "db"),
        # Sums of G unit normals in the input dtype.
        tol={"dw": Tol(5e-2, 1e-2), "db": Tol(5e-2, 1e-2)},
        tags=("tutorial", "reduction", "mask", "k-loop"),
    )


F16, BF16, F32 = torch.float16, torch.bfloat16, torch.float32
CASES = register(
    # (1151, 8192) fp16 is the tutorial's unit test; (4096, 1024/8192) sample
    # its benchmark sweep (512 * i); the rest vary dtype and alignment.
    [
        _fwd_case(*s)
        for s in [
            (1151, 8192, F16),
            (4096, 1024, F16),
            (4096, 8192, F16),
            (128, 1024, F32),
            (128, 1024, BF16),
            (1, 7, F16),
            (37, 1000, F32),
        ]
    ]
    + [_bwd_case(*s) for s in [(1151, 8192, F16), (128, 1024, F16), (37, 1000, F32)]]
    + [_dwdb_case(*s) for s in [(96, 8192, F16), (256, 1024, F16), (37, 1000, F32)]]
)
