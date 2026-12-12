"""bf16 GEMV (decode, M <= 8) tile sweep on Talker / code predictor shapes, cold DRAM.

python bench/bf16_gemv_bench.py
"""

import itertools
import os
import sys

import torch
import triton
import triton.language as tl

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from omni_rt import kernels as K  # noqa: E402

dev = "cuda"


@triton.jit
def _gemv_bf16(
    X,
    W,
    Y,
    N,
    stride_xm,
    stride_wn,
    stride_ym,
    M: tl.constexpr,
    K: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    rn = tl.program_id(0) * BN + tl.arange(0, BN)
    n_ok = rn < N
    mm = tl.arange(0, 8)
    acc = tl.zeros([BN, 8], tl.float32)
    for k0 in range(0, K, BK):
        kk = k0 + tl.arange(0, BK)
        w = tl.load(
            W + rn[:, None] * stride_wn + kk[None, :], mask=n_ok[:, None], other=0.0
        ).to(tl.float32)
        for m in tl.static_range(M):
            x = tl.load(X + m * stride_xm + kk).to(tl.float32)
            acc += tl.where(mm[None, :] == m, tl.sum(w * x[None, :], 1)[:, None], 0.0)
    for m in tl.static_range(M):
        y = tl.sum(tl.where(mm[None, :] == m, acc, 0.0), 1)
        tl.store(Y + m * stride_ym + rn, y.to(Y.dtype.element_ty), mask=n_ok)


def bench(fn, ws, iters=None):
    iters = iters or max(8, len(ws) * 2)
    for w in ws[:2]:
        fn(w)
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(True), torch.cuda.Event(True)
    a.record()
    for i in range(iters):
        fn(ws[i % len(ws)])
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / iters * 1e3


def main():
    shapes = {
        "cp_qkv": (4096, 1024),
        "cp_o": (1024, 2048),
        "cp_gu": (6144, 1024),
        "cp_down": (1024, 3072),
        "cp_head": (2048, 1024),
        "tk_q": (2560, 1024),
        "tk_sh_gu": (1536, 1024),
        "lm_head": (152064, 2048),
    }
    for name, (n, k) in shapes.items():
        nb = n * k * 2
        ws = [
            (torch.randn(n, k + 64, device=dev) * 0.02).bfloat16()[:, :k]
            for _ in range(max(2, (512 << 20) // nb))
        ]
        for m in (1, 3):
            x = torch.randn(m, k, device=dev).bfloat16()
            y = torch.empty(m, n, device=dev, dtype=torch.float32)
            res = [(bench(lambda w: K.linear(x, w, y), ws), "_mm")]
            for bn, bk, wp in itertools.product(
                (1, 2, 4, 8, 16), (256, 512, 1024), (1, 2, 4)
            ):
                if k % bk or bn * bk > 8192:
                    continue
                res.append(
                    (
                        bench(
                            lambda w: _gemv_bf16[(triton.cdiv(n, bn),)](
                                x,
                                w,
                                y,
                                n,
                                x.stride(0),
                                w.stride(0),
                                y.stride(0),
                                M=m,
                                K=k,
                                BN=bn,
                                BK=bk,
                                num_warps=wp,
                            ),
                            ws,
                        ),
                        f"gemv bn{bn} bk{bk} w{wp}",
                    )
                )
            res.sort()
            mm = [r for r in res if r[1] == "_mm"][0][0]
            print(
                f"{name:8s} m={m} best {res[0][0]:7.1f} us {nb / res[0][0] / 1e3:5.0f} GB/s "
                f"{res[0][1]:22s} | 2nd {res[1][1]} | _mm {mm:.1f} us"
            )


if __name__ == "__main__":
    main()
