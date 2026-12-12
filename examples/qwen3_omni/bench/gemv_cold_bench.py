"""W4A16 / bf16 GEMV variants at decode batch sizes, weights streamed from DRAM.

Rotates through weight copies totalling > 256 MB so nothing is MALL-resident.
  python bench/gemv_cold_bench.py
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
def _gemv(
    X,
    W,
    S,
    Y,
    stride_xm,
    stride_wn,
    stride_sn,
    stride_ym,
    M: tl.constexpr,
    K: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    rn = tl.program_id(0) * BN + tl.arange(0, BN)
    C: tl.constexpr = BK // 8
    c = tl.arange(0, C)
    j = tl.arange(0, 8)
    acc = tl.zeros([BN, 8], tl.float32)  # column m holds token m (M <= 8)
    mm = tl.arange(0, 8)
    for k0 in range(0, K, BK):
        w = tl.load(W + rn[:, None] * stride_wn + (k0 // 8 + c)[None, :])
        s = tl.load(S + rn[:, None] * stride_sn + (k0 // 32 + c // 4)[None, :]).to(
            tl.float32
        )
        q = ((w[:, :, None] >> (4 * j)[None, None, :]) & 0xF).to(tl.float32) - 8.0
        for m in tl.static_range(M):
            x = tl.load(X + m * stride_xm + k0 + 8 * c[:, None] + j[None, :]).to(
                tl.float32
            )
            part = tl.sum(tl.sum(q * x[None, :, :], 2) * s, 1)
            acc += tl.where(mm[None, :] == m, part[:, None], 0.0)
    for m in tl.static_range(M):
        tl.store(
            Y + m * stride_ym + rn,
            tl.sum(tl.where(mm[None, :] == m, acc, 0.0), 1).to(tl.bfloat16),
        )


@triton.jit
def _gemv3(
    X,
    W,
    S,
    Y,
    stride_xm,
    stride_wn,
    stride_sn,
    stride_ym,
    M: tl.constexpr,
    K: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """Constant per-nibble shifts (bitfield extracts); -8 folded into sum(x)."""
    rn = tl.program_id(0) * BN + tl.arange(0, BN)
    C: tl.constexpr = BK // 8
    G: tl.constexpr = BK // 32
    c = tl.arange(0, C)
    g = tl.arange(0, G)
    mm = tl.arange(0, 8)
    acc = tl.zeros([BN, 8], tl.float32)
    for k0 in range(0, K, BK):
        w = tl.load(W + rn[:, None] * stride_wn + (k0 // 8 + c)[None, :])
        s = tl.load(S + rn[:, None] * stride_sn + (k0 // 32 + g)[None, :]).to(
            tl.float32
        )
        for m in tl.static_range(M):
            xb = X + m * stride_xm + k0
            part = tl.zeros([BN, C], tl.float32)
            for jj in tl.static_range(8):
                xj = tl.load(xb + 8 * c + jj).to(tl.float32)
                part += ((w >> (4 * jj)) & 0xF).to(tl.float32) * xj[None, :]
            xs = tl.sum(
                tl.reshape(tl.load(xb + tl.arange(0, BK)).to(tl.float32), [G, 32]), 1
            )
            pg = tl.sum(tl.reshape(part, [BN, G, 4]), 2) - 8.0 * xs[None, :]
            r = tl.sum(pg * s, 1)
            acc += tl.where(mm[None, :] == m, r[:, None], 0.0)
    for m in tl.static_range(M):
        tl.store(
            Y + m * stride_ym + rn,
            tl.sum(tl.where(mm[None, :] == m, acc, 0.0), 1).to(tl.bfloat16),
        )


def gemv3(x, packed, scales, out, bn, bk, warps):
    m, k = x.shape
    n = packed.shape[0]
    _gemv3[(n // bn,)](
        x,
        packed,
        scales,
        out,
        x.stride(0),
        packed.stride(0),
        scales.stride(0),
        out.stride(0),
        M=m,
        K=k,
        BN=bn,
        BK=bk,
        num_warps=warps,
    )


def gemv(x, packed, scales, out, bn, bk, warps):
    m, k = x.shape
    n = packed.shape[0]
    _gemv[(n // bn,)](
        x,
        packed,
        scales,
        out,
        x.stride(0),
        packed.stride(0),
        scales.stride(0),
        out.stride(0),
        M=m,
        K=k,
        BN=bn,
        BK=bk,
        num_warps=warps,
    )


def make(n, k, pad, copies):
    ws = []
    for _ in range(copies):
        p = torch.randint(
            -(2**31), 2**31 - 1, (n, k // 8 + pad), dtype=torch.int32, device=dev
        )[:, : k // 8]
        s = (torch.rand(n, k // 32 + (pad // 4), device=dev) * 0.01).half()[
            :, : k // 32
        ]
        ws.append((p, s))
    return ws


def bench(fn, ws, iters=None):
    iters = iters or len(ws) * 4
    for w in ws[:2]:
        fn(w)
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(True), torch.cuda.Event(True)
    a.record()
    for i in range(iters):
        fn(ws[i % len(ws)])
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / iters * 1e3  # us


def check():
    n, k = 512, 2048
    p, sc = make(n, k, 0, 1)[0]
    j = torch.arange(8, device=dev, dtype=torch.int32) * 4
    w = (((p[..., None] >> j) & 0xF).float() - 8).reshape(
        n, k
    ) * sc.float().repeat_interleave(32, 1)
    for m in (1, 6):
        x = torch.randn(m, k, device=dev).bfloat16()
        out = torch.empty(m, n, device=dev, dtype=torch.bfloat16)
        gemv3(x, p, sc, out, 16, 256, 4)
        ref = x.float() @ w.T
        print(
            "check m=%d rel %.2e"
            % (m, ((out.float() - ref).norm() / ref.norm()).item())
        )


def main():
    check()
    shapes = {
        "qkv": (5120, 2048),
        "o": (2048, 4096),
        "gate_up": (1536, 2048),
        "down": (2048, 768),
    }
    for name, (n, k) in shapes.items():
        bytes_ = n * k // 2 + n * k // 32 * 2
        copies = max(4, (512 << 20) // bytes_)
        for pad in (8,):
            ws = make(n, k, pad, copies)
            for m in (1, 6):
                x = torch.randn(m, k, device=dev).bfloat16()
                out = torch.empty(m, n, device=dev, dtype=torch.bfloat16)
                res = []
                us = bench(lambda w: K.w4_linear(x, w, out), ws)
                res.append((us, "w4_mm"))
                for bn, bk, warps in itertools.product(
                    (4, 8, 16, 32), (128, 256, 512), (2, 4, 8)
                ):
                    if n % bn or k % bk or bn * bk // 8 > 8192:
                        continue
                    us = bench(lambda w: gemv3(x, w[0], w[1], out, bn, bk, warps), ws)
                    res.append((us, f"gemv3 bn{bn} bk{bk} w{warps}"))
                res.sort()
                for us, cfg in res[:3]:
                    print(
                        f"{name:8s} pad{pad} m={m}  {us:7.1f} us  {bytes_ / us / 1e3:6.1f} GB/s  {cfg}"
                    )
                print(
                    f"{name:8s} pad{pad} m={m}  w4_mm {[r for r in res if r[1]=='w4_mm'][0][0]:.1f} us"
                )


if __name__ == "__main__":
    main()
