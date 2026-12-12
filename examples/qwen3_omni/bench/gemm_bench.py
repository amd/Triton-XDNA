"""W4A16 prefill GEMM variants (M = 2048 tokens), tile sweep.

python bench/gemm_bench.py
"""

import itertools
import os
import sys

import torch
import triton
import triton.language as tl

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from omni_rt import kernels as K  # noqa: E402
from omni_rt.weights import _pad  # noqa: E402

dev = "cuda"


@triton.jit
def _w4_mm_split(
    X,
    W,
    S,
    Y,
    M,
    stride_xm,
    stride_wn,
    stride_sn,
    stride_ym,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """One dot per nibble position: no reshape; x columns 8c + jj."""
    rn = tl.program_id(0) * BN + tl.arange(0, BN)
    rm = tl.program_id(1) * BM + tl.arange(0, BM)
    m_ok = rm < M
    C: tl.constexpr = BK // 8
    c = tl.arange(0, C)
    acc = tl.zeros([BM, BN], tl.float32)
    for k0 in range(0, K, BK):
        w = tl.load(W + rn[:, None] * stride_wn + (k0 // 8 + c)[None, :])
        s = tl.load(S + rn[:, None] * stride_sn + (k0 // 32 + c // 4)[None, :]).to(
            tl.float32
        )
        m8 = -8.0 * s
        for jj in tl.static_range(8):
            wq = (((w >> (4 * jj)) & 0xF).to(tl.float32) * s + m8).to(tl.float16)
            x = tl.load(
                X + rm[:, None] * stride_xm + k0 + 8 * c[None, :] + jj,
                mask=m_ok[:, None],
                other=0.0,
            ).to(tl.float16)
            acc += tl.dot(x, tl.trans(wq))
    tl.store(
        Y + rm[:, None] * stride_ym + rn[None, :],
        acc.to(tl.bfloat16),
        mask=m_ok[:, None],
    )


def rand_w4(n, k):
    p = torch.randint(-(2**31), 2**31 - 1, (n, k // 8), dtype=torch.int32, device=dev)
    s = (torch.rand(n, k // 32, device=dev) * 0.01).half()
    return _pad(p, 8), _pad(s, 8)


def t(fn, it=10):
    fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(True), torch.cuda.Event(True)
    a.record()
    for _ in range(it):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / it


def main():
    M = 2048
    for name, (n, k) in {
        "qkv": (5120, 2048),
        "o": (2048, 4096),
        "gate_up": (1536, 2048),
    }.items():
        w = rand_w4(n, k)
        x = torch.randn(M, k, device=dev).bfloat16()
        y = torch.empty(M, n, device=dev, dtype=torch.bfloat16)
        fl = 2 * M * n * k
        res = []
        for bm, bn, bk, wp, st in itertools.product(
            (64, 128), (64, 128), (32, 64, 128), (4, 8), (1, 2)
        ):
            if bn * bk > 16384 or bm * bk > 16384:
                continue
            try:
                ms = t(
                    lambda: K._w4_mm[(n // bn, triton.cdiv(M, bm))](
                        x,
                        w[0],
                        w[1],
                        y,
                        M,
                        x.stride(0),
                        w[0].stride(0),
                        w[1].stride(0),
                        y.stride(0),
                        N=n,
                        K=k,
                        BM=bm,
                        BN=bn,
                        BK=bk,
                        num_warps=wp,
                        num_stages=st,
                    )
                )
                res.append((ms, f"reshape bm{bm} bn{bn} bk{bk} w{wp} s{st}"))
            except Exception as e:  # out of resources
                pass
            if bk >= 64:
                try:
                    ms = t(
                        lambda: _w4_mm_split[(n // bn, triton.cdiv(M, bm))](
                            x,
                            w[0],
                            w[1],
                            y,
                            M,
                            x.stride(0),
                            w[0].stride(0),
                            w[1].stride(0),
                            y.stride(0),
                            N=n,
                            K=k,
                            BM=bm,
                            BN=bn,
                            BK=bk,
                            num_warps=wp,
                            num_stages=st,
                        )
                    )
                    res.append((ms, f"split bm{bm} bn{bn} bk{bk} w{wp} s{st}"))
                except Exception:
                    pass
        res.sort()
        cur = t(lambda: K.w4_linear(x, w, y))
        print(f"{name} current {cur:.2f} ms ({fl / cur / 1e9:.1f} TF)")
        for ms, cfg in res[:4]:
            print(f"{name} {ms:.2f} ms ({fl / ms / 1e9:.1f} TF) {cfg}")
    # bf16 dense dot for reference: what the WMMA path reaches without dequant
    a = torch.randn(M, 2048, device=dev).bfloat16()
    b = torch.randn(5120, 2048, device=dev).bfloat16()
    y = torch.empty(M, 5120, device=dev, dtype=torch.bfloat16)
    best = min(
        (
            t(
                lambda: K._mm[(5120 // bn, M // bm)](
                    a,
                    b,
                    y,
                    M,
                    5120,
                    a.stride(0),
                    b.stride(0),
                    y.stride(0),
                    K=2048,
                    BM=bm,
                    BN=bn,
                    BK=bk,
                    num_warps=wp,
                )
            ),
            f"bm{bm} bn{bn} bk{bk} w{wp}",
        )
        for bm, bn, bk, wp in itertools.product((64, 128), (64, 128), (32, 64), (4, 8))
    )
    print(
        f"bf16 dense {best[0]:.2f} ms ({2 * M * 5120 * 2048 / best[0] / 1e9:.1f} TF) {best[1]}"
    )


if __name__ == "__main__":
    main()
