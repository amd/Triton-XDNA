"""Code2Wav conv1d tile sweep on its real shapes (one 50-frame chunk).

python bench/conv_bench.py
"""

import itertools
import os
import sys

import torch
import triton

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from omni_rt import nn  # noqa: E402

dev = "cuda"


def t(fn, it=5):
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
    # (T, C, N, taps, dil): units of blocks 1-4, block transconvs, conv_in
    shapes = [
        (1592, 768, 768, 7, 3),
        (7955, 384, 384, 7, 3),
        (31816, 192, 192, 7, 3),
        (95445, 96, 96, 7, 3),
        (7955, 768, 1920, 2, 1),
        (31816, 192, 288, 2, 1),
        (200, 1024, 1536, 7, 1),
    ]
    for T, C, N, taps, dil in shapes:
        x = torch.randn(T, C, device=dev).bfloat16()
        w = (torch.randn(N, taps * C, device=dev) * 0.02).bfloat16()
        b = torch.zeros(N, device=dev).bfloat16()
        a = torch.rand(C, device=dev) + 0.5
        ib = torch.rand(C, device=dev) + 0.5
        fl = 2 * T * N * C * taps
        res = []
        for bm, bn, bk, wp, snake in itertools.product(
            (64, 128, 256), (32, 64, 128), (32, 64), (4, 8), (True, False)
        ):
            if C % bk or bn > max(32, triton.next_power_of_2(N)) or bm * bn > 32768:
                continue
            out = torch.empty(T, N, device=dev, dtype=torch.bfloat16)

            def run():
                nn._conv1d[(triton.cdiv(N, bn), triton.cdiv(T, bm))](
                    x,
                    w,
                    b,
                    a,
                    ib,
                    None,
                    out,
                    T,
                    C,
                    N,
                    0,
                    x.stride(0),
                    0,
                    out.stride(0),
                    KT=taps,
                    DIL=dil,
                    SNAKE=snake,
                    HAS_RES=False,
                    CLAMP=False,
                    BM=bm,
                    BN=bn,
                    BK=bk,
                    num_warps=wp,
                    num_stages=1,
                )

            try:
                res.append((t(run), f"bm{bm} bn{bn} bk{bk} w{wp} snake={snake}"))
            except Exception:
                pass
        cur = t(lambda: nn.conv1d(x, w, b, taps, dil, snake=(a, ib)))
        res.sort()
        best_s = min(r for r in res if "True" in r[1])
        best_n = min(r for r in res if "False" in r[1])
        print(
            f"T{T} C{C} N{N} k{taps}: current {cur:.2f} ms ({fl / cur / 1e9:.1f} TF) | "
            f"best fused {best_s[0]:.2f} ms {best_s[1]} | best plain {best_n[0]:.2f} ms "
            f"({fl / best_n[0] / 1e9:.1f} TF) {best_n[1]}",
            flush=True,
        )


if __name__ == "__main__":
    main()
