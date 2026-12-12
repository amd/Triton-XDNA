"""kernels.qk_prep_tiles vs qk_prep (one launch per cache), and its time at
4096 tokens.

python tests/test_qk_prep_tiles.py
"""

import time

import torch

from common import dev
from omni_rt import kernels as K

QH, KH, HD, BS = 32, 4, 128, 16


def case(T, mrope, nb=600):
    torch.manual_seed(T)
    qkv = torch.randn(T, (QH + 2 * KH) * HD, device=dev).bfloat16()
    qn = torch.rand(HD, device=dev).bfloat16() + 0.5
    kn = torch.rand(HD, device=dev).bfloat16() + 0.5
    cs = K.rope_table(HD, 1e6, 65536, dev)
    pos = torch.randint(0, 60000, (3, T), dtype=torch.int32, device=dev)
    slots = torch.randperm(nb * BS, device=dev)[:T].int()
    slots[::7] = -1  # skipped
    sec = (24, 20, 20) if mrope else None

    def caches():
        z = lambda dt: torch.zeros(nb, BS, KH, HD, dtype=dt, device=dev)
        s = lambda: torch.zeros(nb, BS, KH, device=dev)
        return (
            z(torch.bfloat16),
            z(torch.bfloat16),
            z(torch.int8),
            z(torch.int8),
            s(),
            s(),
        )

    a, b = caches(), caches()
    qa = torch.empty(T, QH * HD, dtype=torch.bfloat16, device=dev)
    qb = torch.empty_like(qa)
    K.qk_prep(
        qkv, qn, kn, 1e-6, cs, pos, slots, qa, a[2], a[3], QH, KH, sec, a[4], a[5]
    )
    K.qk_prep(qkv, qn, kn, 1e-6, cs, pos, slots, qa, a[0], a[1], QH, KH, sec)
    K.qk_prep_tiles(
        qkv, qn, kn, 1e-6, cs, pos, slots, qb, QH, KH, sec, kv=b[:2], kv8=b[2:]
    )
    names = ("k", "v", "k8", "v8", "ks", "vs")
    worst = [(qa.float() - qb.float()).abs().max().item()]
    for n, x, y in zip(names, a, b):
        worst.append((x.float() - y.float()).abs().max().item())
    print(
        f"T={T} mrope={mrope}: max abs q/" + "/".join(names),
        " ".join(f"{w:.1e}" for w in worst),
    )
    # bf16 values may differ by one rounding step (norm summed in another order)
    assert worst[0] < 0.07 and worst[1] < 0.07 and worst[2] == 0, worst
    assert worst[3] <= 1 and worst[4] == 0, worst
    return qkv, qn, kn, cs, pos, slots, sec, a, qa


def main():
    for T in (1, 15, 16, 333):
        for mrope in (False, True):
            case(T, mrope)
    qkv, qn, kn, cs, pos, slots, sec, a, q = case(4096, True, nb=600)

    def t(fn, n=20):
        fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / n * 1e3

    old = t(
        lambda: (
            K.qk_prep(
                qkv,
                qn,
                kn,
                1e-6,
                cs,
                pos,
                slots,
                q,
                a[2],
                a[3],
                QH,
                KH,
                sec,
                a[4],
                a[5],
            ),
            K.qk_prep(qkv, qn, kn, 1e-6, cs, pos, slots, q, a[0], a[1], QH, KH, sec),
        )
    )
    new = t(
        lambda: K.qk_prep_tiles(
            qkv, qn, kn, 1e-6, cs, pos, slots, q, QH, KH, sec, kv=a[:2], kv8=a[2:]
        )
    )
    print(
        f"4096 tokens, both caches: two qk_prep {old:.2f} ms, qk_prep_tiles {new:.2f} ms"
    )
    print("ok")


if __name__ == "__main__":
    main()
