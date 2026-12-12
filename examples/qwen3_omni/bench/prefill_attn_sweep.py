"""kv_prefill launch-config sweep: 900 new tokens on a 32K-token bf16 history.

python bench/prefill_attn_sweep.py
"""

import itertools
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from omni_igpu.paged_attention import kv_prefill  # noqa: E402

dev = "cuda"
QH, KH, HD, BS = 32, 4, 128, 16


def t(fn, it=3):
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
    ctx, new = 32768, 900
    total = ctx + new
    nb = -(-total // BS)
    kc = torch.randn(nb, BS, KH, HD, device=dev).bfloat16()
    vc = torch.randn(nb, BS, KH, HD, device=dev).bfloat16()
    bt = torch.randperm(nb, device=dev, dtype=torch.int32)[None]
    q = torch.randn(new, QH, HD, device=dev).bfloat16()
    out = torch.empty_like(q)
    cu = torch.tensor([0, new], device=dev, dtype=torch.int32)
    sl = torch.tensor([total], device=dev, dtype=torch.int32)
    fl = new * total * QH * HD * 4  # QK + PV (causal tail ignored)
    res = []
    for bq, tile, w, st, wpe in itertools.product(
        (16, 32), (32, 64), (4, 8), (1, 2), (0, 4, 6, 8)
    ):
        kw = dict(block_q=bq, tile=tile, num_warps=w, num_stages=st)
        if wpe:
            kw["waves_per_eu"] = wpe
        try:
            ms = t(lambda: kv_prefill(q, kc, vc, bt, cu, sl, HD**-0.5, out, **kw))
        except Exception:
            continue
        res.append((ms, kw))
        print(f"{ms:7.2f} ms {fl / ms / 1e9:5.1f} TF {kw}", flush=True)
    res.sort(key=lambda r: r[0])
    print("best:", [(round(m, 2), k) for m, k in res[:3]])


if __name__ == "__main__":
    main()
