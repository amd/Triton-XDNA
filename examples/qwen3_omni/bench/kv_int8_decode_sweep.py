"""kv_decode on the runtime's int8 cache layout (contiguous int8 [blocks, 16, KH,
128] + fp32 scales [blocks, 16, KH]): 3 sequences x 32K tokens, launch sweep.

  python bench/kv_int8_decode_sweep.py
"""

import itertools
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from omni_igpu.paged_attention import DecodeWorkspace, kv_decode  # noqa: E402

dev = "cuda"
QH, KH, HD, BS = 32, 4, 128, 16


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
    S, ctx = 3, 32768
    nb = S * ctx // BS
    k = torch.randint(-127, 128, (nb, BS, KH, HD), dtype=torch.int8, device=dev)
    v = torch.randint(-127, 128, (nb, BS, KH, HD), dtype=torch.int8, device=dev)
    ks = torch.rand(nb, BS, KH, device=dev) * 0.01
    vs = torch.rand(nb, BS, KH, device=dev) * 0.01
    bt = torch.randperm(nb, device=dev, dtype=torch.int32).view(S, -1)
    sl = torch.full((S,), ctx, dtype=torch.int32, device=dev)
    q = torch.randn(S, QH, HD, device=dev).bfloat16()
    out = torch.empty_like(q)
    nbytes = S * ctx * KH * (2 * HD + 8)
    ref = None
    res = []
    # num_stages=2 with 64-key tiles faults (GPU memory fault in _decode_segments); 1 stage only
    for seg, tile, w, st in itertools.product(
        (512, 1024, 2048, 4096), (16, 32, 64, 128), (2, 4, 8), (1,)
    ):
        ws = DecodeWorkspace(S, QH, HD, 65536, seg, dev)
        if os.environ.get("TRACE"):
            print("try", seg, tile, w, st, flush=True)
        try:
            ms = t(
                lambda: kv_decode(
                    q,
                    k,
                    v,
                    bt,
                    sl,
                    65536,
                    HD**-0.5,
                    ws,
                    ks,
                    vs,
                    out=out,
                    tile=tile,
                    num_warps=w,
                    num_stages=st,
                )
            )
        except Exception:
            continue
        torch.cuda.synchronize()
        if ref is None:
            ref = out.float().clone()
        err = ((out.float() - ref).norm() / ref.norm()).item()
        res.append((ms, f"seg{seg} tile{tile} w{w} s{st}", err))
    res.sort()
    for ms, cfg, err in res[:6]:
        print(
            f"{ms:6.2f} ms {nbytes / ms / 1e6:5.0f} GB/s  {cfg}  (vs first config rel {err:.1e})"
        )
    cur = [r for r in res if r[1] == "seg512 tile32 w4 s1"]
    print("current (seg512 tile32 w4 s1):", f"{cur[0][0]:.2f} ms" if cur else "n/a")


if __name__ == "__main__":
    main()
