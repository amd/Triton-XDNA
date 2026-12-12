"""Host-side cost per call of omni_igpu launches (GPU kept busy so it never waits).

A long matmul occupies the GPU first; calls are then timed on the CPU only, so
the number is the Python + Triton launcher cost, not GPU time. Reference point:
a single torch op. Explains why fusing for fewer launches pays on this stack.
"""

import os
import sys
import time

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests")
)
import common as C  # noqa: E402
import torch  # noqa: E402
from omni_igpu.attn_block import attn_block_decode  # noqa: E402
from omni_igpu.paged_attention import DecodeWorkspace, kv_decode  # noqa: E402

big = torch.randn(8192, 8192, device="cuda")


def host_cost(fn, iters=200):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    for _ in range(3):
        big @ big  # queued GPU work that outlasts the timed calls
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    t = (time.perf_counter() - t0) / iters * 1e6
    torch.cuda.synchronize()
    return t


ctx = [3000]
bt, nb = C.block_tables(ctx)
_, k, v = C.bf16_cache(nb)
seq = torch.tensor(ctx, dtype=torch.int32, device=C.dev)
slot = (bt[0, (ctx[0] - 1) // C.BS] * C.BS + (ctx[0] - 1) % C.BS).view(1).long()
qkv = torch.randn(1, (C.NQ + 2 * C.NKV) * C.HD, device=C.dev).bfloat16()
q = qkv[:, : C.NQ * C.HD].reshape(1, C.NQ, C.HD).contiguous()
pos = torch.stack([seq - 1] * 3).long()
cos_sin = torch.randn(4096, C.HD, device=C.dev).bfloat16()
w = torch.ones(C.HD, device=C.dev, dtype=torch.bfloat16)
out = torch.empty(1, C.NQ * C.HD, device=C.dev, dtype=torch.bfloat16)
ws = DecodeWorkspace(8, C.NQ, C.HD, 65536, 512, C.dev)
y = torch.empty(4096, device="cuda")
print(
    f"torch.add (1 launch)        {host_cost(lambda: torch.add(y, 1.0, out=y)):6.1f} us/call"
)
print(
    f"kv_decode (2 launches)      {host_cost(lambda: kv_decode(q, k, v, bt, seq, ctx[0], C.SCALE, ws, out=out.view(1, C.NQ, C.HD))):6.1f} us/call"
)
print(
    f"attn_block (2 launches)     {host_cost(lambda: attn_block_decode(qkv, w, w, 1e-6, cos_sin, pos, [24, 20, 20], k, v, slot, bt, seq, C.NQ, C.NKV, C.SCALE, ws, out)):6.1f} us/call"
)
