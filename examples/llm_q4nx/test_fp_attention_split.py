#!/usr/bin/env python3
"""Standalone check of the fused prefill's attention with split scores
(`fp_superkernel.attention.Kind(..., split=True)`, attn_bfp16.cc's
ATTN_SPLIT_SCORES, which Qwen2.5 runs) against numpy.

The scores are large and nearly equal, as Qwen2.5's q / k biases make them:
about 100, spread by about 1, where a bf16 score is good to 0.5. A softmax of
the bf16 scores alone is far off; one that keeps each score's remainder is
not. The cores' result has to be much closer to the exact softmax than the
bf16 scores' is, which a dropped remainder or a lost rounding of it would
undo. Chunks past the first read several K blocks, so the running maximum
moves across blocks and the online rescaling is exercised, and the causal
mask cuts the diagonal block and the extra block of each pair.

q, K and V reach the cores as bfp16 (8 values sharing an exponent), so the
reference starts from the values that the host's bfp16 records hold.

Not an example: `scripts/run_tests.py` runs every *.py directly under an
example directory, and `llm_q4nx` is excluded from the sweep as a library.
CI runs it from scripts/run_llm_gates.py.
"""

import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fp_superkernel import attention as SA  # noqa: E402
from fp_superkernel import build as FB  # noqa: E402
from fp_superkernel import host as FH  # noqa: E402

KIND = SA.Kind(128, 32, split=True)
#: the op's two column groups, one KV head and HG q heads each
GROUPS = ("a0", "a1")
HG = 2
ROUNDS = [HG * KIND.subrounds()]
#: q rows a chunk holds
T = SA.M
#: Tokens of KV the test holds.
MAX_LEN = 512


def call(bufs, nk, q0, k0):
    """`attn`'s arguments and constexprs on `bufs`, each group's q tiles, KV
    records and output: nk K blocks of the records from block k0, the chunk's
    first q block q0."""
    rt = SA.runtime([KIND], ROUNDS, [SA.NO_WINDOW])
    args = (*bufs, nk // 2, nk * 2 * KIND.qt(), q0, k0, *rt)
    return args, SA.constexprs(GROUPS, [KIND], ROUNDS, 1, 0, FB.ATTN_S)


def build(out):
    import torch
    from triton.backends.amd_triton_npu.fused_device import FusedDevice

    dev = FusedDevice("fused_prefill", str(Path(out) / "proj"))
    u8, bf = torch.uint8, torch.bfloat16
    bufs = [torch.empty(1, dtype=t) for t in (u8, u8, bf) * len(GROUPS)]
    args, kw = call(bufs, 2, 0, 0)
    proj = str(Path(dev.proj) / "attn")
    air = FB.superkernel_air(SA.attn, args, dict(kw, enable_fp_fusion=False), proj)
    dev.add_air("attn", air, call=(SA.attn, args, kw, ("O0", "O1")))
    FB.compile_device(dev)
    dev.save(out)


def bfp_values(x):
    """x bf16 [..., 8] as the bfp16 groups the host writes hold them: each
    group's int8 mantissas times 2^(exponent - 133), as f32."""
    rec = FH.bfp_rows(x)
    e = rec[..., 0].astype(np.int32)
    m = rec[..., 1:].view(np.int8).astype(np.float32)
    return m * np.exp2((e - 133).astype(np.float32))[..., None]


def softmax_av(s, keep, v):
    s = np.where(keep, s, -np.inf)
    p = np.exp(s - s.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    return np.einsum("htk,kd->htd", p, v)


def untile(o, tq):
    """The cores' output [heads, M/tq tiles][dh/8][tq/8][8][8] as rows
    [heads, M, dh]."""
    h, m, dh = o.shape
    t = o.reshape(h, m // tq, dh // 8, tq // 8, 8, 8)
    return t.transpose(0, 1, 3, 4, 2, 5).reshape(h, m, dh)


def main():
    rng = np.random.default_rng(0)
    dh, lk = KIND.dh, KIND.lk
    heads = HG * len(GROUPS)
    # a shared direction gives every score the same large part; the rest
    # spreads them by about 1
    # (|u|^2 / sqrt(dh) = 100)
    u = rng.standard_normal(dh).astype(np.float32)
    u *= np.sqrt(100 * np.sqrt(dh)) / np.linalg.norm(u)
    k = (u + 0.3 * rng.standard_normal((MAX_LEN, dh))).astype(bfloat16)
    v = rng.standard_normal((MAX_LEN, dh)).astype(bfloat16)
    kq = bfp_values(k.reshape(MAX_LEN, dh // 8, 8)).reshape(MAX_LEN, dh)
    # V's groups run along the keys
    vq = bfp_values(v.T.reshape(dh, MAX_LEN // 8, 8)).reshape(dh, MAX_LEN).T
    cases, names = [], []
    for r0 in (0, 128, 352):
        q = (u + 0.3 * rng.standard_normal((heads, T, dh))).astype(bfloat16)
        q0, k0 = r0 // lk, 0
        nk = -(-(r0 + T) // lk)
        nk += nk % 2
        ks = np.zeros((nk * lk, dh), bfloat16)
        vs = np.zeros((nk * lk, dh), bfloat16)
        n = min(nk * lk, MAX_LEN)
        ks[:n], vs[:n] = k[:n], v[:n]
        cases.append((q, ks, vs, nk, q0, k0, r0))
        names.append(f"r0={r0} K blocks={nk}")

    with tempfile.TemporaryDirectory() as d:
        build(d)
        from triton.backends.amd_triton_npu.fused_program import FusedProgram

        prog = FusedProgram(d, "fused_prefill")
        ok = True
        for name, (q, ks, vs, nk, q0, k0, r0) in zip(names, cases):
            kvb = prog.zeros((nk, 2 * KIND.qt()), np.uint8)
            FH.kv_rec_bfp(ks, vs, 0, len(ks), dh, lk, kvb.host(write=True))
            bufs, outs = [], []
            for c in range(len(GROUPS)):
                qc = np.ascontiguousarray(q[c * HG : (c + 1) * HG])
                qb = prog.zeros(qc.size * 9 // 8, np.uint8)
                FH.q_bfp(qc, lk, qb.host(write=True))
                ob = prog.empty(qc.shape, bfloat16)
                bufs += [qb, kvb, ob]
                outs.append(ob)
            args, kw = call(bufs, nk, q0, k0)
            with prog:
                SA.attn[(1,)](*args, **kw)
            got = np.concatenate(
                [untile(ob.host().astype(np.float32), lk) for ob in outs]
            )

            # the exact softmax of the cores' inputs, and the same of the
            # scores rounded to bf16 (what a dropped remainder leaves)
            e = r0 + T
            qq = bfp_values(q.reshape(heads, T, dh // 8, 8)).reshape(heads, T, dh)
            s = np.einsum("htd,kd->htk", qq, kq[:e]) / np.sqrt(dh)
            keep = (r0 + np.arange(T)[:, None]) >= np.arange(e)[None, :]
            ref = softmax_av(s, keep[None], vq[:e])
            hi = softmax_av(s.astype(bfloat16).astype(np.float32), keep[None], vq[:e])
            err = np.linalg.norm(got - ref) / np.linalg.norm(ref)
            err_hi = np.linalg.norm(hi - ref) / np.linalg.norm(ref)
            spread = float(np.median(s.max(-1) - np.median(s, -1)))
            print(
                f"{name}: score ~{float(np.median(s)):.0f}, spread {spread:.2f}; "
                f"relerr {err:.4f}, bf16 scores alone {err_hi:.4f}",
                flush=True,
            )
            ok &= err < 3e-2 and err < err_hi / 4
    assert ok
    print("PASS")


if __name__ == "__main__":
    os.environ.setdefault("AMD_TRITON_NPU_TARGET", "npu2")
    main()
