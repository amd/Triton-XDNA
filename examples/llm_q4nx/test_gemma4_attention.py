#!/usr/bin/env python3
"""Standalone check of Gemma4's prefill attention (`fp_superkernel.attention`
with both of Gemma4-E2B's kinds) against a numpy reference.

Both attention ops are built as `gemma4_triton_fused` builds them and called
as the prefill calls them (`gemma4_triton_fused.attn_call` on a
`FusedProgram`): per column, q tiles for its half of the heads and the KV
records of the layer from the chunk's first K block on, both bfp16 as the
host writes them (`fp_superkernel.host`), and the output in the cores' tile
order. Checked: the first chunk of a prompt and later ones, for the causal
op and for the sliding-window op past its window.

Not an example: `scripts/run_tests.py` runs every *.py directly under an
example directory, and `llm_q4nx` is excluded from the sweep as a library.
CI runs it from the test action.
"""

import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "gemma4_e2b_q4nx")]
import gemma4_triton_fused as T  # noqa: E402
from fp_superkernel import attention as SA  # noqa: E402
from fp_superkernel import build as FB  # noqa: E402
from fp_superkernel import host as FH  # noqa: E402

#: Tokens of KV the test holds.
MAX_LEN = 768


def build(out):
    """The attention ops on one device, built into `out` as
    gemma4_triton_fused builds them."""
    from triton.backends.amd_triton_npu.fused_device import FusedDevice

    dev = FusedDevice("fused_prefill", str(Path(out) / "proj"))
    for op in T.KINDS:
        T.add_attention(dev, op)
    FB.compile_device(dev)
    dev.save(out)


def reference(q, k, v, r0, window):
    """softmax(q k^T / sqrt(dh), causal or windowed) v for the chunk at r0, in
    float32. q [heads, t, dh]; k, v [r0 + t, dh]."""
    h, t, dh = q.shape
    qpos = r0 + np.arange(t)[:, None]
    kpos = np.arange(k.shape[0])[None, :]
    d = qpos - kpos
    keep = (d >= 0) & (d < window) if window else d >= 0
    s = np.einsum("htd,kd->htk", q, k) / np.sqrt(dh)
    s = np.where(keep[None], s, -np.inf)
    p = np.exp(s - s.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    return np.einsum("htk,kd->htd", p, v)


def untile(o, tq):
    """The cores' output [heads, M/tq tiles][dh/8][tq/8][8][8] as rows
    [heads, M, dh]."""
    h, m, dh = o.shape
    t = o.reshape(h, m // tq, dh // 8, tq // 8, 8, 8)
    return t.transpose(0, 1, 3, 4, 2, 5).reshape(h, m, dh)


def run(out, cases):
    from triton.backends.amd_triton_npu.fused_program import FusedProgram

    prog = FusedProgram(out, "fused_prefill")
    res = []
    for op, q, k, v, nk, q0, k0 in cases:
        kind = T.KINDS[op]
        kvb = prog.zeros((nk, 2 * kind.qt()), np.uint8)
        FH.kv_rec_bfp(k, v, 0, len(k), kind.dh, kind.lk, kvb.host(write=True))
        bufs, outs = [], []
        for c in range(len(T.GROUPS)):
            qc = np.ascontiguousarray(q[c * T.HG : (c + 1) * T.HG])
            qb = prog.zeros(qc.size * 9 // 8, np.uint8)
            FH.q_bfp(qc, kind.lk, qb.host(write=True))
            ob = prog.empty(qc.shape, bfloat16)
            bufs += [qb, kvb, ob]
            outs.append(ob)
        args, kw = T.attn_call(op, bufs, nk, q0, k0)
        with prog:
            SA.attn[(1,)](*args, **kw)
        res.append(
            np.concatenate(
                [untile(ob.host().astype(np.float32), kind.lk) for ob in outs]
            )
        )
    return res


def main():
    rng = np.random.default_rng(0)
    cases, refs, names = [], [], []
    for op, kind in T.KINDS.items():
        window = T.WINDOWS.get(op)
        k = rng.standard_normal((MAX_LEN, kind.dh)).astype(bfloat16)
        v = rng.standard_normal((MAX_LEN, kind.dh)).astype(bfloat16)
        # the first chunk and later ones: past the window, for the windowed
        # op
        for r0 in (0, 640) if window else (0, 256, 512):
            t = T.M
            q = rng.standard_normal((T.HEADS, t, kind.dh)).astype(bfloat16)
            q0 = r0 // kind.lk
            nend = -(-(r0 + t) // kind.lk)
            k0 = max(0, q0 - window // kind.lk) if window else 0
            # the cores read K blocks in pairs; the extra one is masked
            nk = nend - k0
            nk += nk % 2
            ks = np.zeros((nk * kind.lk, kind.dh), bfloat16)
            vs = np.zeros((nk * kind.lk, kind.dh), bfloat16)
            n = min(nk * kind.lk, MAX_LEN - k0 * kind.lk)
            ks[:n], vs[:n] = k[k0 * kind.lk :][:n], v[k0 * kind.lk :][:n]
            cases.append((op, q, ks, vs, nk, q0, k0))
            e = r0 + t
            kf, vf = k.astype(np.float32), v.astype(np.float32)
            refs.append(reference(q.astype(np.float32), kf[:e], vf[:e], r0, window))
            names.append(f"{op} r0={r0} k0={k0}")
    with tempfile.TemporaryDirectory() as d:
        build(d)
        outs = run(d, cases)
    # S and P are bf16, and so is the output accumulated over K blocks,
    # against an f32 reference.
    ok = True
    for name, got, ref in zip(names, outs, refs):
        rel = np.linalg.norm(got - ref) / np.linalg.norm(ref)
        print(f"{name}: relerr {rel:.5f}", flush=True)
        ok &= rel < 6e-2
    assert ok
    print("PASS")


if __name__ == "__main__":
    os.environ.setdefault("AMD_TRITON_NPU_TARGET", "npu2")
    main()
