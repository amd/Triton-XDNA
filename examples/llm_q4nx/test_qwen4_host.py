#!/usr/bin/env python3
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The prefill's host ops in Triton CPU (`qwen4_host`) against mlir-air's
host C (qwen4_35b_a3b_q4nx/kernels/q4_host.c, built here as mlir-air builds
it), bit for bit.

    python test_qwen4_host.py [MLIR_AIR_SRC]

MLIR_AIR_SRC: mlir-air's source tree (default: the one airsrc finds, which
`make air-src` fetches).

Not an example: `scripts/run_tests.py` runs every *.py directly under an
example directory, and `llm_q4nx` is excluded from the sweep as a library.
"""

import ctypes
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch

EX = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, EX)
from qwen4_host import hc as HC  # noqa: E402
from qwen4_host import npexp as NE  # noqa: E402
from qwen4_host import tiles as TI  # noqa: E402
from qwen4_host import gdn as GD  # noqa: E402
from qwen4_host import attn as AT  # noqa: E402
from qwen4_host import txn as TX  # noqa: E402

# shared/fused_prefill/hostops.py _flags
FLAGS = [
    "-O3",
    "-march=native",
    "-ffp-contract=off",
    "-fopenmp",
    "-fno-trapping-math",
    "-shared",
    "-fPIC",
    "-DNT=1",
]


def c_lib(src, path="programming_examples/llms/qwen4_35b_a3b_q4nx/kernels/q4_host.c"):
    so = os.path.join(tempfile.mkdtemp(), "libhost.so")
    subprocess.run(
        ["gcc", *FLAGS, os.path.join(src, path), "-o", so, "-lm"], check=True
    )
    return ctypes.CDLL(so)


def ptr(a):
    return ctypes.c_void_p(a.ctypes.data)


def same(name, got, ref):
    g, r = np.asarray(got).reshape(-1), np.asarray(ref).reshape(-1)
    bad = np.flatnonzero(g.view(np.int32) != r.view(np.int32))
    d = int(bad.size)
    print(
        f"  {name}: {d} of {ref.size} differ"
        + "".join(f"; [{i}] {g[i]!r} vs {r[i]!r}" for i in bad[:3])
    )
    return d == 0


def bf16_bits(x):
    u = np.ascontiguousarray(x, np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def test_gdn(q, rng, T):
    """gdn_chunk_z on three chunks, each carrying hist and the state; in the
    third, v (its rows and hist's) and the first heads' state near the bottom
    of the normal range, so that the rule's products and sums reach denormals
    (flushed, as the C's FTZ / DAZ)."""
    ok = True
    NC, NZ, NV, DK = GD.NC, GD.NZ, GD.NV, GD.DK
    conv = (0.3 * rng.standard_normal((4, NC))).astype(np.float32)
    nega = (-np.exp(rng.uniform(-3, 1, NV))).astype(np.float32)
    dtb = rng.uniform(-6, 2, NV).astype(np.float32)
    normw = (1 + 0.2 * rng.standard_normal(DK)).astype(np.float32)
    hist_c = rng.standard_normal((3, NC)).astype(np.float32)
    st_c = (0.01 * rng.standard_normal((NV, DK, DK))).astype(np.float32)
    hist_t, st_t = torch.from_numpy(hist_c.copy()), torch.from_numpy(st_c.copy())
    for t in (37, 2, 5):
        ldl = NC + NZ + 64
        x = rng.standard_normal((t, ldl)) * 2
        if t == 5:
            v0 = 2 * GD.NK * DK
            x[:, v0:NC] *= 1e-36
            hist_c[:, v0:] *= 1e-36
            hist_t.copy_(torch.from_numpy(hist_c))
            st_c[:4] = (1e-37 * rng.standard_normal((4, DK, DK))).astype(np.float32)
            # a state as the rule leaves it: no denormals (flushed)
            st_c[np.abs(st_c) < np.float32(2.0**-126)] = 0.0
            st_t.copy_(torch.from_numpy(st_c))
        lin = bf16_bits(x)
        ba = bf16_bits(
            np.concatenate(
                [rng.standard_normal((t, NV)) * 2, rng.standard_normal((t, NV)) * 4], 1
            )
        )
        u = np.empty((t + 3, NC), np.float32)
        y = np.empty((t, NC), np.float32)
        out_c = np.empty((t, NZ), np.float32)
        zv = lin[:, NC:]
        q.gdn_chunk_z(ptr(lin), ldl, ctypes.c_void_p(zv.ctypes.data), ldl, ptr(ba), 2 * NV, t, ptr(hist_c),
                      ptr(conv), ptr(nega), ptr(dtb), ptr(normw), ptr(st_c), ptr(u), ptr(y), ptr(out_c), 1)  # fmt: skip
        L = torch.from_numpy(lin.view(np.int16))
        out = GD.gdn_chunk_z(L, L[:, NC:], torch.from_numpy(ba.view(np.int16)), hist_t, torch.from_numpy(conv),
                             torch.from_numpy(nega), torch.from_numpy(dtb), torch.from_numpy(normw), st_t, T)  # fmt: skip
        ok &= same(f"gdn_chunk_z out (t {t})", out.numpy(), out_c)
        ok &= same(f"gdn_chunk_z state (t {t})", st_t.numpy(), st_c)
        ok &= same(f"gdn_chunk_z hist (t {t})", hist_t.numpy(), hist_c)
    return ok


def test_scatter(ho, rng):
    """rs_scatter_n: three expert blocks (mg 3, 1, 2) into 50 output rows,
    rows shared between blocks; n not a multiple of 64."""
    gnc, rounds, hr, n, nout = 8, 4, 4, 2000, 50
    mgs = [3, 1, 2]
    sizes = [gnc * rounds * m * hr * 1024 for m in mgs]
    coff = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
    c = bf16_bits(rng.standard_normal(sum(sizes)))
    jobs = []
    for j, m in enumerate(mgs):
        tj = int(rng.integers(1, hr * 16 * m))
        jobs.append(
            (
                int(coff[j]),
                m,
                rng.choice(nout, tj).astype(np.int64),
                rng.uniform(0, 1, tj).astype(np.float32),
            )
        )
    out_c = rng.standard_normal((nout, n)).astype(np.float32)
    out_t = torch.from_numpy(out_c.copy())
    cc = np.asarray([j[0] for j in jobs], np.int64)
    mg = np.asarray([j[1] for j in jobs], np.int32)
    t = np.asarray([len(j[2]) for j in jobs], np.int32)
    r0 = np.concatenate([[0], np.cumsum(t[:-1], dtype=np.int64)]).astype(np.int64)
    rows = np.ascontiguousarray(np.concatenate([j[2] for j in jobs]), np.int64)
    w = np.ascontiguousarray(np.concatenate([j[3] for j in jobs]), np.float32)
    ho.rs_scatter_n(ptr(out_c), n, nout, n, ptr(c), gnc, rounds, hr, len(jobs), ptr(cc), ptr(mg), ptr(t), ptr(r0),
                    ptr(rows), ptr(w))  # fmt: skip
    HC.rs_scatter_n(out_t, torch.from_numpy(c.view(np.int16)), gnc, rounds, hr, jobs, n)
    return same("rs_scatter_n", out_t.numpy(), out_c)


def test_attn(q, rng, T):
    """attn_prefill after 70 earlier tokens, the last tokens with the
    indexer's selection (C idx_select on random scores)."""
    NQ, NKV, DH = AT.NQ, AT.NKV, AT.DH
    P0, L, pool, topk = 70, 45, 8, 12
    ldq = 2 * NQ * DH + 64
    y = rng.standard_normal((L, ldq)).astype(np.float32)
    qv, gv = y[:, : NQ * DH], y[:, NQ * DH : 2 * NQ * DH]
    kv = (rng.standard_normal((P0 + L, 2 * NKV * DH)) * 0.5).astype(np.float32)
    k, v = kv[:, : NKV * DH], kv[:, NKV * DH :]
    npool = (P0 + L) // pool
    score = rng.standard_normal((L, npool)).astype(np.float32)
    score[:, 3] = score[:, 4]  # a tie
    off = np.zeros(L + 1, np.int32)
    sel = np.zeros(L * (topk + 1) * pool, np.int32)
    q.idx_select(ptr(score), npool, P0, L, pool, topk, ptr(off), ptr(sel), 1)
    td = int(np.argmax(np.diff(off) > 0))
    off_t, sel_t = AT.idx_select(torch.from_numpy(score), P0, L, pool, topk)
    ok = same("idx_select off", off_t.numpy(), off)
    ok &= same("idx_select sel", sel_t.numpy()[: off[-1]], sel[: off[-1]])
    qc = np.ascontiguousarray(qv)
    o_c = np.empty((L, NQ * DH), np.float32)
    q.attn_prefill(ptr(qc), NQ * DH, ctypes.c_void_p(gv.ctypes.data), ldq, ctypes.c_void_p(k.ctypes.data),
                   ctypes.c_void_p(v.ctypes.data), 2 * NKV * DH, P0, L, td, ptr(off), ptr(sel), ptr(o_c), NQ * DH, 1)  # fmt: skip
    Y, KV = torch.from_numpy(y), torch.from_numpy(kv)
    o = AT.attn_prefill(torch.from_numpy(qc), Y[:, NQ * DH :], KV, KV[:, NKV * DH :], P0, td,
                        torch.from_numpy(off), torch.from_numpy(sel), T)  # fmt: skip
    print(f"  (attention: td {td} of {L} tokens dense)")
    return ok & same("attn_prefill", o.numpy(), o_c)


def main():
    from triton.backends.amd_triton_npu.driver_scope import driver_scope

    import airsrc

    src = sys.argv[1] if len(sys.argv) > 1 else str(airsrc.air_llms_root().parents[1])
    q = c_lib(src)
    ho = c_lib(src, "programming_examples/llms/shared/fused_prefill/kernels/hostops.c")
    rng = np.random.default_rng(5)
    L, eps = 37, 1e-6
    res = rng.standard_normal((L, HC.HC_W)).astype(np.float32)
    norm = (1 + 0.1 * rng.standard_normal(HC.HC_W)).astype(np.float32)
    inject = (0.05 * rng.standard_normal((HC.HC_N, HC.HC_W))).astype(np.float32)
    out = rng.standard_normal((L, HC.HC_D)).astype(np.float32)
    inj = (3 * rng.standard_normal((L, HC.HC_N))).astype(np.float32)
    ok = True
    with driver_scope("cpu"):
        T = HC.expf_table()
        # hc_norm_rows
        xn_c, inj_c = np.empty_like(res), np.empty((L, HC.HC_N), np.float32)
        q.hc_norm_rows(
            ptr(res),
            ptr(norm),
            ptr(inject),
            ptr(xn_c),
            ptr(inj_c),
            L,
            ctypes.c_float(eps),
            1,
        )
        xn, ij = HC.hc_norm_rows(
            torch.from_numpy(res),
            torch.from_numpy(norm),
            torch.from_numpy(inject),
            eps,
            T,
        )
        ok &= same("hc_norm_rows xn", xn.numpy(), xn_c)
        ok &= same("hc_norm_rows inj", ij.numpy(), inj_c)
        # hc_combine_rows
        r_c = res.copy()
        q.hc_combine_rows(ptr(r_c), ptr(out), ptr(inj), L, 1)
        r = HC.hc_combine_rows(
            torch.from_numpy(res.copy()),
            torch.from_numpy(out),
            torch.from_numpy(inj),
            T,
        )
        ok &= same("hc_combine_rows", r.numpy(), r_c)
        # hc_mix_tiles: gate tiles of a row-split GEMM output (bf16 bits)
        # (rounds: the up GEMM's, HC_W / 64 / gnc)
        gnc, rounds, mg, hr, slot, t = 8, HC.HC_W // 64 // 8, 3, 4, 2, 45
        c = (rng.standard_normal(gnc * rounds * mg * hr * 1024) * 4).astype(np.float32)
        c16 = (c.view(np.uint32) >> 16).astype(np.uint16)
        xn = rng.standard_normal((t, HC.HC_W)).astype(np.float32)
        x_c = np.empty((t, HC.HC_D), np.float32)
        q.hc_mix_tiles(ptr(xn), ptr(c16), gnc, rounds, mg, hr, slot, ptr(x_c), t, 1)
        x = HC.hc_mix_tiles(
            torch.from_numpy(xn),
            torch.from_numpy(c16.view(np.int16)),
            gnc,
            rounds,
            mg,
            hr,
            slot,
            t,
        )
        ok &= same("hc_mix_tiles", x.numpy(), x_c)
        # router_logits
        xr = rng.standard_normal((19, 2048)).astype(np.float32)
        wt = (0.02 * rng.standard_normal((2048, 256))).astype(np.float32)
        o_c = np.empty((19, 256), np.float32)
        q.router_logits(ptr(xr), 19, 2048, ptr(wt), 256, ptr(o_c), 1)
        ok &= same(
            "router_logits",
            HC.router_logits(torch.from_numpy(xr), torch.from_numpy(wt)).numpy(),
            o_c,
        )
        # numpy's float32 exp, and the mixer's SiLU (prefill.py mix)
        xe = np.concatenate([rng.uniform(-110, 95, 1 << 16), rng.standard_normal(1 << 14),
                             [0.0, -0.0, np.inf, -np.inf, np.nan, 88.72, -103.9]]).astype(np.float32)  # fmt: skip
        ok &= same("np_exp", NE.np_exp(torch.from_numpy(xe)).numpy(), np.exp(xe))
        lo = (8 * rng.standard_normal((33, 512))).astype(np.float32)
        v = lo.copy()
        v /= HC.HC_N
        v *= 1.0 / (1.0 + np.exp(-v))
        ok &= same(
            "mix_silu", NE.mix_silu(torch.from_numpy(lo.copy()), HC.HC_N).numpy(), v
        )
        # tile_a_rows: bfp16 A tiles of some rows (gaps, a ragged last block,
        # values to round up a group, tiny groups)
        K, TM, TK = 512, 32, 128
        xs = (
            rng.standard_normal((300, K)) * np.exp2(rng.integers(-20, 6, (300, 1)))
        ).astype(np.float32)
        xs[5, :8] = 127.9 / 64  # a group that rounds to 128
        xs[6, :16] = 1e-38
        rows = np.ascontiguousarray(rng.choice(300, 75, replace=False).astype(np.int64))
        ntile = (75 + TM - 1) // TM * (K // TK)
        a_c = np.full(ntile * 72 * (TM // 8) * (TK // 8), 0x5A, np.uint8)
        dr, dk = K // TK, 1
        ho.tile_a_rows(
            ptr(xs),
            K,
            ptr(rows),
            75,
            K,
            TM,
            TK,
            ptr(a_c),
            ctypes.c_long(dr),
            ctypes.c_long(dk),
        )
        a = torch.from_numpy(np.full(a_c.size, 0x5A, np.uint8).view(np.int8))
        TI.tile_a_rows(torch.from_numpy(xs), torch.from_numpy(rows), a, dr, dk, TM, TK)
        d = int((a.numpy().view(np.uint8) != a_c).sum())
        print(f"  tile_a_rows: {d} of {a_c.size} bytes differ")
        ok &= d == 0
        # tile_a_rows_n: the same rows as two jobs, the second's tiles after the first's
        h = ntile * 72 * (TM // 8) * (TK // 8)
        a2 = torch.from_numpy(np.full(2 * h, 0x5A, np.uint8).view(np.int8))
        TI.tile_a_rows_n(
            torch.from_numpy(xs),
            [(rows[:40], 0, dr, dk), (rows, h, dr, dk)],
            a2,
            TM,
            TK,
        )
        b2 = a2.numpy().view(np.uint8)
        a1 = np.full(h, 0x5A, np.uint8)
        ho.tile_a_rows(
            ptr(xs),
            K,
            ptr(rows),
            40,
            K,
            TM,
            TK,
            ptr(a1),
            ctypes.c_long(dr),
            ctypes.c_long(dk),
        )
        d = int((b2[:h] != a1).sum()) + int((b2[h:] != a_c).sum())
        print(f"  tile_a_rows_n: {d} of {2 * h} bytes differ")
        ok &= d == 0
        ok &= test_scatter(ho, rng)
        # txn_jobs: 5 jobs of a synthetic task block
        L, Lw = 300, 12
        tasks = rng.integers(0, 2**32, (2, L), dtype=np.uint64).astype(np.uint32)
        waits = rng.integers(0, 2**32, Lw, dtype=np.uint64).astype(np.uint32)
        plus = np.array([10, 50, 120, 299 - 1], np.int64)
        parg = np.array([0, 1, 2, 2], np.int32)
        off = rng.integers(0, 2**40, (5, 3)).astype(np.int64)
        d_c = np.zeros(5 * (L + Lw), np.uint32)
        ho.txn_jobs(
            ptr(d_c),
            ptr(tasks),
            L,
            ptr(waits),
            Lw,
            ptr(plus),
            ptr(parg),
            4,
            ptr(off),
            5,
        )
        d_t = np.zeros_like(d_c)
        TX.txn_jobs(d_t, tasks, waits, plus, parg, off)
        nd = int((d_t != d_c).sum())
        print(f"  txn_jobs: {nd} of {d_c.size} words differ")
        ok &= nd == 0
        # q4k_prefill: random Q4_K row groups (2 groups of 4 blocks)
        blk = rng.integers(0, 256, (2, 4, 4736)).astype(np.uint8)
        sc = bf16_bits(rng.uniform(-0.02, 0.02, (2, 4, 64)))
        blk.reshape(-1, 4736)[:, 4608:4736] = sc.reshape(-1, 64).view(np.uint8)
        d_c = np.zeros(2 * 4 * 5120, np.uint8)
        ho.q4k_prefill(ptr(blk), ctypes.c_long(8), ptr(d_c))
        d_t = TI.q4k_prefill(
            torch.from_numpy(blk.reshape(-1)),
            torch.zeros(2 * 4 * 5120, dtype=torch.uint8),
        )
        nd = int((d_t.numpy() != d_c).sum())
        print(f"  q4k_prefill: {nd} of {d_c.size} bytes differ")
        ok &= nd == 0
        ok &= test_gdn(q, rng, T)
        ok &= test_attn(q, rng, T)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
