#!/usr/bin/env python3
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""`fp_superkernel.host` against mlir-air's `hostops.c` (built from the pinned
sources), byte for byte, at the shapes Llama-3.2-1B's prefill calls them
with. Every row op runs at t = 128, then t = 77, then t = 1, so rows the
reused bf16 tiles keep from an earlier call are packed too; A is a paired
chunk's strided view of a buffer of random bytes. The bfp16 inputs mix the
cases the format treats specially. Needs gcc with OpenMP; no NPU, no weights.

    python test_fp_superkernel_host.py
"""

import sys
import tempfile

import numpy as np
from ml_dtypes import bfloat16

import airsrc

airsrc.register_air_examples()
from air_examples.llms.shared.fused_prefill import hostops as AH  # noqa: E402
from fp_superkernel import host as T  # noqa: E402

M, TM, TK, D, DQ, DK, DH, INTER = 128, 32, 128, 2048, 2048, 512, 64, 8192
TILE = 72 * (TM // 8) * (TK // 8)
EPS = 1e-5
rng = np.random.default_rng(0)
fails = []


def check(name, a, b):
    a, b = np.ascontiguousarray(a).view(np.uint8), np.ascontiguousarray(b).view(
        np.uint8
    )
    d = int(np.count_nonzero(a != b))
    print(f"  {'ok  ' if d == 0 else 'FAIL'} {name}: {d} bytes differ of {a.size}")
    if d:
        fails.append(name)


def f32(*shape, s=1.0):
    """Activations: normal, a few outliers, some exact zeros and -0."""
    x = (rng.standard_normal(shape) * s).astype(np.float32)
    x.flat[rng.random(x.size) < 0.01] *= 50
    x.flat[rng.random(x.size) < 0.01] = 0.0
    x.flat[rng.random(x.size) < 0.01] = -0.0
    return x


def bf16(*shape, s=1.0):
    return f32(*shape, s=s).astype(bfloat16)


class A:
    """A paired chunk's A view (slot 1 of 2) into random bytes, one copy each
    for air and ours."""

    def __init__(self, k):
        full = rng.integers(0, 256, (M // TM, k // TK + 1, 2, TILE), dtype=np.uint8)
        self.ref, self.got = full.copy(), full.copy()
        self.k = k

    def views(self):
        return self.ref[:, : self.k // TK, 1], self.got[:, : self.k // TK, 1]


w_d = (1 + rng.standard_normal(D) * 0.1).astype(bfloat16).astype(np.float32)
ts = (128, 77, 1)


def f32_ops():
    a = A(D)
    for t in ts:
        x = f32(t, D, s=0.3)
        AH.tile_a(x, a.views()[0], TM, TK)
        T.tile_a(x, a.views()[1], TM, TK)
        check(f"tile_a t={t}", a.ref, a.got)

    a = A(D)
    for t in ts:
        x = f32(t, D, s=0.3)
        AH.rms_tile(x, w_d, EPS, a.views()[0], TM, TK)
        T.rms_tile(x, w_d, EPS, a.views()[1], TM, TK)
        check(f"rms_tile t={t}", a.ref, a.got)

    a = A(D)
    # post: Gemma's norm on a sublayer's output before the residual add
    post_d = f32(D, s=0.5)
    for t in ts:
        for w in (w_d, None):
            for post in (None, post_d):
                x = f32(t, D, s=0.3)
                c = bf16(M, 2304, s=0.1)  # the o/down GEMM's output, padded
                xr, xg = x.copy(), x.copy()
                dr, dg = a.views() if w is not None else (None, None)
                AH.add_rms_tile(xr, c, t, post, EPS, w, dr, TM, TK)
                T.add_rms_tile(xg, c, t, post, EPS, w, dg, TM, TK)
                nm = (
                    f"add_rms_tile t={t} w={'y' if w is not None else 'n'} "
                    f"post={'y' if post is not None else 'n'}"
                )
                check(nm + " x", xr, xg)
                check(nm + " A", a.ref, a.got)

    a = A(INTER)
    for t in ts:
        g, u = bf16(M, 8448, s=0.5), bf16(M, 8448, s=0.5)
        AH.glu_tile(g, u, t, INTER, a.views()[0], TM, TK)
        T.glu_tile(g, u, t, INTER, a.views()[1], TM, TK)
        check(f"glu_tile t={t}", a.ref, a.got)

    for t in ts:
        qkv = bf16(M, 3072, s=2.0)
        ang = (
            np.arange(300, 300 + t)[:, None]
            * (1.0 / 500000 ** (np.arange(0, DH, 2) / DH))[None]
        )
        cs, sn = (f(ang).astype(bfloat16).astype(np.float32) for f in (np.cos, np.sin))
        for nm, c0, nh, rope, hs, rs, shape in (
            ("q", 0, 16, (cs, sn, DH), M * DH, DH, (16, M, DH)),
            ("k", DQ, 8, (cs, sn, DH), DH, DK, (t, DK)),
            ("v", DQ + DK, 8, None, DH, DK, (t, DK)),
        ):
            fill = rng.integers(0, 1 << 16, shape, dtype=np.uint16)
            dr, dg = fill.copy(), fill.copy()
            AH.head_post(qkv, t, c0, nh, DH, None, None, EPS, rope, 1.0, dr, hs, rs)
            T.head_post(qkv, t, c0, nh, DH, None, None, EPS, rope, 1.0, dg, hs, rs)
            check(f"head_post {nm} t={t}", dr, dg)

    head_post_dims("")

    a = A(DQ)
    for t in ts:
        for h0 in (0, 16):
            o = bf16(16, M, DH)
            AH.o_tile(o, t, h0, DQ, a.views()[0], TM, TK, 32)
            T.o_tile(o, t, h0, DQ, a.views()[1], TM, TK, 32)
            check(f"o_tile t={t} h0={h0}", a.ref, a.got)
        # head dim 256 (Gemma3): 4 heads a group
        for h0 in (0, 4):
            o = bf16(4, M, 256)
            AH.o_tile(o, t, h0, DQ, a.views()[0], TM, TK, 32)
            T.o_tile(o, t, h0, DQ, a.views()[1], TM, TK, 32)
            check(f"o_tile dh=256 t={t} h0={h0}", a.ref, a.got)

    for t in ts:
        c = bf16(M, 12288)
        check(
            f"bf16_to_f32 t={t}",
            AH.bf16_to_f32(c, t, 12000),
            T.bf16_to_f32(c, t, 12000),
        )
        x = f32(t, D, s=3.0)
        check(f"rms t={t}", AH.rms(x, w_d, EPS), T.rms(x, w_d, EPS))
        check(f"round_bf16 t={t}", AH.round_bf16(x.copy()), T.round_bf16(x.copy()))


def head_post_dims(tag):
    """head_post at head dims 128 and 256, q / k normed or not, q / k / v
    biased or not."""
    # head dim 128: Qwen3's q / k norm before full rope, and Phi-4-mini's
    # partial rope (96 of 128 columns, its half in pieces of 32 and 16); head
    # dim 256: Gemma3's (8 q heads, 4 KV heads, normed, full rope); the q /
    # k / v bias of Qwen2.5 (one vector over q | k | v)
    for dh, hq, hk, rots in ((128, 24, 8, (128, 96)), (256, 8, 4, (256,))):
        dq, dk = hq * dh, hk * dh
        for t in ts:
            qkv = bf16(M, dq + 2 * dk, s=2.0)
            # biases as Qwen2.5's run large (its scores reach the tens of
            # thousands)
            bias = f32(dq + 2 * dk, s=8.0)
            for rot in rots:
                ang = (
                    np.arange(300, 300 + t)[:, None]
                    * (1.0 / 10000 ** (np.arange(0, rot, 2) / rot))[None]
                )
                cs, sn = (
                    f(ang).astype(bfloat16).astype(np.float32) for f in (np.cos, np.sin)
                )
                qs, ks = (hq, M, dh), (t, dk)
                for nm, c0, nh, rope, norm, b, hs, rs, shape in (
                    ("q", 0, hq, (cs, sn, rot), None, None, M * dh, dh, qs),
                    ("k", dq, hk, (cs, sn, rot), None, None, dh, dk, ks),
                    ("v", dq + dk, hk, None, None, None, dh, dk, ks),
                    ("q normed", 0, hq, (cs, sn, rot), f32(dh), None, M * dh, dh, qs),
                    ("k normed", dq, hk, (cs, sn, rot), f32(dh), None, dh, dk, ks),
                    ("q biased", 0, hq, (cs, sn, rot), None, bias, M * dh, dh, qs),
                    ("k biased", dq, hk, (cs, sn, rot), None, bias, dh, dk, ks),
                    ("v biased", dq + dk, hk, None, None, bias, dh, dk, ks),
                ):
                    if norm is not None and rot != dh:
                        continue  # no model norms q / k under a partial rope
                    fill = rng.integers(0, 1 << 16, shape, dtype=np.uint16)
                    dr, dg = fill.copy(), fill.copy()
                    args = (qkv, t, c0, nh, dh, b, norm, 1e-6, rope, 1.0)
                    AH.head_post(*args, dr, hs, rs)
                    T.head_post(*args, dg, hs, rs)
                    check(f"head_post{tag} dh={dh} rot={rot} {nm} t={t}", dr, dg)


def bits(shape):
    """bf16 bit patterns mixing the cases bfp16 treats specially: zeros,
    values too small to keep next to large ones, mantissas that round to
    128, ties, negatives."""
    n = int(np.prod(shape))
    e = rng.integers(100, 140, n)
    tiny = rng.random(n) < 0.05
    e[tiny] = rng.integers(0, 10, tiny.sum())
    man = rng.integers(0, 128, n)
    man[rng.random(n) < 0.1] = 127  # 1.1111111b: rounds up at small shifts
    sgn = rng.integers(0, 2, n)
    b = (sgn << 15) | (e << 7) | man
    b[rng.random(n) < 0.03] = 0
    # some groups of 8 all one value (the group's own max: exact)
    g = b.reshape(-1, 8)
    same = rng.random(len(g)) < 0.05
    g[same] = g[same, :1]
    return b.astype(np.uint16).reshape(shape)


def tiles(M, K, TM, TK, t, k0, k1, pad_k=0):
    src = bits((M // TM, K // TK, TM, TK))
    tile = 72 * (TM // 8) * (TK // 8)
    # dst wider in K than src (a strided view), as Prefill.a_chunk
    full = rng.integers(0, 256, (M // TM, K // TK + pad_k, tile), dtype=np.uint8)
    ref, got = full.copy(), full.copy()
    rv, gv = ref[:, : K // TK], got[:, : K // TK]
    AH._to_bfp(src.view(np.uint16), t, rv, k0, k1)
    T.tiles_bfp(src, t, gv, k0, k1)
    check(f"tiles_bfp M={M} K={K} t={t} k=[{k0},{k1}) pad={pad_k}", ref, got)


def q(nh, M, dh, tq):
    src = bits((nh, M, dh))
    n = nh * M * dh * 9 // 8
    full = rng.integers(0, 256, n + 64, dtype=np.uint8)
    ref, got = full.copy(), full.copy()
    AH.q_bfp(src, tq, ref[:n])
    T.q_bfp(src, tq, got[:n])
    check(f"q_bfp nh={nh} M={M} dh={dh} tq={tq}", ref, got)


def kv(t, ld, c0, dh, lkp):
    k, v = bits((t, ld)), bits((t, ld))
    n = -(-t // lkp) * 2 * lkp * dh * 9 // 8
    full = rng.integers(0, 256, n + 64, dtype=np.uint8)
    ref, got = full.copy(), full.copy()
    AH.kv_rec_bfp(k, v, c0, t, dh, lkp, ref[:n])
    T.kv_rec_bfp(k, v, c0, t, dh, lkp, got[:n])
    check(f"kv_rec_bfp t={t} ld={ld} c0={c0} dh={dh} lkp={lkp}", ref, got)


def bfp_ops():
    tiles(128, 2048, 32, 128, 128, 0, 2048)
    tiles(128, 2048, 32, 128, 77, 0, 2048)
    tiles(128, 2048, 32, 128, 128, 64, 1000, pad_k=3)
    tiles(64, 8192, 32, 128, 33, 0, 8192)
    tiles(64, 1024, 32, 128, 1, 8, 16)
    tiles(128, 1024, 32, 128, 0, 0, 1024)
    q(32, 128, 64, 32)
    q(4, 256, 128, 64)
    q(4, 128, 256, 32)
    kv(128, 512, 0, 64, 32)
    kv(77, 512, 192, 64, 32)
    kv(1, 512, 448, 64, 32)
    kv(100, 1024, 128, 128, 64)
    kv(77, 1024, 256, 256, 32)
    for n in (8 * 1000 + 8 * 3, 8 * 64):
        src = bits((n // 8, 8))
        check(f"bfp_rows groups={n // 8}", AH.bfp_rows(src), T.bfp_rows(src))


def scalar_hostops(d):
    """hostops.c built without AVX-512 into d: the scalar head_post, whose
    q / k norm sums its lanes in turn."""
    import subprocess

    flags = ["-O3", "-march=native", "-mno-avx512f", "-ffp-contract=off"]
    flags += ["-fopenmp", "-fno-trapping-math", "-shared", "-fPIC", "-DNT=4"]
    so = f"{d}/libhostops.so"
    subprocess.run(["gcc", *flags, AH._SRC, "-o", so, "-lm"], check=True)
    with open(f"{d}/libhostops.flags", "w") as f:
        f.write(" ".join(flags))


def q4k_ops():
    """q4k_as_q4's nibbles and constants against those of hostops.c's
    q4k_prefill packets (Hy-Memory's Q4_K prefill), unpacked: the int4
    packets then dequantize the same weights to the same bits."""
    nbr, ncb, bb = 8, 2, 4736
    blocks = rng.integers(0, 256, (nbr, ncb, bb), dtype=np.uint8)
    # d and dmin [32 rows] bf16: small, of both signs
    blocks[..., 4608:] = (
        (rng.standard_normal((nbr, ncb, 64)) * 1e-2)
        .astype(bfloat16)
        .view(np.uint8)
        .reshape(nbr, ncb, 128)
    )
    q, sc, mn = T.q4k_as_q4(blocks)
    # the packets: row groups [group, column block, 4 blocks] as packed,
    # out as [group, column block, pair, K half, block, 2560]
    rg = blocks.reshape(nbr // 4, 4, ncb, bb).transpose(0, 2, 1, 3)
    pf = AH.q4k_prefill(np.ascontiguousarray(rg).reshape(-1, 4, bb))
    pf = pf.reshape(nbr // 4, ncb, 2, 2, 2, 2560)
    # nibbles [.., p, g, kq, o, r, c] of byte pairs (K 2 c, 2 c + 1)
    nb = pf[..., :2048].reshape(nbr // 4, ncb, 2, 2, 2, 2, 4, 4, 2, 8, 4)
    nib = np.stack([nb & 15, nb >> 4], axis=-1)
    # -> [group, pair, block, p, o, r, column block, h, g, kq, c, e]
    nib = nib.transpose(0, 2, 4, 5, 8, 9, 1, 3, 6, 7, 10, 11)
    want_q = nib.reshape(nbr * 32, ncb * 256)
    cst = (
        pf[..., 2048:]
        .copy()
        .view(np.uint16)
        .reshape(nbr // 4, ncb, 2, 2, 2, 4, 2, 2, 16)
    )
    # [group, cb, pair, h, block, g, p, scale | min, i] -> [rows, K / 32]
    cst = cst.transpose(7, 0, 2, 4, 6, 8, 1, 3, 5)
    want_sc = cst[0].reshape(nbr * 32, ncb * 8)
    want_mn = cst[1].reshape(nbr * 32, ncb * 8)
    check("q4k_as_q4 nibbles", q, want_q)
    check("q4k_as_q4 scales", sc.astype(bfloat16).view(np.uint16), want_sc)
    check("q4k_as_q4 mins", mn.astype(bfloat16).view(np.uint16), want_mn)

    # q4k_packets: two matrices of row blocks gathered from two arrays, the
    # second's rows padded, K padded by two steps
    from air_examples.llms.shared.fused_prefill import packing as P

    other = blocks[::-1].copy()
    other[..., 4608:] = blocks[..., 4608:]
    pick = [[(0, i) for i in range(nbr)], [(1, 5), (0, 2), (1, 0), (0, 7)]]
    npd = P.n_pad(nbr * 32)
    rows = np.full((2, npd // 32, 2), -1, np.int64)
    want = []
    for m, pk in enumerate(pick):
        rows[m, : len(pk)] = pk
        src = np.stack([(blocks, other)[a][r] for a, r in pk])
        p = P.pack_q4(*T.q4k_as_q4(src))
        want.append(np.pad(p, ((0, npd // 64 - len(p)), (0, 2), (0, 0))))
    got = np.zeros((2, npd // 64, ncb * 2 + 2, 5120), np.uint8)
    T.q4k_packets([blocks, other], rows, ncb * 256, got)
    check("q4k_packets", np.stack(want), got)


def expert_ops():
    """A MoE layer's expert jobs (Hy-Memory's prefill): tile_a_rows_n and
    glu_tile_a_n into single and paired blocks' A, scatter_add_rows_n of
    jobs that share output rows, at Hy's d = 2048 and expert width 768."""
    d, inter, n = 2048, 768, 300
    nsingle, npair = 3, 2
    kd = (d // TK, inter // TK)

    def blocks(k):
        # [pairs, then singles] of a part's A as mlir-air's HyPrefill lays
        # them out (packing.a_layout), in one buffer of random bytes
        size = M // TM * (k + 1) * TILE * (2 * npair + nsingle)
        return rng.integers(0, 256, size, dtype=np.uint8)

    def views(buf, k):
        pa = M // TM * (k + 1) * 2 * TILE
        sa = M // TM * (k + 1) * TILE
        out = []
        for i in range(npair):
            v = buf[i * pa : (i + 1) * pa].reshape(M // TM, k + 1, 2, TILE)
            out += [v[:, :k, 0], v[:, :k, 1]]
        for i in range(nsingle):
            o = npair * pa + i * sa
            out.append(buf[o : o + sa].reshape(M // TM, k + 1, 1, TILE)[:, :k, 0])
        return out

    # rows of each job: distinct within a job, shared across jobs
    lens = [128, 128, 128, 77, 128, 1, 50]
    rows = [np.sort(rng.choice(n, t, replace=False)) for t in lens]
    x = f32(n, d)
    full = blocks(kd[0])
    ref, got = full.copy(), full.copy()
    AH.tile_a_rows_n(x, list(zip(rows, views(ref, kd[0]))), TM, TK)
    T.tile_a_rows_n(x, list(zip(rows, views(got, kd[0]))), TM, TK)
    check(f"tile_a_rows_n jobs={len(lens)}", ref, got)

    # up | gate in turns of TK columns; gates past the exp clamps too
    c = bf16(M * len(lens), 2 * inter, s=4.0)
    far = np.asarray([-200.0, 100.0, -90.0, 89.0], np.float32)
    c.reshape(-1)[::97] = far[np.arange(c[:, :].size)[::97] % 4].astype(bfloat16)
    cj = [c[i * M : i * M + t] for i, t in enumerate(lens)]
    full = blocks(kd[1])
    ref, got = full.copy(), full.copy()
    AH.glu_tile_a_n(list(zip(cj, lens, views(ref, kd[1]))), inter, TM, TK)
    T.glu_tile_a_n(list(zip(cj, lens, views(got, kd[1]))), inter, TM, TK)
    check(f"glu_tile_a_n jobs={len(lens)}", ref, got)

    y = bf16(M * len(lens), 2048 + 64)
    yj = [y[i * M : i * M + t] for i, t in enumerate(lens)]
    wj = [rng.random(t).astype(np.float32) for t in lens]
    for b in (np.zeros(d, np.float32), f32(d)):
        out = f32(n, d)
        ref, got = out.copy(), out.copy()
        AH.scatter_add_rows_n(ref, list(zip(yj, rows, wj)), b, d)
        T.scatter_add_rows_n(got, list(zip(yj, rows, wj)), b, d)
        check(f"scatter_add_rows_n bias={'y' if b.any() else '0'}", ref, got)


def main():
    with tempfile.TemporaryDirectory() as d:
        AH.build(d, 4)
        AH.load(d)
        f32_ops()
        bfp_ops()
        q4k_ops()
        expert_ops()
    # head_post against the build of a CPU without AVX-512 (what host.py
    # matches on one)
    with tempfile.TemporaryDirectory() as d:
        scalar_hostops(d)
        AH.load(d)
        avx512, T.AVX512 = T.AVX512, False
        try:
            head_post_dims(" (no AVX-512)")
        finally:
            T.AVX512 = avx512
    if fails:
        print(f"{len(fails)} check(s) failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
