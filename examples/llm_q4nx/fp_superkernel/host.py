# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The prefill's host side as Triton kernels on triton-cpu, byte for byte as
mlir-air's `hostops.c` computes it: the f32 row ops between the device's
GEMMs and attention, and the bfp16 conversions of what the device reads.

`hostops.c` sums squares in 16 fixed lanes and adds the lanes in turn;
products and sums round one at a time (it is built -ffp-contract=off, and
every launch here has fp fusion off). bf16 rounding is to nearest even on the
bits. The tilers write bf16 tiles [M/TM, KS, TM, TK] into one buffer per A
shape, reused across calls, then `tiles_bfp` packs rows [0, t).

bfp16ebs8: per 8 bf16 values one exponent byte (127 + the largest value's
exponent) and 8 int8 mantissas, value * 2^(6 - exponent) rounded to even. A
group whose mantissas round past 127 moves up an exponent and is rounded
again from the values. Groups whose largest biased exponent is below 8 are
all zeros.
"""

import threading

import numpy as np
import triton
import triton.language as tl
from host_kernels import Ptr, _tile_off
from triton.backends.amd_triton_npu.driver_scope import driver_scope
from triton.backends.amd_triton_npu.fused_program import _LAUNCH_PREFIX

# every launch: no mul+add fusion, and as many row threads as hostops.c
# takes by default
LAUNCH = dict(enable_fp_fusion=False, num_cpu_threads=4)


_compiled = {}
# (the driver scope of a compile is the process's: one compile at a time)
_compile_lock = threading.Lock()


def _cpu_avx512():
    """Whether this CPU has AVX-512F, as hostops.c's build (-march=native)
    sees it."""
    try:
        from numpy._core._multiarray_umath import __cpu_features__
    except ImportError:  # numpy < 2
        from numpy.core._multiarray_umath import __cpu_features__
    return bool(__cpu_features__.get("AVX512F"))


#: hostops.c takes its AVX-512 head_post here. Its scalar one differs: it
#: adds the (absent) bias, 0, to each value (a -0 becomes +0), and its q / k
#: norm sums its lanes in turn rather than in a tree. head_post matches the
#: build it runs beside, which is mlir-air's fused prefill's.
AVX512 = _cpu_avx512()


def _spec(v):
    """What Triton specializes an argument on: a pointer's 16-byte
    alignment; an int being 1, a multiple of 16, or past 32 bits."""
    if type(v) is Ptr:
        return (v.a.dtype, v.p % 16 == 0)
    if isinstance(v, (int, np.integer)):
        v = int(v)
        return (v == 1, v % 16 == 0, -(2**31) <= v < 2**31)
    return type(v)


def launch(kern, grid, *args, threads=None, **cx):
    """kern[grid](*args, **cx, **LAUNCH) on the host, its compiled form called
    directly: compiled once per argument specialization and constexprs,
    launched without Triton's per-call binding. Arguments are numpy arrays
    (as `Ptr`) and ints. `threads`, the CPU threads if not LAUNCH's."""
    opts = dict(LAUNCH, **({} if threads is None else {"num_cpu_threads": threads}))
    key = (kern, tuple(map(_spec, args)), opts["num_cpu_threads"], *cx.items())
    hit = _compiled.get(key)
    if hit is None:
        with _compile_lock, driver_scope("cpu"):
            ck = kern.warmup(*args, grid=grid, **cx, **opts)
            ck._init_handles()
        # every parameter in order, constexprs too (as jit.run passes
        # them): the constexprs' values, the arguments' slots
        slots = [cx.get(p.name) for p in kern.params]
        at = [i for i, p in enumerate(kern.params) if p.name not in cx]
        hit = _compiled[key] = (ck, slots, at)
    ck, slots, at = hit
    vals = slots.copy()
    for i, a in zip(at, args):
        vals[i] = a.p if type(a) is Ptr else a
    g = tuple(grid) + (1,) * (3 - len(grid))
    head = [g[0], g[1], g[2], 0, ck.function, ck.packed_metadata, None, None, None]
    assert len(head) == _LAUNCH_PREFIX
    ck.run(*head, *vals)


@triton.jit
def _rint(y):
    """Round to nearest even for |y| < 2^22 (triton-cpu has no rint): the
    sum lies in [2^23, 2^24), whose spacing is 1."""
    return (y + 12582912.0) - 12582912.0


@triton.jit
def _gt_max(a, b):
    """hostops.c bfp_block's max: top = a > top ? a : top (no NaN rule)."""
    return tl.where(a > b, a, b)


@triton.jit
def _bfp(b):
    """b int32 [8, N], bf16 bit patterns, group j in column j -> (exponent
    bytes [N], mantissas [8, N]), int32. The groups run along the vector
    lanes, as hostops.c bfp_block keeps its rows: the group maxima are
    elementwise across the 8 rows."""
    emax = tl.max((b >> 7) & 0xFF, 0)
    sc = ((260 - emax) << 23).to(tl.float32, bitcast=True)[None, :]
    x = (b << 16).to(tl.float32, bitcast=True)
    m = _rint(x * sc)
    up = tl.reduce(tl.abs(m), 0, _gt_max) > 127.0
    # (rare: as hostops.c, the groups are rounded again only when one went up)
    if tl.max(up.to(tl.int32), 0) > 0:
        m = tl.where(up[None, :], _rint(x * sc * 0.5), m)
    live = emax >= 8
    e = tl.where(live, emax + up.to(tl.int32), 0)
    m = tl.where(live[None, :], m.to(tl.int32), 0)
    return e, m


@triton.jit
def _store_bfp(D, off, b, mask):
    """Groups b [8, N] (_bfp) as 9-byte records at D + off [N].

    The 8 mantissas go out as one 8-byte store per record: triton-cpu
    lowers an [N, 8] uint8 store to 16-byte masked stores, and the masked-off
    half of a buffer's last record reaches into the next mapping. That
    brings its first line into the CPU cache as written, and a device output
    there (another BO) loses its first 64 bytes when the line is written
    back."""
    e, m = _bfp(b)
    c = tl.arange(0, 8)[:, None]
    # the 8 mantissa bytes as one int64: two int32 words of 4 bytes each
    lo = tl.sum(tl.where(c < 4, (m & 0xFF) << (8 * (c % 4)), 0), 0)
    hi = tl.sum(tl.where(c >= 4, (m & 0xFF) << (8 * (c % 4)), 0), 0)
    m8 = lo.to(tl.uint32).to(tl.int64) | (hi.to(tl.int64) << 32)
    if mask is None:
        tl.store(D + off, (e & 0xFF).to(tl.uint8))
        tl.store((D + off + 1).to(tl.pointer_type(tl.int64)), m8)
    else:
        tl.store(D + off, (e & 0xFF).to(tl.uint8), mask=mask)
        tl.store((D + off + 1).to(tl.pointer_type(tl.int64)), m8, mask=mask)


@triton.jit
def _tiles_bfp(
    S, D, k0, k1, ns, s0, dr, dk,
    KS: tl.constexpr, TM: tl.constexpr, TK: tl.constexpr,
):  # fmt: skip
    # one program: 8 rows (block b of row tile ty) by one K step s, its 8x8
    # blocks along K in turn (hostops.c tiles_bfp's item)
    rs = tl.program_id(0)
    rb, s = rs // ns, s0 + rs % ns
    ty, b = rb // (TM // 8), rb % (TM // 8)
    g = tl.arange(0, 8)
    c = tl.arange(0, 8)[:, None]
    blk = ((ty * KS + s) * TM + b * 8) * TK
    tile = 72 * (TM // 8) * (TK // 8)
    off = (ty * dr + s * dk) * tile + 72 * (b % 2) + 144 * (b // 2) * (TK // 8) + 9 * g
    for kb in range(TK // 8):
        k = s * TK + kb * 8
        if (k >= k0) & (k < k1):
            bits = tl.load(S + blk + g[None, :] * TK + kb * 8 + c).to(tl.int32)
            _store_bfp(D, off + 144 * kb, bits, None)


def tiles_bfp(tiles, t, dst, k0=0, k1=None):
    """hostops._to_bfp into bfp16 bytes: rows [0, t), columns [k0, k1) of
    bf16 tiles [M/tm, K/tk, tm, tk] into dst [M/tm, K/tk, tile] (may be a
    strided view)."""
    _, ks, tm, tk = tiles.shape
    k1 = ks * tk if k1 is None else k1
    assert dst.ndim == 3 and dst.strides[2] == 1, dst.strides
    dr, dk = (v // dst.shape[2] for v in dst.strides[:2])
    s0 = k0 // tk
    ns = (k1 + tk - 1) // tk - s0
    nrs = (t + 7) // 8 * ns
    if nrs:
        launch(_tiles_bfp, (nrs,), Ptr(tiles.view("uint16")), Ptr(dst), k0, k1, ns, s0, dr, dk,
            KS=ks, TM=tm, TK=tk)  # fmt: skip


@triton.jit
def _q_bfp(Q, D, TQ: tl.constexpr, DH: tl.constexpr):
    # one program: tile ht (head, tq rows), its 8x8 blocks in turn
    # (hostops.c q_bfp's item); groups per row, along dh
    ht = tl.program_id(0)
    g = tl.arange(0, 8)
    c = tl.arange(0, 8)[:, None]
    for mq in range(TQ // 8):
        for x in range(DH // 8):
            bits = tl.load(Q + (ht * TQ + mq * 8 + g[None, :]) * DH + x * 8 + c).to(
                tl.int32
            )
            off = 72 * ((TQ // 8) * (DH // 8) * ht + mq * (DH // 8) + x) + 9 * g
            _store_bfp(D, off, bits, None)


def q_bfp(q, tq, dst):
    """hostops.q_bfp: q bf16 [nh, M, dh] as bfp16, per head per tq-row tile
    the 8x8 blocks [tq/8][dh/8], into dst (bytes)."""
    nh, m, dh = q.shape
    launch(_q_bfp, (nh * (m // tq),), Ptr(q.view("uint16")), Ptr(dst), TQ=tq, DH=dh)


@triton.jit
def _kv_rec_bfp(K, V, ld, c0, t, D, LKP: tl.constexpr, DH: tl.constexpr):
    # one program: an lkp-row record (hostops.c kv_rec_bfp's item), its 8x8
    # blocks in turn; rows past t read as zeros
    bk = tl.program_id(0)
    g = tl.arange(0, 8)
    c = tl.arange(0, 8)[:, None]
    half = 72 * (DH // 8) * (LKP // 8)
    for x in range(DH // 8):
        for y in range(LKP // 8):
            off = 2 * half * bk + 72 * (x * (LKP // 8) + y) + 9 * g
            # K: group per key row g, along dh
            r = bk * LKP + y * 8 + c
            kb = tl.load(K + r * ld + c0 + x * 8 + g[None, :], mask=r < t, other=0).to(
                tl.int32
            )
            _store_bfp(D, off, tl.trans(kb), None)
            # V transposed: group per dh column g, along keys c
            vb = tl.load(V + r * ld + c0 + x * 8 + g[None, :], mask=r < t, other=0).to(
                tl.int32
            )
            _store_bfp(D, half + off, vb, None)


def kv_rec_bfp(k, v, c0, t, dh, lkp, dst):
    """hostops.kv_rec_bfp: columns [c0, c0 + dh) of k and v bf16 [t, ld] as
    bfp16 records, per lkp rows the K blocks [dh/8][lkp/8] then V's
    transposed; rows past t zero."""
    nb = (t + lkp - 1) // lkp
    if nb:
        launch(_kv_rec_bfp, (nb,), Ptr(k.view("uint16")), Ptr(v.view("uint16")), k.shape[1], c0, t,
            Ptr(dst), LKP=lkp, DH=dh)  # fmt: skip


@triton.jit
def _bfp_rows(S, D, n, BN: tl.constexpr):
    i = tl.program_id(0) * BN + tl.arange(0, BN)
    c = tl.arange(0, 8)[:, None]
    live = i < n
    bits = tl.load(S + i[None, :] * 8 + c, mask=live[None, :], other=0).to(tl.int32)
    _store_bfp(D, 9 * i, bits, live)


def bfp_rows(src):
    """hostops.bfp_rows: src [..., 8] bf16 -> bfp16 groups [..., 9] uint8."""
    src = np.ascontiguousarray(src)
    out = np.empty(src.shape[:-1] + (9,), np.uint8)
    n = src.size // 8
    if n:
        launch(
            _bfp_rows, (-(-n // 1024),), Ptr(src.view("uint16")), Ptr(out), n, BN=1024
        )
    return out


def pack_bf16(w):
    """packing.pack_bf16: bf16 weights [out, in] as the GEMM's bfp16
    packets. Its conversion is hostops' bfp_rows, a C library the prefills
    here do not load, so it runs as bfp_rows above for the call."""
    import airsrc

    airsrc.register_air_examples()
    from air_examples.llms.shared.fused_prefill import packing as P

    saved, P.H.bfp_rows = P.H.bfp_rows, bfp_rows
    try:
        return P.pack_bf16(w)
    finally:
        P.H.bfp_rows = saved


@triton.jit
def _f2bf(x):
    u = x.to(tl.uint32, bitcast=True)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).to(tl.uint16)


@triton.jit
def _bf2f(b):
    return (b.to(tl.uint32) << 16).to(tl.float32, bitcast=True)


@triton.jit
def _lanes_sum(acc):
    """hostops.c sumsq's end: s = 0, then s += acc[l] for l in turn."""
    ln = tl.arange(0, 16)
    s = tl.sum(tl.where(ln == 0, acc, 0.0))
    for k in tl.static_range(1, 16):
        s += tl.sum(tl.where(ln == k, acc, 0.0))
    return s


@triton.jit
def _inv_rms(s, eps, N: tl.constexpr):
    """1.f / sqrtf(sumsq / n + eps)."""
    return tl.div_rn(1.0, tl.sqrt_rn(s / N + eps))


@triton.jit
def _sumsq(A, N: tl.constexpr):
    ln = tl.arange(0, 16)
    acc = tl.zeros((16,), tl.float32)
    for j in range(0, N, 16):
        a = tl.load(A + j + ln)
        acc += a * a
    return _lanes_sum(acc)


@triton.jit
def _tile_a(X, D, N: tl.constexpr, TM: tl.constexpr, TK: tl.constexpr):
    r = tl.program_id(0)
    ln = tl.arange(0, 16)
    for j in range(0, N, 16):
        x = tl.load(X + r * N + j + ln)
        tl.store(D + _tile_off(r, j + ln, N // TK, TM, TK), _f2bf(x))


@triton.jit
def _rms_tile(X, W, eps, D, N: tl.constexpr, TM: tl.constexpr, TK: tl.constexpr):
    r = tl.program_id(0)
    ln = tl.arange(0, 16)
    inv = _inv_rms(_sumsq(X + r * N, N), eps, N)
    for j in range(0, N, 16):
        y = tl.load(X + r * N + j + ln) * inv * tl.load(W + j + ln)
        tl.store(D + _tile_off(r, j + ln, N // TK, TM, TK), _f2bf(y))


@triton.jit
def _add_rms_tile(
    X, C, ldc, P, W, eps, D,
    N: tl.constexpr, TM: tl.constexpr, TK: tl.constexpr, HAS_W: tl.constexpr,
    HAS_POST: tl.constexpr,
):  # fmt: skip
    # scale 1: x += c, or with post x += rms(c) * post (Gemma's norm after a
    # sublayer); then, with w, dst = bf16(rms(x) * w)
    r = tl.program_id(0)
    ln = tl.arange(0, 16)
    pinv = 1.0
    if HAS_POST:
        pacc = tl.zeros((16,), tl.float32)
        for j in range(0, N, 16):
            cv = _bf2f(tl.load(C + r * ldc + j + ln))
            pacc += cv * cv
        pinv = _inv_rms(_lanes_sum(pacc), eps, N)
    acc = tl.zeros((16,), tl.float32)
    for j in range(0, N, 16):
        cv = _bf2f(tl.load(C + r * ldc + j + ln))
        if HAS_POST:
            cv = cv * pinv * tl.load(P + j + ln)
        a = tl.load(X + r * N + j + ln) + cv
        tl.store(X + r * N + j + ln, a)
        acc += a * a
    if HAS_W:
        inv = _inv_rms(_lanes_sum(acc), eps, N)
        for j in range(0, N, 16):
            y = tl.load(X + r * N + j + ln) * inv * tl.load(W + j + ln)
            tl.store(D + _tile_off(r, j + ln, N // TK, TM, TK), _f2bf(y))


@triton.jit
def _glu_tile(G, ldg, U, ldu, D, N: tl.constexpr, TM: tl.constexpr, TK: tl.constexpr):
    r = tl.program_id(0)
    ln = tl.arange(0, 16)
    for j in range(0, N, 16):
        g = _bf2f(tl.load(G + r * ldg + j + ln))
        u = _bf2f(tl.load(U + r * ldu + j + ln))
        tl.store(D + _tile_off(r, j + ln, N // TK, TM, TK), _f2bf(g * u))


@triton.jit
def _reduce_add16(acc):
    """_mm512_reduce_add_ps's order: lanes l + 8, l + 4, l + 2, l + 1 added
    in halves."""
    ln = tl.arange(0, 16)
    t0 = tl.sum(tl.where(ln == 8, acc, 0.0)) + tl.sum(tl.where(ln == 0, acc, 0.0))
    t1 = tl.sum(tl.where(ln == 9, acc, 0.0)) + tl.sum(tl.where(ln == 1, acc, 0.0))
    t2 = tl.sum(tl.where(ln == 10, acc, 0.0)) + tl.sum(tl.where(ln == 2, acc, 0.0))
    t3 = tl.sum(tl.where(ln == 11, acc, 0.0)) + tl.sum(tl.where(ln == 3, acc, 0.0))
    t4 = tl.sum(tl.where(ln == 12, acc, 0.0)) + tl.sum(tl.where(ln == 4, acc, 0.0))
    t5 = tl.sum(tl.where(ln == 13, acc, 0.0)) + tl.sum(tl.where(ln == 5, acc, 0.0))
    t6 = tl.sum(tl.where(ln == 14, acc, 0.0)) + tl.sum(tl.where(ln == 6, acc, 0.0))
    t7 = tl.sum(tl.where(ln == 15, acc, 0.0)) + tl.sum(tl.where(ln == 7, acc, 0.0))
    u0 = t4 + t0
    u1 = t5 + t1
    u2 = t6 + t2
    u3 = t7 + t3
    return (u0 + u2) + (u1 + u3)


@triton.jit
def _head_post(
    S, ld, col0, nh, CS, SN, W, BI, eps, scale, D, hs, rs,
    DH: tl.constexpr, ROT: tl.constexpr, R1: tl.constexpr, NORM: tl.constexpr,
    VEC: tl.constexpr, BIAS: tl.constexpr,
):  # fmt: skip
    # one program per row (hostops.c head_post's item), its heads in turn;
    # with BIAS each value + its bias BI[col0 + h DH + i] first; with NORM
    # each head RMS-normed by weight W; rope on the first ROT columns, its
    # half ROT / 2 in pieces of R1 and the rest; as hostops.c's AVX-512 path
    # with VEC, else as its scalar one
    r = tl.program_id(0)
    for h in range(nh):
        _head_post_one(
            S + r * ld + col0 + h * DH, D + h * hs + r * rs, CS, SN, W,
            BI + col0 + h * DH, eps, r, scale, DH, ROT, R1, NORM, VEC, BIAS,
        )  # fmt: skip


@triton.jit
def _head_in(src, i, B, W, inv, NORM: tl.constexpr, VEC: tl.constexpr,
             BIAS: tl.constexpr):  # fmt: skip
    """Columns i of a head + its bias B if BIAS (else the scalar path's + 0,
    unless VEC), normed as head_post's (v * inv) * w if NORM."""
    v = _bf2f(tl.load(src + i))
    if BIAS:
        v = v + tl.load(B + i)
    elif not VEC:
        v = v + 0.0
    if NORM:
        v = v * inv * tl.load(W + i)
    return v


@triton.jit
def _rope_part(src, dst, CS, SN, W, B, inv, r, scale, HR: tl.constexpr,
               O: tl.constexpr, N: tl.constexpr, NORM: tl.constexpr,
               VEC: tl.constexpr, BIAS: tl.constexpr):  # fmt: skip
    i = O + tl.arange(0, N)
    a = _head_in(src, i, B, W, inv, NORM, VEC, BIAS)
    b = _head_in(src, HR + i, B, W, inv, NORM, VEC, BIAS)
    c = tl.load(CS + r * HR + i)
    s = tl.load(SN + r * HR + i)
    tl.store(dst + i, _f2bf((a * c - b * s) * scale))
    tl.store(dst + HR + i, _f2bf((b * c + a * s) * scale))


@triton.jit
def _head_post_one(
    src, dst, CS, SN, W, B, eps, r, scale,
    DH: tl.constexpr, ROT: tl.constexpr, R1: tl.constexpr, NORM: tl.constexpr,
    VEC: tl.constexpr, BIAS: tl.constexpr,
):  # fmt: skip
    inv = 1.0
    if NORM:
        # head_post's sum of squares in 16 lanes, then its AVX-512 path's
        # _mm512_reduce_add_ps, or its scalar path's sumsq (lanes in turn)
        ln = tl.arange(0, 16)
        acc = tl.zeros((16,), tl.float32)
        for j in range(0, DH, 16):
            v = _head_in(src, j + ln, B, W, 1.0, False, VEC, BIAS)
            acc += v * v
        if VEC:
            inv = _inv_rms(_reduce_add16(acc), eps, DH)
        else:
            inv = _inv_rms(_lanes_sum(acc), eps, DH)
    if ROT > 0:
        HR: tl.constexpr = ROT // 2
        _rope_part(src, dst, CS, SN, W, B, inv, r, scale, HR, 0, R1, NORM, VEC, BIAS)
        if R1 < HR:
            _rope_part(
                src, dst, CS, SN, W, B, inv, r, scale, HR, R1, HR - R1, NORM, VEC,
                BIAS,
            )  # fmt: skip
    if ROT < DH:
        i = ROT + tl.arange(0, DH - ROT)
        v = _head_in(src, i, B, W, inv, NORM, VEC, BIAS)
        tl.store(dst + i, _f2bf(v * scale))


@triton.jit
def _o_tile(
    O, h0, nh, D,
    DH: tl.constexpr, M: tl.constexpr, TQ: tl.constexpr, K: tl.constexpr,
    TM: tl.constexpr, TK: tl.constexpr,
):  # fmt: skip
    # o [nh][M/tq] tiles [dh/8][tq/8][8][8] -> heads [h0, h0 + nh) of A
    r = tl.program_id(0)
    j = tl.arange(0, DH)
    i = r % TQ
    # row i's 8-column pieces, each 8 contiguous values (hostops.c memcpys
    # 16 bytes at a time)
    jb = tl.arange(0, DH // 8)[:, None]
    jc = tl.arange(0, 8)[None, :]
    for h in range(nh):
        src = (
            O
            + h * M * DH
            + r // TQ * TQ * DH
            + (jb * (TQ >> 3) + (i >> 3)) * 64
            + (i & 7) * 8
            + jc
        )
        v = tl.reshape(tl.load(src), (DH,))
        tl.store(D + _tile_off(r, (h0 + h) * DH + j, K // TK, TM, TK), v)


@triton.jit
def _bf16_to_f32(S, ld, D, N: tl.constexpr, CH: tl.constexpr):
    r = tl.program_id(0)
    for j in range(0, N, CH):
        c = j + tl.arange(0, CH)
        tl.store(D + r * N + c, _bf2f(tl.load(S + r * ld + c, mask=c < N)), mask=c < N)


@triton.jit
def _rms(X, W, eps, Y, N: tl.constexpr):
    r = tl.program_id(0)
    ln = tl.arange(0, 16)
    inv = _inv_rms(_sumsq(X + r * N, N), eps, N)
    for j in range(0, N, 16):
        tl.store(
            Y + r * N + j + ln, tl.load(X + r * N + j + ln) * inv * tl.load(W + j + ln)
        )


@triton.jit
def _round_bf16(X, n, BN: tl.constexpr):
    i = tl.program_id(0) * BN + tl.arange(0, BN)
    x = tl.load(X + i, mask=i < n)
    tl.store(X + i, _bf2f(_f2bf(x)), mask=i < n)


# ---- launchers (hostops.py's interface) ------------------------------------

_tiles = {}


def _bf16_tiles(dst, tm, tk):
    """hostops._bf16_tiles: one zeroed bf16 tile buffer per A shape, reused
    by every call in the process (so two prefills do not run at once)."""
    key = (dst.shape[0], dst.shape[1], tm, tk)
    if key not in _tiles:
        _tiles[key] = np.zeros(key, np.uint16)
    return _tiles[key]


def _f32(a):
    return np.ascontiguousarray(a, np.float32)


def tile_a(x, dst, tm, tk):
    """x [t, K] float32 -> dst, the GEMM's A (bfp16 tiles)."""
    x = _f32(x)
    t, k = x.shape
    assert k % tk == 0, k
    a = _bf16_tiles(dst, tm, tk)
    if t:
        launch(_tile_a, (t,), Ptr(x), Ptr(a), N=k, TM=tm, TK=tk)
    tiles_bfp(a, t, dst)


def rms_tile(x, w, eps, dst, tm, tk):
    """dst (A) = bf16(rms(x) * w); x [t, n] float32."""
    x = _f32(x)
    t, n = x.shape
    a = _bf16_tiles(dst, tm, tk)
    if t:
        launch(_rms_tile, (t,), Ptr(x), Ptr(_f32(w)), eps, Ptr(a), N=n, TM=tm, TK=tk)
    tiles_bfp(a, t, dst)


def add_rms_tile(x, c, t, post, eps, w, dst, tm, tk, scale=1.0):
    """x[:t] += post ? rms(c) * post : c (c bf16 [R, ld]), in place; then dst
    (A) = bf16(rms(x) * w) if w is given. hostops' add_rms_tile at scale 1."""
    assert scale == 1.0
    assert x.dtype == np.float32 and x.flags.c_contiguous
    n = x.shape[1]
    a = None if dst is None else _bf16_tiles(dst, tm, tk)
    if t:
        launch(_add_rms_tile, (t,), Ptr(x), Ptr(c.view(np.uint16)), c.shape[1],
            Ptr(_f32(post) if post is not None else x),
            Ptr(_f32(w) if w is not None else x), eps, Ptr(a if a is not None else x),
            N=n, TM=tm, TK=tk, HAS_W=w is not None,
            HAS_POST=post is not None)  # fmt: skip
    if a is not None:
        tiles_bfp(a, t, dst)


def glu_tile(g, u, t, n, dst, tm, tk):
    """dst (A of K = n) = bf16(g[:t, :n] * u[:t, :n]); g, u bf16 [R, ld]."""
    a = _bf16_tiles(dst, tm, tk)
    if t:
        launch(_glu_tile, (t,), Ptr(g.view(np.uint16)), g.shape[1], Ptr(u.view(np.uint16)), u.shape[1],
            Ptr(a), N=n, TM=tm, TK=tk)  # fmt: skip
    tiles_bfp(a, t, dst)


def head_post(src, t, col0, nh, dh, bias, norm, eps, rope, scale, dst, hs, rs):
    """hostops.head_post: heads [col0, col0 + nh * dh) of src bf16 [R, ld],
    + bias[col0 + h dh + i] if given (Qwen2.5's q / k / v bias, over all of
    q | k | v), each RMS-normed by `norm` (per head, Qwen3's q / k norm) if
    given, rotary (rope = (cos, sin, rot) or None), * scale, into bf16
    dst[h * hs + r * rs + i]."""
    cs, sn, rot = rope or (None, None, 0)
    if rot:
        cs, sn = _f32(cs), _f32(sn)
    # rope's half in power-of-two pieces (Phi-4's partial rotary: 48 = 32 + 16)
    hr = rot // 2
    r1 = 1 << (hr.bit_length() - 1) if hr else 0
    if hr and (hr - r1) & (hr - r1 - 1):
        raise ValueError(f"rotary half {hr} is not two powers of two")
    w = _f32(norm) if norm is not None else None
    bi = _f32(bias) if bias is not None else None
    # hostops.c's AVX-512 head_post, when built so and the shape takes it
    vec = AVX512 and dh % 16 == 0 and dh <= 512 and hr % 16 == 0
    if t:
        launch(_head_post, (t,), Ptr(src.view(np.uint16)), src.shape[1], col0, nh,
            Ptr(cs if rot else src), Ptr(sn if rot else src),
            Ptr(w if w is not None else src), Ptr(bi if bi is not None else src),
            float(eps), scale, Ptr(dst.view(np.uint16)), hs, rs, DH=dh, ROT=rot,
            R1=r1, NORM=w is not None, VEC=vec, BIAS=bi is not None)  # fmt: skip


def o_tile(o, t, h0, k, dst, tm, tk, tq):
    """Heads of o bf16 [nh, M, dh], in tiles of tq rows as the attention
    cores write them, into heads [h0, h0 + nh) of dst (A, K = k)."""
    nh, m, dh = o.shape
    a = _bf16_tiles(dst, tm, tk)
    if t:
        launch(
            _o_tile,
            (t,),
            Ptr(o.view(np.uint16)),
            h0,
            nh,
            Ptr(a),
            DH=dh,
            M=m,
            TQ=tq,
            K=k,
            TM=tm,
            TK=tk,
        )
    tiles_bfp(a, t, dst, h0 * dh, (h0 + nh) * dh)


def bf16_to_f32(src, rows, n):
    """src [R, ld] bf16 (C order) -> new float32 [rows, n]."""
    out = np.empty((rows, n), np.float32)
    if rows:
        launch(
            _bf16_to_f32,
            (rows,),
            Ptr(src.view(np.uint16)),
            src.shape[1],
            Ptr(out),
            N=n,
            CH=1024,
        )
    return out


def rms(x, w, eps):
    """x / sqrt(mean(x^2) + eps) * w per row, float32."""
    x = _f32(x)
    n = x.shape[-1]
    y = np.empty_like(x)
    launch(_rms, (x.size // n,), Ptr(x), Ptr(_f32(w)), eps, Ptr(y), N=n)
    return y


def round_bf16(x):
    """x float32 (C order), rounded to bf16 in place; returns x."""
    assert x.dtype == np.float32 and x.flags.c_contiguous
    if x.size:
        launch(_round_bf16, (-(-x.size // 4096),), Ptr(x), x.size, BN=4096)
    return x


# ---- a MoE layer's experts (hostops.c's *_n jobs) ---------------------------


@triton.jit
def _vexp(x):
    """hostops.c vexp: e^x by Cody-Waite reduction and a degree-6 Taylor
    polynomial, its f32 constants as the C source rounds them."""
    x = tl.where(x < -87.0, -87.0, tl.where(x > 88.0, 88.0, x))
    n = _rint(x * 1.4426950216293335)
    r = x - n * 0.693145751953125
    r = r - n * 1.428606765330187e-06
    p = 0.0013888889225199819 * r + 0.008333333767950535
    p = p * r + 0.0416666679084301
    p = p * r + 0.1666666716337204
    p = p * r + 0.5
    p = p * r + 1.0
    p = p * r + 1.0
    return p * ((n.to(tl.int32) + 127) << 23).to(tl.float32, bitcast=True)


@triton.jit
def _job_item(IJ, IRS, DOFF, DR, DK, KS: tl.constexpr, TM: tl.constexpr, TK: tl.constexpr):  # fmt: skip
    """Program p's job, its rows (8 from rb * 8) and the byte offsets of their
    groups' records in the job's K step s (tiles_bfp's layout)."""
    p = tl.program_id(0)
    j = tl.load(IJ + p)
    rs = tl.load(IRS + p)
    rb, s = rs // KS, rs % KS
    ty, b = rb // (TM // 8), rb % (TM // 8)
    tile = 72 * (TM // 8) * (TK // 8)
    off = (
        tl.load(DOFF + j)
        + (ty * tl.load(DR + j) + s * tl.load(DK + j)) * tile
        + 72 * (b % 2)
        + 144 * (b // 2) * (TK // 8)
        + 9 * tl.arange(0, 8)
    )
    return j, rb * 8 + tl.arange(0, 8), s, off


@triton.jit
def _tile_a_rows_n(X, ldx, ROWS, R0, T, IJ, IRS, D, DOFF, DR, DK, KS: tl.constexpr, TM: tl.constexpr, TK: tl.constexpr):  # fmt: skip
    # one program: 8 rows of a job by one K step (hostops.c tile_a_rows_rs)
    j, r, s, off = _job_item(IJ, IRS, DOFF, DR, DK, KS, TM, TK)
    live = (r < tl.load(T + j))[None, :]
    xr = tl.load(ROWS + tl.load(R0 + j) + r, mask=r < tl.load(T + j), other=0)
    c = tl.arange(0, 8)[:, None]
    for kb in range(TK // 8):
        v = tl.load(X + xr[None, :] * ldx + s * TK + kb * 8 + c, mask=live, other=0.0)
        bits = tl.where(live, _f2bf(v).to(tl.int32), 0)
        _store_bfp(D, off + 144 * kb, bits, None)


@triton.jit
def _glu_tile_a_n(C, COFF, ldc, T, IJ, IRS, D, DOFF, DR, DK, KS: tl.constexpr, TM: tl.constexpr, TK: tl.constexpr):  # fmt: skip
    # one program: 8 rows of a job by one K step (hostops.c glu_tile_a_rs):
    # bf16(u * SiLU(g)), u and g in turns of TK columns of the job's rows
    j, r, s, off = _job_item(IJ, IRS, DOFF, DR, DK, KS, TM, TK)
    live = (r < tl.load(T + j))[None, :]
    rr = tl.where(r < tl.load(T + j), r, 0)
    cj = (C + tl.load(COFF + j)).to(tl.pointer_type(tl.uint16))
    i = tl.arange(0, 8)[:, None]
    for kb in range(TK // 8):
        up = cj + rr[None, :] * ldc + 2 * s * TK + kb * 8 + i
        gv = _bf2f(tl.load(up + TK))
        sg = tl.div_rn(1.0, 1.0 + _vexp(-gv))
        y = _bf2f(tl.load(up)) * gv * sg
        bits = tl.where(live, _f2bf(y).to(tl.int32), 0)
        _store_bfp(D, off + 144 * kb, bits, None)


@triton.jit
def _scatter_add_rows_n(O, ldo, Y, B, ROW, E0, EY, EW, N: tl.constexpr, CH: tl.constexpr):  # fmt: skip
    # one program: an output row, its entries (y row, weight) in job order:
    # o += w (y + b), each sum in the order of hostops.c's jobs in turn
    p = tl.program_id(0)
    row = tl.load(ROW + p)
    e0 = tl.load(E0 + p)
    e1 = tl.load(E0 + p + 1)
    for j0 in range(0, N, CH):
        col = j0 + tl.arange(0, CH)
        m = col < N
        o = tl.load(O + row * ldo + col, mask=m)
        b = tl.load(B + col, mask=m)
        for e in range(e0, e1):
            yp = (Y + tl.load(EY + e)).to(tl.pointer_type(tl.uint16))
            o = o + tl.load(EW + e) * (_bf2f(tl.load(yp + col, mask=m)) + b)
        tl.store(O + row * ldo + col, o, mask=m)


def _bytes_at(arrs):
    """A uint8 pointer at the lowest of arrs' addresses, and each one's byte
    offset from it: buffers of several jobs as one pointer argument."""
    adr = np.asarray([a.ctypes.data for a in arrs], np.int64)
    base = Ptr(np.empty(0, np.uint8))
    base.p = int(adr.min())
    return base, adr - adr.min()


def _jobs_dst(dsts):
    """bfp16 A views' pointer, byte offsets and tile strides (tiles_bfp)."""
    for d in dsts:
        assert d.ndim == 3 and d.strides[2] == 1, d.strides
    base, off = _bytes_at(dsts)
    dr = np.asarray([d.strides[0] // d.shape[2] for d in dsts], np.int64)
    dk = np.asarray([d.strides[1] // d.shape[2] for d in dsts], np.int64)
    return base, off, dr, dk


def _items(t, ks):
    """Every job's items (8 rows by one K step): their job and index."""
    nit = (np.asarray(t, np.int64) + 7) // 8 * ks
    ij = np.repeat(np.arange(len(nit), dtype=np.int32), nit)
    start = np.concatenate([[0], np.cumsum(nit)[:-1]])
    irs = (np.arange(int(nit.sum())) - np.repeat(start, nit)).astype(np.int32)
    return ij, irs


def tile_a_rows_n(x, jobs, tm, tk):
    """hostops.tile_a_rows_n: x[rows] into dst, the GEMM's A, for each (rows,
    dst) of jobs; x float32 [*, K] (C order), dst bfp16 A views."""
    if not jobs:
        return
    x = _f32(x)
    rows = [np.asarray(r, np.int64) for r, _ in jobs]
    t = np.asarray([len(r) for r in rows], np.int32)
    r0 = np.concatenate([[0], np.cumsum(t[:-1], dtype=np.int64)])
    allr = np.ascontiguousarray(np.concatenate(rows), np.int64)
    d, doff, dr, dk = _jobs_dst([d for _, d in jobs])
    ks = x.shape[1] // tk
    ij, irs = _items(t, ks)
    if ij.size:
        launch(_tile_a_rows_n, (ij.size,), Ptr(x), x.shape[1], Ptr(allr), Ptr(r0),
            Ptr(t), Ptr(ij), Ptr(irs), d, Ptr(doff), Ptr(dr), Ptr(dk), KS=ks, TM=tm,
            TK=tk)  # fmt: skip


def glu_tile_a_n(jobs, n, tm, tk):
    """hostops.glu_tile_a_n: bf16(u * SiLU(g)) of c's first t rows into dst,
    the GEMM's A (K = n), for each (c, t, dst) of jobs; c bf16 [*, ldc] (rows
    C order, the same ldc) holds u and g in turns of tk columns."""
    if not jobs:
        return
    ldc = jobs[0][0].shape[1]
    assert all(c.shape[1] == ldc and c.strides[1] == 2 for c, _, _ in jobs)
    assert all(c.strides[0] == 2 * ldc for c, _, _ in jobs)
    cb, coff = _bytes_at([c for c, _, _ in jobs])
    t = np.asarray([t for _, t, _ in jobs], np.int32)
    d, doff, dr, dk = _jobs_dst([d for _, _, d in jobs])
    ks = n // tk
    ij, irs = _items(t, ks)
    if ij.size:
        launch(_glu_tile_a_n, (ij.size,), cb, Ptr(coff), ldc, Ptr(t), Ptr(ij),
            Ptr(irs), d, Ptr(doff), Ptr(dr), Ptr(dk), KS=ks, TM=tm, TK=tk)  # fmt: skip


def scatter_add_rows_n(out, jobs, b, n):
    """hostops.scatter_add_rows_n: out[rows[i]] += w[i] (y[i] + b) for each
    (y, rows, w) of jobs in turn; out float32 [*, ldo] (C order), y bf16 [t,
    ldy] (rows C order). A job's rows are distinct; jobs may share rows, whose
    sums then go in job order."""
    if not jobs:
        return
    assert out.dtype == np.float32 and out.flags.c_contiguous
    assert all(y.strides[1] == 2 for y, _, _ in jobs)
    yb, yoff = _bytes_at([y for y, _, _ in jobs])
    rows = np.concatenate([np.asarray(r, np.int64) for _, r, _ in jobs])
    ey = np.concatenate(
        [o + np.arange(len(r), dtype=np.int64) * y.strides[0]
         for o, (y, r, _) in zip(yoff, jobs)]
    )  # fmt: skip
    ew = np.concatenate([np.asarray(w, np.float32) for _, _, w in jobs])
    # the entries by output row, each row's in job order
    o = np.argsort(rows, kind="stable")
    urow, start = np.unique(rows[o], return_index=True)
    e0 = np.append(start, rows.size).astype(np.int64)
    if urow.size:
        launch(_scatter_add_rows_n, (urow.size,), Ptr(out), out.shape[1], yb,
            Ptr(_f32(b)), Ptr(urow), Ptr(e0), Ptr(np.ascontiguousarray(ey[o])),
            Ptr(np.ascontiguousarray(ew[o])), N=n, CH=min(512, triton.next_power_of_2(n)))  # fmt: skip


def q4k_as_q4(blocks):
    """Q4_K blocks [rows / 32, K / 256, 4736] as the bundle stores them -> the
    int4 GEMM's (q, scale, mn) of `packing.pack_q4`: nibbles q [rows, K] and,
    per row and 32 columns, w = scale q + mn. A block is 32 rows x 256
    columns: its 6-bit scales then mins [8 groups][32 rows] (bytes), the
    nibbles (column c's byte c 16 + row / 2, the low nibble the even row),
    then d and dmin [32 rows] (bf16). scale and mn are d (dmin) times the
    group's scale (min), rounded once to bf16, as mlir-air's Q4_K prefill
    packets hold them (hostops.c q4k_prefill); their dequantization is then
    the int4 packets'."""
    import numpy as np
    from ml_dtypes import bfloat16

    b = np.ascontiguousarray(blocks, np.uint8)
    nbr, ncb, bb = b.shape
    assert bb == 4736, b.shape
    qb = b[..., 512:4608].reshape(nbr, ncb, 256, 16)
    # [rows block, column block, column, row]
    q = np.stack([qb & 15, qb >> 4], axis=-1).reshape(nbr, ncb, 256, 32)
    q = q.transpose(0, 3, 1, 2).reshape(nbr * 32, ncb * 256)
    d = b[..., 4608:4736].copy().view(np.uint16)
    df = (d[..., :32].astype(np.uint32) << 16).view(np.float32)
    mf = (d[..., 32:].astype(np.uint32) << 16).view(np.float32)
    sb = b[..., :256].reshape(nbr, ncb, 8, 32).astype(np.float32)
    mb = b[..., 256:512].reshape(nbr, ncb, 8, 32).astype(np.float32)
    # [rows block, column block, group, row] -> [rows, K / 32]
    sc = (sb * df[:, :, None, :]).astype(bfloat16).astype(np.float32)
    mn = (mb * mf[:, :, None, :]).astype(bfloat16).astype(np.float32)
    sc = sc.transpose(0, 3, 1, 2).reshape(nbr * 32, ncb * 8)
    mn = mn.transpose(0, 3, 1, 2).reshape(nbr * 32, ncb * 8)
    return q.astype(np.uint8), sc, mn


@triton.jit
def _q4k_packets(S, ROWB, nrb, D, nt, KS: tl.constexpr, KV: tl.constexpr, NCB: tl.constexpr):  # fmt: skip
    # one program: packet (matrix m, row tile, K step ks) of 64 rows by 128
    # columns from the Q4_K blocks of its two 32-row blocks (byte offsets in
    # ROWB, -1 for padding rows); K steps from KV on are padding
    p = tl.program_id(0)
    m = p // (nt * KS)
    ti = p % (nt * KS) // KS
    ks = p % KS
    out = D + p.to(tl.int64) * 5120
    cb = ks // 2
    # nibbles: byte o holds q[n, k] (low) and q[n, k + 1], n = nb 8 + nn,
    # k = kb 8 + 2 kp (pack_q4's [nb][kb][nn][kk / 2])
    o = tl.arange(0, 4096)
    n = o // 512 * 8 + o // 4 % 8
    k = (ks % 2) * 128 + o // 32 % 16 * 8 + o % 4 * 2
    rb = tl.load(ROWB + m * nrb + ti * 2 + n // 32)
    live = (rb >= 0) & (ks < KV)
    src = S + rb + cb * 4736 + 512 + k * 16 + n % 32 // 2
    sh = n % 2 * 4
    q0 = (tl.load(src, mask=live, other=0).to(tl.int32) >> sh) & 15
    q1 = (tl.load(src + 16, mask=live, other=0).to(tl.int32) >> sh) & 15
    tl.store(out + o, (q0 | (q1 << 4)).to(tl.uint8))
    # scales then mins [4 groups of 32 columns][64 rows]: bf16(byte d)
    i = tl.arange(0, 256)
    c = i % 64
    rb = tl.load(ROWB + m * nrb + ti * 2 + c // 32)
    live = (rb >= 0) & (ks < KV)
    blk = S + rb + cb * 4736
    gi = (ks % 2) * 4 + i // 64
    sb = tl.load(blk + gi * 32 + c % 32, mask=live, other=0).to(tl.float32)
    mb = tl.load(blk + 256 + gi * 32 + c % 32, mask=live, other=0).to(tl.float32)
    d = _bf2f(
        tl.load(
            (blk + 4608).to(tl.pointer_type(tl.uint16)) + c % 32, mask=live, other=0
        )
    )
    dm = _bf2f(
        tl.load(
            (blk + 4672).to(tl.pointer_type(tl.uint16)) + c % 32, mask=live, other=0
        )
    )
    o16 = (out + 4096).to(tl.pointer_type(tl.uint16))
    tl.store(o16 + i, tl.where(live, _f2bf(sb * d), 0))
    tl.store(o16 + 256 + i, tl.where(live, _f2bf(mb * dm), 0))


def q4k_packets(blocks, rows, k, out):
    """Q4_K matrices as the int4 GEMM's packets (`packing.pack_q4` of
    `q4k_as_q4`'s q, scale, mn), straight from the bundle's blocks: blocks, a
    list of Q4_K arrays [row blocks, K / 256, 4736] (C order); rows int64 [m,
    npd / 32, 2], per 32 output rows of each of m matrices (array, row block)
    of blocks, or (-1, -1) for zero (padding) rows; out uint8 [m, npd / 64,
    KS, 5120], K steps past k zero."""
    blocks = [np.ascontiguousarray(b, np.uint8) for b in blocks]
    ncb = k // 256
    assert all(b.shape[1:] == (ncb, 4736) for b in blocks), [b.shape for b in blocks]
    m, nrb, _ = rows.shape
    ks = out.shape[2]
    assert out.shape == (m, nrb // 2, ks, 5120) and out.flags.c_contiguous
    base, off = _bytes_at(blocks)
    rb = np.where(
        rows[..., 0] >= 0,
        off[rows[..., 0]] + rows[..., 1].astype(np.int64) * (ncb * 4736),
        -1,
    ).astype(np.int64)
    launch(_q4k_packets, (out.size // 5120,), base, Ptr(np.ascontiguousarray(rb)),
        nrb, Ptr(out), nrb // 2, KS=ks, KV=k // 128, NCB=ncb)  # fmt: skip
    return out
