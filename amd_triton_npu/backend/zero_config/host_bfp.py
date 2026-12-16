# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""Host-side bfp16 packing for the zero-config GEMM and attention routes, as
Triton kernels run on triton-cpu."""

import numpy as np
import triton
import triton.language as tl
from triton.backends.amd_triton_npu.driver_scope import driver_scope
from triton.backends.amd_triton_npu.fused_program import _LAUNCH_PREFIX


class Ptr:
    """A numpy array (or a view of one) as a Triton pointer argument. An
    argument that is one already (a `FusedProgram` buffer) is passed as is.
    The dtype's name is read only when asked for: a launcher that calls the
    compiled kernel directly asks only to compile."""

    __slots__ = ("p", "dt")

    def __new__(cls, a):
        return a if hasattr(a, "data_ptr") else super().__new__(cls)

    def __init__(self, a):
        if self is not a:
            self.p, self.dt = a.ctypes.data, a.dtype

    @property
    def dtype(self):
        return self.dt.name

    def data_ptr(self):
        return self.p


@triton.jit
def _tile_off(r, c, KS: tl.constexpr, TM: tl.constexpr, TK: tl.constexpr):
    return ((r // TM * KS + c // TK) * TM + r % TM) * TK + c % TK


# every launch: no mul+add fusion, and as many row threads as hostops.c
# takes by default
LAUNCH = dict(enable_fp_fusion=False, num_cpu_threads=4)

#: compiled kernels, by kernel and specialization
_compiled = {}


def _spec(v):
    """What Triton specializes an argument on: a pointer's 16-byte
    alignment; an int being 1, a multiple of 16, or past 32 bits."""
    if type(v) is Ptr:
        return (v.dt, v.p % 16 == 0)
    if isinstance(v, (int, np.integer)):
        v = int(v)
        return (v == 1, v % 16 == 0, -(2**31) <= v < 2**31)
    return type(v)


def launch(kern, grid, *args, **cx):
    """kern[grid](*args, **cx, **LAUNCH) on the host, its compiled form called
    directly: compiled once per argument specialization and constexprs,
    launched without Triton's per-call binding. Arguments are numpy arrays
    (as `Ptr`) and ints."""
    key = (kern, tuple(map(_spec, args)), *cx.items())
    hit = _compiled.get(key)
    if hit is None:
        with driver_scope("cpu"):
            ck = kern.warmup(*args, grid=grid, **cx, **LAUNCH)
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
    m8 = tl.sum((m & 0xFF).to(tl.int64) << (8 * c).to(tl.int64), 0)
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
