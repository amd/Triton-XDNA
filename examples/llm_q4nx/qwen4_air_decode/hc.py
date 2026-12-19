# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The Qwen4 decode's HC core (mlir-air's qwen4 kernels/hcore.cc, op for
op): the four residual streams res [HC][D] (float32) stay in its L1 for a
wave, and it runs the hyper-connection steps around the sublayers:

  xn_s  = res_s / sqrt(mean(res_s^2) + eps) * norm_s       (hc_norm)
  gate  = up . silu(down . xn / HC)   the GEMV array; hc_down_acc between
  x     = (1 / HC) sum_s xn_s * gate_s                     (hc_mix; the array
          gives sigmoid(gate))
  inj_s = 2 sigmoid(inject_s . xn / HC)                     (hc_inject)
  res_s += inj_s * out                                      (hc_combine)

Products are f32m.mac16's bf16 limbs and the sigmoids f32m.sigmoid_native,
as hcore.cc's, so that every elementwise result is the C++ kernel's bit for
bit (the cores' MACs do not round each add to nearest: the same operations
in the same order are what match). hcore.cc's sums run in 16 lanes, lane l
taking elements l, l + 16, ...; here a 32-lane loop stepping by 16 keeps
that order in lanes 0-15 (lanes 16-31 are discarded), and the 16 lanes are
then added in halves as aie::reduce_add does. Records are float32 [REC].

st float32 [16]: [0, 4) 1 / rms of each stream, [4, 8) the inject sums,
then the combine weights.
"""

import triton
import triton.language as tl

from .f32m import bfr, mac16, sigmoid_f32_at, sigmoid_native_at

D_ = tl.constexpr(2048)
HC_ = tl.constexpr(4)
COLS_ = tl.constexpr(128)  # columns of a mix round
EPS_ = tl.constexpr(1e-6)


@triton.jit
def rsqrt_f32(m):
    """f32_math.h rsqrt_f32 of a positive float32 scalar: the vector unit's
    1 / sqrt estimate, then two Newton steps y (1.5 - 0.5 m y^2) in the
    C++'s order, here in scalar float32 (the C++'s multiplies are the
    vector unit's emulated ones, which round differently in the last bit:
    this is native-transcendental code, held to the agreed per-layer cos)."""
    y = tl.math.rsqrt(m)
    for _ in tl.static_range(2):
        t = (y * y) * m
        y = y * (1.5 - t * 0.5)
    return y


@triton.jit
def _half_add(sq, W: tl.constexpr):
    """sq[i] += sq[W + i], i < W, as a 16-lane vector add."""
    h = tl.arange(0, 16)
    for i in tl.static_range(W):
        tl.store(sq + 16 + i, tl.load(sq + W + i))
    tl.store(sq + h, tl.load(sq + h) + tl.load(sq + 16 + h))


@triton.jit
def red16(sq):
    """aie::reduce_add of sq[0:16] (float32): lanes i and i + 8 added, then
    i and i + 4, i + 2, i + 1, each level a vector add as the C++'s (its
    adds do not round as scalar float adds do in every case); the upper
    half of each level moved down through sq[16:32] by scalar copies (a
    vector read 8 floats in is unaligned). sq: 32 floats, overwritten."""
    _half_add(sq, 8)
    _half_add(sq, 4)
    _half_add(sq, 2)
    _half_add(sq, 1)
    return tl.load(sq)


@triton.jit
def dot16(a, b, sq, n, one):
    """hcore.cc's sum of a[i] b[i] over n float32 (a 16-lane mac16 chain,
    then reduce_add); sq 32 floats of scratch. a and b are read 16 past n."""
    k = tl.arange(0, 32)
    tl.store(sq + k, tl.zeros([32], tl.float32))
    for c in range(n // 16):
        tl.store(
            sq + k,
            mac16(
                tl.load(sq + k), tl.load(a + c * 16 + k), tl.load(b + c * 16 + k), one
            ),
        )
    return red16(sq)


@triton.jit(noinline=True)
def dot16_at(a, ao, b, bo, sq, n, k1):
    """sq[0] = dot16(a + ao, b + bo, ...) over n, out of line (its code once
    in the core's program memory); k1 the run-time 1 `one` is made from. (A
    call takes buffers and ints: a pointer into a buffer does not pass.)"""
    one = tl.full([32], k1, tl.int32).to(tl.bfloat16).to(tl.float32)
    dot16(a + ao, b + bo, sq, n, one)


@triton.jit(noinline=True)
def rsqrt_at(p):
    """p[0] = rsqrt_f32(p[0]), out of line."""
    tl.store(p, rsqrt_f32(tl.load(p)))


@triton.jit
def _rsqrt(sq, m):
    """rsqrt_f32(m) through rsqrt_at on sq[0]."""
    tl.store(sq, m)
    rsqrt_at(sq)
    return tl.load(sq)


@triton.jit
def hc_load(res, rec, s):
    """res_s = rec[0:D]: a stream of the wave's input."""
    k = tl.arange(0, 32)
    for c in range(D_ // 32):
        tl.store(res + s * D_ + c * 32 + k, tl.load(rec + c * 32 + k))


@triton.jit
def hc_norm(xn2, res, rec, st, sq, s, one, k1):
    """xn2[D (s % 2) ..] = bf16(res_s / rms(res_s) * rec[0:D]); st[s] =
    1 / rms(res_s): two streams to a buffer, the GEMV array's input."""
    k = tl.arange(0, 32)
    r = res + s * D_
    dot16_at(res, s * D_, res, s * D_, sq, D_, k1)
    inv = _rsqrt(sq, tl.load(sq) * (1.0 / D_) + EPS_)
    tl.store(st + s, inv)
    iv = tl.full([32], inv, tl.float32)
    xn = xn2 + (s % 2) * D_
    z = tl.zeros([32], tl.float32)
    for c in range(D_ // 32):
        o = c * 32 + k
        v = mac16(z, mac16(z, tl.load(r + o), iv, one), tl.load(rec + o), one)
        tl.store(xn + o, v.to(tl.bfloat16))


@triton.jit
def hc_down_acc(o, u, lo, s, sq, one, k1):
    """Part s of the down projection, the array's round [128 rows of stream
    2 s | the same rows of stream 2 s + 1 | the next 128 rows of each]: lo
    (float32 [256]) sums every row's partials over both parts; after the
    second, o = bf16(silu(lo)), the up projection's input."""
    k = tl.arange(0, 32)
    for i in range(256 // 32):
        g = i // 4
        j = (i % 4) * 32
        v = tl.load(u + 256 * g + j + k).to(tl.float32) + tl.load(
            u + 256 * g + 128 + j + k
        ).to(tl.float32)
        # run-time branches as 0/1-trip loops: an if does not lower here
        for _ in range(tl.where(s == 0, 1, 0)):
            tl.store(lo + i * 32 + k, v)
        for _ in range(tl.where(s > 0, 1, 0)):
            tl.store(lo + i * 32 + k, v + tl.load(lo + i * 32 + k))
    z = tl.zeros([32], tl.float32)
    for _ in range(tl.where(s == HC_ // 2 - 1, 1, 0)):
        for i in range(256 // 32):
            x = tl.load(lo + i * 32 + k)
            tl.store(sq + k, bfr(x))
            sigmoid_native_at(sq, k1)
            tl.store(o + i * 32 + k, mac16(z, x, tl.load(sq + k), one).to(tl.bfloat16))


@triton.jit
def hc_mix(xo, g, res, rec, st, sq, r, one, MIX_PER_REC: tl.constexpr):
    """Round r of the mix: g the sigmoid of the gates of columns 128 r .. of
    each stream [HC][128]; rec the norm weights of MIX_PER_REC rounds, round
    r's [HC][128] at (r % MIX_PER_REC) HC 128: xo's columns 128 r ... The
    streams in a rolled loop (program memory), the sum in sq (32 floats)."""
    k = tl.arange(0, 32)
    nw = rec + (r % MIX_PER_REC) * HC_ * COLS_
    z = tl.zeros([32], tl.float32)
    q = tl.full([32], 1.0 / HC_, tl.float32)
    for i in range(COLS_ // 32):
        tl.store(sq + k, z)
        for s in range(HC_):
            xn = mac16(
                z,
                tl.load(res + s * D_ + COLS_ * r + i * 32 + k),
                tl.full([32], tl.load(st + s), tl.float32),
                one,
            )
            xn = mac16(z, xn, tl.load(nw + s * COLS_ + i * 32 + k), one)
            tl.store(
                sq + k,
                mac16(
                    tl.load(sq + k),
                    xn,
                    tl.load(g + s * COLS_ + i * 32 + k).to(tl.float32),
                    one,
                ),
            )
        tl.store(
            xo + COLS_ * r + i * 32 + k,
            mac16(z, tl.load(sq + k), q, one).to(tl.bfloat16),
        )


@triton.jit
def hc_inject(res, rec, st, sq, sc, j, one, k1):
    """Inject record j = s HC + k of a mixer: rec[0:D] = inject[k, stream s]
    norm_s / HC, so st[4 + k] += st[s] (res_s . rec) = inject_k . xn / HC;
    after the last, st[4 .. 8) = 2 sigmoid_f32(that), the combine weights
    (sc, k1: sigmoid_f32_at's)."""
    s = j // HC_
    kk = j % HC_
    dot16_at(res, s * D_, rec, k1 - 1, sq, D_, k1)  # (a run-time 0: one copy)
    d = tl.load(st + s) * tl.load(sq)
    prev = tl.load(st + 4 + kk)
    tl.store(st + 4 + kk, tl.where(s > 0, prev + d, d))
    for _ in range(tl.where(j == HC_ * HC_ - 1, 1, 0)):
        k = tl.arange(0, 32)
        tl.store(sq + k, tl.load(st + k))
        sigmoid_f32_at(sq, sc, k1)
        v = tl.load(sq + k)
        tl.store(sq + k, v + v)
        for q in range(HC_):
            tl.store(st + 4 + q, tl.load(sq + 4 + q))


@triton.jit
def hc_combine(res, o, st, r, n, one):
    """res_s[n r .. n r + n) += st[4 + s] o[0:n] (bf16), every stream, as
    f32_math fma16."""
    k = tl.arange(0, 32)
    for s in range(HC_):
        w = tl.full([32], tl.load(st + 4 + s), tl.float32)
        p = res + s * D_ + r * n
        for i in range(n // 32):
            tl.store(
                p + i * 32 + k,
                mac16(
                    tl.load(p + i * 32 + k),
                    tl.load(o + i * 32 + k).to(tl.float32),
                    w,
                    one,
                ),
            )


@triton.jit
def hc_combine_experts(res, u, st, rg, one):
    """Row group rg % 16 of the routed experts' down projections, one expert
    a column (128 rows each, their routing weights applied): res_s[128 (rg %
    16) ..] += st[4 + s] sum_e u[128 e ..] (the sum in expert order), every
    stream, as fma16."""
    k = tl.arange(0, 32)
    rg = rg % (D_ // 128)
    for i in range(128 // 32):
        y = tl.load(u + i * 32 + k).to(tl.float32)
        for e in tl.static_range(1, HC_):
            y = y + tl.load(u + e * 128 + i * 32 + k).to(tl.float32)
        for s in range(HC_):
            p = res + s * D_ + 128 * rg + i * 32 + k
            tl.store(
                p,
                mac16(
                    tl.load(p), y, tl.full([32], tl.load(st + 4 + s), tl.float32), one
                ),
            )


@triton.jit
def hc_sgate(o, rec, sq, fs, one):
    """The shared expert's gate logit: o[0] = bf16(x . w), x = o (the mixed
    x, bf16 [D]), w = rec[0:D] (float32), a 16-lane mac16 chain as
    hcore.cc's (dot16's order); a chunk's upper half moved down through fs
    (64 floats of scratch: x's halves are 32 bytes, an unaligned read)."""
    k = tl.arange(0, 32)
    tl.store(sq + k, tl.zeros([32], tl.float32))
    for c in range(D_ // 32):
        tl.store(fs + k, tl.load(o + c * 32 + k).to(tl.float32))
        for half in range(2):
            a = bfr(tl.load(fs + half * 16 + k))
            tl.store(
                sq + k,
                mac16(tl.load(sq + k), a, tl.load(rec + c * 32 + half * 16 + k), one),
            )
    tl.store(o, red16(sq).to(tl.bfloat16))


PCH_ = tl.constexpr(8)  # a stream's PLE chunks
PC_ = tl.constexpr(256)  # a chunk's columns
# _key(1e-6), _key(-1e-6): float32 1e-6 and -1e-6 as ordered ints
KEY_EPS, KEY_MEPS = tl.constexpr(897988541), tl.constexpr(-897988542)


@triton.jit
def _key(x):
    """An int32 ordered as the float32 scalar x (a scalar float compare
    fails the core's schedule)."""
    b = x.to(tl.int32, bitcast=True)
    return tl.where(b < 0, b ^ 2147483647, b)


@triton.jit
def _neg(x):
    """-x of a float32 scalar, on its sign bit."""
    return (x.to(tl.int32, bitcast=True) ^ -2147483648).to(tl.float32, bitcast=True)


@triton.jit
def ple_gate(res, rec, st, sq, sc, s, one, k1):
    """hcore.cc ple_gate, stream s: rec = [a_s (D) | mean(value^2)]; sc =
    a_s . res_s / rms(res_s); st[8 + s] = sigmoid(sign(sc) sqrt(max(|sc|,
    1e-6))), st[12 + s] = st[8 + s] / sqrt(st[8 + s]^2 mean(value^2) + eps).
    The sigmoid f32m.sigmoid_f32_at's on 16 lanes of sq (32 floats; sc,
    k1 its)."""
    r = res + s * D_
    dot16_at(res, s * D_, res, s * D_, sq, D_, k1)
    rr = tl.load(sq)
    dot16_at(res, s * D_, rec, k1 - 1, sq, D_, k1)  # (a run-time 0: one copy)
    ar = tl.load(sq)
    c = ar * _rsqrt(sq, rr * (1.0 / D_) + EPS_)
    # (the compares on _key: KEY_EPS = _key(1e-6), KEY_MEPS = _key(-1e-6);
    # -0.0's key is -1, so c < 0 is a key below -1)
    kc = _key(c)
    m = tl.where(kc > KEY_EPS, c, tl.where(kc < KEY_MEPS, _neg(c), 1e-6))
    mag = m * _rsqrt(sq, m)
    z = tl.where(kc > 0, mag, tl.where(kc < -1, _neg(mag), 0.0))
    k = tl.arange(0, 32)
    tl.store(sq + k, tl.full([32], z, tl.float32))
    sigmoid_f32_at(sq, sc, k1)
    g = tl.load(sq)
    tl.store(st + 8 + s, g)
    tl.store(st + 12 + s, g * _rsqrt(sq, g * g * tl.load(rec + D_) + EPS_))


@triton.jit
def _sigmoid_fine(a, sq, one, z16, k1):
    """hcore.cc sigmoid_fine: sigmoid of a's bf16 part h corrected by the
    rest l = a - h, s + s (1 - s) l, every product mac16's. l a float sub:
    h passes through an integer add of z16 (a run-time 0), or a - f32(h)
    folds to 0."""
    hb = a.to(tl.bfloat16).to(tl.int16, bitcast=True)
    h = (hb + z16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    tl.store(sq + tl.arange(0, 32), h)
    sigmoid_native_at(sq, k1)
    s = tl.load(sq + tl.arange(0, 32))
    z = tl.zeros([32], tl.float32)
    return mac16(s, mac16(z, s, 1.0 - s, one), a - h, one)


@triton.jit
def ple_conv(res, rec, st, sq, c, one, k1):
    """hcore.cc ple_conv, chunk c (stream c / PCH, columns PC (c % PCH) ..):
    rec = [value, nc_s, the conv taps w0 .. w3, n_s at P - 9, P - 6, P - 3]
    there, [9][PC]; res_s += value g_s + silu(acc), acc = w3 n + w0 h9 + w1
    h6 + w2 h3, n = value st[12 + s] nc_s."""
    s = c // PCH_
    r = res + s * D_ + PC_ * (c % PCH_)
    k = tl.arange(0, 32)
    gs = tl.full([32], tl.load(st + 8 + s), tl.float32)
    ns = tl.full([32], tl.load(st + 12 + s), tl.float32)
    z = tl.zeros([32], tl.float32)
    z16 = tl.full([32], k1 - 1, tl.int16)
    for i in range(PC_ // 32):
        o = i * 32 + k
        v = tl.load(rec + o)
        n = mac16(z, mac16(z, v, ns, one), tl.load(rec + PC_ + o), one)
        acc = mac16(z, tl.load(rec + 5 * PC_ + o), n, one)
        # (static: a vector carried by a run-time loop becomes a buffer
        # outside L1)
        for t in tl.static_range(3):
            acc = mac16(
                acc,
                tl.load(rec + (2 + t) * PC_ + o),
                tl.load(rec + (6 + t) * PC_ + o),
                one,
            )
        tl.store(
            r + o,
            tl.load(r + o)
            + mac16(
                mac16(z, v, gs, one), acc, _sigmoid_fine(acc, sq, one, z16, k1), one
            ),
        )


@triton.jit
def ple_step(res, rec, st, sq, sc, i, one, k1):
    """hcore.cc ple_step, PLE record i of a layer: the gates (i < HC), then
    the chunks; a record whose last word is 0 (not the n-gram layer's) adds
    nothing and is skipped. (0/1 loops: a run-time if does not lower here.)"""
    on = tl.where(_key(tl.load(rec + 2560 - 1)) != 0, 1, 0)
    for _ in range(on * tl.where(i < HC_, 1, 0)):
        ple_gate(res, rec, st, sq, sc, i, one, k1)
    for _ in range(on * tl.where(i < HC_, 0, 1)):
        ple_conv(res, rec, st, sq, i - HC_, one, k1)
