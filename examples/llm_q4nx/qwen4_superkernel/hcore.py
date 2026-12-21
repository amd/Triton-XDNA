# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The HC core of the Qwen4-35B-A3B decode wave as Triton functions on one
core's L1 buffers, a port of mlir-air's `kernels/hcore.cc`.

The four residual streams `res` [HC][D] (float32) stay in the core's L1 for a
wave; every hyper-connection step runs around the layers' sublayers, as
FastFlowLM computes them:

    xn_s  = res_s / sqrt(mean(res_s^2) + eps) * norm_s          (hc_norm)
    gate  = up . silu(down . xn / HC)   the GEMV array, with hc_down_acc
            summing a row's two partials and taking the SiLU
    x     = (1 / HC) sum_s xn_s * sigmoid(gate_s)               (hc_mix)
    inj_s = 2 sigmoid(inject_s . xn / HC)                       (hc_inject)
    res_s += inj_s * out                        (hc_combine / _experts)

Host records are float32 [REC] and keep `hc_host.py`'s layout exactly, so the
host packing of mlir-air's decode can be reused unchanged.

Written for AIE2P through Triton, which forces three things on every line:

* there is no float32 vector multiply on the core, so a float32 product goes
  through bf16 hi/lo limbs (`_limbs`, as `f32_math.h`'s `mac16` does:
  ah bh + ah bl + al bh, relative error ~1e-5).  Only products of values that
  are already bf16 are written as a plain multiply, since the backend matches
  `extf(bf16) * extf(bf16)` to the native bf16 multiply.
* the core has 16 KB of program memory and must hold every kernel below at
  once, so each loop the C marks `AIE_LOOP_NO_UNROLL` takes a run-time trip
  count here (`k`, an int the host sets to 1): a constant one is unrolled.
  Nothing vector-valued is carried across such a loop; the accumulators live
  in L1 buffers (`sq`, `lo`).
* constants are taken from a run-time value where the compiler would
  otherwise fold a rounding away (`ones`, and the `zf` of `hc_load`).

`st` is float32 [32] (16 used, as the C's): [0, 4) 1 / rms of each stream,
[4, 8) the inject sums and then the combine weights, [8, 12) the PLE gates,
[12, 16) the PLE norm scales.  Lanes [16, 32) are padding, read whole by the
float32 sigmoid; zero them once before the wave (`hc_st_zero`).

Program memory (the core ELF's .text, of the tile's 16384 bytes):

    hc_load, norm, down_acc, mix, inject, sgate, combine, combine_experts
                                                      12368 (75.5 %)
    hc_load, ple_gate, ple_conv, ple_step              10992 (67.1 %)
    both                                       overflows by 3984

Triton inlines every call, so the C's `noinline` sharing of `sigmoid_f32` and
`rsqrt_f32` across kernels is not available: the n-gram block needs its own
copy of everything the mixer's kernels already hold.  Putting the n-gram
block on a second core, or a single on-core "sigmoid step" both paths feed,
is what the integration has to decide.
"""

import triton
import triton.language as tl

from fp_superkernel.gemm import L2E_HI, L2E_LO, exp2_fit
from hy_superkernel.moe import _sigmoid
from hy_superkernel.q4k import _limbs, ones

D = 2048
HC = 4
HC_RANK = 256  # the mixers' rank, hc_down_acc's rows
COLS = 128  # a mix round's columns of each stream
ROUNDS = D // COLS  # 16
MIX_PER_REC = 4  # mix rounds' norm columns a record (hc_host)
REC = 2560  # a host record's floats (hc_host.REC)
N_INJ = HC * HC
SL = 128  # a routed-expert row group
PC = 256  # a PLE chunk's columns
PCH = D // PC
N_PLE = HC + HC * PCH  # PLE records: the gates, then the chunks
EPS = 1e-6
V = 32  # lanes a step

D_ = tl.constexpr(D)
HC_ = tl.constexpr(HC)
COLS_ = tl.constexpr(COLS)
RANK_ = tl.constexpr(HC_RANK)
MPR_ = tl.constexpr(MIX_PER_REC)
SL_ = tl.constexpr(SL)
EPS_ = tl.constexpr(EPS)
V_ = tl.constexpr(V)
NINJ_ = tl.constexpr(N_INJ)
PC_ = tl.constexpr(PC)
PCH_ = tl.constexpr(PCH)
REC_ = tl.constexpr(REC)


# ---------------------------------------------------------------- helpers


@triton.jit
def _rolled(n: tl.constexpr, k):
    """`n` as a value known only at run time (k is 1): the loop it bounds is
    kept rolled, as the C's AIE_LOOP_NO_UNROLL does."""
    return tl.where(k > 0, n, 0)


@triton.jit
def _slimbs(a, N: tl.constexpr):
    """A scalar float32 as two bf16 broadcasts (as f32) whose sum is it to 16
    significant bits.  Taken on the scalar unit: a vector round of a
    broadcast would fold away."""
    h = a.to(tl.bfloat16)
    lo = (a - h.to(tl.float32)).to(tl.bfloat16)
    return (
        tl.full([N], h, tl.bfloat16).to(tl.float32),
        tl.full([N], lo, tl.bfloat16).to(tl.float32),
    )


@triton.jit
def _mac16(acc, a, b, one):
    """acc + a b of float32 vectors, f32_math.h's mac16: each operand split
    into bf16 hi + lo, hi hi + hi lo + lo hi in float32."""
    ah, al = _limbs(a, one)
    bh, bl = _limbs(b, one)
    return ((acc + ah * bh) + ah * bl) + al * bh


@triton.jit
def _fmul16(a, b, one):
    """a b of float32 vectors (f32_math.h's fmul16)."""
    ah, al = _limbs(a, one)
    bh, bl = _limbs(b, one)
    return ((ah * bh) + ah * bl) + al * bh


@triton.jit
def _rsqrt(m):
    """1 / sqrt(m), m > 0, on the scalar unit: the bit-level guess and two
    Newton steps (as gemma4_superkernel.kernels.rms_norm takes it)."""
    x2 = m * 0.5
    # not >> 1: mlir-aie makes a scalar shift a rounding SRS
    i = 0x5F3759DF - m.to(tl.int32, bitcast=True) // 2
    r = i.to(tl.float32, bitcast=True)
    r = r * (1.5 - x2 * r * r)
    r = r * (1.5 - x2 * r * r)
    return r


@triton.jit
def _sigmoid_bf(g):
    """sigmoid of bf16 `g`, as bf16: f32_math.h's sigmoid_native accuracy,
    written as the fused prefill's SiLU drain writes it (fp_superkernel.gemm
    `_silu`), sigmoid(-a) = exp(-a) sigmoid(a) where 1 - sigmoid would
    cancel."""
    bf = tl.bfloat16
    a_ = tl.abs(g)
    tv = tl.extra.cuda.libdevice.tanh((a_ * 0.5).to(tl.float32)).to(bf)
    sp = (tv + 1.0) * 0.5
    a32 = a_.to(tl.float32)
    e = exp2_fit(tl.fma(a32, L2E_LO, a32 * L2E_HI))
    return tl.where(g < tl.zeros_like(g), e * sp, sp)


@triton.jit
def _hsum(sq):
    """The 32 float32 lanes at sq added up.  The cores reduce 16 lanes at a
    time: a vector.reduction of 32 f32 does not legalize."""
    k = tl.arange(0, 16)
    return tl.sum(tl.load(sq + k) + tl.load(sq + 16 + k))


@triton.jit
def hc_st_zero(st):
    """st [32] float32 cleared, before a wave's first mixer."""
    r = tl.arange(0, V_)
    tl.store(st + r, tl.zeros([V_], tl.float32))


# ---------------------------------------------------------------- kernels


@triton.jit
def hc_load(res, rec, s, k):
    """res_s = rec[0:D]: the wave's input stream s."""
    r = tl.arange(0, V_)
    # a run-time zero added: a plain copy loop becomes a call to memcpy,
    # a byte loop on the cores
    zf = tl.full([V_], tl.where(k > 0, 0.0, 1.0), tl.float32)
    rp = res + s * D_
    for c in range(_rolled(D_ // V_, k)):
        o = c * V_ + r
        tl.store(rp + o, tl.load(rec + o) + zf)


@triton.jit
def hc_norm(xn2, res, rec, st, sq, s, k):
    """xn[D (s % 2) ..] = bf16(res_s / rms(res_s) * rec[0:D]); st[s] = 1 /
    rms(res_s).  Two streams to a buffer, the GEMV array's input; sq is 32
    float32 of scratch."""
    one = ones(k, V_)
    r = tl.arange(0, V_)
    n = _rolled(D_ // V_, k)
    rp = res + s * D_
    tl.store(sq + r, tl.zeros([V_], tl.float32))
    for c in range(n):
        v = tl.load(rp + c * V_ + r)
        hi, lo = _limbs(v, one)
        a = tl.load(sq + r)
        a = ((a + hi * hi) + hi * lo) + lo * hi
        tl.store(sq + r, a)
    ms = _hsum(sq) * (1.0 / D_) + EPS_
    inv = _rsqrt(ms)
    tl.store(st + s, inv)
    ih, il = _slimbs(inv, V_)
    xn = xn2 + (s % 2) * D_
    for c in range(n):
        o = c * V_ + r
        vh, vl = _limbs(tl.load(rp + o), one)
        t = ((vh * ih) + vh * il) + vl * ih
        th, tlo = _limbs(t, one)
        wh, wl = _limbs(tl.load(rec + o), one)
        tl.store(xn + o, (((th * wh) + th * wl) + tlo * wh).to(tl.bfloat16))


@triton.jit
def hc_down_acc(o, u, lo, s, k):
    """Part s of the down projection, the GEMV array's round: u is [128 rows
    of stream 2 s | the same rows of stream 2 s + 1 | the next 128 rows of
    each] (hc_host.mixer_units).  lo (float32 [256]) sums every row's
    partials over both parts, and after the second o = bf16(silu(lo)), the up
    projection's input."""
    one = ones(k, V_)
    r = tl.arange(0, V_)
    n = _rolled(RANK_ // V_, k)
    # the first part starts the sums (the C's `if (s)` on the accumulate)
    for _ in range(tl.where(s > 0, 0, 1)):
        for c in range(n):
            tl.store(lo + c * V_ + r, tl.zeros([V_], tl.float32))
    for c in range(n):
        # row 32 c of 256 = group c // 4, its column 32 (c % 4)
        g = (c // 4) * 2 * SL_ + (c % 4) * V_
        v = tl.load(u + g + r).to(tl.float32) + tl.load(u + g + SL_ + r).to(tl.float32)
        p = lo + c * V_ + r
        tl.store(p, tl.load(p) + v)
    for _ in range(tl.where(s == HC_ // 2 - 1, 1, 0)):
        for c in range(n):
            x = tl.load(lo + c * V_ + r)
            sg = _sigmoid_bf(x.to(tl.bfloat16)).to(tl.float32)
            xh, xl = _limbs(x, one)
            tl.store(o + c * V_ + r, (xl * sg + xh * sg).to(tl.bfloat16))


@triton.jit
def hc_mix(xo, g, res, rec, st, sq, rnd, k):
    """Round `rnd` of the mix: g is the GEMV array's sigmoid(gate) of columns
    128 rnd .. of each stream, [HC][128]; rec the norm weights of MIX_PER_REC
    rounds, this round's [HC][128] at (rnd % MIX_PER_REC) HC 128.  xo's
    columns 128 rnd .. are written, xn recomputed in float32 from res.  sq is
    32 float32 of scratch: the four streams' sum stays there, so that the
    stream loop is one copy of the code and not four."""
    one = ones(k, V_)
    r = tl.arange(0, V_)
    nw = rec + (rnd % MPR_) * (HC_ * COLS_)
    rp = res + COLS_ * rnd
    # 1 / HC: an exact power of two, so a bf16 multiply of each limb is exact
    q = tl.full([V_], 1.0 / HC_, tl.bfloat16).to(tl.float32)
    for c in range(_rolled(COLS_ // V_, k)):
        o = c * V_ + r
        tl.store(sq + r, tl.zeros([V_], tl.float32))
        for s in range(_rolled(HC_, k)):
            sh, sl = _slimbs(tl.load(st + s), V_)
            vh, vl = _limbs(tl.load(rp + s * D_ + o), one)
            t = ((vh * sh) + vh * sl) + vl * sh
            th, tlo = _limbs(t, one)
            wh, wl = _limbs(tl.load(nw + s * COLS_ + o), one)
            xn = ((th * wh) + th * wl) + tlo * wh
            # sigmoid(gate) is already bf16: its low limb is zero
            gv = tl.load(g + s * COLS_ + o).to(tl.float32)
            xh, xl = _limbs(xn, one)
            tl.store(sq + r, (tl.load(sq + r) + xl * gv) + xh * gv)
        xh, xl = _limbs(tl.load(sq + r), one)
        tl.store(xo + COLS_ * rnd + o, (xh * q + xl * q).to(tl.bfloat16))


@triton.jit
def hc_inject(res, rec, st, sq, ts, j, k, n7):
    """Inject record j = s HC + target of a mixer, taken after x is sent (the
    array runs the sublayer meanwhile): rec[0:D] = inject[target, stream s] *
    norm_s / HC, so st[4 + target] += st[s] (res_s . rec) = inject . xn / HC;
    after the last, the combine weights 2 sigmoid(that).  sq and ts are 32
    float32 of scratch, n7 the run-time 7 of `_sigmoid`."""
    one = ones(k, V_)
    r = tl.arange(0, V_)
    s = j // HC_
    tgt = j % HC_
    rp = res + s * D_
    tl.store(sq + r, tl.zeros([V_], tl.float32))
    for c in range(_rolled(D_ // V_, k)):
        o = c * V_ + r
        tl.store(
            sq + r, _mac16(tl.load(sq + r), tl.load(rp + o), tl.load(rec + o), one)
        )
    d = tl.load(st + s) * _hsum(sq)
    prev = tl.load(st + HC_ + tgt)
    tl.store(st + HC_ + tgt, tl.where(s > 0, prev + d, d))
    for _ in range(tl.where(j == NINJ_ - 1, 1, 0)):
        # lanes 4 .. 7 of 2 sigmoid(st); the vector's other lanes unused
        v = _sigmoid(tl.load(st + r), ts, n7)
        tl.store(ts + r, v + v)
        for q in range(_rolled(HC_, k)):
            tl.store(st + HC_ + q, tl.load(ts + HC_ + q))


@triton.jit
def hc_sgate(o, rec, sq, k):
    """The shared expert's gate logit: o[0] = bf16(x . w), x = o (the mixed x,
    bf16 [D]), w = rec[0:D] (float32).  The GLU core takes o[0], in the buffer
    the HC core sends everything in."""
    one = ones(k, V_)
    r = tl.arange(0, V_)
    tl.store(sq + r, tl.zeros([V_], tl.float32))
    for c in range(_rolled(D_ // V_, k)):
        ov = tl.load(o + c * V_ + r).to(tl.float32)
        bh, bl = _limbs(tl.load(rec + c * V_ + r), one)
        a = tl.load(sq + r)
        tl.store(sq + r, (a + ov * bh) + ov * bl)
    tl.store(o, _hsum(sq).to(tl.bfloat16))


@triton.jit
def hc_combine(res, o, st, rnd, k, N: tl.constexpr):
    """res_s[N rnd .. N rnd + N) += st[4 + s] o[0:N], every stream: round
    `rnd` of N outputs (the whole output at rnd = 0, N = D)."""
    r = tl.arange(0, V_)
    n = _rolled(N // V_, k)
    off = rnd * N
    for s in range(_rolled(HC_, k)):
        wh, wl = _slimbs(tl.load(st + HC_ + s), V_)
        rp = res + s * D_ + off
        for c in range(n):
            o32 = c * V_ + r
            ov = tl.load(o + o32).to(tl.float32)
            a = tl.load(rp + o32)
            tl.store(rp + o32, (a + ov * wh) + ov * wl)


@triton.jit
def hc_combine_experts(res, u, st, rg, k):
    """Row group rg % 16 of the routed experts' down projections (rg counts on
    through the turns), one expert a column (128 rows each), their routing
    weights already applied: res_s[128 (rg % 16) ..] += st[4 + s] sum_e
    u[128 e ..], every stream."""
    one = ones(k, V_)
    r = tl.arange(0, V_)
    row = (rg % (D_ // SL_)) * SL_
    for c in range(_rolled(SL_ // V_, k)):
        o = c * V_ + r
        y = tl.load(u + o).to(tl.float32)
        for e in tl.static_range(1, HC_):
            y += tl.load(u + e * SL_ + o).to(tl.float32)
        yh, yl = _limbs(y, one)
        for s in range(_rolled(HC_, k)):
            wh, wl = _slimbs(tl.load(st + HC_ + s), V_)
            p = res + s * D_ + row + o
            a = tl.load(p)
            tl.store(p, ((a + yh * wh) + yh * wl) + yl * wh)


# ---------------------------------------------- the n-gram (PLE) block


@triton.jit
def _sigmoid_fine(a, one):
    """sigmoid of a float32 vector at sigmoid_native's accuracy: that of a's
    bf16 part h, corrected to first order by the rest l = a - h,
    s + s (1 - s) l (dropping l would err by (1 - s) |a| 2^-9 relative)."""
    hb = a.to(tl.bfloat16)
    hi = hb.to(tl.float32)
    lo = a - hi * one
    s = _sigmoid_bf(hb).to(tl.float32)
    oh, ol = _limbs(one - s, one)
    return s + _fmul16(s * oh + s * ol, lo, one)


@triton.jit
def ple_gate(res, rec, st, sq, ts, s, k, n7):
    """The PLE gate of stream s: rec = [a_s (D) | mean(value^2)], a_s =
    rms(key_s) nk_s nq_s / sqrt(D) (the host's, from the token's n-gram
    rows), so that sc = a_s . res_s / rms(res_s); st[8 + s] =
    sigmoid(sign(sc) sqrt(max(|sc|, 1e-6))), st[12 + s] = st[8 + s] /
    sqrt(st[8 + s]^2 mean(value^2) + eps).  sq is 64 float32 of scratch (two
    accumulators), ts 32."""
    one = ones(k, V_)
    r = tl.arange(0, V_)
    rp = res + s * D_
    tl.store(sq + r, tl.zeros([V_], tl.float32))
    tl.store(sq + V_ + r, tl.zeros([V_], tl.float32))
    for c in range(_rolled(D_ // V_, k)):
        o = c * V_ + r
        vh, vl = _limbs(tl.load(rp + o), one)
        a = tl.load(sq + r)
        tl.store(sq + r, ((a + vh * vh) + vh * vl) + vl * vh)
        bh, bl = _limbs(tl.load(rec + o), one)
        b = tl.load(sq + V_ + r)
        tl.store(sq + V_ + r, ((b + vh * bh) + vh * bl) + vl * bh)
    sc = _hsum(sq + V_) * _rsqrt(_hsum(sq) * (1.0 / D_) + EPS_)
    # |sc| and its sign on the bits: a scalar float compare does not lower
    # here (`arith.cmpf` on a scalar fails the vector cast).  Positive
    # floats order as their bits, so the clamp to 1e-6 is an integer max;
    # sc = 0 gives +1e-3 where the C gives 0, which no residual reaches.
    b = sc.to(tl.int32, bitcast=True)
    m = tl.maximum(b & 0x7FFFFFFF, 0x358637BD).to(tl.float32, bitcast=True)
    mag = m * _rsqrt(m)  # sqrt(m)
    z = tl.where(b < 0, 0.0 - mag, mag)
    tl.store(ts + r, _sigmoid(tl.full([V_], z, tl.float32), ts, n7))
    g = tl.load(ts)
    tl.store(st + 2 * HC_ + s, g)
    tl.store(st + 3 * HC_ + s, g * _rsqrt(g * g * tl.load(rec + D_) + EPS_))


@triton.jit
def ple_conv(res, rec, st, sq, c, k):
    """PLE chunk c (stream c / PCH, columns PC (c % PCH) ..): rec = [value,
    nc_s, the conv taps w0 .. w3, n_s at P - 9, P - 6, P - 3] there, [9][PC];
    res_s += value g_s + silu(acc), acc = w3 n + w0 h9 + w1 h6 + w2 h3,
    n = value st[12 + s] nc_s."""
    one = ones(k, V_)
    r = tl.arange(0, V_)
    s = c // PCH_
    rp = res + s * D_ + PC_ * (c % PCH_)
    gh, gl = _slimbs(tl.load(st + 2 * HC_ + s), V_)
    nh, nl = _slimbs(tl.load(st + 3 * HC_ + s), V_)
    for i in range(_rolled(PC_ // V_, k)):
        o = i * V_ + r
        vh, vl = _limbs(tl.load(rec + o), one)
        t = ((vh * nh) + vh * nl) + vl * nh  # value * st[12 + s]
        n = _fmul16(t, tl.load(rec + PC_ + o), one)  # * nc_s
        # the three history taps, acc in sq between them: the loop is one
        # copy of the code, and a vector a run-time loop carries would fail
        # the schedule
        tl.store(sq + r, _fmul16(tl.load(rec + 5 * PC_ + o), n, one))
        for j in range(_rolled(3, k)):
            tl.store(
                sq + r,
                _mac16(
                    tl.load(sq + r),
                    tl.load(rec + (2 + j) * PC_ + o),
                    tl.load(rec + (6 + j) * PC_ + o),
                    one,
                ),
            )
        acc = tl.load(sq + r)
        vg = ((vh * gh) + vh * gl) + vl * gh  # value * g_s
        p = rp + o
        tl.store(p, tl.load(p) + (vg + _fmul16(acc, _sigmoid_fine(acc, one), one)))


@triton.jit
def ple_step(res, rec, st, sq, ts, i, k, n7):
    """PLE record i of a layer: the gates (i < HC), then the chunks.  Its
    last word is 1 on the n-gram layer; elsewhere the record is zeros, which
    add nothing, and the step returns at once.  The flag is read as an int:
    a float compare as a loop's bound fails the schedule."""
    on = tl.where(tl.load(rec + REC_ - 1).to(tl.int32, bitcast=True) != 0, 1, 0)
    for _ in range(tl.where(i < HC_, on, 0)):
        ple_gate(res, rec, st, sq, ts, i, k, n7)
    for _ in range(tl.where(i < HC_, 0, on)):
        ple_conv(res, rec, st, sq, i - HC_, k)
