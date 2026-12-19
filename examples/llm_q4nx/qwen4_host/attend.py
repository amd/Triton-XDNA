# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A decode attention layer's host side (mlir-air qwen4_35b_a3b_q4nx/kernels/
attn_host.c attend_layer, as its Q4Decoder.attend calls it while the layers'
dispatch runs) as Triton CPU kernels, bit for bit the C's (built -O3
-march=native -ffp-contract=off: no contraction but its explicit fmadds):

  q, k   each head's x / rms(x) * w, then rope on the first ROPE_DIM dims, in
         double (norm_rope_head; libm pow, cos, sin: scalar here, the vector
         ones are not glibc's), as float32
  caches the token's key (bf16, to nearest even) and value at row L - 1; the
         raw indexer key into the unfinished pool, a full pool's mean normed
         and roped into the pools
  select past the dense range (more than topk pools): the indexer's query
         heads normed and roped, each pool's score (16-lane fmadds, AVX-512's
         reduce, relu, sum over heads, scale), the topk pools (idx_select1)
  attend attn_decode: the keys in blocks of AK split into `shares` runs (one
         a thread there), each run's running max / sum / output (glibc
         expf, sums in order, fma chains), merged in run order
  out    bf16 (to nearest even)

Run inside `driver_scope("cpu")`; launches pass enable_fp_fusion=False."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from .hc import expf, expf_table

NQ, NKV, DH, AK = 16, 2, 256, 64
AG = NQ // NKV
ROPE_DIM = 64
I_NH, I_DH, I_POOL = 4, 128, 4
DQ, DK = NQ * DH, NKV * DH
DH_, AK_, AG_, NKV_ = (
    tl.constexpr(DH),
    tl.constexpr(AK),
    tl.constexpr(AG),
    tl.constexpr(NKV),
)
NQ_, DQ_, DK_, I_DH_ = (
    tl.constexpr(NQ),
    tl.constexpr(DQ),
    tl.constexpr(DK),
    tl.constexpr(I_DH),
)
ROPE_DIM_ = tl.constexpr(ROPE_DIM)


@triton.jit
def _ld(xh, j, BITS: tl.constexpr):
    """x[j] as float64: x float64, or with BITS bf16 bits (int16)."""
    if BITS:
        return (
            ((tl.load(xh + j).to(tl.int32) & 65535) << 16)
            .to(tl.float32, bitcast=True)
            .to(tl.float64)
        )
    else:
        return tl.load(xh + j)


@triton.jit
def _nr(xh, w, yh, mh, pos, k, DHN: tl.constexpr, BITS: tl.constexpr):
    """One head: yh = rope(x / rms(x) * w) at pos (y float32), as attn_host.c
    norm_rope_head; x at xh as _ld reads it; k float64 [eps, theta] (a float
    argument would be a float32); mh (DHN float64) scratch."""
    eps = tl.load(k)
    theta = tl.load(k + 1)
    i = tl.arange(0, DHN)
    ss = tl.full([], 0.0, tl.float64)
    for j in range(DHN):
        v = _ld(xh, j, BITS)
        ss += v * v
    r = 1.0 / tl.sqrt(ss / DHN + eps)
    tl.store(mh + i, _ld(xh, i, BITS) * r * tl.load(w + i).to(tl.float64))
    pd = pos.to(tl.float64)
    for j in range(ROPE_DIM_ // 2):
        f = pd * libdevice.pow(theta, -(2.0 * j.to(tl.float64)) / ROPE_DIM_)
        c = tl.math.cos(f).to(tl.float32).to(tl.float64)
        s = tl.math.sin(f).to(tl.float32).to(tl.float64)
        a = tl.load(mh + j)
        b = tl.load(mh + j + ROPE_DIM_ // 2)
        tl.store(yh + j, (a * c - b * s).to(tl.float32))
        tl.store(yh + j + ROPE_DIM_ // 2, (b * c + a * s).to(tl.float32))
    tail = i >= ROPE_DIM_
    tl.store(yh + i, tl.load(mh + i).to(tl.float32), mask=tail)


@triton.jit
def _bf16_bits(v):
    """float32 -> bf16 bits (int16), to nearest even (attn_host.c f2bf)."""
    u = v.to(tl.uint32, bitcast=True)
    return (
        ((u + 32767 + ((u >> 16) & 1)) >> 16).to(tl.uint16).to(tl.int16, bitcast=True)
    )


@triton.jit(do_not_specialize=["pos"])
def _norm_rope(x, w, y, m, pos, k, DHN: tl.constexpr):
    """Head pid of x float64 [heads, DHN] (_nr) into y."""
    h = tl.program_id(0)
    _nr(x + h * DHN, w, y + h * DHN, m + h * DHN, pos, k, DHN, False)


@triton.jit(do_not_specialize=["pos", "npend", "rnd"])
def _qk(att, qn, kn, q, kf, m, kc, vc, pend, ixo, rnd, pos, npend, k):
    """The token's q and k (the first NQ + NKV programs), as attend_layer
    takes them from the NPU's projections att (bf16 bits [DQ + 2 DK]): each
    head normed and roped (_nr) into q (float32 [NQ, DH]) or kf, a k head
    also into the key cache's row pos as bf16 bits; the last program copies
    the value into the value cache's row and the indexer's raw key (the
    second round of ixo, from rnd) into the unfinished pool's row npend
    (float32)."""
    h = tl.program_id(0)
    d = tl.arange(0, DH_)
    if h < NQ_:
        _nr(att + h * DH_, qn, q + h * DH_, m + h * DH_, pos, k, DH_, True)
    elif h < NQ_ + NKV_:
        kh = h - NQ_
        _nr(att + DQ_ + kh * DH_, kn, kf + kh * DH_, m + h * DH_, pos, k, DH_, True)
        tl.store(
            kc + pos.to(tl.int64) * DK_ + kh * DH_ + d,
            _bf16_bits(tl.load(kf + kh * DH_ + d)),
        )
    else:
        e = tl.arange(0, DK_)
        tl.store(vc + pos.to(tl.int64) * DK_ + e, tl.load(att + DQ_ + DK_ + e))
        c = tl.arange(0, I_DH_)
        rk = ((tl.load(ixo + rnd + c).to(tl.int32) & 65535) << 16).to(
            tl.float32, bitcast=True
        )
        tl.store(pend + npend * I_DH_ + c, rk)


def norm_rope(x, w, pos, eps, theta):
    """x float64 [heads, dh], w float32 [dh] -> float32 [heads, dh]."""
    heads, dh = x.shape
    y = torch.empty(heads, dh, dtype=torch.float32)
    m = torch.empty(heads, dh, dtype=torch.float64)
    k = torch.tensor([eps, theta], dtype=torch.float64)
    _norm_rope[(heads,)](x.contiguous(), w, y, m, pos, k, dh, enable_fp_fusion=False)
    return y


@triton.jit
def _pool_scores(iq, pools, score, scale, I_NH_: tl.constexpr, I_DH_: tl.constexpr):
    """Pool pid's score: sum over heads of relu(iq_h . pool), the dot as 16
    lanes of fmadds reduced as AVX-512's reduce_add, times scale."""
    b = tl.program_id(0)
    k = tl.arange(0, 16)
    s = 0.0
    for h in range(I_NH_):
        acc = tl.zeros([16], tl.float32)
        for i in range(0, I_DH_, 16):
            acc = tl.fma(
                tl.load(iq + h * I_DH_ + i + k), tl.load(pools + b * I_DH_ + i + k), acc
            )
        # _mm512_reduce_add_ps: halves of 8, of 4, then (0 + 2), (1 + 3), their sum
        a8 = tl.reshape(acc, [2, 8])
        t8 = tl.sum(tl.where(tl.arange(0, 2)[:, None] == 0, a8, 0.0), 0) + tl.sum(
            tl.where(tl.arange(0, 2)[:, None] == 1, a8, 0.0), 0
        )
        a4 = tl.reshape(t8, [2, 4])
        t4 = tl.sum(tl.where(tl.arange(0, 2)[:, None] == 0, a4, 0.0), 0) + tl.sum(
            tl.where(tl.arange(0, 2)[:, None] == 1, a4, 0.0), 0
        )
        a2 = tl.reshape(t4, [2, 2])
        t2 = tl.sum(tl.where(tl.arange(0, 2)[:, None] == 0, a2, 0.0), 0) + tl.sum(
            tl.where(tl.arange(0, 2)[:, None] == 1, a2, 0.0), 0
        )
        d = tl.sum(tl.where(tl.arange(0, 2) == 0, t2, 0.0)) + tl.sum(
            tl.where(tl.arange(0, 2) == 1, t2, 0.0)
        )
        s += tl.where(d > 0.0, d, 0.0)
    tl.store(score + b, s * scale)


@triton.jit(do_not_specialize=["nv"])
def _pool_keep(score, nv, keep, TOPK: tl.constexpr, B: tl.constexpr):
    """Pool pid kept: fewer than TOPK pools before it by (score desc,
    index asc), counted B at a time."""
    b = tl.program_id(0)
    sb = tl.load(score + b)
    cnt = 0
    for j0 in range(0, nv, B):
        j = j0 + tl.arange(0, B)
        live = j < nv
        sj = tl.load(score + j, mask=live, other=-float("inf"))
        cnt += tl.sum((((sj > sb) | ((sj == sb) & (j < b))) & live).to(tl.int32))
    tl.store(keep + b, (cnt < TOPK).to(tl.int32))


@triton.jit(do_not_specialize=["nv", "n_tail"])
def _pool_keys(keep, nv, n_tail, sel, POOL: tl.constexpr, TOPK: tl.constexpr):
    """The kept pools' keys ascending, then the unfinished pool's n_tail
    keys (attn_host.c idx_select for one token)."""
    m = tl.arange(0, POOL)
    p = 0
    for b in range(nv):
        k = tl.load(keep + b)
        tl.store(sel + p * POOL + m, b * POOL + m, mask=(m >= 0) & (k != 0))
        p += k
    tl.store(sel + TOPK * POOL + m, nv * POOL + m, mask=m < n_tail)


def idx_select1(score, P, pool, topk):
    """attn_host.c idx_select of one token at P (score float32 [nv]): its
    keys (int32), the topk pools of highest score (ties to the lower pool)
    ascending, then the unfinished pool's."""
    nv = score.numel()
    keep = torch.empty(nv, dtype=torch.int32)
    _pool_keep[(nv,)](score, nv, keep, topk, 1024)
    n_tail = P + 1 - nv * pool
    sel = torch.empty(topk * pool + n_tail, dtype=torch.int32)
    _pool_keys[(1,)](keep, nv, n_tail, sel, pool, topk)
    return sel


@triton.jit
def _bf(p, mask):
    """bf16 bits at p (int16) as float32."""
    return ((tl.load(p, mask=mask, other=0).to(tl.int32) & 65535) << 16).to(
        tl.float32, bitcast=True
    )


@triton.jit(do_not_specialize=["n", "shares"])
def _attn_part(
    q, kc, vc, ldk, keys, n, shares, pm, pl, po, kt, ps, T, SEL: tl.constexpr
):
    """Share pid of attn_host.c attn_decode (its thread me): blocks
    [blocks me / shares, blocks (me + 1) / shares) of the n keys (rows
    keys[j], or j), for each KV head its AG query heads at once, as the C's
    ab_begin / ab_load_bf16 / ab_scores / ab_softmax / ab_pv: the key block
    transposed into kt, every row's scores fmas over d in order, the running
    max / sum / output per row; the share's max, sum and output into pm, pl,
    po [share][head] (_attn_merge merges them). kt [DH AK], ps [AG AK] a
    share's scratch."""
    me = tl.program_id(0)
    dd = tl.arange(0, DH_)
    jj = tl.arange(0, AK_)
    rr = tl.arange(0, AG_)
    blocks = (n + AK_ - 1) // AK_
    b0 = blocks * me // shares
    b1 = blocks * (me + 1) // shares
    ktm = kt + me * (DH_ * AK_)
    pw = ps + me * (AG_ * AK_)
    for kvh in tl.static_range(NKV_):
        qr = q + (kvh * AG_ + rr) * DH_
        m = tl.full([AG_], -1e30, tl.float32)
        lsum = tl.zeros([AG_], tl.float32)
        ov = tl.zeros([AG_, DH_], tl.float32)
        for b in range(b0, b1):
            kb = b * AK_
            nk = tl.minimum(n - kb, AK_)
            live = jj < nk
            if SEL:
                rows = tl.load(keys + kb + jj, mask=live, other=0)
            else:
                rows = kb + jj
            kblk = _bf(
                kc + rows.to(tl.int64)[:, None] * ldk + kvh * DH_ + dd[None, :],
                live[:, None],
            )
            tl.store(ktm + dd[None, :] * AK_ + jj[:, None], kblk)
            acc = tl.zeros([AG_, AK_], tl.float32)
            for d in range(DH_):
                qd = tl.load(qr + d) * 0.0625
                acc = tl.fma(
                    tl.zeros([AG_, AK_], tl.float32) + qd[:, None],
                    tl.load(ktm + d * AK_ + jj)[None, :],
                    acc,
                )
            sc = tl.where(live[None, :], acc, -float("inf"))
            mx = tl.maximum(tl.max(sc, 1), m)
            alpha = expf(m - mx, T)
            p = tl.where(live[None, :], expf(acc - mx[:, None], T), 0.0)
            tl.store(pw + rr[:, None] * AK_ + jj[None, :], p)
            s = tl.zeros([AG_], tl.float32)
            for j in range(nk):
                s += tl.load(pw + rr * AK_ + j)
            lsum = lsum * alpha + s
            m = mx
            # (a row whose max held has alpha 1.0: x * 1.0 is x)
            ov = ov * alpha[:, None]
            for j in range(nk):
                if SEL:
                    r = tl.load(keys + kb + j).to(tl.int64)
                else:
                    r = (kb + j).to(tl.int64)
                vj = _bf(vc + r * ldk + kvh * DH_ + dd, dd >= 0)
                pj = tl.load(pw + rr * AK_ + j)
                ov = tl.fma(
                    tl.zeros([AG_, DH_], tl.float32) + pj[:, None], vj[None, :], ov
                )
        h = kvh * AG_ + rr
        tl.store(pm + me * 16 + h, m)
        tl.store(pl + me * 16 + h, lsum)
        tl.store(po + (me * 16 + h)[:, None] * DH_ + dd[None, :], ov)


@triton.jit(do_not_specialize=["shares"])
def _attn_merge(pm, pl, po, o, shares, T):
    """Head pid: the shares' maxima, sums and outputs merged in share order
    (attn_host.c attn_decode's end), o = their output / sum as bf16 bits
    (int16, to nearest even: attend_layer's f2bf into OB)."""
    h = tl.program_id(0)
    dd = tl.arange(0, DH_)
    mx = -1e30
    for sh in range(shares):
        v = tl.load(pm + sh * 16 + h)
        mx = tl.where(v > mx, v, mx)
    lsum = 0.0
    acc = tl.zeros([DH_], tl.float32)
    for sh in range(shares):
        a = expf(tl.load(pm + sh * 16 + h) - mx, T)
        lsum += tl.load(pl + sh * 16 + h) * a
        acc += tl.load(po + (sh * 16 + h) * DH_ + dd) * a
    inv = tl.div_rn(1.0, lsum)
    tl.store(o + h * DH_ + dd, _bf16_bits(acc * inv))


def _f(bits):
    """bf16 bits (int16 / uint16 as int16) -> float32."""
    return (bits.to(torch.int32) << 16).view(torch.float32)


class Attend:
    """One attention layer's host state and its answer for a token. The
    caches (torch, int16 bits / float32), as attend_layer takes them: kc, vc
    [rows, DK], pools [rows / I_POOL + 1, I_DH], pend [I_POOL, I_DH], npend
    [1] (int32); the norms qn, kn [DH], iqn, ikn [I_DH] (float32)."""

    def __init__(self, kc, vc, pools, pend, npend, norms, eps, theta, topk, nt):
        self.kc, self.vc, self.pools, self.pend, self.npend = kc, vc, pools, pend, npend
        self.qn, self.kn, self.iqn, self.ikn = norms
        self.eps, self.theta, self.topk, self.nt = eps, theta, topk, nt
        self.T = expf_table()
        # the shares' scratch (at most nt shares): their maxima, sums and
        # outputs per head, a key block transposed and a block's scores each
        self.pm = torch.empty(nt * 16, dtype=torch.float32)
        self.pl = torch.empty(nt * 16, dtype=torch.float32)
        self.po = torch.empty(nt * 16 * DH, dtype=torch.float32)
        self.kt = torch.empty(nt * DH * AK, dtype=torch.float32)
        self.ps = torch.empty(nt * AG * AK, dtype=torch.float32)
        # _qk's: q, k (float32), its scratch, [eps, theta] as float64
        self.q = torch.empty(NQ, DH, dtype=torch.float32)
        self.kf = torch.empty(NKV, DH, dtype=torch.float32)
        self.m = torch.empty(NQ + NKV, DH, dtype=torch.float64)
        self.k = torch.tensor([eps, theta], dtype=torch.float64)

    def warmup(self):
        """Compile every kernel __call__ launches, dense and past the dense
        range, on scratch caches (this layer's state untouched). The decode's
        cores wait a bounded time for the answer (decode.ANSWER_SAFE): a
        kernel compiled inside a dispatch outlasts it. Their run-time ints
        are not specialized, so these are all the variants."""
        rows = (self.topk + 2) * I_POOL
        for L in (I_POOL, rows):
            a = Attend(torch.zeros(rows, DK, dtype=torch.int16), torch.zeros(rows, DK, dtype=torch.int16),
                       torch.zeros(rows // I_POOL + 1, I_DH), torch.zeros(I_POOL, I_DH),
                       torch.full([1], I_POOL - 1, dtype=torch.int32), (self.qn, self.kn, self.iqn, self.ikn),
                       self.eps, self.theta, self.topk, self.nt)  # fmt: skip
            a(
                torch.zeros(DQ + 2 * DK, dtype=torch.int16),
                torch.zeros(2 * 512, dtype=torch.int16),
                L,
            )

    def __call__(self, att, ixo, L, out=None):
        """att [DQ + 2 DK], ixo [2 round] (int16 bf16 bits) for the token at
        L - 1 -> the output [DQ] as bf16 bits (int16), into out if given."""
        P = L - 1
        rnd = ixo.numel() // 2
        npend = int(self.npend[0])
        _qk[(NQ + NKV + 1,)](att, self.qn, self.kn, self.q, self.kf, self.m, self.kc, self.vc, self.pend, ixo, rnd, P,
                             npend, self.k, enable_fp_fusion=False)  # fmt: skip
        q = self.q
        npend += 1
        if npend == I_POOL:
            b = P // I_POOL
            s = torch.zeros(I_DH, dtype=torch.float64)
            for j in range(I_POOL):
                s = s + self.pend[j].to(torch.float64)
            self.pools[b] = norm_rope(
                (s / I_POOL).view(1, I_DH), self.ikn, I_POOL * b, self.eps, self.theta
            )[0]
            npend = 0
        self.npend[0] = npend
        nv = L // I_POOL
        keys, n, sel = torch.zeros(1, dtype=torch.int32), L, False
        if nv > self.topk:
            iq = norm_rope(_f(ixo[: I_NH * I_DH]).to(torch.float64).view(I_NH, I_DH), self.iqn, P, self.eps,
                           self.theta)  # fmt: skip
            score = torch.empty(nv, dtype=torch.float32)
            # 1.0f / sqrtf(I_DH), in float32
            scale = float(torch.tensor(1.0) / torch.tensor(float(I_DH)).sqrt())
            _pool_scores[(nv,)](
                iq, self.pools, score, scale, I_NH, I_DH, enable_fp_fusion=False
            )
            keys = idx_select1(score, P, I_POOL, self.topk)
            n, sel = keys.numel(), True
        blocks = (n + AK - 1) // AK
        shares = min(blocks, self.nt)
        o = torch.empty(DQ, dtype=torch.int16) if out is None else out
        _attn_part[(shares,)](q, self.kc, self.vc, DK, keys, n, shares, self.pm, self.pl, self.po, self.kt, self.ps,
                              self.T, SEL=sel, enable_fp_fusion=False)  # fmt: skip
        _attn_merge[(NQ,)](
            self.pm, self.pl, self.po, o, shares, self.T, enable_fp_fusion=False
        )
        return o
