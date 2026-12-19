# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The decode's host steps around the NPU's layers as Triton CPU kernels, with
the arithmetic of mlir-air's (qwen4_35b_a3b_q4nx/hc_host.py and q4_host.c,
built -O3 -march=native -ffp-contract=off):

  bf16_gemv, f32_gemv   q4_host.c's: per row 16 lane sums, the lanes added in
                        order (the n-gram key / value products, the head
                        mixer's down / up products)
  Ple                   hc_host.Ple: the n-gram block's NPU records of a
                        token (records) and its history after the token's run
                        (advance)
  head_mix              hc_host.head_mix: the head mixer on the last layer's
                        streams, the LM head's input

numpy's sums are its pairwise sums (8 lanes over blocks of 128, the blocks
added as a binary tree), a mean over a non-contiguous axis a sum in order;
numpy's float32 exp is npexp.np_expf. Ple.advance's float64 exp is Triton
CPU's (numpy's float64 exp may differ in the last bit; its result is rounded
to float32 after a product). The n-gram table's rows are read as mlir-air's
(Qwen4Q4nx.ngram, file reads). Run inside `driver_scope("cpu")`."""

import os

import numpy as np
import torch
import triton
import triton.language as tl

from .npexp import np_expf

HC, D = 4, 2048
HC_, D_ = tl.constexpr(HC), tl.constexpr(D)


# ---- q4_host.c's products ------------------------------------------------------------


@triton.jit
def _lanes_in_order(acc):
    """acc[0] + acc[1] + ... + acc[15], in that order (a lane picked out by a
    sum with zeros, which is exact)."""
    j = tl.arange(0, 16)
    s = tl.sum(tl.where(j == 0, acc, 0.0))
    for i in tl.static_range(1, 16):
        s += tl.sum(tl.where(j == i, acc, 0.0))
    return s


@triton.jit
def _gemv(w, x, y, cols, RB: tl.constexpr, BF16: tl.constexpr):
    """y[r] = w[r] . x for RB rows: 16 lane sums over cols (a multiple of
    16), then the lanes in order (q4_host.c bf16_gemv / f32_gemv)."""
    j = tl.arange(0, 16)
    for k in range(RB):
        r = tl.program_id(0) * RB + k
        acc = tl.zeros([16], tl.float32)
        for c in range(0, cols, 16):
            if BF16:
                wv = (tl.load(w + r * cols + c + j).to(tl.int32) << 16).to(
                    tl.float32, bitcast=True
                )
            else:
                wv = tl.load(w + r * cols + c + j)
            acc += wv * tl.load(x + c + j)
        tl.store(y + r, _lanes_in_order(acc))


def _mv(w, x, bf16):
    rows, cols = w.shape
    assert cols % 16 == 0
    y = torch.empty(rows, dtype=torch.float32)
    rb = 16 if rows % 16 == 0 else 1
    _gemv[(rows // rb,)](w, x.contiguous(), y, cols, rb, bf16, enable_fp_fusion=False)
    return y


def bf16_gemv(w, x):
    """w [rows, cols] bf16 bits (int16) times x float32 [cols] (q4_host.c
    bf16_gemv)."""
    return _mv(w, x, True)


def f32_gemv(w, x):
    """w [rows, cols] float32 times x [cols] (q4_host.c f32_gemv)."""
    return _mv(w, x, False)


# ---- numpy's reductions --------------------------------------------------------------


@triton.jit
def _tree8(r):
    """((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7)): adjacent pairs, level
    by level (a sum of two is exact in either order)."""
    r = tl.sum(tl.reshape(r, [4, 2]), axis=1)
    r = tl.sum(tl.reshape(r, [2, 2]), axis=1)
    return tl.sum(r)


@triton.jit
def np_sum2048(p):
    """numpy's pairwise sum of p[0:2048] (float32 or float64 as p): 16 blocks
    of 128, each 8 lanes over 16 steps then _tree8, the blocks added as a
    binary tree."""
    j8 = tl.arange(0, 8)
    j16 = tl.arange(0, 16)
    leaves = tl.zeros([16], p.dtype.element_ty)
    for b in tl.static_range(16):
        r = tl.load(p + b * 128 + j8)
        for i in range(1, 16):
            r += tl.load(p + b * 128 + i * 8 + j8)
        leaves = tl.where(j16 == b, _tree8(r), leaves)
    v = tl.sum(tl.reshape(leaves, [8, 2]), axis=1)
    v = tl.sum(tl.reshape(v, [4, 2]), axis=1)
    v = tl.sum(tl.reshape(v, [2, 2]), axis=1)
    return tl.sum(v)


# ---- the head mixer (hc_host.head_mix) -----------------------------------------------


@triton.jit
def _rms_rows(a, sq, out, norm, eps, MUL: tl.constexpr):
    """out[s] = a[s] / sqrt(mean(a[s]^2) + eps) (hc_host.rms, float32), times
    norm[s] with MUL; sq: 2048 floats of scratch a row."""
    s = tl.program_id(0)
    d = tl.arange(0, D_)
    v = tl.load(a + s * D_ + d)
    tl.store(sq + s * D_ + d, v * v)
    ms = np_sum2048(sq + s * D_) / 2048.0
    o = tl.div_rn(v, tl.sqrt_rn(ms + eps))
    if MUL:
        o = o * tl.load(norm + s * D_ + d)
    tl.store(out + s * D_ + d, o)


@triton.jit
def _silu_div(v, out, n, HCD: tl.constexpr, B: tl.constexpr):
    """out = (v / HC) / (1 + np.exp(-(v / HC)))."""
    i = tl.program_id(0) * B + tl.arange(0, B)
    m = i < n
    x = tl.load(v + i, mask=m) / 4.0
    tl.store(out + i, tl.div_rn(x, 1.0 + np_expf(-x)), mask=m)


@triton.jit
def _mix_out(xn, gate, out):
    """out = mean over the streams of xn_s / (1 + np.exp(-gate_s)): numpy's
    mean over axis 0, the streams added in order, then / HC."""
    d = tl.program_id(0) * 512 + tl.arange(0, 512)
    acc = tl.div_rn(tl.load(xn + d), 1.0 + np_expf(-tl.load(gate + d)))
    for s in tl.static_range(1, HC_):
        acc += tl.div_rn(
            tl.load(xn + s * D_ + d), 1.0 + np_expf(-tl.load(gate + s * D_ + d))
        )
    tl.store(out + d, acc / 4.0)


def head_mix(norm, down, up, res, eps):
    """hc_host.head_mix: norm [HC D], down [RANK, HC D], up [HC D, RANK]
    (float32), res [HC, D] the last layer's streams -> the LM head's input
    [D] (float32)."""
    res = res.contiguous().float()
    sq = torch.empty(HC, D, dtype=torch.float32)
    xn = torch.empty(HC, D, dtype=torch.float32)
    _rms_rows[(HC,)](res, sq, xn, norm, eps, True, enable_fp_fusion=False)
    lo = f32_gemv(down, xn.reshape(-1))
    t = torch.empty_like(lo)
    _silu_div[(triton.cdiv(lo.numel(), 256),)](
        lo, t, lo.numel(), HC * D, 256, enable_fp_fusion=False
    )
    gate = f32_gemv(up, t)
    out = torch.empty(D, dtype=torch.float32)
    _mix_out[(D // 512,)](xn, gate, out, enable_fp_fusion=False)
    return out


# ---- the n-gram block (hc_host.Ple) --------------------------------------------------


@triton.jit
def _ple_a(key, sq, nk, nq, a, value, vsq, mv, eps, c64):
    """a[s] = rms(key_s) nk_s nq_s / sqrt(D) (float64: numpy divides the
    float32 product by its float64 sqrt(D)); on program 0 also mv =
    mean(value^2) in float64."""
    s = tl.program_id(0)
    d = tl.arange(0, D_)
    k = tl.load(key + s * D_ + d)
    tl.store(sq + s * D_ + d, k * k)
    ms = np_sum2048(sq + s * D_) / 2048.0
    p = (
        tl.div_rn(k, tl.sqrt_rn(ms + eps))
        * tl.load(nk + s * D_ + d)
        * tl.load(nq + s * D_ + d)
    )
    tl.store(a + s * D_ + d, p.to(tl.float64) / tl.load(c64 + 2))
    if s == 0:
        v = tl.load(value + d).to(tl.float64)
        tl.store(vsq + d, v * v)
        tl.store(mv, np_sum2048(vsq) / 2048.0)


@triton.jit
def _ple_advance(a, res, value, nc, mv, sq, n, c64):
    """Stream s's history row: sc = a_s . r / sqrt(mean(r^2) + eps) (float64,
    r = res_s), g = sigmoid(sign(sc) sqrt(max(|sc|, 1e-6))), ns = g /
    sqrt(g^2 mv + eps); n_s = float32(value ns) nc_s."""
    s = tl.program_id(0)
    d = tl.arange(0, D_)
    r = tl.load(res + s * D_ + d).to(tl.float64)
    tl.store(sq + (2 * s) * D_ + d, tl.load(a + s * D_ + d) * r)
    tl.store(sq + (2 * s + 1) * D_ + d, r * r)
    num = np_sum2048(sq + (2 * s) * D_)
    eps = tl.load(c64)
    den = tl.sqrt(np_sum2048(sq + (2 * s + 1) * D_) / 2048.0 + eps)
    sc = num / den
    m = tl.sqrt(tl.maximum(tl.abs(sc), tl.load(c64 + 1)))
    m = tl.where(sc > 0, m, tl.where(sc < 0, -m, 0.0 * m))
    g = 1.0 / (1.0 + tl.exp(-m))
    ns = g / tl.sqrt(g * g * tl.load(mv) + eps)
    v = (tl.load(value + d).to(tl.float64) * ns).to(tl.float32)
    tl.store(n + s * D_ + d, v * tl.load(nc + s * D_ + d))


def _parallel_reader(t):
    """The n-gram table t reads a token's rows (as hc_host.Ple installs
    q4_host.c pread_rows): rows mostly cold on disk, so every row's read is
    asked for first (POSIX_FADV_WILLNEED: the kernel reads them together),
    then each is read in turn. I/O only."""
    fd = os.open(t.path, os.O_RDONLY)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)

    def read(rows):
        offs = [
            int(r) * t.row_bytes + t.table_offset
            for r in np.asarray(rows, np.int64).reshape(-1)
        ]
        for o in offs:
            os.posix_fadvise(fd, o, t.row_bytes, os.POSIX_FADV_WILLNEED)
        out = np.empty((len(offs), t.row_bytes), np.uint8)
        for i, o in enumerate(offs):
            b = os.pread(fd, t.row_bytes, o)
            if len(b) != t.row_bytes:
                raise OSError(f"{t.path}: short n-gram row read")
            out[i] = np.frombuffer(b, np.uint8)
        return out

    t.read = read


class Ple:
    """hc_host.Ple for one sequence, its arithmetic in Triton CPU: key [HC D,
    PLE_DIM] and value [D, PLE_DIM] bf16 bits (int16), conv [HC D, 4], nk,
    nq, nc [HC D] float32; table: the n-gram rows' reader (Qwen4Q4nx.ngram,
    embed(tokens, start, n)); hist rows HIST of [HC D]."""

    def __init__(
        self, key, value, conv, nk, nq, nc, table, hist_rows, eps, n_ple, rec, pch
    ):
        self.key, self.value = key.contiguous(), value.contiguous()
        self.conv = conv.float().contiguous()
        self.nk, self.nq, self.nc = (t.float().contiguous() for t in (nk, nq, nc))
        self.table, self.eps = table, eps
        # the float64 constants numpy takes as doubles (a float argument
        # reaches a kernel as float32): eps, the 1e-6 floor, sqrt(D)
        self.c64 = torch.tensor([eps, 1e-6, np.sqrt(D)], dtype=torch.float64)
        self.hist_rows, self.n_ple, self.rec, self.pch = hist_rows, n_ple, rec, pch
        self.reset()

    @classmethod
    def from_weights(cls, w, W, n_ple, rec, pch):
        """The n-gram block of the bundle `w` (mlir-air's Qwen4Q4nx, its
        module W), its weights as hc_host.Ple loads them."""

        def raw(n):
            name = w.name(W.PLE_LAYER, f"ple.{n}_proj.weight")
            a = np.array(np.asarray(w.raw(name)).view(np.int16)).reshape(w.shape(name))
            return torch.from_numpy(a)

        p = "ple."
        conv, nk, nq, nc = (
            torch.from_numpy(np.asarray(w.vec(W.PLE_LAYER, p + n), np.float32).copy())
            for n in (
                "conv1d.weight",
                "norm_key.weight",
                "norm_query.weight",
                "norm_conv.weight",
            )
        )
        hist = (W.PLE_CONV - 1) * W.PLE_NGRAM
        t = w.ngram
        _parallel_reader(t)
        return cls(
            raw("key"),
            raw("value"),
            conv.T,
            nk,
            nq,
            nc,
            t,
            hist,
            W.EPS,
            n_ple,
            rec,
            pch,
        )

    def reset(self):
        self.tokens = []
        self.hist = torch.zeros(self.hist_rows, HC * D, dtype=torch.float32)

    def records(self, tok):
        """The NPU's records of token tok at position len(tokens) [N_PLE,
        REC] (the gates', then the chunks'); keeps what advance needs."""
        toks = self.tokens + [tok]
        emb = torch.from_numpy(
            np.ascontiguousarray(
                self.table.embed(toks, len(toks) - 1, 1)[0], np.float32
            )
        )
        key, value = bf16_gemv(self.key, emb), bf16_gemv(self.value, emb)
        a = torch.empty(HC, D, dtype=torch.float64)
        mv = torch.empty(1, dtype=torch.float64)
        sq = torch.empty(HC, D, dtype=torch.float32)
        vsq = torch.empty(D, dtype=torch.float64)
        _ple_a[(HC,)](key, sq, self.nk, self.nq, a, value, vsq, mv, self.eps, self.c64,
                      enable_fp_fusion=False)  # fmt: skip
        rec = torch.zeros(self.n_ple, self.rec, dtype=torch.float32)
        rec[:HC, :D] = a.float()
        rec[:HC, D] = mv.float()
        pc = D // self.pch
        cw = self.conv.T.reshape(4, HC, self.pch, pc)
        nc = self.nc.reshape(HC, self.pch, pc)
        h = self.hist.reshape(self.hist_rows, HC, self.pch, pc)
        vr = value.reshape(1, self.pch, pc).expand(HC, self.pch, pc)
        # chunk (s, j)'s row: value, norm, the 4 conv taps, history rows 0, 3, 6
        parts = [vr, nc, cw[0], cw[1], cw[2], cw[3], h[0], h[3], h[6]]
        rec[HC : HC + HC * self.pch, : 9 * pc] = torch.stack(parts, 2).reshape(
            HC * self.pch, 9 * pc
        )
        rec[:, self.rec - 1] = 1.0
        self._pending = (tok, a, value, mv)
        return rec

    def advance(self, res_in):
        """After the token's run: res_in [HC, D] the n-gram layer's input
        residual; the token's normed row joins the history."""
        tok, a, value, mv = self._pending
        n = torch.empty(HC, D, dtype=torch.float32)
        sq = torch.empty(2 * HC, D, dtype=torch.float64)
        _ple_advance[(HC,)](a, res_in.contiguous().float(), value, self.nc, mv, sq, n, self.c64,
                            enable_fp_fusion=False)  # fmt: skip
        self.hist = torch.cat([self.hist[1:], n.reshape(1, HC * D)])
        self.tokens.append(tok)


# ---- the LM head's input (Q4Decoder.lm) ----------------------------------------------


@triton.jit
def _lm_norm(x, xb, nw, sq, c64):
    """xb = bf16(x); nw[0:D] = sqrt(mean(xb^2) + eps), the mean numpy's float64
    pairwise one (as bf16 bits, int16). In chunks of 512 (a 2048-lane float64
    vector does not lower)."""
    d = tl.arange(0, 512)
    for c in tl.static_range(D_ // 512):
        b = tl.load(x + c * 512 + d).to(tl.bfloat16)
        tl.store(xb + c * 512 + d, b.to(tl.int16, bitcast=True))
        v = b.to(tl.float32).to(tl.float64)
        tl.store(sq + c * 512 + d, v * v)
    r = tl.sqrt(np_sum2048(sq) / 2048.0 + tl.load(c64)).to(tl.float32)
    for c in tl.static_range(D_ // 512):
        tl.store(
            nw + c * 512 + d,
            tl.full([512], r, tl.float32).to(tl.bfloat16).to(tl.int16, bitcast=True),
        )


def lm_inputs(x, eps):
    """The LM head's x and norm weight, bf16 [D] each (Q4Decoder.lm: Qwen4 has
    no final norm, the weight rms(x) undoes the head's): from the head
    mixer's x (float32 [D])."""
    xb = torch.empty(D, dtype=torch.int16)
    nw = torch.empty(D, dtype=torch.int16)
    sq = torch.empty(D, dtype=torch.float64)
    _lm_norm[(1,)](
        x.contiguous().float(),
        xb,
        nw,
        sq,
        torch.tensor([eps], dtype=torch.float64),
        enable_fp_fusion=False,
    )
    return xb.view(torch.bfloat16), nw.view(torch.bfloat16)


# ---- the indexer's pools of a prompt (hc_host.idx_pool) ------------------------------


@triton.jit
def _idx_pool(raw, kn, cs, out, sq, eps, DH: tl.constexpr, H: tl.constexpr):
    """Pool b = program b: m = rms(mean of raw[4 b .. 4 b + 3]) kn (float64,
    numpy's: the rows added in order, the squares' mean its pairwise sum of
    DH = 128, one block), then RoPE at 4 b on the first 2 H dims with cs[b]
    = [cos | sin] (float32, numpy's, as rope_cs gives them); float32 out."""
    b = tl.program_id(0)
    d = tl.arange(0, DH)
    m = tl.load(raw + (4 * b) * DH + d).to(tl.float64)
    for j in tl.static_range(1, 4):
        m += tl.load(raw + (4 * b + j) * DH + d).to(tl.float64)
    m = m / 4.0
    tl.store(sq + b * DH + d, m * m)
    j8 = tl.arange(0, 8)
    r = tl.load(sq + b * DH + j8)
    for i in range(1, DH // 8):
        r += tl.load(sq + b * DH + i * 8 + j8)
    ms = _tree8(r) / DH
    m = m / tl.sqrt(ms + tl.load(eps)) * tl.load(kn + d).to(tl.float64)
    tl.store(sq + b * DH + d, m)
    h = tl.arange(0, H)
    c = tl.load(cs + b * 2 * H + h).to(tl.float64)
    s = tl.load(cs + b * 2 * H + H + h).to(tl.float64)
    m0 = tl.load(sq + b * DH + h)
    m1 = tl.load(sq + b * DH + H + h)
    tl.store(out + b * DH + h, (m0 * c - m1 * s).to(tl.float32))
    tl.store(out + b * DH + H + h, (m1 * c + m0 * s).to(tl.float32))
    rest = tl.arange(0, DH)
    tl.store(out + b * DH + rest, m.to(tl.float32), mask=rest >= 2 * H)


def idx_pools(raw, kn, eps, theta, rope_dim, pool=4):
    """The complete pools of the indexer's raw keys raw [n, DH] (float32) as
    hc_host.idx_pool makes them: [n // pool, DH] float32."""
    n, dh = raw.shape
    nv = n // pool
    out = torch.empty(nv, dh, dtype=torch.float32)
    if nv == 0:
        return out
    h = rope_dim // 2
    pos = torch.arange(nv, dtype=torch.float64) * pool
    inv = 1.0 / (
        theta ** (torch.arange(0, rope_dim, 2, dtype=torch.float64) / rope_dim)
    )
    f = pos[:, None] * inv[None, :]
    cs = torch.cat([torch.cos(f), torch.sin(f)], 1).float().contiguous()
    sq = torch.empty(nv, dh, dtype=torch.float64)
    _idx_pool[(nv,)](raw.contiguous().float(), kn.contiguous().float(), cs, out, sq,
                     torch.tensor([eps], dtype=torch.float64), dh, h, enable_fp_fusion=False)  # fmt: skip
    return out
