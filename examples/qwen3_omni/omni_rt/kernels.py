"""Triton kernels of the runtime other than attention and MoE.

W4A16 weights stay in the checkpoint's compressed-tensors packing: packed
[N, K // 8] int32, value k = 8 * c + i in bits 4i..4i+3 of word c, stored as
q + 8 (symmetric int4); scales [N, K // 32] fp16. Dots run in fp16 (bf16
activations convert exactly unless out of fp16 range) with fp32 accumulation.

Rows are padded (weights.py) so the row stride is not a power of two; reading
BN rows at a 1 or 2 KB stride loses DRAM bandwidth.

Decode (M <= 8) uses GEMV kernels: nibbles are unpacked with constant shifts (one
bitfield extract each) and the -8 offset is applied once per 32-group through
sum(x) (bench/gemv_cold_bench.py compares the variants). Prefill uses tl.dot on
dequantized fp16 tiles.

Every store is masked to its tensor's extent; index inputs (token ids, slots,
positions) are clamped or range-checked before use.
"""

import torch
import triton
import triton.language as tl

from omni_igpu.launch import launch

# --------------------------------------------------------------------------- W4A16


@triton.jit
def _dequant(W, S, rows, k0, stride_wn, stride_sn, BN: tl.constexpr, BK: tl.constexpr):
    """[BN, BK] fp16 dequantized weight tile for rows x [k0, k0 + BK).

    A nibble q becomes the fp16 1024 + q by OR-ing it into the mantissa of
    1024.0 (0x6400), exactly and without an int-to-float conversion; the rest
    is fp16 arithmetic with a single rounding."""
    c = tl.arange(0, BK // 8)
    w = tl.load(W + rows[:, None] * stride_wn + (k0 // 8 + c)[None, :])
    j = tl.arange(0, 8)
    q = ((w[:, :, None] >> (4 * j)[None, None, :]) & 0xF) | 0x6400
    q = q.to(tl.int16).to(tl.float16, bitcast=True)
    s = tl.load(
        S + rows[:, None] * stride_sn + (k0 // 32 + tl.arange(0, BK // 32))[None, :]
    ).to(tl.float16)
    q = (tl.reshape(q, [BN, BK // 32, 32]) - 1032.0) * s[:, :, None]
    return tl.reshape(q, [BN, BK])


@triton.jit
def _w4_mm(
    X,
    W,
    S,
    Y,
    M,
    stride_xm,
    stride_wn,
    stride_sn,
    stride_ym,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    rn = tl.program_id(0) * BN + tl.arange(0, BN)
    rm = tl.program_id(1) * BM + tl.arange(0, BM)
    m_ok = rm < M
    acc = tl.zeros([BM, BN], tl.float32)
    for k0 in range(0, K, BK):
        w = _dequant(W, S, rn, k0, stride_wn, stride_sn, BN, BK)
        x = tl.load(
            X + rm[:, None] * stride_xm + (k0 + tl.arange(0, BK))[None, :],
            mask=m_ok[:, None],
            other=0.0,
        ).to(tl.float16)
        acc += tl.dot(x, tl.trans(w))
    tl.store(
        Y + rm[:, None] * stride_ym + rn[None, :],
        acc.to(Y.dtype.element_ty),
        mask=m_ok[:, None],
    )


@triton.jit
def _w4_mm_grouped(
    X,
    W,
    S,
    Y,
    M,
    stride_xm,
    stride_wn,
    stride_sn,
    stride_ym,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP: tl.constexpr,
):
    """_w4_mm on a 1-D grid: GROUP row tiles run next to each other for each
    column tile, so they share its dequantized weights while cached."""
    pid = tl.program_id(0)
    npm = tl.cdiv(M, BM)
    per: tl.constexpr = GROUP * (N // BN)
    first = (pid // per) * GROUP
    gs = tl.minimum(npm - first, GROUP)
    pm = first + (pid % per) % gs
    pn = (pid % per) // gs
    rn = pn * BN + tl.arange(0, BN)
    rm = pm * BM + tl.arange(0, BM)
    m_ok = rm < M
    acc = tl.zeros([BM, BN], tl.float32)
    for k0 in range(0, K, BK):
        w = _dequant(W, S, rn, k0, stride_wn, stride_sn, BN, BK)
        x = tl.load(
            X + rm[:, None] * stride_xm + (k0 + tl.arange(0, BK))[None, :],
            mask=m_ok[:, None],
            other=0.0,
        ).to(tl.float16)
        acc += tl.dot(x, tl.trans(w))
    tl.store(
        Y + rm[:, None] * stride_ym + rn[None, :],
        acc.to(Y.dtype.element_ty),
        mask=m_ok[:, None],
    )


@triton.jit
def _w4_group_sums(w, xb, C: tl.constexpr, G: tl.constexpr, BN: tl.constexpr):
    """Unscaled 32-group partials of one BK = 8C slice: for words w [BN, C] and
    x at xb, sum_k q[k] x[k] - 8 sum_k x[k] per (row, group) -> [BN, G] fp32."""
    c = tl.arange(0, C)
    part = tl.zeros([BN, C], tl.float32)
    for jj in tl.static_range(8):
        xj = tl.load(xb + 8 * c + jj).to(tl.float32)
        part += ((w >> (4 * jj)) & 0xF).to(tl.float32) * xj[None, :]
    xs = tl.sum(
        tl.reshape(tl.load(xb + tl.arange(0, 8 * C)).to(tl.float32), [G, 32]), 1
    )
    return tl.sum(tl.reshape(part, [BN, G, 4]), 2) - 8.0 * xs[None, :]


@triton.jit
def _w4_gemv(
    X,
    W,
    S,
    Y,
    stride_xm,
    stride_wn,
    stride_sn,
    stride_ym,
    M: tl.constexpr,
    K: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    rn = tl.program_id(0) * BN + tl.arange(0, BN)
    C: tl.constexpr = BK // 8
    G: tl.constexpr = BK // 32
    mm = tl.arange(0, 8)
    acc = tl.zeros([BN, 8], tl.float32)  # column m: token m
    for k0 in range(0, K, BK):
        w = tl.load(W + rn[:, None] * stride_wn + (k0 // 8 + tl.arange(0, C))[None, :])
        s = tl.load(S + rn[:, None] * stride_sn + (k0 // 32 + tl.arange(0, G))[None, :])
        s = s.to(tl.float32)
        for m in tl.static_range(M):
            r = tl.sum(_w4_group_sums(w, X + m * stride_xm + k0, C, G, BN) * s, 1)
            acc += tl.where(mm[None, :] == m, r[:, None], 0.0)
    for m in tl.static_range(M):
        y = tl.sum(tl.where(mm[None, :] == m, acc, 0.0), 1)
        tl.store(Y + m * stride_ym + rn, y.to(Y.dtype.element_ty))


W4_GEMV_NARROW = True  # False: 16 rows a program at m > 1 (A/B runs)


def w4_linear(x, w, out=None, bn=None, bk=None, bm=None, warps=None):
    """x [M, K] bf16 @ W4 [N, K]^T -> [M, N] bf16. w = (packed, scales)."""
    packed, scales = w
    m, k = x.shape
    n = packed.shape[0]
    assert packed.shape[1] * 8 == k and scales.shape[1] * 32 == k
    if m <= 8:
        bk = bk or (512 if k % 512 == 0 else 256)
        # several rows: 4 output rows a program
        bn = bn or (8 if m == 1 else 4 if W4_GEMV_NARROW else 16)
        assert n % bn == 0 and k % bk == 0 and x.stride(1) == 1
        out = torch.empty(m, n, dtype=x.dtype, device=x.device) if out is None else out
        launch(
            _w4_gemv,
            (n // bn,),
            x,
            packed,
            scales,
            out,
            x.stride(0),
            packed.stride(0),
            scales.stride(0),
            out.stride(0),
            M=m,
            K=k,
            BN=bn,
            BK=bk,
            num_warps=warps or (4 if m == 1 else 2),
        )
        return out
    out = torch.empty(m, n, dtype=x.dtype, device=x.device) if out is None else out
    if (
        256 <= m < 2048
        and (bm, bn, bk, warps) == (None,) * 4
        and n % 128 == 0
        and k % 32 == 0
    ):
        # a voice turn's ~900 tokens: 256 x 128 tiles, all row tiles of a column
        # tile together while its weights are cached
        launch(
            _w4_mm_grouped,
            (triton.cdiv(m, 256) * (n // 128),),
            x,
            packed,
            scales,
            out,
            m,
            x.stride(0),
            packed.stride(0),
            scales.stride(0),
            out.stride(0),
            N=n,
            K=k,
            BM=256,
            BN=128,
            BK=32,
            GROUP=8,
            num_warps=8,
            num_stages=1,
        )
        return out
    # tile sizes from the bench/gemm_bench.py sweep
    big = m >= 256
    bm = bm or (128 if big else 64)
    bn = bn or (128 if big else 64)
    bk = bk or (32 if big else 64)
    warps = warps or 4
    assert n % bn == 0 and k % bk == 0
    launch(
        _w4_mm,
        (n // bn, triton.cdiv(m, bm)),
        x,
        packed,
        scales,
        out,
        m,
        x.stride(0),
        packed.stride(0),
        scales.stride(0),
        out.stride(0),
        N=n,
        K=k,
        BM=bm,
        BN=bn,
        BK=bk,
        num_warps=warps,
        num_stages=1,
    )
    return out


# --------------------------------------------------------------------------- dense


@triton.jit
def _mm(
    X,
    W,
    Y,
    M,
    N,
    stride_xm,
    stride_wn,
    stride_ym,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    rn = tl.program_id(0) * BN + tl.arange(0, BN)
    rm = tl.program_id(1) * BM + tl.arange(0, BM)
    m_ok = rm < M
    n_ok = rn < N
    acc = tl.zeros([BM, BN], tl.float32)
    for k0 in range(0, K, BK):
        kk = k0 + tl.arange(0, BK)
        w = tl.load(W + rn[:, None] * stride_wn + kk[None, :], mask=n_ok[:, None])
        x = tl.load(
            X + rm[:, None] * stride_xm + kk[None, :], mask=m_ok[:, None], other=0.0
        )
        acc += tl.dot(x.to(w.dtype), tl.trans(w))
    tl.store(
        Y + rm[:, None] * stride_ym + rn[None, :],
        acc.to(Y.dtype.element_ty),
        mask=m_ok[:, None] & n_ok[None, :],
    )


@triton.jit
def _gemv(
    X,
    W,
    Y,
    N,
    stride_xm,
    stride_wn,
    stride_ym,
    M: tl.constexpr,
    K: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """Dense (bf16/fp16) GEMV for M <= 8 rows: narrow row tiles, many programs."""
    rn = tl.program_id(0) * BN + tl.arange(0, BN)
    n_ok = rn < N
    mm = tl.arange(0, 8)
    acc = tl.zeros([BN, 8], tl.float32)  # column m: token m
    for k0 in range(0, K, BK):
        kk = k0 + tl.arange(0, BK)
        w = tl.load(
            W + rn[:, None] * stride_wn + kk[None, :], mask=n_ok[:, None], other=0.0
        ).to(tl.float32)
        for m in tl.static_range(M):
            x = tl.load(X + m * stride_xm + kk).to(tl.float32)
            acc += tl.where(mm[None, :] == m, tl.sum(w * x[None, :], 1)[:, None], 0.0)
    for m in tl.static_range(M):
        y = tl.sum(tl.where(mm[None, :] == m, acc, 0.0), 1)
        tl.store(Y + m * stride_ym + rn, y.to(Y.dtype.element_ty), mask=n_ok)


def linear(x, w, out=None, out_dtype=None, bm=None, bn=None, bk=None, warps=None):
    """x [M, K] @ w [N, K]^T (w fp16/bf16, dot in w's dtype) -> [M, N].

    M <= 8 (decode): _gemv, one row and 4 warps per program when K is a
    multiple of 1024, else 2-row tiles and one warp. Larger M: tiled tl.dot.
    """
    m, k = x.shape
    n = w.shape[0]
    assert w.shape[1] == k
    if out is None:
        out = torch.empty(m, n, dtype=out_dtype or x.dtype, device=x.device)
    if m <= 8 and k % 256 == 0 and x.stride(1) == 1 and w.stride(1) == 1:
        if k % 1024 == 0 and (bn, bk, warps) == (None, None, None):
            # a row per program, 4 warps over the whole K (up to 2048): long
            # contiguous reads per program
            bn, bk, warps = 1, min(k, 2048), 4
        bk = bk or (512 if k % 512 == 0 else 256)
        bn = bn or 2
        launch(
            _gemv,
            (triton.cdiv(n, bn),),
            x,
            w,
            out,
            n,
            x.stride(0),
            w.stride(0),
            out.stride(0),
            M=m,
            K=k,
            BN=bn,
            BK=bk,
            num_warps=warps or 1,
        )
        return out
    small = m <= 16
    bm = bm or (16 if small else 64)
    bn = bn or (16 if small else 64)
    bk = bk or (128 if small else 64)
    warps = warps or (2 if small else 4)
    assert k % bk == 0
    launch(
        _mm,
        (triton.cdiv(n, bn), triton.cdiv(m, bm)),
        x,
        w,
        out,
        m,
        n,
        x.stride(0),
        w.stride(0),
        out.stride(0),
        K=k,
        BM=bm,
        BN=bn,
        BK=bk,
        num_warps=warps,
    )
    return out


# --------------------------------------------------------------------------- norms


@triton.jit
def _add_rmsnorm(
    H,
    D,
    W,
    OUT,
    ROWS,
    stride_h,
    stride_d,
    stride_o,
    num_rows,
    eps,
    N: tl.constexpr,
    ADD: tl.constexpr,
    HAS_ROWS: tl.constexpr,
):
    """H += D (fp32 residual) if ADD, then OUT = rmsnorm(H) * W in bf16.

    With HAS_ROWS, output row r reads (and updates) row ROWS[r] of H and D.
    """
    r = tl.program_id(0)
    src = r
    if HAS_ROWS:
        src = tl.minimum(tl.maximum(tl.load(ROWS + r), 0), num_rows - 1)
    c = tl.arange(0, N)
    h = tl.load(H + src * stride_h + c)
    if ADD:
        h += tl.load(D + src * stride_d + c).to(tl.float32)
        tl.store(H + src * stride_h + c, h)
    y = h * tl.rsqrt(tl.sum(h * h, 0) / N + eps) * tl.load(W + c).to(tl.float32)
    tl.store(OUT + r * stride_o + c, y.to(OUT.dtype.element_ty))


def add_rmsnorm(h, d, w, eps, out, rows=None):
    """h [M, N] fp32 residual (updated in place with d when d is not None)."""
    m, n = h.shape
    launch(
        _add_rmsnorm,
        (m if rows is None else rows.shape[0],),
        h,
        h if d is None else d,
        w,
        out,
        rows,
        h.stride(0),
        0 if d is None else d.stride(0),
        out.stride(0),
        m,
        eps,
        N=n,
        ADD=d is not None,
        HAS_ROWS=rows is not None,
        num_warps=4,
    )
    return out


@triton.jit
def _embed(IDS, E, H, stride_e, stride_h, vocab, N: tl.constexpr):
    r = tl.program_id(0)
    t = tl.minimum(tl.maximum(tl.load(IDS + r), 0), vocab - 1).to(tl.int64)
    c = tl.arange(0, N)
    tl.store(H + r * stride_h + c, tl.load(E + t * stride_e + c).to(tl.float32))


def embed(ids, table, out):
    """ids [M] int -> out [M, N] fp32 residual."""
    launch(
        _embed,
        (ids.shape[0],),
        ids,
        table,
        out,
        table.stride(0),
        out.stride(0),
        table.shape[0],
        N=table.shape[1],
        num_warps=4,
    )
    return out


# --------------------------------------------------------------------------- RoPE


def rope_table(head_dim, theta, max_pos, device):
    """[max_pos, head_dim] bf16 (as vLLM's cache): cos in the first half, sin in
    the second."""
    inv = 1.0 / theta ** (
        torch.arange(0, head_dim, 2, dtype=torch.float64, device=device) / head_dim
    )
    f = torch.arange(max_pos, dtype=torch.float64, device=device)[:, None] * inv
    return torch.cat([f.cos(), f.sin()], 1).bfloat16().contiguous()


@triton.jit
def _qk_prep(
    QKV,
    QW,
    KW,
    COS_SIN,
    POS,
    SLOT,
    Q,
    KC,
    VC,
    KS,
    VS,
    stride_qkv,
    stride_pos,
    stride_cs,
    stride_q,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_sb,
    stride_ss,
    stride_sh,
    num_slots,
    max_pos,
    EPS: tl.constexpr,
    QH: tl.constexpr,
    KH: tl.constexpr,
    HD: tl.constexpr,
    BS: tl.constexpr,
    SH: tl.constexpr,
    SW: tl.constexpr,
    MROPE: tl.constexpr,
    QUANT: tl.constexpr,
):
    """q/k RMSNorm + (M)RoPE, q -> Q, k and v -> cache at SLOT.

    A program per q head, or per kv head (k and v). Grid (tokens, QH + KH).
    QUANT: the cache is int8 with an fp32 scale per (slot, head) in KS / VS
    (symmetric, absmax / 127, round to nearest).
    """
    t = tl.program_id(0)
    h = tl.program_id(1)
    d = tl.arange(0, HD)
    index = d % (HD // 2)
    if MROPE:
        axis = tl.where(
            (index % 3 == 1) & (index <= 3 * SH),
            1,
            tl.where((index % 3 == 2) & (index <= 3 * SW), 2, 0),
        )
    else:
        axis = index * 0
    pos = tl.minimum(tl.maximum(tl.load(POS + axis * stride_pos + t), 0), max_pos - 1)
    cos = tl.load(COS_SIN + pos * stride_cs + index)
    sin = tl.load(COS_SIN + pos * stride_cs + HD // 2 + index)
    row = QKV + t * stride_qkv
    is_q = h < QH
    x = tl.load(row + h * HD + d).to(tl.float32)
    w = tl.load(tl.where(is_q, QW, KW) + d).to(tl.float32)
    z = (x * tl.rsqrt(tl.sum(x * x, 0) / HD + EPS) * w).to(tl.bfloat16)
    partner = tl.load(row + h * HD + (d + HD // 2) % HD).to(tl.float32)
    zp = (
        partner
        * tl.rsqrt(tl.sum(x * x, 0) / HD + EPS)
        * tl.load(tl.where(is_q, QW, KW) + (d + HD // 2) % HD).to(tl.float32)
    ).to(tl.bfloat16)
    a = z * cos
    b = zp * sin
    y = tl.where(d < HD // 2, a - b, a + b).to(tl.bfloat16)
    if is_q:
        tl.store(Q + t * stride_q + h * HD + d, y)
    else:
        kvh = h - QH
        slot = tl.load(SLOT + t)
        if (slot >= 0) & (slot < num_slots):
            dst = (slot // BS) * stride_kb + (slot % BS) * stride_ks + kvh * stride_kh
            v = tl.load(row + (QH + KH + kvh) * HD + d)
            if QUANT:
                sdst = (
                    (slot // BS) * stride_sb + (slot % BS) * stride_ss + kvh * stride_sh
                )
                kf = y.to(tl.float32)
                vf = v.to(tl.float32)
                ks = tl.maximum(tl.max(tl.abs(kf), 0), 1e-8) / 127.0
                vs = tl.maximum(tl.max(tl.abs(vf), 0), 1e-8) / 127.0
                tl.store(KC + dst + d, tl.floor(kf / ks + 0.5).to(tl.int8))
                tl.store(VC + dst + d, tl.floor(vf / vs + 0.5).to(tl.int8))
                tl.store(KS + sdst, ks)
                tl.store(VS + sdst, vs)
            else:
                tl.store(KC + dst + d, y)
                tl.store(VC + dst + d, v)


def qk_prep(
    qkv,
    q_norm,
    k_norm,
    eps,
    cos_sin,
    positions,
    slots,
    q_out,
    k_cache,
    v_cache,
    num_heads,
    num_kv_heads,
    mrope_section=None,
    k_scale=None,
    v_scale=None,
):
    """qkv [T, (QH + 2KH) hd]; positions [3, T]; q_out [T, QH * hd]. With k_scale /
    v_scale ([blocks, BS, KH] fp32) the caches are int8."""
    t = qkv.shape[0]
    hd = q_norm.shape[0]
    sec = mrope_section or (0, 0, 0)
    quant = k_scale is not None
    ss = k_scale.stride() if quant else (0, 0, 0)
    launch(
        _qk_prep,
        (t, num_heads + num_kv_heads),
        qkv,
        q_norm,
        k_norm,
        cos_sin,
        positions,
        slots,
        q_out,
        k_cache,
        v_cache,
        k_scale,
        v_scale,
        qkv.stride(0),
        positions.stride(0),
        cos_sin.stride(0),
        q_out.stride(0),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        ss[0],
        ss[1],
        ss[2],
        k_cache.shape[0] * k_cache.shape[1],
        cos_sin.shape[0],
        EPS=eps,
        QH=num_heads,
        KH=num_kv_heads,
        HD=hd,
        BS=k_cache.shape[1],
        SH=sec[1],
        SW=sec[2],
        MROPE=mrope_section is not None,
        QUANT=quant,
        num_warps=1,
    )
    return q_out


@triton.jit
def _qk_prep_tiles(
    QKV,
    QW,
    KW,
    COS_SIN,
    POS,
    SLOT,
    Q,
    KC,
    VC,
    K8,
    V8,
    KS,
    VS,
    T,
    stride_qkv,
    stride_pos,
    stride_cs,
    stride_q,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_8b,
    stride_8s,
    stride_8h,
    stride_sb,
    stride_ss,
    stride_sh,
    num_slots,
    max_pos,
    EPS: tl.constexpr,
    QH: tl.constexpr,
    KH: tl.constexpr,
    HD: tl.constexpr,
    BS: tl.constexpr,
    SH: tl.constexpr,
    SW: tl.constexpr,
    MROPE: tl.constexpr,
    INT8: tl.constexpr,
    BT: tl.constexpr,
):
    """_qk_prep over BT tokens x one head per program (grid (QH + KH, tokens /
    BT)), writing the bf16 cache and, with INT8, its int8 copy in one pass.
    Each row is handled as its two RoPE halves."""
    h = tl.program_id(0)
    t = tl.program_id(1) * BT + tl.arange(0, BT)
    t_ok = t < T
    HALF: tl.constexpr = HD // 2
    i = tl.arange(0, HALF)
    if MROPE:
        axis = tl.where(
            (i % 3 == 1) & (i <= 3 * SH),
            1,
            tl.where((i % 3 == 2) & (i <= 3 * SW), 2, 0),
        )
    else:
        axis = i * 0
    pos = tl.load(
        POS + axis[None, :] * stride_pos + t[:, None], mask=t_ok[:, None], other=0
    )
    pos = tl.minimum(tl.maximum(pos, 0), max_pos - 1)
    cos = tl.load(COS_SIN + pos * stride_cs + i[None, :])
    sin = tl.load(COS_SIN + pos * stride_cs + HALF + i[None, :])
    row = QKV + t[:, None] * stride_qkv + h * HD
    x1 = tl.load(row + i[None, :], mask=t_ok[:, None], other=0.0).to(tl.float32)
    x2 = tl.load(row + HALF + i[None, :], mask=t_ok[:, None], other=0.0).to(tl.float32)
    is_q = h < QH
    W = tl.where(is_q, QW, KW)
    w1 = tl.load(W + i).to(tl.float32)
    w2 = tl.load(W + HALF + i).to(tl.float32)
    r = tl.rsqrt((tl.sum(x1 * x1, 1) + tl.sum(x2 * x2, 1)) / HD + EPS)[:, None]
    z1 = (x1 * r * w1[None, :]).to(tl.bfloat16)
    z2 = (x2 * r * w2[None, :]).to(tl.bfloat16)
    y1 = (z1 * cos - z2 * sin).to(tl.bfloat16)
    y2 = (z2 * cos + z1 * sin).to(tl.bfloat16)
    if is_q:
        o = Q + t[:, None] * stride_q + h * HD + i[None, :]
        tl.store(o, y1, mask=t_ok[:, None])
        tl.store(o + HALF, y2, mask=t_ok[:, None])
    else:
        kvh = h - QH
        slot = tl.load(SLOT + t, mask=t_ok, other=-1)
        ok = t_ok & (slot >= 0) & (slot < num_slots)
        blk = (slot // BS).to(tl.int64)
        vrow = QKV + t[:, None] * stride_qkv + (QH + KH + kvh) * HD
        v1 = tl.load(vrow + i[None, :], mask=t_ok[:, None], other=0.0)
        v2 = tl.load(vrow + HALF + i[None, :], mask=t_ok[:, None], other=0.0)
        m = ok[:, None]
        dst = (blk * stride_kb + (slot % BS) * stride_ks + kvh * stride_kh)[:, None]
        tl.store(KC + dst + i[None, :], y1, mask=m)
        tl.store(KC + dst + HALF + i[None, :], y2, mask=m)
        tl.store(VC + dst + i[None, :], v1, mask=m)
        tl.store(VC + dst + HALF + i[None, :], v2, mask=m)
        if INT8:
            dst = (blk * stride_8b + (slot % BS) * stride_8s + kvh * stride_8h)[:, None]
            sdst = blk * stride_sb + (slot % BS) * stride_ss + kvh * stride_sh
            k1, k2 = y1.to(tl.float32), y2.to(tl.float32)
            f1, f2 = v1.to(tl.float32), v2.to(tl.float32)
            ks = (
                tl.maximum(
                    tl.maximum(tl.max(tl.abs(k1), 1), tl.max(tl.abs(k2), 1)), 1e-8
                )
                / 127.0
            )
            vs = (
                tl.maximum(
                    tl.maximum(tl.max(tl.abs(f1), 1), tl.max(tl.abs(f2), 1)), 1e-8
                )
                / 127.0
            )
            tl.store(
                K8 + dst + i[None, :],
                tl.floor(k1 / ks[:, None] + 0.5).to(tl.int8),
                mask=m,
            )
            tl.store(
                K8 + dst + HALF + i[None, :],
                tl.floor(k2 / ks[:, None] + 0.5).to(tl.int8),
                mask=m,
            )
            tl.store(
                V8 + dst + i[None, :],
                tl.floor(f1 / vs[:, None] + 0.5).to(tl.int8),
                mask=m,
            )
            tl.store(
                V8 + dst + HALF + i[None, :],
                tl.floor(f2 / vs[:, None] + 0.5).to(tl.int8),
                mask=m,
            )
            tl.store(KS + sdst, ks, mask=ok)
            tl.store(VS + sdst, vs, mask=ok)


def qk_prep_tiles(
    qkv,
    q_norm,
    k_norm,
    eps,
    cos_sin,
    positions,
    slots,
    q_out,
    num_heads,
    num_kv_heads,
    mrope_section=None,
    kv=None,
    kv8=None,
    bt=16,
):
    """qk_prep for many tokens; writes kv = (k_cache, v_cache) bf16 and, if
    given, kv8 = (k_cache, v_cache, k_scale, v_scale) int8 in one launch."""
    t = qkv.shape[0]
    hd = q_norm.shape[0]
    sec = mrope_section or (0, 0, 0)
    kc, vc = kv
    k8, v8, ks, vs = kv8 if kv8 is not None else (kc, vc, None, None)
    ss = ks.stride() if ks is not None else (0, 0, 0)
    launch(
        _qk_prep_tiles,
        (num_heads + num_kv_heads, triton.cdiv(t, bt)),
        qkv,
        q_norm,
        k_norm,
        cos_sin,
        positions,
        slots,
        q_out,
        kc,
        vc,
        k8,
        v8,
        ks,
        vs,
        t,
        qkv.stride(0),
        positions.stride(0),
        cos_sin.stride(0),
        q_out.stride(0),
        kc.stride(0),
        kc.stride(1),
        kc.stride(2),
        k8.stride(0),
        k8.stride(1),
        k8.stride(2),
        ss[0],
        ss[1],
        ss[2],
        kc.shape[0] * kc.shape[1],
        cos_sin.shape[0],
        EPS=eps,
        QH=num_heads,
        KH=num_kv_heads,
        HD=hd,
        BS=kc.shape[1],
        SH=sec[1],
        SW=sec[2],
        MROPE=mrope_section is not None,
        INT8=kv8 is not None,
        BT=bt,
        num_warps=4,
    )
    return q_out


# --------------------------------------------------------------------------- sampling


@triton.jit
def _argmax(L, OUT, BAN, stride_l, N, HAS_BAN: tl.constexpr, BLOCK: tl.constexpr):
    """Greedy token per row; with HAS_BAN, ids BAN[r, 0] / BAN[r, 1] (-1: none) are
    never chosen (min_tokens)."""
    r = tl.program_id(0)
    BAN0 = -1
    BAN1 = -1
    if HAS_BAN:
        BAN0 = tl.load(BAN + 2 * r)
        BAN1 = tl.load(BAN + 2 * r + 1)
    best = tl.full([BLOCK], float("-inf"), tl.float32)
    idx = tl.zeros([BLOCK], tl.int32)
    for n0 in range(0, N, BLOCK):
        c = n0 + tl.arange(0, BLOCK)
        v = tl.load(L + r * stride_l + c, mask=c < N, other=float("-inf")).to(
            tl.float32
        )
        v = tl.where((c == BAN0) | (c == BAN1), float("-inf"), v)
        upd = v > best
        best = tl.where(upd, v, best)
        idx = tl.where(upd, c, idx)
    m = tl.max(best, 0)
    tl.store(OUT + r, tl.min(tl.where(best == m, idx, N), 0))


def argmax(logits, out, ban=None):
    """ban: optional int32 [S, 2] ids each row may not pick."""
    launch(
        _argmax,
        (logits.shape[0],),
        logits,
        out,
        ban,
        logits.stride(0),
        logits.shape[1],
        HAS_BAN=ban is not None,
        BLOCK=1024,
        num_warps=4,
    )
    return out


# --------------------------------------------------------------------------- MLP glue


@triton.jit
def _silu_mul(GU, OUT, stride_g, stride_o, I, BLOCK: tl.constexpr):
    """OUT = silu(GU[:, :I]) * GU[:, I:] (gate and up rounded to bf16 first)."""
    r = tl.program_id(0)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    ok = c < I
    g = tl.load(GU + r * stride_g + c, mask=ok, other=0.0).to(tl.float32)
    u = tl.load(GU + r * stride_g + I + c, mask=ok, other=0.0).to(tl.float32)
    tl.store(
        OUT + r * stride_o + c,
        (g / (1.0 + tl.exp(-g)) * u).to(OUT.dtype.element_ty),
        mask=ok,
    )


def silu_mul(gu, out):
    m, i2 = gu.shape
    launch(
        _silu_mul,
        (m, triton.cdiv(i2 // 2, 1024)),
        gu,
        out,
        gu.stride(0),
        out.stride(0),
        i2 // 2,
        BLOCK=1024,
        num_warps=4,
    )
    return out


@triton.jit
def _shared_add(OUT, SH, X, G, stride_o, stride_s, stride_x, N: tl.constexpr):
    """OUT[r] += sigmoid(X[r] . G) * SH[r] (the Talker's gated shared expert)."""
    r = tl.program_id(0)
    c = tl.arange(0, N)
    x = tl.load(X + r * stride_x + c).to(tl.float32)
    gate = tl.sum(x * tl.load(G + c).to(tl.float32), 0)
    gate = 1.0 / (1.0 + tl.exp(-gate.to(tl.bfloat16).to(tl.float32)))
    o = tl.load(OUT + r * stride_o + c).to(tl.float32)
    o += gate * tl.load(SH + r * stride_s + c).to(tl.float32)
    tl.store(OUT + r * stride_o + c, o.to(OUT.dtype.element_ty))


def shared_add(out, sh, x, g):
    m, n = out.shape
    launch(
        _shared_add,
        (m,),
        out,
        sh,
        x,
        g,
        out.stride(0),
        sh.stride(0),
        x.stride(0),
        N=n,
        num_warps=4,
    )
    return out


@triton.jit
def _gather_add(
    H,
    D,
    ROWS,
    OUT,
    stride_h,
    stride_d,
    stride_o,
    num_rows,
    N: tl.constexpr,
    HAS_D: tl.constexpr,
):
    """OUT[r] = H[ROWS[r]] (+ D[ROWS[r]]): the logical hidden state h + pending delta."""
    r = tl.program_id(0)
    src = tl.minimum(tl.maximum(tl.load(ROWS + r), 0), num_rows - 1).to(tl.int64)
    c = tl.arange(0, N)
    v = tl.load(H + src * stride_h + c).to(tl.float32)
    if HAS_D:
        v += tl.load(D + src * stride_d + c).to(tl.float32)
    tl.store(OUT + r * stride_o + c, v.to(OUT.dtype.element_ty))


def gather_add(h, d, rows, out):
    launch(
        _gather_add,
        (rows.shape[0],),
        h,
        h if d is None else d,
        rows,
        out,
        h.stride(0),
        0 if d is None else d.stride(0),
        out.stride(0),
        h.shape[0],
        N=h.shape[1],
        HAS_D=d is not None,
        num_warps=4,
    )
    return out


def lin(x, w, out):
    """Linear with either weight kind: W4 (packed, scales) or a dense bf16/fp16 matrix."""
    if isinstance(w, tuple):
        return w4_linear(x, w, out)
    return linear(x, w, out)


# --------------------------------------------------------------------------- sampling


# offset grows with every draw: specializing on it (== 1, divisible by 16)
# compiled new variants in the middle of a run
@triton.jit(do_not_specialize=["seed", "offset", "sup_lo", "sup_hi", "keep_id"])
def _sample(
    L,
    OUT,
    SEEN,
    stride_l,
    stride_o,
    stride_s,
    V,
    seed,
    offset,
    temp,
    top_p,
    penalty,
    sup_lo,
    sup_hi,
    keep_id,
    VP: tl.constexpr,
    TOPK: tl.constexpr,
    KP: tl.constexpr,
    HAS_SEEN: tl.constexpr,
):
    """One token per row: repetition penalty (tokens marked in SEEN), suppression of
    [sup_lo, sup_hi) except keep_id, temperature, top-k, top-p, then a draw from
    Triton's counter-based RNG (seed, offset + row). Marks the drawn token in SEEN."""
    r = tl.program_id(0)
    v = tl.arange(0, VP)
    ok = v < V
    l = tl.load(L + r * stride_l + v, mask=ok, other=float("-inf")).to(tl.float32)
    if HAS_SEEN:
        seen = tl.load(SEEN + r * stride_s + v, mask=ok, other=0) != 0
        l = tl.where(seen, tl.where(l > 0, l / penalty, l * penalty), l)
    l = tl.where((v >= sup_lo) & (v < sup_hi) & (v != keep_id), float("-inf"), l)
    l = l / temp
    j = tl.arange(0, KP)
    vals = tl.full([KP], float("-inf"), tl.float32)
    ids = tl.zeros([KP], tl.int32)
    for i in tl.static_range(TOPK):
        m = tl.max(l, 0)
        a = tl.min(tl.where(l == m, v, VP), 0)
        vals = tl.where(j == i, m, vals)
        ids = tl.where(j == i, a, ids)
        l = tl.where(v == a, float("-inf"), l)
    p = tl.exp(vals - tl.max(vals, 0))
    p = p / tl.sum(p, 0)
    keep = (tl.cumsum(p, 0) - p) < top_p  # sorted descending; the first always kept
    p = tl.where(keep, p, 0.0)
    c = tl.cumsum(p, 0) / tl.sum(p, 0)
    u = tl.rand(seed, offset + r)
    pick = tl.minimum(tl.sum((c < u).to(tl.int32), 0), TOPK - 1)
    tok = tl.sum(tl.where(j == pick, ids, 0), 0)
    tl.store(OUT + r * stride_o, tok)
    if HAS_SEEN:
        tl.store(SEEN + r * stride_s + tok, 1)


def sample(
    logits,
    out,
    seed,
    offset,
    temperature=1.0,
    top_k=50,
    top_p=1.0,
    penalty=1.0,
    seen=None,
    suppress=(0, 0),
    keep_id=-1,
):
    """logits [S, V] -> out [S] int32 (may be strided, e.g. a column of a codes
    matrix). seen: int8 [S, V] repetition bitmap (updated)."""
    s, v = logits.shape
    launch(
        _sample,
        (s,),
        logits,
        out,
        seen,
        logits.stride(0),
        out.stride(0),
        0 if seen is None else seen.stride(0),
        v,
        seed,
        offset,
        temperature,
        top_p,
        penalty,
        suppress[0],
        suppress[1],
        keep_id,
        VP=triton.next_power_of_2(v),
        TOPK=top_k,
        KP=triton.next_power_of_2(top_k),
        HAS_SEEN=seen is not None,
        num_warps=4,
    )
    return out


@triton.jit
def _codec_input(
    CODES,
    E0,
    EC,
    TEXT,
    OUT,
    stride_c,
    stride_t,
    stride_o,
    stride_ec,
    NG: tl.constexpr,
    V0,
    VC,
    N: tl.constexpr,
):
    """OUT[r] = E0[codes[r, 0]] + sum_g EC[g - 1][codes[r, g]] + TEXT[r] (fp32).

    The Talker's per-frame input: all 16 codec embeddings of the previous frame
    plus the next text row (projected Thinker embedding or tts_pad)."""
    r = tl.program_id(0)
    c = tl.arange(0, N)
    t0 = tl.minimum(tl.maximum(tl.load(CODES + r * stride_c), 0), V0 - 1).to(tl.int64)
    acc = tl.load(E0 + t0 * N + c).to(tl.float32)
    for g in range(1, NG):
        t = tl.minimum(tl.maximum(tl.load(CODES + r * stride_c + g), 0), VC - 1).to(
            tl.int64
        )
        acc += tl.load(EC + (g - 1) * stride_ec + t * N + c).to(tl.float32)
    acc += tl.load(TEXT + r * stride_t + c).to(tl.float32)
    tl.store(OUT + r * stride_o + c, acc)


def codec_input(codes, e0, ec, text, out):
    """codes [S, 16] int32, e0 [V0, N], ec [15, VC, N], text [S, N] -> out [S, N] fp32."""
    s, ng = codes.shape
    launch(
        _codec_input,
        (s,),
        codes,
        e0,
        ec,
        text,
        out,
        codes.stride(0),
        text.stride(0),
        out.stride(0),
        ec.stride(0),
        NG=ng,
        V0=e0.shape[0],
        VC=ec.shape[1],
        N=e0.shape[1],
        num_warps=4,
    )
    return out


# --------------------------------------------------------------------------- quantization


@triton.jit
def _quant_w4(W, P, S, stride_w, stride_p, stride_s, K):
    """Symmetric int4, group 32, round to nearest: one program per (row, group).

    Writes the checkpoint's packing (q + 8, value 8c + i in bits 4i of word c)."""
    r = tl.program_id(0)
    g = tl.program_id(1)
    j = tl.arange(0, 32)
    w = tl.load(W + r * stride_w + g * 32 + j).to(tl.float32)
    amax = tl.max(tl.abs(w), 0)
    scale = tl.where(amax > 0, amax / 7.5, 1.0).to(tl.float16)
    q = tl.floor(w / scale.to(tl.float32) + 0.5)
    q = (tl.minimum(tl.maximum(q, -8.0), 7.0) + 8.0).to(tl.int32)
    q2 = tl.reshape(q, [4, 8])
    word = tl.sum(q2 << (4 * tl.arange(0, 8))[None, :], 1)
    tl.store(P + r * stride_p + g * 4 + tl.arange(0, 4), word)
    tl.store(S + r * stride_s + g, scale)


def quant_w4(w, pad_words=8, pad_scales=8):
    """bf16/fp16 [..., N, K] -> (packed [..., N, K/8] int32, scales [..., N, K/32] fp16),
    rows padded like the checkpoint's W4 weights (weights.py)."""
    lead = w.shape[:-1]
    k = w.shape[-1]
    w2 = w.reshape(-1, k)
    n = w2.shape[0]
    p = torch.zeros(n, k // 8 + pad_words, dtype=torch.int32, device=w.device)
    s = torch.zeros(n, k // 32 + pad_scales, dtype=torch.float16, device=w.device)
    launch(
        _quant_w4,
        (n, k // 32),
        w2,
        p,
        s,
        w2.stride(0),
        p.stride(0),
        s.stride(0),
        k,
        num_warps=1,
    )
    return (p.view(*lead, -1)[..., : k // 8], s.view(*lead, -1)[..., : k // 32])
