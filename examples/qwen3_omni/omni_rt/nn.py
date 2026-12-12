"""Triton kernels for the fp16 encoders (vision ViT, audio, Code2Wav).

  linear     x @ W^T (+ bias) (+ GELU / SiLU) (+ residual), fp32 accumulation
  layernorm  with weight and bias, any row width
  attention  non-causal, varlen (cu_seqlens), head_dim padded to a power of two
  rope_2d    the ViT's (h, w) rotary embedding, in place on q and k
  conv2d     3x3 / stride 2 / pad 1 as an implicit GEMM (+ bias + GELU)
  gather     rows of a table, optionally a weighted sum of several (bilinear)

Activations between kernels are fp32 (residual streams) or fp16 (GEMM inputs).
Every load/store is masked to its tensor's extent.
"""

import math

import torch
import triton
import triton.language as tl

from omni_igpu.launch import launch


def h2d(data, dtype=torch.int32, device="cuda"):
    """Host list / array -> device tensor without blocking the host.

    torch.tensor(..., device=gpu) copies from pageable memory, which returns only
    once the copy has run, i.e. after everything already queued on the stream;
    issued after a prefill pass, it holds the scheduler for the whole pass. A
    pinned staging copy is asynchronous (torch's caching host allocator keeps the
    pages until the copy is done)."""
    t = data if isinstance(data, torch.Tensor) else torch.as_tensor(data, dtype=dtype)
    return t.to(dtype).pin_memory().to(device, non_blocking=True)


GELU_NONE, GELU_TANH, GELU_ERF, SILU = 0, 1, 2, 3


@triton.jit
def _gelu(x, ACT: tl.constexpr):
    if ACT == 1:
        k: tl.constexpr = 0.7978845608028654  # sqrt(2 / pi)
        t = k * (x + 0.044715 * x * x * x)
        # tanh via exp, stable for large |t|
        e = tl.exp(-2.0 * tl.abs(t))
        th = (1.0 - e) / (1.0 + e)
        th = tl.where(t < 0, -th, th)
        return 0.5 * x * (1.0 + th)
    elif ACT == 2:
        return 0.5 * x * (1.0 + tl.erf(x * 0.7071067811865476))
    elif ACT == 3:
        return x / (1.0 + tl.exp(-x))
    else:
        return x


@triton.jit
def _lin(
    X,
    W,
    B,
    SC,
    R,
    Y,
    M,
    N,
    K,
    stride_xm,
    stride_wn,
    stride_rm,
    stride_ym,
    HAS_BIAS: tl.constexpr,
    ACT: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_RES: tl.constexpr,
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
        k_ok = kk < K
        x = tl.load(
            X + rm[:, None] * stride_xm + kk[None, :],
            mask=m_ok[:, None] & k_ok[None, :],
            other=0.0,
        )
        w = tl.load(
            W + rn[:, None] * stride_wn + kk[None, :],
            mask=n_ok[:, None] & k_ok[None, :],
            other=0.0,
        )
        acc += tl.dot(x.to(w.dtype), tl.trans(w))
    if HAS_BIAS:
        acc += tl.load(B + rn, mask=n_ok, other=0.0).to(tl.float32)[None, :]
    acc = _gelu(acc, ACT)
    if HAS_SCALE:
        acc *= tl.load(SC + rn, mask=n_ok, other=0.0).to(tl.float32)[None, :]
    mask = m_ok[:, None] & n_ok[None, :]
    if HAS_RES:
        acc += tl.load(
            R + rm[:, None] * stride_rm + rn[None, :], mask=mask, other=0.0
        ).to(tl.float32)
    tl.store(
        Y + rm[:, None] * stride_ym + rn[None, :], acc.to(Y.dtype.element_ty), mask=mask
    )


def linear(
    x, w, b=None, act=GELU_NONE, res=None, out=None, out_dtype=torch.float16, scale=None
):
    """x [M, K] @ w [N, K]^T + b, act, * scale, + res -> out [M, N] (out may alias res).

    The dot runs in w's dtype (fp16 or bf16) with fp32 accumulation."""
    m, k = x.shape
    n = w.shape[0]
    assert w.shape[1] == k and x.stride(1) == 1 and w.stride(1) == 1
    if out is None:
        out = torch.empty(m, n, dtype=out_dtype, device=x.device)
    big = m > 256
    # Up to 256 rows, one row of tall, narrow tiles reads the weights once.
    if big:
        bm, bn, bk = 128, 128, 32
    else:
        bm = min(256, max(128, triton.next_power_of_2(m)))
        bn, bk = 16, 128 if bm <= 128 else 64
    launch(
        _lin,
        (triton.cdiv(n, bn), triton.cdiv(m, bm)),
        x,
        w,
        b,
        scale,
        res,
        out,
        m,
        n,
        k,
        x.stride(0),
        w.stride(0),
        0 if res is None else res.stride(0),
        out.stride(0),
        HAS_BIAS=b is not None,
        ACT=act,
        HAS_SCALE=scale is not None,
        HAS_RES=res is not None,
        BM=bm,
        BN=bn,
        BK=bk,
        num_warps=8,
        num_stages=1,
    )
    return out


@triton.jit
def _layernorm(X, W, B, Y, stride_x, stride_y, N, eps, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    c = tl.arange(0, BLOCK)
    ok = c < N
    x = tl.load(X + r * stride_x + c, mask=ok, other=0.0).to(tl.float32)
    mean = tl.sum(x, 0) / N
    d = tl.where(ok, x - mean, 0.0)
    var = tl.sum(d * d, 0) / N
    y = d * tl.rsqrt(var + eps) * tl.load(W + c, mask=ok, other=0.0).to(tl.float32)
    y += tl.load(B + c, mask=ok, other=0.0).to(tl.float32)
    tl.store(Y + r * stride_y + c, y.to(Y.dtype.element_ty), mask=ok)


def layernorm(x, w, b, eps, out=None, out_dtype=torch.float16):
    m, n = x.shape
    if out is None:
        out = torch.empty(m, n, dtype=out_dtype, device=x.device)
    launch(
        _layernorm,
        (m,),
        x,
        w,
        b,
        out,
        x.stride(0),
        out.stride(0),
        n,
        eps,
        BLOCK=triton.next_power_of_2(n),
        num_warps=4,
    )
    return out


@triton.jit
def _rope_2d(
    QKV,
    POS,
    stride_t,
    stride_h,
    H: tl.constexpr,
    HD: tl.constexpr,
    HALF_P: tl.constexpr,
    theta,
):
    """Rotate q and k (heads 0..H-1 and H..2H-1 of row t) in place.

    Rotary dim i < HD/2 uses inv_freq index i % (HD/4) on axis i // (HD/4)
    (h for the first quarter, w for the second); dims i and i + HD/2 share it.
    """
    t = tl.program_id(0)
    h = tl.program_id(1)  # 0 .. 2H-1
    i = tl.arange(0, HALF_P)
    ok = i < HD // 2
    Q: tl.constexpr = HD // 4
    axis = i // Q
    f = (i % Q).to(tl.float32)
    pos = tl.load(POS + t * 2 + axis, mask=ok, other=0).to(tl.float32)
    ang = pos * tl.exp(-(2.0 * f / (HD // 2)) * tl.log(theta))
    cos = tl.cos(ang)
    sin = tl.sin(ang)
    base = QKV + t * stride_t + h * stride_h
    a = tl.load(base + i, mask=ok, other=0.0).to(tl.float32)
    b = tl.load(base + HD // 2 + i, mask=ok, other=0.0).to(tl.float32)
    tl.store(base + i, (a * cos - b * sin).to(QKV.dtype.element_ty), mask=ok)
    tl.store(base + HD // 2 + i, (b * cos + a * sin).to(QKV.dtype.element_ty), mask=ok)


@triton.jit
def _rope_1d(QKV, stride_t, stride_h, pos0, HD: tl.constexpr, theta):
    """Rotate-half RoPE at position pos0 + row on head program_id(1) of each row."""
    t = tl.program_id(0)
    h = tl.program_id(1)
    i = tl.arange(0, HD // 2)
    ang = (pos0 + t).to(tl.float32) * tl.exp(
        -(2.0 * i.to(tl.float32) / HD) * tl.log(theta)
    )
    cos = tl.cos(ang)
    sin = tl.sin(ang)
    base = QKV + t * stride_t + h * stride_h
    a = tl.load(base + i).to(tl.float32)
    b = tl.load(base + HD // 2 + i).to(tl.float32)
    tl.store(base + i, (a * cos - b * sin).to(QKV.dtype.element_ty))
    tl.store(base + HD // 2 + i, (b * cos + a * sin).to(QKV.dtype.element_ty))


def rope_1d(qk, num_heads, head_dim, theta, pos0=0):
    """In place on the first num_heads heads of each row of qk (q and k heads)."""
    launch(
        _rope_1d,
        (qk.shape[0], num_heads),
        qk,
        qk.stride(0),
        head_dim,
        pos0,
        HD=head_dim,
        theta=float(theta),
        num_warps=1,
    )
    return qk


def rope_2d(qkv, pos_hw, num_heads, head_dim, theta=10000.0):
    """qkv [T, 3 * H * hd] (q, k, v head-major); pos_hw [T, 2] int32."""
    t = qkv.shape[0]
    launch(
        _rope_2d,
        (t, 2 * num_heads),
        qkv,
        pos_hw,
        qkv.stride(0),
        head_dim,
        H=num_heads,
        HD=head_dim,
        HALF_P=triton.next_power_of_2(head_dim // 2),
        theta=float(theta),
        num_warps=1,
    )
    return qkv


@triton.jit
def _attn(
    Q,
    K,
    V,
    O,
    BLK_SEQ,
    BLK_START,
    CU,
    stride_q,
    stride_k,
    stride_v,
    stride_o,
    scale,
    HD: tl.constexpr,
    HDP: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    CAUSAL: tl.constexpr,
    WINDOW: tl.constexpr,
):
    """WINDOW > 0 (with CAUSAL): row i sees keys j with i - WINDOW < j <= i."""
    blk = tl.program_id(0)
    h = tl.program_id(1)
    seq = tl.load(BLK_SEQ + blk)
    if seq < 0:
        return
    s0 = tl.load(CU + seq)
    s1 = tl.load(CU + seq + 1)
    q0 = s0 + tl.load(BLK_START + blk)
    rm = q0 + tl.arange(0, BM)
    m_ok = rm < s1
    d = tl.arange(0, HDP)
    d_ok = d < HD
    q = tl.load(
        Q + rm[:, None] * stride_q + h * HD + d[None, :],
        mask=m_ok[:, None] & d_ok[None, :],
        other=0.0,
    ).to(tl.float16)
    m_i = tl.full([BM], float("-inf"), tl.float32)
    l_i = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, HDP], tl.float32)
    lo = s0
    hi = s1
    if CAUSAL:
        hi = tl.minimum(s1, q0 + BM)
        if WINDOW > 0:
            lo = tl.maximum(s0, q0 - WINDOW + 1)
    for n0 in range(lo, hi, BN):
        rn = n0 + tl.arange(0, BN)
        n_ok = rn < hi
        k = tl.load(
            K + rn[None, :] * stride_k + h * HD + d[:, None],
            mask=n_ok[None, :] & d_ok[:, None],
            other=0.0,
        ).to(tl.float16)
        s = tl.dot(q, k) * scale
        vis = n_ok[None, :]
        if CAUSAL:
            vis = vis & (rn[None, :] <= rm[:, None])
            if WINDOW > 0:
                vis = vis & (rn[None, :] > rm[:, None] - WINDOW)
        s = tl.where(vis, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(
            m_new == float("-inf"), 0.0, m_new
        )  # rows with nothing visible yet
        p = tl.exp2(s - m_safe[:, None])
        alpha = tl.exp2(m_i - m_safe)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(
            V + rn[:, None] * stride_v + h * HD + d[None, :],
            mask=n_ok[:, None] & d_ok[None, :],
            other=0.0,
        ).to(tl.float16)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v)
        m_i = m_new
    out = acc / l_i[:, None]
    tl.store(
        O + rm[:, None] * stride_o + h * HD + d[None, :],
        out.to(O.dtype.element_ty),
        mask=m_ok[:, None] & d_ok[None, :],
    )


def varlen_blocks(cu_seqlens, bm, device):
    """Host-side (program -> sequence, first row) map for attention."""
    seq, start = [], []
    for i in range(len(cu_seqlens) - 1):
        n = cu_seqlens[i + 1] - cu_seqlens[i]
        for s in range(0, n, bm):
            seq.append(i)
            start.append(s)
    return (
        h2d(seq, device=device),
        h2d(start, device=device),
        h2d(cu_seqlens, device=device),
    )


def attention(
    q,
    k,
    v,
    out,
    cu_seqlens,
    num_heads,
    head_dim,
    blocks=None,
    bm=64,
    bn=64,
    causal=False,
    window=0,
):
    """Attention within each [cu[i], cu[i+1]) segment (non-causal by default;
    causal, optionally a sliding window of `window` keys).

    q/k/v/out are [T, H * hd] views (row strides may differ, e.g. slices of qkv).
    """
    if blocks is None:
        blocks = varlen_blocks(cu_seqlens, bm, q.device)
    bseq, bstart, cu = blocks
    launch(
        _attn,
        (bseq.shape[0], num_heads),
        q,
        k,
        v,
        out,
        bseq,
        bstart,
        cu,
        q.stride(0),
        k.stride(0),
        v.stride(0),
        out.stride(0),
        head_dim**-0.5 * 1.4426950408889634,
        HD=head_dim,
        HDP=triton.next_power_of_2(head_dim),
        BM=bm,
        BN=bn,
        CAUSAL=causal,
        WINDOW=window,
        num_warps=4,
        num_stages=1,
    )
    return out


@triton.jit
def _conv2d_s2(
    X,
    W,
    B,
    Y,
    NB,
    C,
    H,
    Wd,
    OH,
    OW,
    O,
    ACT: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    W_MAJOR: tl.constexpr,
):
    """3x3 stride-2 pad-1 conv as implicit GEMM: rows (b, oh, ow), cols o, K = (c, kh, kw).

    W_MAJOR stores [B, OW, O, OH] (the audio encoder's (time, channel x freq) rows)
    instead of [B, O, OH, OW]."""
    rm = tl.program_id(1) * BM + tl.arange(0, BM)
    rn = tl.program_id(0) * BN + tl.arange(0, BN)
    M = NB * OH * OW
    m_ok = rm < M
    n_ok = rn < O
    b = rm // (OH * OW)
    oh = (rm // OW) % OH
    ow = rm % OW
    KT = C * 9
    acc = tl.zeros([BM, BN], tl.float32)
    for k0 in range(0, KT, BK):
        kk = k0 + tl.arange(0, BK)
        k_ok = kk < KT
        c = kk // 9
        kh = (kk % 9) // 3
        kw = kk % 3
        ih = oh[:, None] * 2 - 1 + kh[None, :]
        iw = ow[:, None] * 2 - 1 + kw[None, :]
        ok = (
            m_ok[:, None] & k_ok[None, :] & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < Wd)
        )
        x = tl.load(
            X + ((b[:, None] * C + c[None, :]) * H + ih) * Wd + iw, mask=ok, other=0.0
        )
        w = tl.load(
            W + rn[:, None] * KT + kk[None, :],
            mask=n_ok[:, None] & k_ok[None, :],
            other=0.0,
        )
        acc += tl.dot(x.to(tl.float16), tl.trans(w.to(tl.float16)))
    acc += tl.load(B + rn, mask=n_ok, other=0.0).to(tl.float32)[None, :]
    acc = _gelu(acc, ACT)
    if W_MAJOR:
        dst = ((b[:, None] * OW + ow[:, None]) * O + rn[None, :]) * OH + oh[:, None]
    else:
        dst = ((b[:, None] * O + rn[None, :]) * OH + oh[:, None]) * OW + ow[:, None]
    tl.store(Y + dst, acc.to(Y.dtype.element_ty), mask=m_ok[:, None] & n_ok[None, :])


def conv2d_s2(x, w, b, act=GELU_ERF, out_dtype=torch.float16, w_major=False):
    """x [B, C, H, W] contiguous -> [B, O, ceil(H/2), ceil(W/2)] (or [B, OW, O, OH]
    with w_major); w [O, C, 3, 3]."""
    nb, c, h, wd = x.shape
    o = w.shape[0]
    oh, ow = (h + 1) // 2, (wd + 1) // 2
    assert x.is_contiguous()
    shape = (nb, ow, o, oh) if w_major else (nb, o, oh, ow)
    out = torch.empty(shape, dtype=out_dtype, device=x.device)
    bm, bn, bk = 64, 64, 32
    launch(
        _conv2d_s2,
        (triton.cdiv(o, bn), triton.cdiv(nb * oh * ow, bm)),
        x,
        w.reshape(o, -1),
        b,
        out,
        nb,
        c,
        h,
        wd,
        oh,
        ow,
        o,
        ACT=act,
        BM=bm,
        BN=bn,
        BK=bk,
        W_MAJOR=w_major,
        num_warps=4,
    )
    return out


@triton.jit
def _gather(
    T,
    IDX,
    WTS,
    Y,
    R,
    stride_t,
    stride_y,
    rows_t,
    N,
    NSRC: tl.constexpr,
    WEIGHTED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Y[r] = sum_j WTS[j, r] * T[IDX[j, r]] (or T[IDX[0, r]])."""
    r = tl.program_id(0)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    ok = c < N
    acc = tl.zeros([BLOCK], tl.float32)
    for j in tl.static_range(NSRC):
        i = tl.minimum(tl.maximum(tl.load(IDX + j * R + r), 0), rows_t - 1).to(tl.int64)
        v = tl.load(T + i * stride_t + c, mask=ok, other=0.0).to(tl.float32)
        if WEIGHTED:
            v *= tl.load(WTS + j * R + r)
        acc += v
    tl.store(Y + r * stride_y + c, acc.to(Y.dtype.element_ty), mask=ok)


def gather(table, idx, wts=None, out=None, out_dtype=torch.float32):
    """idx [S, R] (S sources per row, summed with wts [S, R]) or [R]."""
    if idx.dim() == 1:
        idx = idx[None]
    s, r = idx.shape
    n = table.shape[1]
    if out is None:
        out = torch.empty(r, n, dtype=out_dtype, device=table.device)
    launch(
        _gather,
        (r, triton.cdiv(n, 1024)),
        table,
        idx.contiguous(),
        wts,
        out,
        r,
        table.stride(0),
        out.stride(0),
        table.shape[0],
        n,
        NSRC=s,
        WEIGHTED=wts is not None,
        BLOCK=1024,
        num_warps=4,
    )
    return out


@triton.jit
def _scatter_rows(
    SRC,
    ROWS,
    DST,
    stride_s,
    stride_d,
    rows_d,
    N,
    ADD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """DST[ROWS[r]] (+)= SRC[r]; rows outside DST are skipped."""
    r = tl.program_id(0)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    d = tl.load(ROWS + r)
    ok = (c < N) & (d >= 0) & (d < rows_d)
    v = tl.load(SRC + r * stride_s + c, mask=ok, other=0.0).to(tl.float32)
    dst = DST + d.to(tl.int64) * stride_d + c
    if ADD:
        v += tl.load(dst, mask=ok, other=0.0).to(tl.float32)
    tl.store(dst, v.to(DST.dtype.element_ty), mask=ok)


def scatter_rows(src, rows, dst, add=False):
    r, n = src.shape
    launch(
        _scatter_rows,
        (r, triton.cdiv(n, 1024)),
        src,
        rows,
        dst,
        src.stride(0),
        dst.stride(0),
        dst.shape[0],
        n,
        ADD=add,
        BLOCK=1024,
        num_warps=4,
    )
    return dst


def sinusoids(length, channels, max_timescale=10000):
    """The audio encoder's fixed position table (fp32), built once at load."""
    inc = math.log(max_timescale) / (channels // 2 - 1)
    inv = torch.exp(-inc * torch.arange(channels // 2).float())
    t = torch.arange(length)[:, None].float() * inv[None, :]
    return torch.cat([torch.sin(t), torch.cos(t)], 1)


@triton.jit
def _conv1d(
    X,
    W,
    B,
    A,
    IB,
    R,
    Y,
    T,
    C,
    N,
    SHIFT,
    stride_x,
    stride_r,
    stride_y,
    KT: tl.constexpr,
    DIL: tl.constexpr,
    SNAKE: tl.constexpr,
    HAS_RES: tl.constexpr,
    CLAMP: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """Causal conv1d, channel-last, as an implicit GEMM.

    y[t - SHIFT, n] = b[n] + sum_{k, c} W[n, k * C + c] * f(x[t - (KT-1-k) * DIL, c])
    for t >= SHIFT, x rows < 0 being zero; f = SnakeBeta (x + IB * sin(A * x)^2,
    A = exp(alpha), IB = 1 / (exp(beta) + 1e-9)) when SNAKE, else identity.
    C must be a multiple of BK (each K step stays within one tap)."""
    rm = tl.program_id(1) * BM + tl.arange(0, BM)
    rn = tl.program_id(0) * BN + tl.arange(0, BN)
    m_ok = rm < T
    n_ok = rn < N
    acc = tl.zeros([BM, BN], tl.float32)
    for k0 in range(0, KT * C, BK):
        tap = k0 // C
        c = (k0 % C) + tl.arange(0, BK)
        src = rm - (KT - 1 - tap) * DIL
        ok = m_ok & (src >= 0)
        x = tl.load(
            X + src[:, None] * stride_x + c[None, :], mask=ok[:, None], other=0.0
        )
        x = x.to(tl.float32)
        if SNAKE:
            s = tl.sin(x * tl.load(A + c).to(tl.float32)[None, :])
            x = x + tl.load(IB + c).to(tl.float32)[None, :] * s * s
        w = tl.load(
            W + rn[:, None] * (KT * C) + k0 + tl.arange(0, BK)[None, :],
            mask=n_ok[:, None],
            other=0.0,
        )
        acc += tl.dot(x.to(w.dtype), tl.trans(w))
    acc += tl.load(B + rn, mask=n_ok, other=0.0).to(tl.float32)[None, :]
    out_ok = (m_ok & (rm >= SHIFT))[:, None] & n_ok[None, :]
    ro = rm - SHIFT
    if HAS_RES:
        acc += tl.load(
            R + ro[:, None] * stride_r + rn[None, :], mask=out_ok, other=0.0
        ).to(tl.float32)
    if CLAMP:
        acc = tl.minimum(tl.maximum(acc, -1.0), 1.0)
    tl.store(
        Y + ro[:, None] * stride_y + rn[None, :],
        acc.to(Y.dtype.element_ty),
        mask=out_ok,
    )


@triton.jit
def _snake(X, A, IB, Y, T, C, stride_x, stride_y, BT: tl.constexpr, BC: tl.constexpr):
    """SnakeBeta: y = x + IB * sin(A * x)^2 (A = exp(alpha), IB = 1 / (exp(beta) + 1e-9))."""
    rt = tl.program_id(0) * BT + tl.arange(0, BT)
    rc = tl.program_id(1) * BC + tl.arange(0, BC)
    ok = (rt < T)[:, None] & (rc < C)[None, :]
    x = tl.load(X + rt[:, None] * stride_x + rc[None, :], mask=ok, other=0.0).to(
        tl.float32
    )
    s = tl.sin(x * tl.load(A + rc, mask=rc < C, other=0.0)[None, :])
    y = x + tl.load(IB + rc, mask=rc < C, other=0.0)[None, :] * s * s
    tl.store(
        Y + rt[:, None] * stride_y + rc[None, :], y.to(Y.dtype.element_ty), mask=ok
    )


def snake(x, a, ib, out_dtype=torch.bfloat16):
    t, c = x.shape
    out = torch.empty(t, c, dtype=out_dtype, device=x.device)
    launch(
        _snake,
        (triton.cdiv(t, 64), triton.cdiv(c, 64)),
        x,
        a,
        ib,
        out,
        t,
        c,
        x.stride(0),
        out.stride(0),
        BT=64,
        BC=64,
        num_warps=4,
    )
    return out


def conv1d(
    x,
    w,
    b,
    taps,
    dil=1,
    shift=0,
    snake=None,
    res=None,
    clamp=False,
    out_dtype=torch.bfloat16,
):
    """x [T, C] -> [T - shift, N]; w [N, taps * C] (tap-major); snake = (A, IB) or None.

    SnakeBeta runs as its own pass: fused into the conv's operand load it would be
    recomputed per tap and per N tile. Tiles from the bench/conv_bench.py sweep on
    the Code2Wav shapes."""
    if snake is not None:
        x = globals()["snake"](x, *snake)
    t, c = x.shape
    n = w.shape[0]
    bk = 32
    assert c % bk == 0 and w.shape[1] == taps * c and x.stride(1) == 1
    out = torch.empty(t - shift, n, dtype=out_dtype, device=x.device)
    small = t < 1024
    bm = 64 if small else 128
    bn = 32 if (n <= 96 or small) else (64 if n <= 192 else 128)
    launch(
        _conv1d,
        (triton.cdiv(n, bn), triton.cdiv(t, bm)),
        x,
        w,
        b,
        b,
        b,
        res,
        out,
        t,
        c,
        n,
        shift,
        x.stride(0),
        0 if res is None else res.stride(0),
        out.stride(0),
        KT=taps,
        DIL=dil,
        SNAKE=False,
        HAS_RES=res is not None,
        CLAMP=clamp,
        BM=bm,
        BN=bn,
        BK=bk,
        num_warps=4,
        num_stages=1,
    )
    return out


@triton.jit
def _dwconv7(X, W, B, Y, T, C, stride_x, stride_y, BT: tl.constexpr, BC: tl.constexpr):
    """Depthwise causal conv, kernel 7: y[t, c] = b[c] + sum_k w[c, k] x[t - 6 + k, c]."""
    rt = tl.program_id(0) * BT + tl.arange(0, BT)
    rc = tl.program_id(1) * BC + tl.arange(0, BC)
    c_ok = rc < C
    acc = tl.zeros([BT, BC], tl.float32)
    for k in tl.static_range(7):
        src = rt - 6 + k
        ok = (src >= 0) & (rt < T)
        x = tl.load(
            X + src[:, None] * stride_x + rc[None, :],
            mask=ok[:, None] & c_ok[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += x * tl.load(W + rc * 7 + k, mask=c_ok, other=0.0).to(tl.float32)[None, :]
    acc += tl.load(B + rc, mask=c_ok, other=0.0).to(tl.float32)[None, :]
    tl.store(
        Y + rt[:, None] * stride_y + rc[None, :],
        acc.to(Y.dtype.element_ty),
        mask=(rt < T)[:, None] & c_ok[None, :],
    )


def dwconv7(x, w, b, out_dtype=torch.float32):
    t, c = x.shape
    out = torch.empty(t, c, dtype=out_dtype, device=x.device)
    launch(
        _dwconv7,
        (triton.cdiv(t, 32), triton.cdiv(c, 128)),
        x,
        w,
        b,
        out,
        t,
        c,
        x.stride(0),
        out.stride(0),
        BT=32,
        BC=128,
        num_warps=4,
    )
    return out
