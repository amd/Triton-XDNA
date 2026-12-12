"""Paged causal attention over vLLM's TRITON_ATTN KV cache, decode and prefill.

Cache layout is whatever vLLM's backend hands to unified_attention:
  q            [num_tokens, num_q_heads, head_dim]
  k/v cache    [num_blocks, block_size, num_kv_heads, head_dim(+4)]  bf16, or
               int8 for kv_decode
  k/v scales   [num_blocks, block_size, num_kv_heads]  fp32, int8 caches only
               (vLLM stores each slot's scale inline after its int8 values, which
               is why the int8 row is head_dim + 4 bytes and only 8-byte aligned)
  block_table  [num_seqs, max_blocks] int32;  seq_lens [num_seqs] int32

kv_decode: one query token per sequence. A program owns (sequence, kv head,
segment of SEG_TOKENS keys) and every query head of that kv head's GQA group,
so each K/V byte is read once; a second kernel merges the segment partials.

kv_prefill: varlen query chunks over a cached prefix. A program owns BLOCK_Q
query tokens x GQA heads of one kv head, so every K/V tile is shared by that
many rows (vLLM's kernel uses 2 tokens x 8 heads). Keys before the block's first
query are visible to every row and skip the causal mask.

int8 caches (kv_decode): Q stays bf16; K/V convert via fp32 with truncation to
bf16 (exact for int8, and cheaper than the default round-to-nearest conversion).
"""

import torch
import triton
import triton.language as tl

from .launch import launch

LOG2E = 1.4426950408889634


def alignment(cache):
    """Largest power-of-two element alignment (<= 16) of every cache row start.

    Triton only infers alignment from strides that are multiples of 16; vLLM's
    int8 rows (hd + 4 bytes) need the hint or loads degrade to single bytes.
    """
    a = 16
    for st in cache.stride()[:3]:
        while st % a:
            a //= 2
    return a


class DecodeWorkspace:
    """Segment partials, allocated once for the largest batch and context.

    Decode kernels launch a fixed grid of max_segs segments (segments past a
    sequence's end exit at once), so the launch does not depend on the host-side
    max_seq_len and stays valid under graph capture.
    """

    def __init__(self, max_seqs, num_heads, head_dim, max_seq_len, seg_tokens, device):
        self.seg_tokens = seg_tokens
        self.max_segs = triton.cdiv(max_seq_len, seg_tokens)
        self.acc = torch.empty(
            max_seqs,
            num_heads,
            self.max_segs,
            head_dim,
            dtype=torch.float32,
            device=device,
        )
        self.max = torch.empty(
            max_seqs, num_heads, self.max_segs, dtype=torch.float32, device=device
        )
        self.sum = torch.empty_like(self.max)


@triton.jit
def _decode_segments(
    Q,
    K,
    V,
    KS,
    VS,
    BT,
    SEQ_LENS,
    CU_Q,
    ACC,
    MAX,
    SUM,
    stride_qt,
    stride_qh,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_sb,
    stride_ss,
    stride_sh,
    stride_bt,
    stride_at,
    stride_ah,
    stride_ag,
    stride_mt,
    stride_mh,
    qk_scale,
    GQA: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HD: tl.constexpr,
    BS: tl.constexpr,
    TILE: tl.constexpr,
    SEG_TOKENS: tl.constexpr,
    QUANT: tl.constexpr,
    VARLEN: tl.constexpr,
    KV_ALIGN: tl.constexpr,
):
    seq = tl.program_id(0)
    kvh = tl.program_id(1)
    seg = tl.program_id(2)
    q_row = seq
    if VARLEN:  # mixed batch: only sequences with exactly one query token
        q_row = tl.load(CU_Q + seq)
        if tl.load(CU_Q + seq + 1) - q_row != 1:
            return
    seq_len = tl.load(SEQ_LENS + seq)
    start = seg * SEG_TOKENS
    if start >= seq_len:
        return
    end = tl.minimum(start + SEG_TOKENS, seq_len)

    rows = tl.arange(0, BLOCK_H)
    row_ok = rows < GQA
    heads = kvh * GQA + rows
    d = tl.arange(0, HD)
    q = tl.load(
        Q + q_row * stride_qt + heads[:, None] * stride_qh + d[None, :],
        mask=row_ok[:, None],
        other=0.0,
    )

    m_i = tl.full([BLOCK_H], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_H], tl.float32)
    acc = tl.zeros([BLOCK_H, HD], tl.float32)
    t = tl.arange(0, TILE)
    for base in range(start, end, TILE):
        tok = base + t
        ok = tok < end
        blk = tl.load(BT + seq * stride_bt + tok // BS, mask=ok, other=0)
        slot = tok % BS
        kv_off = tl.multiple_of(
            blk * stride_kb + slot * stride_ks + kvh * stride_kh, KV_ALIGN
        )
        k = tl.load(K + kv_off[:, None] + d[None, :], mask=ok[:, None], other=0)
        if QUANT:
            s_off = blk * stride_sb + slot * stride_ss + kvh * stride_sh
            ks = tl.load(KS + s_off, mask=ok, other=0.0)
            kb = k.to(tl.float32).to(tl.bfloat16, fp_downcast_rounding="rtz")
            s = tl.dot(q, tl.trans(kb)) * (ks * qk_scale)[None, :]
        else:
            s = tl.dot(q, tl.trans(k)) * qk_scale
        s = tl.where(ok[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp2(s - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(V + kv_off[:, None] + d[None, :], mask=ok[:, None], other=0)
        if QUANT:
            vs = tl.load(VS + s_off, mask=ok, other=0.0)
            vb = v.to(tl.float32).to(tl.bfloat16, fp_downcast_rounding="rtz")
            acc = acc * alpha[:, None] + tl.dot((p * vs[None, :]).to(tl.bfloat16), vb)
        else:
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    tl.store(
        ACC
        + seq * stride_at
        + heads[:, None] * stride_ah
        + seg * stride_ag
        + d[None, :],
        acc,
        mask=row_ok[:, None],
    )
    tl.store(MAX + seq * stride_mt + heads * stride_mh + seg, m_i, mask=row_ok)
    tl.store(SUM + seq * stride_mt + heads * stride_mh + seg, l_i, mask=row_ok)


@triton.jit
def merge_segments(
    ACC,
    MAX,
    SUM,
    SEQ_LENS,
    CU_Q,
    OUT,
    stride_at,
    stride_ah,
    stride_ag,
    stride_mt,
    stride_mh,
    stride_ot,
    stride_oh,
    HD: tl.constexpr,
    SEG_TOKENS: tl.constexpr,
    NSEG_P2: tl.constexpr,
    VARLEN: tl.constexpr,
):
    seq = tl.program_id(0)
    head = tl.program_id(1)
    o_row = seq
    if VARLEN:
        o_row = tl.load(CU_Q + seq)
        if tl.load(CU_Q + seq + 1) - o_row != 1:
            return
    nseg = tl.cdiv(tl.load(SEQ_LENS + seq), SEG_TOKENS)
    g = tl.arange(0, NSEG_P2)
    ok = g < nseg
    m = tl.load(
        MAX + seq * stride_mt + head * stride_mh + g, mask=ok, other=float("-inf")
    )
    l = tl.load(SUM + seq * stride_mt + head * stride_mh + g, mask=ok, other=0.0)
    w = tl.where(ok, tl.exp2(m - tl.max(m, 0)), 0.0)
    d = tl.arange(0, HD)
    acc = tl.load(
        ACC + seq * stride_at + head * stride_ah + g[:, None] * stride_ag + d[None, :],
        mask=ok[:, None],
        other=0.0,
    )
    out = tl.sum(acc * w[:, None], 0) / tl.sum(l * w, 0)
    tl.store(
        OUT + o_row * stride_ot + head * stride_oh + d, out.to(OUT.dtype.element_ty)
    )


def kv_decode(
    q,
    k_cache,
    v_cache,
    block_table,
    seq_lens,
    max_seq_len,
    scale,
    ws,
    k_scale=None,
    v_scale=None,
    out=None,
    cu_seqlens_q=None,
    tile=32,
    num_warps=2,
    num_stages=1,
):
    """Decode attention. With cu_seqlens_q, q/out are varlen and only rows of
    sequences with exactly one query token are computed (the rest untouched)."""
    num_heads, hd = q.shape[1], q.shape[2]
    num_seqs = seq_lens.shape[0]
    gqa = num_heads // k_cache.shape[2]
    quant = k_scale is not None
    varlen = cu_seqlens_q is not None
    out = torch.empty_like(q) if out is None else out
    assert max_seq_len <= ws.max_segs * ws.seg_tokens
    sb = k_scale.stride() if quant else (0, 0, 0)
    launch(
        _decode_segments,
        (num_seqs, k_cache.shape[2], ws.max_segs),
        q,
        k_cache,
        v_cache,
        k_scale,
        v_scale,
        block_table,
        seq_lens,
        cu_seqlens_q,
        ws.acc,
        ws.max,
        ws.sum,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        sb[0],
        sb[1],
        sb[2],
        block_table.stride(0),
        ws.acc.stride(0),
        ws.acc.stride(1),
        ws.acc.stride(2),
        ws.max.stride(0),
        ws.max.stride(1),
        scale * LOG2E,
        GQA=gqa,
        BLOCK_H=max(16, triton.next_power_of_2(gqa)),
        HD=hd,
        BS=k_cache.shape[1],
        TILE=tile,
        SEG_TOKENS=ws.seg_tokens,
        QUANT=quant,
        VARLEN=varlen,
        KV_ALIGN=alignment(k_cache),
        num_warps=num_warps,
        num_stages=num_stages,  # Triton's AMD default pipelines this loop worse
    )
    launch(
        merge_segments,
        (num_seqs, num_heads),
        ws.acc,
        ws.max,
        ws.sum,
        seq_lens,
        cu_seqlens_q,
        out,
        ws.acc.stride(0),
        ws.acc.stride(1),
        ws.acc.stride(2),
        ws.max.stride(0),
        ws.max.stride(1),
        out.stride(0),
        out.stride(1),
        HD=hd,
        SEG_TOKENS=ws.seg_tokens,
        NSEG_P2=triton.next_power_of_2(ws.max_segs),
        VARLEN=varlen,
    )
    return out


@triton.jit
def _prefill_tile(
    q,
    m_i,
    l_i,
    acc,
    K,
    V,
    BT,
    seq,
    kvh,
    base,
    end,
    pos,
    d,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_bt,
    qk_scale,
    BS: tl.constexpr,
    TILE: tl.constexpr,
    KV_ALIGN: tl.constexpr,
    MASK: tl.constexpr,
):
    tok = base + tl.arange(0, TILE)
    if MASK:
        ok = tok < end
        blk = tl.load(BT + seq * stride_bt + tok // BS, mask=ok, other=0).to(tl.int64)
    else:
        blk = tl.load(BT + seq * stride_bt + tok // BS).to(tl.int64)
    slot = tok % BS
    kv_off = tl.multiple_of(
        blk * stride_kb + slot * stride_ks + kvh * stride_kh, KV_ALIGN
    )
    # K is loaded as (HD, TILE), already the dot's B operand.
    if MASK:
        k = tl.load(K + kv_off[None, :] + d[:, None], mask=ok[None, :], other=0)
        v = tl.load(V + kv_off[:, None] + d[None, :], mask=ok[:, None], other=0)
    else:
        k = tl.load(K + kv_off[None, :] + d[:, None])
        v = tl.load(V + kv_off[:, None] + d[None, :])
    s = tl.dot(q, k) * qk_scale
    if MASK:
        s = tl.where(ok[None, :] & (tok[None, :] <= pos[:, None]), s, float("-inf"))
    m_new = tl.maximum(m_i, tl.max(s, 1))
    m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
    p = tl.exp2(s - m_safe[:, None])
    alpha = tl.exp2(m_i - m_safe)
    l_i = l_i * alpha + tl.sum(p, 1)
    acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
    return m_new, l_i, acc


@triton.jit
def _prefill(
    Q,
    K,
    V,
    BT,
    CU_Q,
    SEQ_LENS,
    OUT,
    QBLK_SEQ,
    QBLK_START,
    stride_qt,
    stride_qh,
    stride_ot,
    stride_oh,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_bt,
    qk_scale,
    GQA: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    HD: tl.constexpr,
    BS: tl.constexpr,
    TILE: tl.constexpr,
    KV_ALIGN: tl.constexpr,
):
    pid = tl.program_id(0)
    kvh = tl.program_id(1)
    seq = tl.load(QBLK_SEQ + pid)
    if seq < 0:
        return
    q_blk_start = tl.load(QBLK_START + pid)  # offset inside this seq's queries
    q0 = tl.load(CU_Q + seq)
    q_len = tl.load(CU_Q + seq + 1) - q0
    seq_len = tl.load(SEQ_LENS + seq)
    ctx = seq_len - q_len  # cached prefix length

    ROWS: tl.constexpr = BLOCK_Q * GQA
    r = tl.arange(0, ROWS)
    qi = q_blk_start + r // GQA  # query index within seq
    head = kvh * GQA + r % GQA
    row_ok = qi < q_len
    pos = ctx + qi  # absolute position, causal limit
    d = tl.arange(0, HD)
    q = tl.load(
        Q + (q0 + qi)[:, None] * stride_qt + head[:, None] * stride_qh + d[None, :],
        mask=row_ok[:, None],
        other=0.0,
    )

    m_i = tl.full([ROWS], float("-inf"), tl.float32)
    l_i = tl.zeros([ROWS], tl.float32)
    acc = tl.zeros([ROWS, HD], tl.float32)
    last = tl.minimum(ctx + q_blk_start + BLOCK_Q, seq_len)  # keys this block may see
    open_end = ((ctx + q_blk_start) // TILE) * TILE  # visible to every row
    for base in range(0, open_end, TILE):
        m_i, l_i, acc = _prefill_tile(
            q,
            m_i,
            l_i,
            acc,
            K,
            V,
            BT,
            seq,
            kvh,
            base,
            last,
            pos,
            d,
            stride_kb,
            stride_ks,
            stride_kh,
            stride_bt,
            qk_scale,
            BS,
            TILE,
            KV_ALIGN,
            False,
        )
    for base in range(open_end, last, TILE):
        m_i, l_i, acc = _prefill_tile(
            q,
            m_i,
            l_i,
            acc,
            K,
            V,
            BT,
            seq,
            kvh,
            base,
            last,
            pos,
            d,
            stride_kb,
            stride_ks,
            stride_kh,
            stride_bt,
            qk_scale,
            BS,
            TILE,
            KV_ALIGN,
            True,
        )

    out = acc / tl.where(l_i == 0, 1.0, l_i)[:, None]
    tl.store(
        OUT + (q0 + qi)[:, None] * stride_ot + head[:, None] * stride_oh + d[None, :],
        out.to(OUT.dtype.element_ty),
        mask=row_ok[:, None],
    )


def _build_qblocks(cu_seqlens_q, block_q, skip_decode, max_blocks):
    """Map program -> (sequence, first query) on the GPU, without a host sync.

    max_blocks bounds sum(ceil(q_len / block_q)); unused slots get seq = -1.
    """
    q_lens = cu_seqlens_q[1:] - cu_seqlens_q[:-1]
    nblk = (q_lens + block_q - 1) // block_q
    if skip_decode:
        nblk = torch.where(q_lens > 1, nblk, torch.zeros_like(nblk))
    ends = torch.cumsum(nblk, 0)
    idx = torch.arange(max_blocks, device=q_lens.device, dtype=ends.dtype)
    seq = torch.searchsorted(ends, idx, right=True)
    valid = seq < q_lens.numel()
    seq_c = seq.clamp(max=q_lens.numel() - 1)
    first = (idx - (ends[seq_c] - nblk[seq_c])) * block_q
    return (
        torch.where(valid, seq_c, -1).to(torch.int32),
        torch.where(valid, first, 0).to(torch.int32),
    )


def kv_prefill(
    q,
    k_cache,
    v_cache,
    block_table,
    cu_seqlens_q,
    seq_lens,
    scale,
    out,
    skip_decode=False,
    block_q=16,
    tile=32,
    num_warps=8,
    num_stages=1,
    **opts,
):
    """Prefill attention for varlen query chunks. skip_decode leaves rows of
    single-token sequences to kv_decode."""
    num_heads, hd = q.shape[1], q.shape[2]
    num_kv = k_cache.shape[2]
    num_seqs = seq_lens.shape[0]
    max_blocks = q.shape[0] // block_q + num_seqs
    qblk_seq, qblk_start = _build_qblocks(
        cu_seqlens_q, block_q, skip_decode, max_blocks
    )
    launch(
        _prefill,
        (max_blocks, num_kv),
        q,
        k_cache,
        v_cache,
        block_table,
        cu_seqlens_q,
        seq_lens,
        out,
        qblk_seq,
        qblk_start,
        q.stride(0),
        q.stride(1),
        out.stride(0),
        out.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        block_table.stride(0),
        scale * LOG2E,
        GQA=num_heads // num_kv,
        BLOCK_Q=block_q,
        HD=hd,
        BS=k_cache.shape[1],
        TILE=tile,
        KV_ALIGN=alignment(k_cache),
        num_warps=num_warps,
        num_stages=num_stages,
        **opts,
    )
    return out
