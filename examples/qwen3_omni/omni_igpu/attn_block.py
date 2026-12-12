"""Fused decode attention block for Qwen3-MoE layers (Thinker), bf16 KV cache.

One launch replaces, per layer and decode step: q_norm, k_norm, MRoPE, the KV
cache write and the attention itself; kv_decode's merge kernel follows.

Input is the qkv_proj output. Each program owns (sequence, kv head, segment of
SEG_TOKENS keys) and all GQA query heads of that kv head. It normalizes and
rotates those q heads in registers, attends over its segment of the cache, and
the program whose segment holds the current token also normalizes/rotates that
token's k, takes it and v from registers (the cache slot is not written yet, and
no other program reads it), then writes both into the cache.

Math follows vLLM's RMSNorm and interleaved MRoPE (bf16 products and sums for
the rotation).

Safety: the cache store is the only write outside the workspace. It is skipped
for PAD_SLOT_ID (-1) and for any slot outside the cache; positions are clamped
to the rotary table. An unguarded store at slot -1 can hang the whole APU, so
keep these guards.
"""

import torch
import triton
import triton.language as tl

from .launch import launch

from .paged_attention import LOG2E, alignment, merge_segments


@triton.jit
def _norm_rope(x, w, cos, sin, d, EPS: tl.constexpr, HD: tl.constexpr):
    """RMSNorm over the last dim (fp32), then neox rotation with the given cos/sin."""
    z = (x * tl.rsqrt(tl.sum(x * x, -1, keep_dims=True) / HD + EPS) * w).to(tl.bfloat16)
    partner = tl.gather(
        z, tl.broadcast_to(((d + HD // 2) % HD)[None, :], z.shape), axis=1
    )
    a = z * cos
    b = partner * sin
    return tl.where(d[None, :] < HD // 2, a - b, a + b)


@triton.jit
def _attn_block_decode(
    QKV,
    QW,
    KW,
    COS_SIN,
    POS,
    KC,
    VC,
    SLOT,
    BT,
    SEQ_LENS,
    ACC,
    MAX,
    SUM,
    stride_qkv,
    stride_pos,
    stride_cs,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_bt,
    stride_at,
    stride_ah,
    stride_ag,
    stride_mt,
    stride_mh,
    qk_scale,
    QH: tl.constexpr,
    KH: tl.constexpr,
    GQA: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HD: tl.constexpr,
    BS: tl.constexpr,
    TILE: tl.constexpr,
    SEG_TOKENS: tl.constexpr,
    EPS: tl.constexpr,
    SH: tl.constexpr,
    SW: tl.constexpr,
    KV_ALIGN: tl.constexpr,
    num_slots,
    max_pos,
):
    seq = tl.program_id(0)
    kvh = tl.program_id(1)
    seg = tl.program_id(2)
    seq_len = tl.load(SEQ_LENS + seq)
    start = seg * SEG_TOKENS
    if start >= seq_len:
        return
    end = tl.minimum(start + SEG_TOKENS, seq_len)
    cur = seq_len - 1  # the token being decoded
    owner = cur < end  # this segment holds it

    d = tl.arange(0, HD)
    # interleaved MRoPE: which of (t, h, w) positions drives each rotary index
    index = d % (HD // 2)
    axis = tl.where(
        (index % 3 == 1) & (index <= 3 * SH),
        1,
        tl.where((index % 3 == 2) & (index <= 3 * SW), 2, 0),
    )
    pos = tl.minimum(tl.maximum(tl.load(POS + axis * stride_pos + seq), 0), max_pos - 1)
    cos = tl.load(COS_SIN + pos * stride_cs + index)[None, :]
    sin = tl.load(COS_SIN + pos * stride_cs + HD // 2 + index)[None, :]

    rows = tl.arange(0, BLOCK_H)
    row_ok = rows < GQA
    heads = kvh * GQA + rows
    row = QKV + seq * stride_qkv
    x = tl.load(
        row + heads[:, None] * HD + d[None, :], mask=row_ok[:, None], other=0.0
    ).to(tl.float32)
    q = _norm_rope(x, tl.load(QW + d).to(tl.float32)[None, :], cos, sin, d, EPS, HD)

    m_i = tl.full([BLOCK_H], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_H], tl.float32)
    acc = tl.zeros([BLOCK_H, HD], tl.float32)
    stop = tl.minimum(end, cur)  # cached keys only
    t = tl.arange(0, TILE)
    for base in range(start, stop, TILE):
        tok = base + t
        ok = tok < stop
        blk = tl.load(BT + seq * stride_bt + tok // BS, mask=ok, other=0)
        kv_off = tl.multiple_of(
            blk * stride_kb + (tok % BS) * stride_ks + kvh * stride_kh, KV_ALIGN
        )
        k = tl.load(KC + kv_off[None, :] + d[:, None], mask=ok[None, :], other=0.0)
        s = tl.dot(q, k) * qk_scale
        s = tl.where(ok[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp2(s - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(VC + kv_off[:, None] + d[None, :], mask=ok[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    if owner:
        kx = tl.load(row + (QH + kvh) * HD + d[None, :]).to(tl.float32)
        k_new = _norm_rope(
            kx, tl.load(KW + d).to(tl.float32)[None, :], cos, sin, d, EPS, HD
        )
        v_new = tl.load(row + (QH + KH + kvh) * HD + d[None, :])
        s_new = tl.sum(q.to(tl.float32) * k_new.to(tl.float32), 1) * qk_scale
        m_new = tl.maximum(m_i, s_new)
        p_new = tl.exp2(s_new - m_new)
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + p_new
        acc = acc * alpha[:, None] + p_new[:, None] * v_new.to(tl.float32)
        m_i = m_new
        # PAD_SLOT_ID (-1) means "do not cache", as in vLLM's reshape_and_cache.
        # Writing it anyway is an out-of-bounds store that can hang the whole APU, so
        # any slot outside the cache is refused, not just -1.
        slot = tl.load(SLOT + seq)
        if (slot >= 0) & (slot < num_slots):
            dst = (slot // BS) * stride_kb + (slot % BS) * stride_ks + kvh * stride_kh
            tl.store(KC + dst + d[None, :], k_new)
            tl.store(VC + dst + d[None, :], v_new)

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


def attn_block_decode(
    qkv,
    q_weight,
    k_weight,
    eps,
    cos_sin,
    positions,
    mrope_section,
    k_cache,
    v_cache,
    slot_mapping,
    block_table,
    seq_lens,
    num_heads,
    num_kv_heads,
    scale,
    ws,
    out,
    tile=16,
    num_warps=2,
):
    """qkv [n, (QH + 2 KH) * hd] -> out [n, QH * hd]; also writes k/v at slot_mapping.

    positions is [3, n] (MRoPE t/h/w). seq_lens include the token being decoded.
    """
    n = seq_lens.shape[0]
    hd = q_weight.shape[0]
    gqa = num_heads // num_kv_heads
    launch(
        _attn_block_decode,
        (n, num_kv_heads, ws.max_segs),
        qkv,
        q_weight,
        k_weight,
        cos_sin,
        positions,
        k_cache,
        v_cache,
        slot_mapping,
        block_table,
        seq_lens,
        ws.acc,
        ws.max,
        ws.sum,
        qkv.stride(0),
        positions.stride(0),
        cos_sin.stride(0),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        block_table.stride(0),
        ws.acc.stride(0),
        ws.acc.stride(1),
        ws.acc.stride(2),
        ws.max.stride(0),
        ws.max.stride(1),
        scale * LOG2E,
        QH=num_heads,
        KH=num_kv_heads,
        GQA=gqa,
        BLOCK_H=max(16, triton.next_power_of_2(gqa)),
        HD=hd,
        BS=k_cache.shape[1],
        TILE=tile,
        SEG_TOKENS=ws.seg_tokens,
        EPS=eps,
        SH=mrope_section[1],
        SW=mrope_section[2],
        KV_ALIGN=alignment(k_cache),
        num_slots=k_cache.shape[0] * k_cache.shape[1],
        max_pos=cos_sin.shape[0],
        num_warps=num_warps,
    )
    o = out.view(n, num_heads, hd)
    launch(
        merge_segments,
        (n, num_heads),
        ws.acc,
        ws.max,
        ws.sum,
        seq_lens,
        None,
        o,
        ws.acc.stride(0),
        ws.acc.stride(1),
        ws.acc.stride(2),
        ws.max.stride(0),
        ws.max.stride(1),
        o.stride(0),
        o.stride(1),
        HD=hd,
        SEG_TOKENS=ws.seg_tokens,
        NSEG_P2=triton.next_power_of_2(ws.max_segs),
        VARLEN=False,
    )
    return out
