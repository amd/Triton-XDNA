"""Qwen3-MoE expert block in Triton: router, top-k, experts, weighted sum.

Expert weights, stacked per layer (gate rows, then up rows, in w13):
  W4A16 (Thinker; packing in kernels.py): w13 = (packed [E, 2I, K // 8] int32,
        scales [E, 2I, K // 32]), w2 = (packed [E, H, I // 8], scales [E, H, I // 32])
  bf16  (Talker): w13 [E, 2I, K], w2 [E, H, I]
Router weight [E, H] fp16 or bf16. Any top-k (the Talker uses 6).

Two paths, same math (gate/up outputs and each expert's down output are rounded
to bf16, as vLLM does):
  decode   few tokens: one program per (token, expert) pair x row tile, GEMV
  prefill  many tokens: pairs sorted by expert into BM-row blocks, then grouped
           GEMMs over the blocks (the sort is Triton too: count, then scatter)

Expert ids are clamped before they index weights, and sorted pair ids are
range-checked before they index activations.
"""

import torch
import triton
import triton.language as tl

from omni_igpu.launch import launch

from . import nn
from .kernels import _dequant, _w4_group_sums


@triton.jit
def _router_topk(
    L,
    t,
    E: tl.constexpr,
    TOPK: tl.constexpr,
    RENORM: tl.constexpr,
    TOPK_P: tl.constexpr,
):
    """softmax -> top-k -> optional renormalization of one token's logits.

    Returns [TOPK_P] ids/weights (TOPK_P = next power of two; extra slots 0)."""
    e = tl.arange(0, E)
    logits = tl.load(L + t * E + e)
    p = tl.exp(logits - tl.max(logits, 0))
    p = p / tl.sum(p, 0)
    j = tl.arange(0, TOPK_P)
    ids = tl.zeros([TOPK_P], tl.int32)
    wts = tl.zeros([TOPK_P], tl.float32)
    for i in tl.static_range(TOPK):
        best = tl.argmax(p, 0)
        ids = tl.where(j == i, best, ids)
        wts = tl.where(j == i, tl.max(p, 0), wts)
        p = tl.where(e == best, -1.0, p)
    if RENORM:
        wts = wts / tl.sum(wts, 0)
    return ids, wts


@triton.jit
def _gate_logits(
    X,
    WG,
    LOGITS,
    stride_x,
    stride_wg,
    E: tl.constexpr,
    K: tl.constexpr,
    BE: tl.constexpr,
    BK: tl.constexpr,
):
    t = tl.program_id(0)
    e = tl.program_id(1) * BE + tl.arange(0, BE)
    acc = tl.zeros([BE], tl.float32)
    for k0 in range(0, K, BK):
        k = k0 + tl.arange(0, BK)
        x = tl.load(X + t * stride_x + k).to(tl.float32)
        w = tl.load(WG + e[:, None] * stride_wg + k[None, :]).to(tl.float32)
        acc += tl.sum(w * x[None, :], 1)
    tl.store(LOGITS + t * E + e, acc)


@triton.jit
def _route(
    LOGITS,
    IDS,
    WTS,
    E: tl.constexpr,
    TOPK: tl.constexpr,
    RENORM: tl.constexpr,
    TOPK_P: tl.constexpr,
):
    t = tl.program_id(0)
    ids, wts = _router_topk(LOGITS, t, E, TOPK, RENORM, TOPK_P)
    j = tl.arange(0, TOPK_P)
    tl.store(IDS + t * TOPK + j, ids, mask=j < TOPK)
    tl.store(WTS + t * TOPK + j, wts, mask=j < TOPK)


# --------------------------------------------------------------------------- decode


@triton.jit
def _gemv_tile(
    W,
    S,
    X,
    rows,
    w_base,
    s_base,
    stride_wn,
    stride_sn,
    k0,
    BN: tl.constexpr,
    BK: tl.constexpr,
    QUANT: tl.constexpr,
):
    """sum over [k0, k0 + BK) of W[rows, k] * x[k] -> [BN] fp32."""
    if not QUANT:
        kk = k0 + tl.arange(0, BK)
        w = tl.load(W + w_base + rows[:, None] * stride_wn + kk[None, :]).to(tl.float32)
        r = tl.sum(w * tl.load(X + kk).to(tl.float32)[None, :], 1)
    else:
        C: tl.constexpr = BK // 8
        G: tl.constexpr = BK // 32
        w = tl.load(
            W
            + w_base
            + rows[:, None] * stride_wn
            + (k0 // 8 + tl.arange(0, C))[None, :]
        )
        s = tl.load(
            S
            + s_base
            + rows[:, None] * stride_sn
            + (k0 // 32 + tl.arange(0, G))[None, :]
        )
        r = tl.sum(_w4_group_sums(w, X + k0, C, G, BN) * s.to(tl.float32), 1)
    return r


@triton.jit
def _dec_gate_up(
    X,
    W13,
    S13,
    IDS,
    ACT,
    stride_x,
    stride_we,
    stride_wn,
    stride_se,
    stride_sn,
    K: tl.constexpr,
    I: tl.constexpr,
    TOPK: tl.constexpr,
    NUM_E: tl.constexpr,
    BK: tl.constexpr,
    BN: tl.constexpr,
    QUANT: tl.constexpr,
):
    pair = tl.program_id(0)
    rows = tl.program_id(1) * BN + tl.arange(0, BN)
    e = tl.load(IDS + pair)
    e = tl.minimum(tl.maximum(e, 0), NUM_E - 1).to(tl.int64)
    xp = X + (pair // TOPK) * stride_x
    g = tl.zeros([BN], tl.float32)
    u = tl.zeros([BN], tl.float32)
    for k0 in range(0, K, BK):
        g += _gemv_tile(
            W13,
            S13,
            xp,
            rows,
            e * stride_we,
            e * stride_se,
            stride_wn,
            stride_sn,
            k0,
            BN,
            BK,
            QUANT,
        )
        u += _gemv_tile(
            W13,
            S13,
            xp,
            rows + I,
            e * stride_we,
            e * stride_se,
            stride_wn,
            stride_sn,
            k0,
            BN,
            BK,
            QUANT,
        )
    g = g.to(tl.bfloat16).to(tl.float32)
    u = u.to(tl.bfloat16).to(tl.float32)
    tl.store(ACT + pair * I + rows, (g / (1.0 + tl.exp(-g)) * u).to(tl.bfloat16))


@triton.jit
def _dec_down(
    ACT,
    W2,
    S2,
    IDS,
    WTS,
    OUT,
    stride_we,
    stride_wn,
    stride_se,
    stride_sn,
    stride_o,
    I: tl.constexpr,
    TOPK: tl.constexpr,
    NUM_E: tl.constexpr,
    BK: tl.constexpr,
    BN: tl.constexpr,
    QUANT: tl.constexpr,
):
    t = tl.program_id(0)
    rows = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros([BN], tl.float32)
    y = tl.zeros([BN], tl.float32)
    KT: tl.constexpr = I // BK
    for it in range(TOPK * KT):
        j = it // KT
        e = tl.load(IDS + t * TOPK + j)
        e = tl.minimum(tl.maximum(e, 0), NUM_E - 1).to(tl.int64)
        y += _gemv_tile(
            W2,
            S2,
            ACT + (t * TOPK + j) * I,
            rows,
            e * stride_we,
            e * stride_se,
            stride_wn,
            stride_sn,
            (it % KT) * BK,
            BN,
            BK,
            QUANT,
        )
        if it % KT == KT - 1:
            acc += tl.load(WTS + t * TOPK + j) * y.to(tl.bfloat16).to(tl.float32)
            y = tl.zeros([BN], tl.float32)
    tl.store(OUT + t * stride_o + rows, acc.to(OUT.dtype.element_ty))


# --------------------------------------------------------------------------- prefill


@triton.jit
def _count(IDS, COUNTS, BLOCK_E, P, max_blocks, BLOCK: tl.constexpr):
    """COUNTS[e] = #pairs routed to expert e; program 0 also resets BLOCK_E to -1."""
    e = tl.program_id(0)
    n = tl.zeros([BLOCK], tl.int32)
    for p0 in range(0, P, BLOCK):
        p = p0 + tl.arange(0, BLOCK)
        n += (tl.load(IDS + p, mask=p < P, other=-1) == e).to(tl.int32)
    tl.store(COUNTS + e, tl.sum(n, 0))
    if e == 0:
        for b0 in range(0, max_blocks, BLOCK):
            b = b0 + tl.arange(0, BLOCK)
            tl.store(BLOCK_E + b, tl.full([BLOCK], -1, tl.int32), mask=b < max_blocks)


@triton.jit
def _scatter(
    IDS,
    COUNTS,
    SORTED,
    INV,
    BLOCK_E,
    P,
    E: tl.constexpr,
    BM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Lay pairs out by expert, each expert's run padded to BM (padding = P);
    INV[pair] = its sorted position."""
    e = tl.program_id(0)
    ee = tl.arange(0, E)
    padded = (tl.load(COUNTS + ee) + BM - 1) // BM * BM
    start = tl.sum(tl.where(ee < e, padded, 0), 0)
    mine = tl.sum(tl.where(ee == e, padded, 0), 0)
    for b in range(0, mine // BM):
        tl.store(BLOCK_E + start // BM + b, e)
    n = 0
    for p0 in range(0, P, BLOCK):
        p = p0 + tl.arange(0, BLOCK)
        hit = tl.load(IDS + p, mask=p < P, other=-1) == e
        pos = start + n + tl.cumsum(hit.to(tl.int32), 0) - 1
        tl.store(SORTED + pos, p, mask=hit)
        tl.store(INV + p, pos, mask=hit)
        n += tl.sum(hit.to(tl.int32), 0)
    for f0 in range(n, mine, BLOCK):
        f = f0 + tl.arange(0, BLOCK)
        tl.store(SORTED + start + f, tl.full([BLOCK], 0, tl.int32) + P, mask=f < mine)


@triton.jit
def _wtile(
    W,
    S,
    rows,
    k0,
    stride_wn,
    stride_sn,
    BN: tl.constexpr,
    BK: tl.constexpr,
    QUANT: tl.constexpr,
):
    """[BN, BK] weight tile for a dot: dequantized fp16, or the bf16 weights."""
    if QUANT:
        w = _dequant(W, S, rows, k0, stride_wn, stride_sn, BN, BK)
    else:
        w = tl.load(W + rows[:, None] * stride_wn + (k0 + tl.arange(0, BK))[None, :])
    return w


@triton.jit
def _grp_gate_up(
    X,
    W13,
    S13,
    SORTED,
    BLOCK_E,
    ACT,
    P,
    stride_x,
    stride_we,
    stride_wn,
    stride_se,
    stride_sn,
    K: tl.constexpr,
    I: tl.constexpr,
    TOPK: tl.constexpr,
    NUM_E: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    QUANT: tl.constexpr,
):
    b = tl.program_id(0)
    e = tl.load(BLOCK_E + b)
    if e < 0:
        return
    e = tl.minimum(e, NUM_E - 1).to(tl.int64)
    pair = tl.load(SORTED + b * BM + tl.arange(0, BM))
    ok = (pair >= 0) & (pair < P)
    tok = tl.where(ok, pair, 0) // TOPK
    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    W = W13 + e * stride_we
    S = S13 + e * stride_se
    g = tl.zeros([BM, BN], tl.float32)
    u = tl.zeros([BM, BN], tl.float32)
    for k0 in range(0, K, BK):
        wg = _wtile(W, S, rn, k0, stride_wn, stride_sn, BN, BK, QUANT)
        wu = _wtile(W, S, rn + I, k0, stride_wn, stride_sn, BN, BK, QUANT)
        x = tl.load(
            X + tok[:, None] * stride_x + (k0 + tl.arange(0, BK))[None, :],
            mask=ok[:, None],
            other=0.0,
        ).to(wg.dtype)
        g += tl.dot(x, tl.trans(wg))
        u += tl.dot(x, tl.trans(wu))
    g = g.to(tl.bfloat16).to(tl.float32)
    u = u.to(tl.bfloat16).to(tl.float32)
    act = (g / (1.0 + tl.exp(-g)) * u).to(tl.bfloat16)
    srow = b * BM + tl.arange(0, BM)  # sorted order: down reads contiguous rows
    tl.store(ACT + srow[:, None] * I + rn[None, :], act, mask=ok[:, None])


@triton.jit
def _grp_down(
    ACT,
    W2,
    S2,
    SORTED,
    BLOCK_E,
    Y,
    P,
    stride_we,
    stride_wn,
    stride_se,
    stride_sn,
    H: tl.constexpr,
    I: tl.constexpr,
    NUM_E: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    QUANT: tl.constexpr,
):
    # the n tiles of a row block are adjacent in launch order (axis 0), so they
    # share the block's activations and its expert's weights in the cache
    b = tl.program_id(1)
    e = tl.load(BLOCK_E + b)
    if e < 0:
        return
    e = tl.minimum(e, NUM_E - 1).to(tl.int64)
    pair = tl.load(SORTED + b * BM + tl.arange(0, BM))
    ok = (pair >= 0) & (pair < P)
    srow = b * BM + tl.arange(0, BM)
    rn = tl.program_id(0) * BN + tl.arange(0, BN)
    W = W2 + e * stride_we
    S = S2 + e * stride_se
    acc = tl.zeros([BM, BN], tl.float32)
    for k0 in range(0, I, BK):
        w = _wtile(W, S, rn, k0, stride_wn, stride_sn, BN, BK, QUANT)
        a = tl.load(
            ACT + srow[:, None] * I + (k0 + tl.arange(0, BK))[None, :],
            mask=ok[:, None],
            other=0.0,
        ).to(w.dtype)
        acc += tl.dot(a, tl.trans(w))
    tl.store(Y + srow[:, None] * H + rn[None, :], acc.to(tl.bfloat16), mask=ok[:, None])


@triton.jit
def _combine(
    Y,
    INV,
    WTS,
    OUT,
    stride_o,
    rows,
    H: tl.constexpr,
    TOPK: tl.constexpr,
    BH: tl.constexpr,
):
    t = tl.program_id(0)
    c = tl.program_id(1) * BH + tl.arange(0, BH)
    acc = tl.zeros([BH], tl.float32)
    for j in range(TOPK):
        r = tl.minimum(tl.maximum(tl.load(INV + t * TOPK + j), 0), rows - 1).to(
            tl.int64
        )
        acc += tl.load(WTS + t * TOPK + j) * tl.load(Y + r * H + c).to(tl.float32)
    tl.store(OUT + t * stride_o + c, acc.to(OUT.dtype.element_ty))


DEC_DOWN_W1 = True  # False: W4 decode down on 4 warps a program (A/B runs)


class MoE:
    """Workspaces for one expert shape, sized for max_tokens per call."""

    def __init__(
        self, num_experts, topk, hidden, inter, renorm, max_tokens, device, bm=64
    ):
        self.E, self.topk, self.H, self.I, self.renorm = (
            num_experts,
            topk,
            hidden,
            inter,
            renorm,
        )
        self.bm = bm
        p = max_tokens * topk
        self.max_blocks = triton.cdiv(p, bm) + num_experts
        f = dict(device=device)
        self.logits = torch.empty(max_tokens, num_experts, dtype=torch.float32, **f)
        self.ids = torch.empty(p, dtype=torch.int32, **f)
        self.wts = torch.empty(p, dtype=torch.float32, **f)
        rows = self.max_blocks * bm  # sorted layout, padding rows included
        self.act = torch.empty(rows, inter, dtype=torch.bfloat16, **f)
        self.y = torch.empty(rows, hidden, dtype=torch.bfloat16, **f)
        self.inv = torch.empty(p, dtype=torch.int32, **f)
        self.counts = torch.empty(num_experts, dtype=torch.int32, **f)
        self.sorted = torch.empty(self.max_blocks * bm, dtype=torch.int32, **f)
        self.block_e = torch.empty(self.max_blocks, dtype=torch.int32, **f)
        self.max_tokens = max_tokens
        # gate_up BN, BK, warps; down BN, BK, warps
        self.grp_cfg = (64, 64, 4, 64, 64, 4)

    def __call__(self, x, gate_w, w13, w2, out, decode_max=8, cfg=None):
        n = x.shape[0]
        assert n <= self.max_tokens
        E, K, I, H, TOPK = self.E, self.H, self.I, self.H, self.topk
        quant = isinstance(w13, tuple)
        if quant:
            (p13, s13), (p2, s2) = w13, w2
            ss13, ss2 = (s13.stride(0), s13.stride(1)), (s2.stride(0), s2.stride(1))
        else:
            p13, p2 = w13, w2
            s13, s2, ss13, ss2 = p13, p2, (0, 0), (0, 0)
        if n > decode_max:  # a tiled matmul; the per-token kernel is slow here
            nn.linear(x, gate_w, out=self.logits[:n])
        else:
            launch(
                _gate_logits,
                (n, E // 16),
                x,
                gate_w,
                self.logits,
                x.stride(0),
                gate_w.stride(0),
                E=E,
                K=K,
                BE=16,
                BK=256,
                num_warps=4,
            )
        launch(
            _route,
            (n,),
            self.logits,
            self.ids,
            self.wts,
            E=E,
            TOPK=TOPK,
            RENORM=self.renorm,
            TOPK_P=triton.next_power_of_2(TOPK),
            num_warps=1,
        )
        if n <= decode_max:
            bn = 16 if n <= 2 else 32
            bk = 256 if n <= 2 else 512
            wg = 4
            if not quant:
                # bf16 experts (the Talker): a whole row of K per load
                bn, bk, wg = 4, 1024, 8
            while K % bk:
                bk //= 2
            bk_d = 256
            while I % bk_d:
                bk_d //= 2
            launch(
                _dec_gate_up,
                (n * TOPK, I // bn),
                x,
                p13,
                s13,
                self.ids,
                self.act,
                x.stride(0),
                p13.stride(0),
                p13.stride(1),
                ss13[0],
                ss13[1],
                K=K,
                I=I,
                TOPK=TOPK,
                NUM_E=E,
                BK=bk,
                BN=bn,
                QUANT=quant,
                num_warps=wg,
            )
            launch(
                _dec_down,
                (n, H // 16),
                self.act,
                p2,
                s2,
                self.ids,
                self.wts,
                out,
                p2.stride(0),
                p2.stride(1),
                ss2[0],
                ss2[1],
                out.stride(0),
                I=I,
                TOPK=TOPK,
                NUM_E=E,
                BK=bk_d,
                BN=16,
                QUANT=quant,
                num_warps=1 if DEC_DOWN_W1 and quant else 4,
            )
            return out
        P = n * TOPK
        launch(
            _count,
            (E,),
            self.ids,
            self.counts,
            self.block_e,
            P,
            self.max_blocks,
            BLOCK=1024,
            num_warps=4,
        )
        launch(
            _scatter,
            (E,),
            self.ids,
            self.counts,
            self.sorted,
            self.inv,
            self.block_e,
            P,
            E=E,
            BM=self.bm,
            BLOCK=1024,
            num_warps=4,
        )
        bn1, bk1, w1, bn2, bk2, w2_ = cfg or self.grp_cfg
        while I % bn1:
            bn1 //= 2
        while H % bn2:
            bn2 //= 2
        launch(
            _grp_gate_up,
            (self.max_blocks, I // bn1),
            x,
            p13,
            s13,
            self.sorted,
            self.block_e,
            self.act,
            P,
            x.stride(0),
            p13.stride(0),
            p13.stride(1),
            ss13[0],
            ss13[1],
            K=K,
            I=I,
            TOPK=TOPK,
            NUM_E=E,
            BM=self.bm,
            BN=bn1,
            BK=bk1,
            QUANT=quant,
            num_warps=w1,
            num_stages=1,
        )
        launch(
            _grp_down,
            (H // bn2, self.max_blocks),
            self.act,
            p2,
            s2,
            self.sorted,
            self.block_e,
            self.y,
            P,
            p2.stride(0),
            p2.stride(1),
            ss2[0],
            ss2[1],
            H=H,
            I=I,
            NUM_E=E,
            BM=self.bm,
            BN=bn2,
            BK=bk2,
            QUANT=quant,
            num_warps=w2_,
            num_stages=1,
        )
        bh = min(1024, H)
        launch(
            _combine,
            (n, H // bh),
            self.y,
            self.inv,
            self.wts,
            out,
            out.stride(0),
            self.y.shape[0],
            H=H,
            TOPK=TOPK,
            BH=bh,
            num_warps=4,
        )
        return out
