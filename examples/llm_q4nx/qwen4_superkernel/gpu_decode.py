# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Qwen4's forward with the rows' state kept on the iGPU: prefill and decode.

`igpu.GpuBackend` answers the engine's products one at a time, each read back
to the host. Here the residual streams, the mixers, the Gated DeltaNet
recurrence, the router and the MoE block are Triton kernels launched back to
back on buffers that stay on the iGPU, and the host waits only where it still
does the work: the attention layers' core and the n-gram block (the engine's
own code), a prompt's grouping of rows by expert, and the logits.

A token is a row of float32 GEMVs. A prompt's rows go through GEMMs that
round their input to bf16 (`igpu._q8_gemm_kernel`), each routed expert once
over the rows routed to it.
"""

import numpy as np
import torch
import triton
import triton.language as tl

import gpu_kernels as gk
from triton.backends.amd_triton_npu.driver_scope import driver_scope

from . import engine as E
from . import igpu as G

W = E.W
DQ, DK = G.DQ, G.DK
DEV = G.DEV
_launch = G._launch


@triton.jit
def _mix_norm_kernel(RES, NORM, INJW, XN, INJP, INJ: tl.constexpr):
    """Stream s of a row of the mixer's input: XN[s] = rmsnorm(RES[s]) *
    NORM[s], and with INJ this stream's part of the HC inject products,
    INJP[s, i]."""
    s = tl.program_id(0)
    row = tl.program_id(1)
    at = s * 2048 + tl.arange(0, 2048)
    x = tl.load(RES + row * 8192 + at)
    xn = x / tl.sqrt(tl.sum(x * x, 0) / 2048 + 1e-6) * tl.load(NORM + at)
    tl.store(XN + row * 8192 + at, xn)
    if INJ:
        for i in range(4):
            part = tl.sum(xn * tl.load(INJW + i * 8192 + at), 0)
            tl.store(INJP + row * 16 + s * 4 + i, part)


@triton.jit
def _mix_out_kernel(XN, GATE, X):
    """X = mean over the streams of XN[s] * sigmoid(GATE[s]): 256 values of
    a row."""
    row = tl.program_id(1)
    at = tl.program_id(0) * 256 + tl.arange(0, 256)
    acc = tl.zeros((256,), dtype=tl.float32)
    for s in range(4):
        xn = tl.load(XN + row * 8192 + s * 2048 + at)
        acc += xn * tl.sigmoid(tl.load(GATE + row * 8192 + s * 2048 + at))
    tl.store(X + row * 2048 + at, acc / 4)


@triton.jit
def _combine_kernel(RES, OUT, INJP):
    """RES[s] += 2 * sigmoid(inj[s]) * OUT of a row, inj[s] the sum of
    INJP[:, s] / HC."""
    s = tl.program_id(0)
    row = tl.program_id(2)
    at = tl.program_id(1) * 256 + tl.arange(0, 256)
    inj = tl.sum(tl.load(INJP + row * 16 + tl.arange(0, 4) * 4 + s), 0) / 4
    rp = RES + row * 8192 + s * 2048 + at
    tl.store(rp, tl.load(rp) + 2 * tl.sigmoid(inj) * tl.load(OUT + row * 2048 + at))


@triton.jit
def _f32_gemv_kernel(X, WF, Y, K, SY):
    """Y = WF x of a row, WF float32 [rows, K] row-major: 16 rows a program."""
    r = tl.program_id(0) * 16 + tl.arange(0, 16)
    row = tl.program_id(1)
    acc = tl.zeros((16,), dtype=tl.float32)
    for k0 in range(0, K, 256):
        k = k0 + tl.arange(0, 256)
        w = tl.load(WF + r[:, None] * K + k[None, :])
        acc += tl.sum(w * tl.load(X + row * K + k), 1)
    tl.store(Y + row * SY + r, acc)


@triton.jit
def _gdn_core_kernel(HIST, P0, RING, CONVW, AB, A, DT, S, Z, NORMW, O, M):
    """Value head h of a Gated DeltaNet layer over M rows in turn: the causal
    conv and SiLU over each row's last CONV inputs (row t's tap j is HIST's
    row (P0 + t + j) % RING), the delta rule on the head's state S[h]
    [DK, DV], and the gated norm of its output into O[t, h]. AB is a row's
    alpha [NVH] then beta [NVH]."""
    h = tl.program_id(0)
    i = tl.arange(0, 128)
    cq = (h // 2) * 128 + i
    ck = 2048 + cq
    cv = 4096 + h * 128 + i
    sp = S + h * 16384 + i[:, None] * 128 + i[None, :]
    s = tl.load(sp)
    a = tl.load(A + h)
    dt = tl.load(DT + h)
    nw = tl.load(NORMW + i)
    for t in range(M):
        q = tl.zeros((128,), dtype=tl.float32)
        k = tl.zeros((128,), dtype=tl.float32)
        v = tl.zeros((128,), dtype=tl.float32)
        for j in range(4):
            row = HIST + ((P0 + t + j) % RING) * 8192
            q += tl.load(CONVW + cq * 4 + j) * tl.load(row + cq)
            k += tl.load(CONVW + ck * 4 + j) * tl.load(row + ck)
            v += tl.load(CONVW + cv * 4 + j) * tl.load(row + cv)
        q = q * tl.sigmoid(q)
        k = k * tl.sigmoid(k)
        v = v * tl.sigmoid(v)
        q = q / tl.sqrt(tl.sum(q * q, 0) + 1e-6) * 0.08838834764831845  # DK ** -0.5
        k = k / tl.sqrt(tl.sum(k * k, 0) + 1e-6)
        beta = tl.sigmoid(tl.load(AB + t * 64 + 32 + h))
        x = tl.load(AB + t * 64 + h) + dt
        g = a * tl.where(x > 20, x, tl.log(1 + tl.exp(x)))  # softplus
        s = s * tl.exp(g)
        delta = (v - tl.sum(s * k[:, None], 0)) * beta
        s = s + k[:, None] * delta[None, :]
        out = tl.sum(s * q[:, None], 0)
        out = out / tl.sqrt(tl.sum(out * out, 0) / 128 + 1e-6) * nw
        zp = t * 4096 + h * 128 + i
        tl.store(O + zp, out * tl.sigmoid(tl.load(Z + zp)))
    tl.store(sp, s)


@triton.jit
def _route_kernel(LOG, RT):
    """The routing of a row's LOG (the router's logits [256], then the shared
    expert's gate logit) into RT: the TOP_K experts' numbers, their weights
    before normalization, and the gate. A program ranks 32 experts against
    all."""
    row = tl.program_id(1)
    i = tl.program_id(0) * 32 + tl.arange(0, 32)
    j = tl.arange(0, 256)
    li = tl.load(LOG + row * 272 + i)
    lj = tl.load(LOG + row * 272 + j)
    ahead = (lj[None, :] > li[:, None]) | (
        (lj[None, :] == li[:, None]) & (j[None, :] < i[:, None])
    )
    rank = tl.sum(ahead.to(tl.int32), 1)
    sel = rank < 8
    tl.store(RT + row * 17 + rank, i.to(tl.float32), mask=sel)
    tl.store(RT + row * 17 + 8 + rank, tl.exp(li - tl.max(lj, 0)), mask=sel)
    if tl.program_id(0) == 0:
        tl.store(RT + row * 17 + 16, tl.sigmoid(tl.load(LOG + row * 272 + 256)))


@triton.jit
def _glu_kernel(A, B, H, N):
    """H = silu(A) * B over N values, 1024 a program."""
    at = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    mask = at < N
    a = tl.load(A + at, mask=mask, other=0.0)
    tl.store(
        H + at, a * tl.sigmoid(a) * tl.load(B + at, mask=mask, other=0.0), mask=mask
    )


@triton.jit
def _q4k_tile(base, g):
    """Group g (32 columns) of a Q4_K block at `base`, for `tl.dot`: its
    4-bit codes [32 columns, 32 rows] as bf16, and per row the scale and the
    min in float32 (w = scale * q + min)."""
    r = tl.arange(0, 32)
    c = g * 32 + tl.arange(0, 32)
    dp = (base + 4608).to(tl.pointer_type(tl.bfloat16))
    b = tl.load(base + 512 + c[:, None] * 16 + (r // 2)[None, :])
    q = ((b >> ((r % 2) * 4)[None, :]) & 15).to(tl.bfloat16)
    sc = tl.load(dp + r).to(tl.float32) * tl.load(base + g * 32 + r).to(tl.float32)
    mn = tl.load(dp + 32 + r).to(tl.float32)
    mn = mn * tl.load(base + 256 + g * 32 + r).to(tl.float32)
    return q, sc, mn


@triton.jit
def _xgu_kernel(X, WG, WU, GT, TOP, H, BM: tl.constexpr):
    """A prompt's routed experts' gate and up: program (a group of up to BM
    (row, slot) pairs routed to one expert, a 32-row block of its I_EXP).
    GT is a group's [expert, pairs, the pairs' numbers 8 row + slot ...],
    TOP a pair's routing weight; H[pair] = top * silu(G x) * (U x). The
    codes go through `tl.dot` as bf16 against the rows rounded to bf16."""
    gt = GT + tl.program_id(0) * (BM + 2)
    rb = tl.program_id(1)
    pr = tl.load(gt + 2 + tl.arange(0, BM))
    mask = tl.arange(0, BM) < tl.load(gt + 1)
    blk = (tl.load(gt) * 16 + rb).to(tl.int64) * 8
    ag = tl.zeros((BM, 32), dtype=tl.float32)
    au = tl.zeros((BM, 32), dtype=tl.float32)
    for j in range(8):
        for g in range(8):
            c = j * 256 + g * 32 + tl.arange(0, 32)
            x = tl.load(
                X + (pr // 8)[:, None] * 2048 + c[None, :],
                mask=mask[:, None],
                other=0.0,
            ).to(tl.bfloat16)
            xs = tl.sum(x.to(tl.float32), 1)[:, None]
            q, sc, mn = _q4k_tile(WG + (blk + j) * 4736, g)
            ag += tl.dot(x, q) * sc[None, :] + xs * mn[None, :]
            q, sc, mn = _q4k_tile(WU + (blk + j) * 4736, g)
            au += tl.dot(x, q) * sc[None, :] + xs * mn[None, :]
    t = tl.load(TOP + pr, mask=mask, other=0.0)[:, None]
    at = H + pr[:, None] * 512 + rb * 32 + tl.arange(0, 32)[None, :]
    tl.store(at, ag * tl.sigmoid(ag) * au * t, mask=mask[:, None])


@triton.jit
def _xdown_kernel(H, WD, GT, OUT, BM: tl.constexpr):
    """The same groups' down products added into their rows of OUT: program
    (a group, a 32-row block of D)."""
    gt = GT + tl.program_id(0) * (BM + 2)
    rb = tl.program_id(1)
    pr = tl.load(gt + 2 + tl.arange(0, BM))
    mask = tl.arange(0, BM) < tl.load(gt + 1)
    blk = (tl.load(gt) * 64 + rb).to(tl.int64) * 2
    acc = tl.zeros((BM, 32), dtype=tl.float32)
    for j in range(2):
        for g in range(8):
            c = j * 256 + g * 32 + tl.arange(0, 32)
            h = tl.load(
                H + pr[:, None] * 512 + c[None, :], mask=mask[:, None], other=0.0
            ).to(tl.bfloat16)
            q, sc, mn = _q4k_tile(WD + (blk + j) * 4736, g)
            acc += tl.dot(h, q) * sc[None, :]
            acc += tl.sum(h.to(tl.float32), 1)[:, None] * mn[None, :]
    at = OUT + (pr // 8)[:, None] * 2048 + rb * 32 + tl.arange(0, 32)[None, :]
    tl.atomic_add(at, acc, mask=mask[:, None], sem="relaxed")


@triton.jit
def _sgate_kernel(O, GATE, SG, N):
    """O = O * sigmoid(GATE) of a row: O [M, N], GATE rows of stride SG."""
    row = tl.program_id(0)
    c = tl.program_id(1) * 1024 + tl.arange(0, 1024)
    mask = c < N
    o = tl.load(O + row * N + c, mask=mask, other=0.0)
    g = tl.load(GATE + row * SG + c, mask=mask, other=0.0)
    tl.store(O + row * N + c, o * tl.sigmoid(g), mask=mask)


@triton.jit
def _norm_rope_kernel(X, SX, NORMW, P0):
    """A head of a row in place: rmsnorm over its DH = 256 values times
    NORMW, then rotate-half RoPE on its first ROPE_DIM = 64 at position
    P0 + row (`Reference.rope`). X rows of stride SX."""
    row = tl.program_id(1)
    i = tl.arange(0, 256)
    at = X + row * SX + tl.program_id(0) * 256
    x = tl.load(at + i)
    n = 1 / tl.sqrt(tl.sum(x * x, 0) / 256 + 1e-6)
    x = x * n * tl.load(NORMW + i)
    rot = i < 64
    j = tl.where(i < 32, i + 32, i - 32)  # the other half's value
    y = (
        tl.load(at + j, mask=rot, other=0.0)
        * n
        * tl.load(NORMW + j, mask=rot, other=0.0)
    )
    # inv = THETA ** (-(i % 32) / 32), THETA = 1e7
    f = (P0 + row).to(tl.float32) * tl.exp(
        (i % 32).to(tl.float32) * -0.5036904890924475
    )
    r = tl.where(i < 32, x * tl.cos(f) - y * tl.sin(f), x * tl.cos(f) + y * tl.sin(f))
    tl.store(at + i, tl.where(rot, r, x))


def _dev(a):
    return a.to(DEV, torch.float32).contiguous()


XBM = 32  # (row, slot) pairs of one expert a program takes


def expert_groups(idx):
    """The (row, slot) pairs of idx [M, TOP_K] grouped by expert, XBM a
    group: int32 [groups, 2 + XBM], a group's expert, its pairs, their
    numbers 8 row + slot."""
    flat = idx.reshape(-1)
    order = np.argsort(flat, kind="stable")
    es, starts, counts = np.unique(flat[order], return_index=True, return_counts=True)
    out = []
    for e, s0, n in zip(es, starts, counts):
        for c0 in range(0, n, XBM):
            g = np.zeros(2 + XBM, np.int32)
            pairs = order[s0 + c0 : s0 + min(n, c0 + XBM)]
            g[0], g[1], g[2 : 2 + len(pairs)] = e, len(pairs), pairs
            out.append(g)
    return np.stack(out)


class GpuDecode:
    """The model's rows on the iGPU: a prompt, then a token at a time. The
    Gated DeltaNet layers' state is here; the attention layers and the n-gram
    block run in `engine`, which keeps their state, the tokens and the
    position."""

    def __init__(self, engine, backend):
        self.e, self.g = engine, backend
        self.seeded = None  # the engine's token list this was seeded from
        self.bufs = {}
        self.p = {}  # layer -> its small float32 weights on the iGPU
        self.hist, self.state = {}, {}
        self.slot = W.CONV - 1

    def _rows(self, M):
        """The work buffers for M rows."""
        if M not in self.bufs:
            z = lambda *s: torch.zeros(s, dtype=torch.float32, device=DEV)  # noqa: E731
            k = W.TOP_K
            self.bufs[M] = dict(
                res=z(M, W.HCD), xn=z(M, W.HCD), gate=z(M, W.HCD), injp=z(M, 16),
                lo=z(M, W.HC_RANK), x=z(M, W.D), z=z(M, W.NVH * W.DV),
                ab=z(M, 2 * W.NVH), o=z(M, W.NVH * W.DV), mixed=z(M, W.D),
                log=z(M, 272), rt=z(M, 17), moe=z(M, W.D),
                h=z(M * k + (1 if M == 1 else 0), W.I_EXP),
                sa=z(M, W.I_SHARED), sb=z(M, W.I_SHARED), sh=z(M, W.I_SHARED),
                hist=z(M + W.CONV - 1, W.QKV),
                qg=z(M, 2 * DQ), kv=z(M, 2 * DK),
            )  # fmt: skip
        return self.bufs[M]

    # ---- weights and state ----

    def _weights(self, l):
        if l not in self.p:
            p = self.e.weights(l)
            router, sgate = p["router"]
            rw = torch.zeros(272, W.D)
            rw[: W.N_EXPERTS], rw[W.N_EXPERTS] = router, sgate
            d = dict(
                hc_attn=[None if a is None else _dev(a) for a in p["hc_attn"][::3]],
                hc_ffn=[None if a is None else _dev(a) for a in p["hc_ffn"][::3]],
                router=_dev(rw),
            )
            if not W.is_attention(l):
                _, _, _, al, be, conv, norm, a, dt = p["mix"]
                d.update(ab=_dev(torch.cat([al, be])), conv=_dev(conv), norm=_dev(norm))
                d.update(a=_dev(a.reshape(-1)), dt=_dev(dt.reshape(-1)))
                assert d["conv"].shape == (W.QKV, W.CONV) and d["a"].numel() == W.NVH
            self.p[l] = d
        return self.p[l]

    def _w(self, l, name, a):
        """The host's small tensor `a` of layer l, on the iGPU."""
        d = self._weights(l)
        if name not in d:
            d[name] = _dev(a)
        return d[name]

    def seed(self):
        """Take the Gated DeltaNet layers' conv history and state from the
        engine (zeros after its reset): slots 0..2 of each ring the last
        inputs, oldest first."""
        e = self.e
        for l in e.layers:
            if W.is_attention(l):
                continue
            hist = torch.zeros(W.CONV, W.QKV)
            hist[: W.CONV - 1] = e.conv.get(l, hist[: W.CONV - 1])
            self.hist[l] = _dev(hist)
            self.state[l] = _dev(e.state.get(l, torch.zeros(W.NVH, W.DK, W.DV)))
        self.slot = W.CONV - 1
        self.seeded = e.tokens

    # ---- a layer ----

    def _gemv(self, l, part, x, y, act=0, scale=None):
        self.g._gemv(l, part, x, y, act, scale)

    def _mix(self, l, which, m, b, M):
        """The mixer `which` of layer l (None: the head's) on res into x."""
        norm, inject = m
        pre = "model.hc_head." if l is None else W.Qwen4Q4nx.name(l, which + ".")
        inj = inject is not None
        _launch(_mix_norm_kernel, (W.HC, M), b["res"], norm, inject if inj else norm,
                b["xn"], b["injp"], int(inj))  # fmt: skip
        self._gemv(None, pre + "down.weight", b["xn"], b["lo"])
        self._gemv(None, pre + "up.weight", b["lo"], b["gate"], 1)
        _launch(_mix_out_kernel, (W.D // 256, M), b["xn"], b["gate"], b["x"])

    def _combine(self, b, out, M):
        _launch(_combine_kernel, (W.HC, W.D // 256, M), b["res"], out, b["injp"])

    def _gdn(self, l, p, b, M):
        ring = self.hist[l]
        if M == 1:  # the ring itself: slot `slot` takes this token's input
            hist, p0, n = ring, self.slot + 1, W.CONV
            self._gemv(l, "linear_attn.qkv_proj.weight", b["x"], hist[self.slot :])
        else:  # the last CONV - 1 inputs, then the rows'
            hist, p0, n = b["hist"], 0, M + W.CONV - 1
            hist[: W.CONV - 1] = ring[: W.CONV - 1]
            self._gemv(l, "linear_attn.qkv_proj.weight", b["x"], hist[W.CONV - 1 :])
        self._gemv(l, "self_attn.gate_proj.weight", b["x"], b["z"])
        _launch(_f32_gemv_kernel, (4, M), b["x"], p["ab"], b["ab"], W.D, 64)
        _launch(_gdn_core_kernel, (W.NVH,), hist, p0, n, p["conv"], b["ab"], p["a"],
                p["dt"], self.state[l], b["z"], p["norm"], b["o"], M)  # fmt: skip
        if M > 1:
            ring[: W.CONV - 1] = hist[M:]
        self._gemv(l, "linear_attn.ssm_out_proj.weight", b["o"], b["mixed"])

    def _attention(self, l, b, M):
        """A fresh prompt's attention layer while every query attends densely
        (`Reference.attention`): the projections and the attention core on
        the iGPU, the head norms and RoPE on the host, which keeps the layer's
        K, V and indexer keys in the engine for the tokens that follow."""
        e = self.e
        qn, kn = e.weights(l)["mix"][5:]
        qg, kv = b["qg"], b["kv"]
        self._gemv(l, "self_attn.q_proj.weight", b["x"], qg)  # q | gate
        self._gemv(l, "self_attn.k_proj.weight", b["x"], kv)
        self._gemv(l, "self_attn.v_proj.weight", b["x"], kv[:, DK:])
        _launch(_norm_rope_kernel, (W.NQ, M), qg, 2 * DQ, self._w(l, "qn", qn), 0)
        _launch(_norm_rope_kernel, (W.NKV, M), kv, 2 * DK, self._w(l, "kn", kn), 0)
        kvh = kv.cpu()
        e.kv[l] = (
            kvh[:, :DK].reshape(M, W.NKV, W.DH),
            kvh[:, DK:].reshape(M, W.NKV, W.DH),
        )
        e.idx_raw[l] = b["x"].cpu() @ e.weights(l)["indexer"][1].T
        o = gk.attn_prefill(qg[:, :DQ], kv[:, :DK], kv[:, DK:], W.NQ, W.NKV, W.DH)
        _launch(_sgate_kernel, (M, triton.cdiv(DQ, 1024)), o, qg[:, DQ:], 2 * DQ, DQ)
        self._gemv(l, "self_attn.o_proj.weight", o, b["mixed"])

    def _moe(self, l, p, b, M):
        g, k = self.g, W.TOP_K
        wg, wu, wd = (
            g._raw(l, f"mlp.{n}_exps_proj.weight")[0] for n in ("gate", "up", "down")
        )
        sp = "mlp.share_{}_exps_proj.weight"
        _launch(_f32_gemv_kernel, (17, M), b["x"], p["router"], b["log"], W.D, 272)
        _launch(_route_kernel, (W.N_EXPERTS // 32, M), b["log"], b["rt"])
        if M == 1:
            (sg, nbj), (su, _), (sd, nbd) = (
                g._raw(l, sp.format(n)) for n in ("gate", "up", "down")
            )
            x, h, rt = b["x"], b["h"], b["rt"]
            _launch(G._expert_gu_kernel, (k, W.I_EXP // 32), x, wg, wu, rt, h)
            _launch(G._q8_gu_kernel, (W.I_SHARED // 32, 2), x, sg, su, h[k], nbj)
            _launch(G._q8_down_kernel, (W.D // 32,), h[k], sd, b["moe"], rt[0, 2 * k :],
                    nbd)  # fmt: skip
            _launch(G._expert_down_kernel, (W.D // 32, k), h, wd, rt, b["moe"])
            return
        # the shared expert, its output times the gate, starts the sum
        self._gemv(l, sp.format("gate"), b["x"], b["sa"])
        self._gemv(l, sp.format("up"), b["x"], b["sb"])
        _launch(_glu_kernel, (triton.cdiv(M * W.I_SHARED, 1024),), b["sa"], b["sb"],
                b["sh"], M * W.I_SHARED)  # fmt: skip
        self._gemv(l, sp.format("down"), b["sh"], b["moe"], scale=b["rt"][:, 2 * k :])
        # each routed expert once, over the rows routed to it
        rt = b["rt"].cpu().numpy()
        top = rt[:, k : 2 * k]
        gt = torch.from_numpy(expert_groups(rt[:, :k].astype(np.int64))).to(DEV)
        tn = torch.from_numpy(top / top.sum(1, keepdims=True)).to(DEV).contiguous()
        _launch(_xgu_kernel, (gt.shape[0], W.I_EXP // 32), b["x"], wg, wu, gt, tn,
                b["h"], XBM)  # fmt: skip
        _launch(_xdown_kernel, (gt.shape[0], W.D // 32), b["h"], wd, gt, b["moe"], XBM)

    def _layer(self, l, b, M):
        e, p = self.e, self._weights(l)
        if l == W.PLE_LAYER:  # the n-gram block: the engine's, on the host
            b["res"].copy_(e.ple(l, b["res"].cpu()))
        self._mix(l, "hc_attn", p["hc_attn"], b, M)
        if W.is_attention(l) and 1 < M <= W.IDX_POOL * W.IDX_TOPK and e.pos == 0:
            self._attention(l, b, M)
        elif W.is_attention(l):  # the attention core: the engine's, on the host
            b["mixed"].copy_(e.attention(l, b["x"].cpu()))
        else:
            self._gdn(l, p, b, M)
        self._combine(b, b["mixed"], M)
        self._mix(l, "hc_ffn", p["hc_ffn"], b, M)
        self._moe(l, p, b, M)
        self._combine(b, b["moe"], M)

    # ---- rows ----

    def forward(self, ids):
        """The logits [VOCAB] (float32 numpy) after the tokens `ids`. A fresh
        prompt longer than the dense attention's reach runs as that many rows
        and then the rest, whose queries the engine's indexer selects for."""
        dense = W.IDX_POOL * W.IDX_TOPK
        if self.e.pos == 0 and len(ids) > dense:
            self._run(ids[:dense], False)
            ids = ids[dense:]
        return self._run(ids, True)

    def _run(self, ids, lm):
        e, M = self.e, len(ids)
        if self.seeded is not e.tokens:
            self.seed()
        if e.head_mixer is None:
            e.head_mixer = [
                None if a is None else E.R.t(a) for a in e.w.mixer(None, None)
            ]
        if None not in self.p:
            self.p[None] = [_dev(e.head_mixer[0]), None]
        if M > 1 and self.slot != W.CONV - 1:  # the rings' inputs to slots 0..2
            for l in self.hist:
                self.hist[l] = torch.roll(self.hist[l], W.CONV - 1 - self.slot, 0)
            self.slot = W.CONV - 1
        ids = [int(t) for t in ids]
        e.tokens += ids
        emb = E.R.t(e.w.embed(ids)).float().repeat(1, W.HC)
        b = self._rows(M)
        out = None
        with driver_scope("gpu"):
            b["res"].copy_(emb)
            for l in e.layers:
                self._layer(l, b, M)
            if lm:
                last = self._rows(1) if M > 1 else b
                if M > 1:
                    last["res"].copy_(b["res"][M - 1 :])
                self._mix(None, None, self.p[None], last, 1)
                logits = torch.empty((1, W.VOCAB), dtype=torch.float32, device=DEV)
                self._gemv(None, "lm_head.weight", last["x"], logits)
                out = logits[0].cpu().numpy()
            else:
                torch.cuda.synchronize()
        if M == 1:
            self.slot = (self.slot + 1) % W.CONV
        e.pos += M
        return out
