# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Qwen4's matrix products on the iGPU, in Triton.

The weights stay on the iGPU as the bundle packs them and the kernels read
them in place, accumulating in float32 without `tl.dot`. The routed experts
are one fused pair of launches a token: `_expert_gu_kernel` runs the token's
TOP_K experts' gate and up products, SiLU, their product and the routing
weight, and `_expert_down_kernel` the down products summed over the experts.
A dense site is `_q8_gemv_kernel`, a row at a time.
"""

import numpy as np
import torch
import triton
import triton.language as tl
from triton.backends.amd_triton_npu.driver_scope import driver_scope

from . import engine as E

W = E.W
DQ, DK = W.NQ * W.DH, W.NKV * W.DH
DEV = "cuda"


@triton.jit
def _q8_gemv_kernel(X, W, Y, NBJ, ACT: tl.constexpr):
    """One 32-row block of W x, W a Q8_0 tensor's blocks as the bundle holds
    them: per (row block, column block) 8704 bytes, bf16 scales [8 groups]
    [32 rows] then int8 codes [256 columns][32 rows]. X, Y float32. With ACT
    the input is silu(X / HC), the hyper-connection mixer's up product's."""
    blk = tl.program_id(0)
    r = tl.arange(0, 32)
    c = tl.arange(0, 256)
    acc = tl.zeros((32,), dtype=tl.float32)
    # a column block's eight groups as one 256-wide tile (the optimization
    # loop's hc_down campaign: 9x over a load per group)
    for j in range(NBJ):
        base = W + (blk * NBJ + j).to(tl.int64) * 8704
        x = tl.load(X + j * 256 + c)
        if ACT:
            x = x / 4
            x = x * tl.sigmoid(x)
        s = tl.load(base.to(tl.pointer_type(tl.bfloat16)) + c).to(tl.float32)
        q = tl.load(base + 512 + c[:, None] * 32 + r[None, :])
        q = tl.reshape(q.to(tl.int8, bitcast=True).to(tl.float32), (8, 32, 32))
        xr = tl.reshape(x, (8, 32))
        acc += tl.sum(tl.sum(q * xr[:, :, None], 1) * tl.reshape(s, (8, 32)), 0)
    tl.store(Y + blk * 32 + r, acc)


@triton.jit
def _q8_gemm_kernel(
    X, W, Y, M, NBJ, SX, SY, SC, BM: tl.constexpr, ACT: tl.constexpr,
    SCALED: tl.constexpr,
):  # fmt: skip
    """Rows [M, K] (stride SX) through a Q8 tensor into Y [M, N] (stride SY):
    program (a 32-row block of N, BM rows of X). A group's 32 codes by 32
    rows go through `tl.dot` as bf16, where an int8 is exact, against the
    input rounded to bf16, and take the group's scales in float32. With ACT
    the input is silu(X / HC); with SCALED row m's output is times SC[17 m]
    (the shared expert's gate, `gpu_decode`'s routing rows)."""
    blk = tl.program_id(0)
    m = tl.program_id(1) * BM + tl.arange(0, BM)
    mask = m < M
    r = tl.arange(0, 32)
    acc = tl.zeros((BM, 32), dtype=tl.float32)
    for j in range(NBJ):
        base = W + (blk * NBJ + j).to(tl.int64) * 8704
        sp = base.to(tl.pointer_type(tl.bfloat16))
        for g in range(8):
            c = g * 32 + tl.arange(0, 32)
            x = tl.load(
                X + m[:, None] * SX + j * 256 + c[None, :],
                mask=mask[:, None],
                other=0.0,
            )
            if ACT:
                x = x / 4
                x = x * tl.sigmoid(x)
            q = tl.load(base + 512 + c[:, None] * 32 + r[None, :])
            q = q.to(tl.int8, bitcast=True).to(tl.bfloat16)
            d = tl.dot(x.to(tl.bfloat16), q)
            acc += d * tl.load(sp + g * 32 + r).to(tl.float32)[None, :]
    if SCALED:
        acc = acc * tl.load(SC + m * 17, mask=mask, other=0.0)[:, None]
    tl.store(Y + m[:, None] * SY + blk * 32 + r[None, :], acc, mask=mask[:, None])


@triton.jit
def _q8_gu_kernel(X, WG, WU, Y, NBJ):
    """silu(G x) * (U x), G and U Q8 tensors of one shape: program (a 32-row
    block, its first or second 16 rows)."""
    blk = tl.program_id(0)
    r = tl.program_id(1) * 16 + tl.arange(0, 16)
    ag = tl.zeros((16,), dtype=tl.float32)
    au = tl.zeros((16,), dtype=tl.float32)
    for j in range(NBJ):
        off = (blk * NBJ + j).to(tl.int64) * 8704
        gs = (WG + off).to(tl.pointer_type(tl.bfloat16))
        us = (WU + off).to(tl.pointer_type(tl.bfloat16))
        for g in range(8):
            c = g * 32 + tl.arange(0, 32)
            x = tl.load(X + j * 256 + c)[:, None]
            at = off + 512 + c[:, None] * 32 + r[None, :]
            q = tl.load(WG + at).to(tl.int8, bitcast=True).to(tl.float32)
            ag += tl.load(gs + g * 32 + r).to(tl.float32) * tl.sum(q * x, 0)
            q = tl.load(WU + at).to(tl.int8, bitcast=True).to(tl.float32)
            au += tl.load(us + g * 32 + r).to(tl.float32) * tl.sum(q * x, 0)
    tl.store(Y + blk * 32 + r, ag * tl.sigmoid(ag) * au)


@triton.jit
def _q8_down_kernel(X, W, Y, SCALE, NBJ):
    """Y = scale * W x (SCALE one float32), W a Q8 tensor: a 32-row block."""
    blk = tl.program_id(0)
    r = tl.arange(0, 32)
    acc = tl.zeros((32,), dtype=tl.float32)
    for j in range(NBJ):
        base = W + (blk * NBJ + j).to(tl.int64) * 8704
        sp = base.to(tl.pointer_type(tl.bfloat16))
        for g in range(8):
            c = g * 32 + tl.arange(0, 32)
            x = tl.load(X + j * 256 + c)
            q = tl.load(base + 512 + c[:, None] * 32 + r[None, :])
            q = q.to(tl.int8, bitcast=True).to(tl.float32)
            acc += tl.load(sp + g * 32 + r).to(tl.float32) * tl.sum(q * x[:, None], 0)
    tl.store(Y + blk * 32 + r, acc * tl.load(SCALE))


@triton.jit
def _q4k_rows(X, W, blk, NBJ):
    """Row block `blk` of W x, as its even and odd rows ([16] float32 each).
    W is a Q4_K tensor's blocks: per (row block, column block) 4736 bytes,
    uint8 scale and min codes [8 groups][32 rows] each, the 4-bit codes
    [256 columns][16 bytes] (a byte's low nibble row 2i, high row 2i + 1),
    then bf16 d and dmin [32 rows]: w = d * sc * q + dmin * m."""
    i = tl.arange(0, 16)
    ae = tl.zeros((16,), dtype=tl.float32)
    ao = tl.zeros((16,), dtype=tl.float32)
    for j in range(NBJ):
        base = W + (blk * NBJ + j).to(tl.int64) * 4736
        dp = (base + 4608).to(tl.pointer_type(tl.bfloat16))
        de = tl.load(dp + 2 * i).to(tl.float32)
        do = tl.load(dp + 2 * i + 1).to(tl.float32)
        me = tl.load(dp + 32 + 2 * i).to(tl.float32)
        mo = tl.load(dp + 33 + 2 * i).to(tl.float32)
        for g in range(8):
            c = g * 32 + tl.arange(0, 32)
            x = tl.load(X + j * 256 + c)
            xs = tl.sum(x, 0)
            b = tl.load(base + 512 + c[:, None] * 16 + i[None, :])
            se = tl.sum((b & 15).to(tl.float32) * x[:, None], 0)
            so = tl.sum((b >> 4).to(tl.float32) * x[:, None], 0)
            gp = base + g * 32 + 2 * i
            ae += de * tl.load(gp).to(tl.float32) * se
            ae += me * tl.load(gp + 256).to(tl.float32) * xs
            ao += do * tl.load(gp + 1).to(tl.float32) * so
            ao += mo * tl.load(gp + 257).to(tl.float32) * xs
    return ae, ao


@triton.jit
def _expert_gu_kernel(X, WG, WU, RT, H):
    """H[s] = top[s] * silu(G x) * (U x) for the token's routed expert s:
    program (s, a 32-row block of the expert's I_EXP = 512). RT is the
    routing, float32 [2, TOP_K]: the experts' numbers, then their weights
    (normalized here by their sum)."""
    s = tl.program_id(0)
    rb = tl.program_id(1)
    blk = tl.load(RT + s).to(tl.int32) * 16 + rb
    ge, go = _q4k_rows(X, WG, blk, 8)
    ue, uo = _q4k_rows(X, WU, blk, 8)
    t = tl.load(RT + 8 + s) / tl.sum(tl.load(RT + 8 + tl.arange(0, 8)), 0)
    at = H + s * 512 + rb * 32 + 2 * tl.arange(0, 16)
    tl.store(at, ge * tl.sigmoid(ge) * ue * t)
    tl.store(at + 1, go * tl.sigmoid(go) * uo * t)


@triton.jit
def _expert_down_kernel(H, WD, RT, OUT):
    """OUT += D[s] H[s] for routed expert s: program (a 32-row block, s).
    Added atomically: the experts' programs of a row block run together."""
    rb = tl.program_id(0)
    s = tl.program_id(1)
    e, o = _q4k_rows(H + s * 512, WD, tl.load(RT + s).to(tl.int32) * 64 + rb, 2)
    at = OUT + rb * 32 + 2 * tl.arange(0, 16)
    tl.atomic_add(at, e, sem="relaxed")
    tl.atomic_add(at + 1, o, sem="relaxed")


_COMPILED = {}


def _launch(fn, grid, *args):
    """`fn[grid](*args)`, the compiled kernel kept by what Triton specializes
    on (dtype, pointer alignment, integer value): a launch through `fn` binds
    and hashes its arguments again, 40 us each over ~450 launches a token."""
    key = (fn,) + tuple(
        a if isinstance(a, int) else (a.dtype, a.data_ptr() % 16) for a in args
    )
    k = _COMPILED.get(key)
    if k is None:
        _COMPILED[key] = fn[grid](*args)
    else:
        k[(*grid, 1, 1)[:3]](*args)


class GpuBackend:
    """The engine's hooks on the iGPU. A layer's tensors are uploaded as the
    bundle packs them (Q8_0 dense, Q4_K experts) the first time the layer
    runs, and the kernels read them in place."""

    def __init__(self, w):
        if not torch.cuda.is_available():
            raise RuntimeError("the iGPU backend needs a torch that sees the iGPU")
        self.w = w
        self.res = {}
        self.launches = 0

    def _raw(self, l, part):
        """(the tensor's blocks on the iGPU, its column blocks)."""
        name = self.w.name(l, part) if l is not None else part
        if name not in self.res:
            raw = torch.from_numpy(np.array(self.w.raw(name), copy=False))
            self.res[name] = (raw.to(DEV), self.w.shape(name)[1])
        return self.res[name]

    # ---- the dense sites ----

    def _gemv(self, l, part, xg, y, act=0, scale=None):
        """Rows xg [t, k] (on the iGPU) through the Q8 tensor `part` into
        y [t, >= its rows] (on the iGPU). No wait for the result. A row is a
        GEMV in float32; more are a GEMM on the rows rounded to bf16."""
        wq, nbj = self._raw(l, part)
        nb = wq.numel() // (nbj * 8704)
        t = xg.shape[0]
        with driver_scope("gpu"):
            if t == 1 and scale is None:
                _launch(_q8_gemv_kernel, (nb,), xg, wq, y, nbj, act)
            else:
                _launch(_q8_gemm_kernel, (nb, triton.cdiv(t, 64)), xg, wq, y, t, nbj,
                        xg.stride(0), y.stride(0), wq if scale is None else scale,
                        64, act, int(scale is not None))  # fmt: skip
        self.launches += 1
        return nb * 32

    def _mm(self, l, part, x, n, host=True):
        """x [t, k] through the Q8 tensor `part`: float32 [t, n]."""
        xg = x.to(DEV, torch.float32).contiguous()
        rows = self.w.shape(self.w.name(l, part) if l is not None else part)[0] * 32
        y = torch.empty((x.shape[0], rows), dtype=torch.float32, device=DEV)
        self._gemv(l, part, xg, y)
        return y[:, :n].cpu() if host else y[:, :n]

    def hc_down(self, key, m, xn):
        # left on the iGPU: `Reference.mix` passes it through SiLU to hc_up
        return self._mm(key[0], f"{key[1]}.down.weight", xn, W.HC_RANK, host=False)

    def hc_up(self, key, m, lo):
        return self._mm(key[0], f"{key[1]}.up.weight", lo, W.HCD)

    def gdn_in(self, l, x, ref):
        al_w, be_w = ref.weights(l)["mix"][3:5]  # 64 rows: the host's
        nz = W.NVH * W.DV
        xg = x.to(DEV, torch.float32).contiguous()
        y = torch.empty((x.shape[0], W.QKV + nz), dtype=torch.float32, device=DEV)
        self._gemv(l, "linear_attn.qkv_proj.weight", xg, y)
        self._gemv(l, "self_attn.gate_proj.weight", xg, y[:, W.QKV :])
        y = y.cpu()
        return y[:, : W.QKV], y[:, W.QKV :], x @ al_w.T, x @ be_w.T

    def attn_in(self, l, x, ref):
        qg = self._mm(l, "self_attn.q_proj.weight", x, 2 * DQ)  # q | gate
        return (
            qg[:, :DQ],
            qg[:, DQ:],
            self._mm(l, "self_attn.k_proj.weight", x, DK),
            self._mm(l, "self_attn.v_proj.weight", x, DK),
        )

    def out_proj(self, l, o):
        part = "self_attn.o_proj" if W.is_attention(l) else "linear_attn.ssm_out_proj"
        return self._mm(l, part + ".weight", o, W.D)

    def shared_gu(self, l, x):
        return (
            self._mm(l, "mlp.share_gate_exps_proj.weight", x, W.I_SHARED),
            self._mm(l, "mlp.share_up_exps_proj.weight", x, W.I_SHARED),
        )

    def shared_down(self, l, h):
        return self._mm(l, "mlp.share_down_exps_proj.weight", h, W.D)

    # ---- the routed experts ----

    def lm_head(self, x):
        """x [1, D] (the head mixer's output): the logits [VOCAB], float32."""
        return self._mm(None, "lm_head.weight", x, W.VOCAB)[0]

    def moe(self, l, x, idx, top, gate):
        """The MoE block's output [t, D] on the host: the routed experts'
        weighted sum plus gate [t] times the shared expert's output."""
        t, k = idx.shape
        wg, wu, wd = (
            self._raw(l, f"mlp.{p}_exps_proj.weight")[0] for p in ("gate", "up", "down")
        )
        (sg, nbj), (su, _), (sd, nbd) = (
            self._raw(l, f"mlp.share_{p}_exps_proj.weight")
            for p in ("gate", "up", "down")
        )
        # one upload a row: x | the experts' numbers | their weights | gate
        up = torch.cat([x, idx.to(torch.float32), top, gate[:, None]], 1).to(DEV)
        out = torch.empty((t, W.D), dtype=torch.float32, device=DEV)
        h = torch.empty((k + 1, W.I_EXP), dtype=torch.float32, device=DEV)
        with driver_scope("gpu"):
            for r in range(t):
                xr, rt = up[r], up[r, W.D :]
                _launch(_expert_gu_kernel, (k, W.I_EXP // 32), xr, wg, wu, rt, h)
                _launch(_q8_gu_kernel, (W.I_SHARED // 32, 2), xr, sg, su, h[k], nbj)
                # the shared expert's output starts the sum the experts add to
                _launch(
                    _q8_down_kernel, (W.D // 32,), h[k], sd, out[r], rt[2 * k :], nbd
                )
                _launch(_expert_down_kernel, (W.D // 32, k), h, wd, rt, out[r])
        self.launches += 4 * t
        return out.cpu()

    def experts(self, l, x, idx, top):
        """x [t, D], idx and top [t, TOP_K]: the experts' weighted sum [t, D]."""
        t, k = idx.shape
        wg, wu, wd = (
            self._raw(l, f"mlp.{p}_exps_proj.weight")[0] for p in ("gate", "up", "down")
        )
        up = torch.cat([x, idx.to(torch.float32), top], 1).to(DEV)
        out = torch.zeros((t, W.D), dtype=torch.float32, device=DEV)
        h = torch.empty((k, W.I_EXP), dtype=torch.float32, device=DEV)
        with driver_scope("gpu"):
            for r in range(t):
                xr, rt = up[r], up[r, W.D :]
                _launch(_expert_gu_kernel, (k, W.I_EXP // 32), xr, wg, wu, rt, h)
                _launch(_expert_down_kernel, (W.D // 32, k), h, wd, rt, out[r])
        self.launches += 2 * t
        return out.cpu()
