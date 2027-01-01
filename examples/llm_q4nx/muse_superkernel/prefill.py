# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Muse Glimmer 1.5 30B's prefill as a Triton program: the NPU kernels (`gemm.gemm`, `attention.flash_attn`)
called on a `FusedProgram`'s buffers -- a call starts its device run and returns -- and the host steps between them
as Triton kernels on triton-cpu (`host`), which wait for the runs whose output they read. The weights are read
through `model.Weights` and packed here.

The schedule is mlir-air's run-time shape GEMM prefill's, call for call: a prompt runs in blocks
(attention.blocks), each through every layer, in one or two halves (attention.half_rows); a
layer of a half is six stages -- 0 the input norm and the q | gate | k | v GEMM, 1 attention_pre per 128-row chunk
and the attention, 2 the gated attention output and the o GEMM, 3 the post-attention and pre-MLP norms and the
up | gate GEMM in column chunks, 4 per chunk SiLU(gate) * up and the down GEMM's K pieces as their columns are
ready, 5 the post-MLP norm and the next layer's input norm -- the halves' stages interleaved (ORDER) so
that the host works on one half while the device runs the other's. A GEMM's K pieces are summed on the host, the
ones done folded while the device still runs the next (`Buffer.ready`).

A buffer the device and the host share in parts is passed as a region (`Buffer.region`): a chunk's columns of a C
buffer, a chunk's K tiles of the down GEMM's A, a block's rows of the attention's operands -- so a use waits for,
and syncs, only its part.

    python -m muse_superkernel.prefill build OUT
    python -m muse_superkernel.prefill check [--prompt-len N]
    python -m muse_superkernel.prefill bench [--lengths 1024,2048,4096]
"""

import sys
import time

import numpy as np
from triton.backends.amd_triton_npu.fused_program import FusedProgram

from . import attention as TA
from . import build as B
from . import gemm as TG
from . import host as H
from . import model as W

DQ = W.NQ * W.DH  # q's width (and the output gate's)
OP = 64 * W.DH * 9 // 8  # one packed 64 x 128 operand of the attention
CHUNK = 128  # rows the host prepares at a time (attention_pre)
# a layer's stages (stage, half, layer offset), by the number of halves; the first layer's stage 0 goes before
ORDER = {
    1: [(1, 0, 0), (2, 0, 0), (3, 0, 0), (4, 0, 0), (5, 0, 0), (0, 0, 1)],
    2: [
        (1, 0, 0),
        (1, 1, 0),
        (2, 0, 0),
        (2, 1, 0),
        (3, 0, 0),
        (3, 1, 0),
        (4, 0, 0),
        (4, 1, 0),
        (5, 0, 0),
        (0, 0, 1),
        (5, 1, 0),
        (0, 1, 1),
    ],
}


class _Gemm:
    """One of the layer's GEMMs: `kind`, K x N, its K pieces [(first K step, K steps)], N padded to column groups
    in `split` chunks of `cg` groups."""

    def __init__(self, kind, K, N, split):
        self.kind, self.K, self.N = kind, K, N
        self.NP = TG.padded_n(N)
        self.gn = self.NP // TG.GROUP
        self.pieces = TG.k_pieces(K // TG.TK, TG.RT_KP // TG.TK)
        self.split, self.cg = split, self.gn // split


def _gu_blocks(gate, up, units):
    """The up | gate GEMM's weight: gate's and up's Q4_K block rows ([rows / 32, K / 256, 4608] each) in units of
    GU_UNIT gate rows, then the same up rows; zero rows past theirs."""
    ub = B.GU_UNIT // 32
    ncb = gate.shape[1]
    out = np.zeros((units, 2, ub, ncb, W.Q4K_BYTES), np.uint8)
    for i, rows in enumerate((gate, up)):
        pad = np.zeros((units * ub, ncb, W.Q4K_BYTES), np.uint8)
        pad[: len(rows)] = rows
        out[:, i] = pad.reshape(units, ub, ncb, W.Q4K_BYTES)
    return out.reshape(-1, ncb, W.Q4K_BYTES)


class HostKV:
    """The layers' K and V rows on the host, as `dense_kv_layout` lays out one group: layer j's (K, V), each
    [max_len, NKV * DH] bf16 bits (`decode.KVCache` is the same in pages the iGPU shares).
    """

    def __init__(self, n_layers, max_len):
        self.rows = np.zeros((n_layers, 2, max_len, W.NKV * W.DH), np.uint16)

    def host(self, j):
        return self.rows[j, 0], self.rows[j, 1]


class Prefill:
    """prefill(ids) -> the prompt's hidden states after the last layer, float32 [n, d], on the devices in
    `build_dir` (build.build) and the weights `w` (model.Weights). Each layer's K (normed, roped) and V rows go
    to `kv` (a decode's `decode.KVCache`, so that the decode continues from them in place), or to a `HostKV`.
    """

    eps, post_eps = W.EPS, W.POST_EPS

    #: the rows `tapped` keeps: the drafter's window (igpu_prefill.IgpuPrefill's)
    TAPPED = 2048

    def __init__(self, build_dir, w, layers=None, kv=None):
        self.w = w
        # with `taps` (indices into `layers`), `tapped` then holds the prompt's last TAPPED rows after those
        # layers, side by side (as a speculative decode's drafter takes them), on the iGPU
        self.taps, self.tapped, self.kept = (), None, {}
        self.max_len = TA.MAX_LEN
        self.layers = list(range(W.N_LAYERS)) if layers is None else list(layers)
        self.kv = HostKV(len(self.layers), self.max_len) if kv is None else kv
        self.prog = FusedProgram(build_dir, B.NAME)
        split = {"gu": B.GU_SPLIT}
        self.gx = {
            op: _Gemm(kind, K, N, split.get(op, 1))
            for op, (kind, K, N) in B.GEMMS.items()
        }
        # the GEMMs' constexprs, per half size and kind
        self.kw = {
            (m, g.kind): B.gemm_call(m, g.kind)[1]
            for m in TA.GMS
            for g in self.gx.values()
        }
        # the attention's operands, laid out for the longest prompt
        rows = TA.padded(self.max_len)
        self.nb = rows // 64
        self.qp = self.prog.empty(W.NQ * self.nb * OP, "int8")
        self.pa = self.prog.empty(rows * W.NQ * W.DH * 9 // 8, "int8")
        self.kvp = [
            self.prog.empty(W.NKV * self.nb * 2 * OP, "int8") for _ in self.layers
        ]
        inv = 1.0 / W.THETA ** (np.arange(0, W.DH, 2) / W.DH)
        ang = np.arange(self.max_len)[:, None] * inv[None]
        self.cs = np.ascontiguousarray(np.cos(ang), np.float32)
        self.sn = np.ascontiguousarray(np.sin(ang), np.float32)
        self.qg = np.zeros((self.max_len, self.gx["qgkv"].N), np.uint16)
        self.bufs = {}
        self.times = {}
        self.valid = (
            0  # rows of the cache whose keys and values the attention's operands hold
        )
        self.load()

    # ---- the model ----

    def _raw(self, L, part, k):
        return self.w.blocks(W.name(L, part), k)

    def _weight(self, g, blocks):
        """Q4_K blocks [N / 32, K / 256, 4608] -> GEMM g's B buffer (bfp16, as the cores' dq4k_bfp16)."""
        b = self.prog.empty(g.NP * g.K * 9 // 8, "int8")
        blocks = np.ascontiguousarray(blocks, np.uint8)
        H.q4k_pack_b(blocks, 0, g.K, 0, g.NP, TG.TN, b)
        return b

    def load(self):
        """Every layer's weights into the GEMMs' B buffers, and its norms."""
        sa, ml = "self_attn.", "mlp."
        self.wt, self.norms = [], []
        for L in self.layers:
            qkv = np.concatenate(
                [
                    self._raw(L, sa + f"{n}_proj.weight", W.D)
                    for n in ("q", "gate", "k", "v")
                ]
            )
            gu = _gu_blocks(
                self._raw(L, ml + "gate_proj.weight", W.D),
                self._raw(L, ml + "up_proj.weight", W.D),
                B.GU_UNITS,
            )
            g = self.gx
            self.wt.append(
                dict(
                    qgkv=self._weight(g["qgkv"], qkv),
                    o=self._weight(g["o"], self._raw(L, sa + "o_proj.weight", DQ)),
                    gu=self._weight(g["gu"], gu),
                    dn=self._weight(
                        g["dn"], self._raw(L, ml + "down_proj.weight", W.I)
                    ),
                )
            )

            def vec(part, L=L):
                return np.ascontiguousarray(self.w.vec(W.name(L, part)), np.float32)

            # the four norms hold 1 + w (the model's centred RMSNorm)
            n_in, n_pa, n_pf, n_po = (
                vec(f"{n}.weight")
                for n in (
                    "input_layernorm",
                    "post_attention_layernorm",
                    "pre_feedforward_layernorm",
                    "post_feedforward_layernorm",
                )
            )

            self.norms.append(
                dict(
                    attn=n_in,
                    attn_post=n_pa,
                    ffn=n_pf,
                    ffn_post=n_po,
                    qn=vec("self_attn.q_norm.weight"),
                    kn=vec("self_attn.k_norm.weight"),
                )
            )

    def _bufs(self, m):
        """Half size m's buffers, made on its first prompt: per half the A buffers (x: the q | gate | k | v
        GEMM's, o, u: the up | gate GEMM's), the GLU buffer (the down GEMM's A), a C buffer per K piece of each
        GEMM and the host's f32 sums of K pieces."""
        if m not in self.bufs:
            P = self.prog
            gx = self.gx
            A = [
                {
                    k: P.empty(m * gx[op].K * 9 // 8, "int8")
                    for k, op in (("x", "qgkv"), ("o", "o"), ("u", "gu"))
                }
                for _ in range(2)
            ]
            U = [P.empty(m // 64 * B.GLU_KT * 4608, "int8") for _ in range(2)]
            C = [
                {
                    op: [P.empty(m * g.NP, "int16") for _ in g.pieces]
                    for op, g in gx.items()
                }
                for _ in range(2)
            ]
            acc = [
                {
                    op: np.empty(m * g.NP, np.float32)
                    for op, g in gx.items()
                    if op != "gu"
                }
                for _ in range(2)
            ]
            self.bufs[m] = (A, C, U, acc)
        return self.bufs[m]

    # ---- the GEMMs ----

    def _start(self, op, j, h, pieces=None, chunk=0):
        """Layer j's GEMM `op` of half h on its A buffer, K pieces `pieces` (all by default), column chunk
        `chunk`: {piece: the part of its C buffer it writes}."""
        g, M = self.gx[op], self.M
        a = (
            self.A[h]["u" if op == "gu" else "x" if op == "qgkv" else "o"]
            if op != "dn"
            else None
        )
        kw = self.kw[M, g.kind]
        out = {}
        for kp in range(len(g.pieces)) if pieces is None else pieces:
            kb, ks = g.pieces[kp]
            c = self.C[h][op][kp]
            n = g.cg * TG.GROUP * M * 2  # bytes of a chunk's columns
            if g.split > 1:
                c = c.region([(chunk * n, (chunk + 1) * n)])
            if op == "dn":  # the down GEMM reads the K tiles of its piece
                a = self.U[h].region(self._tiles(M, kb, kb + ks))
            TG.gemm[(1,)](a, self.wt[j][op], c, ks, g.cg, 0, chunk * g.cg, kb, **kw)
            out[kp] = c
        return out

    def _tiles(self, M, t0, t1):
        """The down GEMM's A (U, [M / 64][kt][4608 B]): bytes of K tiles [t0, t1) of every row tile."""
        kt = B.GLU_KT
        return [((r * kt + t0) * 4608, (r * kt + t1) * 4608) for r in range(M // 64)]

    def _cs(self, op, runs, t, h):
        """op's K pieces' C buffers (rows [0, t) read): while the device still runs a piece, the ones done are
        summed into the half's f32 accumulator, in piece order, so that what is left to sum is short.
        (accumulator or None, the pieces not in it)."""
        g, acc = self.gx[op], self.acc[h][op]
        kps = sorted(runs)
        folded, pend = False, []
        for i, kp in enumerate(kps):
            t0 = time.perf_counter()
            c = runs.pop(kp)
            c.host()  # (its run waited for, its output synced)
            pend.append(c)
            self._t("gemm_wait", t0)
            if i + 1 < len(kps) and len(pend) > 1 - folded:
                if not runs[kps[i + 1]].ready():
                    t0 = time.perf_counter()
                    H.psum_fold(acc, pend, self.M, t, g.gn * 8, not folded)
                    self._t("fold", t0)
                    folded, pend = True, []
        return (acc if folded else None), pend

    def _t(self, k, t0):
        self.times[k] = self.times.get(k, 0.0) + time.perf_counter() - t0

    # ---- a prompt ----

    def prefill(self, ids, start=0):
        """The hidden rows after the last layer of the tokens `ids` at positions [start, start + len(ids)),
        float32 [len(ids), D]. `start`, a multiple of attention.STEP, continues the prompt whose rows [0, start)
        are in the cache (`kv`): rows of it this prefill did not write itself, or that were written over since
        (`invalidate`), are packed from the cache first."""
        ids = [int(t) for t in np.asarray(ids).reshape(-1)]
        n = start + len(ids)
        if n > self.max_len:
            raise ValueError(f"prompt of {n} tokens exceeds max_len {self.max_len}")
        if start % TA.STEP:
            raise ValueError(
                f"a prompt continues at a multiple of {TA.STEP} rows, not {start}"
            )
        x = np.empty((n, W.D), np.float32)  # rows [0, start) unused
        x[start:] = H.rms(np.asarray(self.w.embed(ids), np.float32), None, W.EPS)
        chunks = [(r0, min(CHUNK, n - r0)) for r0 in range(start, n, CHUNK)]
        self.rt = (
            start > 0
        )  # a continuation: run-time attention builds where they hold the keys
        # the tapped layers' rows, of the prompt's last TAPPED rows (copied as each layer finishes a half)
        self.tap0 = max(start, n - self.TAPPED)
        self.kept = {j: np.empty((n - self.tap0, W.D), np.float32) for j in self.taps}
        with self.prog:
            self._pack_cached(start)
            for r0, r1 in TA.blocks(n, start):
                self._run(x, r0, r1, chunks)
        self.n = self.valid = n
        self.tapped = None
        if self.taps:
            import torch

            rows = np.concatenate([self.kept[j] for j in self.taps], 1)
            self.tapped = torch.from_numpy(rows).to("cuda")
        self.kept = {}
        return x[start:]

    def invalidate(self, row):
        """The cache's rows from `row` on were written by another (the decode, an iGPU prefill), which has
        finished writing them before the next prefill."""
        self.valid = min(self.valid, row)

    def _pack_cached(self, start):
        """Rows [valid, start) of every layer's keys and values, from the cache into the attention's operands."""
        r0 = self.valid // 64 * 64
        if start <= r0:
            return
        t0 = time.perf_counter()
        b0, b1 = r0 // 64, -(-start // 64)
        for j in range(len(self.layers)):
            ks, vs = self.kv.host(j)
            kvp = self.kvp[j].region(
                [
                    ((h * self.nb + b0) * 2 * OP, (h * self.nb + b1) * 2 * OP)
                    for h in range(W.NKV)
                ]
            )
            H.kv_pack(ks[r0:start], vs[r0:start], r0, start - r0, self.nb, W.NKV, kvp)
        self._t("kv_pack", t0)

    def _run(self, x, b0, b1, chunks):
        """Every layer of block [b0, b1) of the prompt, x in place."""
        n = b1 - b0
        gm = TA.half_rows(n)
        self.M = gm
        self.A, self.C, self.U, self.acc = self._bufs(gm)
        self._prepare(b0, b1, gm)
        self.packed = {}
        self.rows = [(b0 + h * gm, min(gm, n - h * gm)) for h in range(-(-n // gm))]
        self.hchunks = [
            [c for c, (r0, _) in enumerate(chunks) if h0 <= r0 < h0 + gm]
            for h0, _ in self.rows
        ]
        self.chunks, self.pend = chunks, {}
        stages = (
            self._s_qkv,
            self._s_attn,
            self._s_o,
            self._s_gu,
            self._s_dn,
            self._s_post,
        )
        nl = len(self.layers)
        for h in range(len(self.rows)):
            self._s_qkv(x, 0, h)
        for j in range(nl):
            for st, h, dj in ORDER[len(self.rows)]:
                if j + dj < nl:
                    stages[st](x, j + dj, h)

    def _prepare(self, r0, r1, gm):
        """The block's kernels, and its padding rows' 64-row blocks (past r1, below the padded end) of qp and
        every layer's kvp zeroed."""
        self.fa_runs = TA.runs(r0, r1, gm, self.rt)
        b0, b1 = -(-r1 // 64), TA.padded(r1) // 64
        if b1 > b0:
            q = self.qp.region(
                [
                    ((h * self.nb + b0) * OP, (h * self.nb + b1) * OP)
                    for h in range(W.NQ)
                ]
            )
            a = q.host(write=True)
            for h in range(W.NQ):
                a[(h * self.nb + b0) * OP : (h * self.nb + b1) * OP] = 0
            for kvp in self.kvp:
                spans = [
                    ((h * self.nb + b0) * 2 * OP, (h * self.nb + b1) * 2 * OP)
                    for h in range(W.NKV)
                ]
                a = kvp.region(spans).host(write=True)
                for lo, hi in spans:
                    a[lo:hi] = 0

    def _rms_pack(self, A, x, t, w):
        t0 = time.perf_counter()
        H.rms_pack_a(x, t, self.M, w, self.eps, W.D, [A])
        self._t("pack", t0)

    def _s_qkv(self, x, j, h):
        r0, t = self.rows[h]
        # packed by the previous layer's _s_post but in the first layer
        if not self.packed.pop(h, False):
            self._rms_pack(self.A[h]["x"], x[r0 : r0 + t], t, self.norms[j]["attn"])
        self.pend[("qgkv", h)] = self._start("qgkv", j, h)

    def _s_attn(self, x, j, h):
        """attention_pre per chunk of the half, then the half's attention."""
        cs = self._cs("qgkv", self.pend.pop(("qgkv", h)), self.rows[h][1], h)
        t0 = time.perf_counter()
        R0, t = self.rows[h]
        for c in self.hchunks[h]:
            r0, tc = self.chunks[c]
            self._attention_pre(j, cs, r0 - R0, r0, tc)
        self._t("attn_pre", t0)
        s, e, ks = self.fa_runs[h]
        v = ks[0 if W.is_full(self.layers[j]) else 1]
        blk = W.NQ * W.DH * 64 * 9 // 8  # pa's bytes a 64-row block
        pa = self.pa.region([(R0 // 64 * blk, -(-(R0 + t) // 64) * blk)])
        # what it reads: its rows' queries [q0, q1) of every head, the keys [0, q1) of every kv head (so that the
        # host fills the next half's rows while it runs)
        q0, q1 = s // 64, e // 64
        nb = self.nb
        qp = self.qp.region(
            [((h * nb + q0) * OP, (h * nb + q1) * OP) for h in range(W.NQ)]
        )
        kvp = self.kvp[j].region(
            [(h * nb * 2 * OP, (h * nb + q1) * 2 * OP) for h in range(W.NKV)]
        )
        kernel = TA.call(v)[0]
        # a run-time build's scalars: its first q pass, the half's
        args = TA.runtime_args(s // 256, v[1], v[2]) if v[0] == "rt" else []
        kernel[(1,)](qp, kvp, pa, *args, enable_fp_fusion=False, **B.attn_call(v))
        self.pend[("att", h)] = pa

    def _attention_pre(self, j, cs, rc, r0, t):
        """Rows [r0, r0 + t) (rows rc on of the half's C buffers) of the q | gate | k | v GEMM summed into qg;
        their q (normed, roped but on a full layer, scaled to log2 units by log2e / sqrt(dh)) and K (likewise) and
        V into the attention's operands, K and V also into the layer's rows of `kv`."""
        L, nm = self.layers[j], self.norms[j]
        full = W.is_full(L)
        ks, vs = self.kv.host(j)
        kb, vb = ks[r0 : r0 + t], vs[r0 : r0 + t]
        b0, b1 = r0 // 64, -(-(r0 + t) // 64)
        qp = self.qp.region(
            [((h * self.nb + b0) * OP, (h * self.nb + b1) * OP) for h in range(W.NQ)]
        )
        kvp = self.kvp[j].region(
            [
                ((h * self.nb + b0) * 2 * OP, (h * self.nb + b1) * 2 * OP)
                for h in range(W.NKV)
            ]
        )
        acc, pend = cs
        H.qkv_post_fa(
            acc,
            pend,
            self.M,
            rc,
            r0,
            t,
            W.NQ,
            W.NKV,
            2 * DQ,
            nm["qn"],
            nm["kn"],
            W.EPS,
            None if full else self.cs[r0:],
            None if full else self.sn[r0:],
            float(np.log2(np.e) / np.sqrt(W.DH)),
            self.nb,
            qp,
            kvp,
            self.qg[r0 : r0 + t],
            kb,
            vb,
        )

    def _s_o(self, x, j, h):
        pa = self.pend.pop(("att", h))
        R0, t = self.rows[h]
        t0 = time.perf_counter()
        H.fa_o_pack(
            pa,
            self.nb,
            W.NQ,
            TA.PA_QMAP,
            R0,
            t,
            self.qg[R0 : R0 + t, DQ:],
            0,
            DQ,
            [self.A[h]["o"]],
        )
        self._t("attn_post", t0)
        self.pend[("o", h)] = self._start("o", j, h)

    def _s_gu(self, x, j, h):
        """x += the o GEMM's output (through the post-attention norm); then the MLP's A = rms(x) * w_ffn and the
        up | gate GEMM's runs, chunk by chunk of N."""
        r0, t = self.rows[h]
        nm = self.norms[j]
        cs = self._cs("o", self.pend.pop(("o", h)), t, h)
        self._post_add(
            cs, x[r0 : r0 + t], t, nm["attn_post"], self.A[h]["u"], nm["ffn"]
        )
        self.pend[("gu", h)] = [
            self._start("gu", j, h, chunk=ch) for ch in range(B.GU_SPLIT)
        ]

    def _s_dn(self, x, j, h):
        """Per chunk of the up | gate GEMM's columns: its K pieces summed into SiLU(gate) * up, packed into the
        GLU buffer; then each down K piece queued as soon as its K tiles are there."""
        t = self.rows[h][1]
        pieces = self.gx["dn"].pieces
        per = B.GU_UNITS // B.GU_SPLIT  # units a chunk
        icu = B.GU_UNIT
        dn, ready = {}, 0
        for ch, runs in enumerate(self.pend.pop(("gu", h))):
            t0 = time.perf_counter()
            cs = [runs[kp] for kp in sorted(runs)]
            for c in cs:
                c.host()
            self._t("gemm_wait", t0)
            t0 = time.perf_counter()
            c0 = ch * per * icu // 64
            c1 = min((ch + 1) * per * icu, W.I) // 64
            u = self.U[h].region(
                self._tiles(self.M, c0, -(-min((ch + 1) * per * icu, W.I) // 64))
            )
            H.glu_pack(
                cs,
                self.M,
                t,
                icu,
                ch * per,
                (ch + 1) * per,
                W.I,
                B.GLU_KT,
                u,
            )
            self._t("glu", t0)
            while ready < len(pieces) and sum(pieces[ready]) <= c1:
                dn.update(self._start("dn", j, h, [ready]))
                ready += 1
        assert ready == len(pieces)
        self.pend[("dn", h)] = dn

    def _s_post(self, x, j, h):
        """x += the down GEMM's output (through the post-MLP norm), and the next layer's input norm packed into
        its q | gate | k | v GEMM's A (_s_qkv's)."""
        r0, t = self.rows[h]
        cs = self._cs("dn", self.pend.pop(("dn", h)), t, h)
        nxt = j + 1 < len(self.layers)
        self._post_add(
            cs,
            x[r0 : r0 + t],
            t,
            self.norms[j]["ffn_post"],
            *((self.A[h]["x"], self.norms[j + 1]["attn"]) if nxt else ()),
        )
        self.packed[h] = nxt
        if j in self.kept:
            a, b = max(r0, self.tap0), r0 + t
            if b > a:
                self.kept[j][a - self.tap0 : b - self.tap0] = x[a:b]

    def _post_add(self, cs, xh, t, w, A=None, wn=None):
        t0 = time.perf_counter()
        acc, pend = cs
        H.post_add(
            acc,
            pend,
            self.M,
            t,
            w,
            self.post_eps,
            xh,
            wn,
            self.eps,
            W.D,
            [A] if A is not None else (),
            self.M,
        )
        self._t("host", t0)


def bench(pf, prompt, lengths, runs):
    """Wall time of warm prefills of prompt(n) at each of lengths: one untimed, then `runs` timed (a FusedProgram
    runs several kernels a call, so a whole prefill is timed, not a kernel)."""
    for n in lengths:
        ids = prompt(n)
        pf.prefill(ids)
        ts = []
        for _ in range(runs):
            t0 = time.perf_counter()
            pf.prefill(ids)
            ts.append((time.perf_counter() - t0) * 1e3)
        ts.sort()
        print(
            f"[bench] prefill L={n} median {ts[len(ts) // 2]:.1f} ms min {ts[0]:.1f} ms",
            flush=True,
        )


def _continue(build_dir, w, ids):
    import torch

    from . import decode as D
    from .igpu_prefill import IgpuPrefill

    n = len(ids)
    s = n // 2 // TA.STEP * TA.STEP
    if not s:
        raise SystemExit(f"continue: a prompt of at least {2 * TA.STEP} tokens")
    kv = D.KVCache(W.N_LAYERS, n)
    dec = D.Decode(w, kv)
    pf = Prefill(build_dir, w, kv=kv)

    def last(x):
        return torch.as_tensor(x[-1]).float().cpu()

    def cos(a, b):
        return float(torch.nn.functional.cosine_similarity(a, b, dim=0))

    t0 = time.perf_counter()
    whole = last(pf.prefill(ids))
    print(f"{n} tokens: {time.perf_counter() - t0:.3f} s whole")
    pf.prefill(ids[:s])
    t0 = time.perf_counter()
    own = last(pf.prefill(ids[s:], start=s))
    print(f"{n - s} tokens after {s} (rows its own): {time.perf_counter() - t0:.3f} s")
    ig = IgpuPrefill(dec)
    ig.prefill(ids[:s])
    torch.cuda.synchronize()  # the rows written before the NPU reads them
    pf.invalidate(0)
    t0 = time.perf_counter()
    other = last(pf.prefill(ids[s:], start=s))
    print(
        f"{n - s} tokens after {s} (rows the iGPU's): {time.perf_counter() - t0:.3f} s"
    )
    gpu = last(ig.prefill(ids))
    a, b = (int(dec.head.logits(r).argmax()) for r in (whole, gpu))
    c = [cos(own, whole), cos(other, whole), cos(whole, gpu)]
    print(
        f"{n} tokens: last row cos own {c[0]:.5f}, iGPU's rows {c[1]:.5f}, "
        f"against the iGPU prefill {c[2]:.5f}; next token {a} vs iGPU {b}"
    )
    ok = c[0] > 0.9999 and c[1] > 0.999 and c[2] > 0.99 and a == b
    print("PASS!" if ok else "failed.")
    return 0 if ok else 1


def main():
    """build OUT: every device into OUT. check: a prompt's prefill against the PyTorch reference (the last
    position's logits, by cosine and next token). continue: a prompt prefilled whole, then from its middle on over
    the cache -- rows this prefill wrote, then rows the iGPU prefill wrote -- each against the whole, and the
    whole against the iGPU prefill (the reference is too slow for a long prompt). bench: [bench] lines at
    --lengths. All but build run on the cached build (`build.fused_prefill`)."""
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "check", "continue", "bench"])
    ap.add_argument("out", nargs="?", help="build: the directory")
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--prompt-len", type=int, default=0, help="repeat to N tokens")
    ap.add_argument("--layers", type=int, default=W.N_LAYERS)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--lengths", default="1024,2048,4096", help="bench: prompt lengths")
    args = ap.parse_args()
    if args.cmd == "build":
        B.build(args.out)
        return 0
    w = W.Weights()
    base = w.tokenizer().encode(args.prompt).ids

    def prompt(n):
        return (base * (n // len(base) + 1))[:n]

    build_dir = B.fused_prefill()["build_dir"]
    if args.cmd == "bench":
        pf = Prefill(build_dir, w)
        bench(pf, prompt, [int(v) for v in args.lengths.split(",")], args.runs)
        return 0
    ids = prompt(args.prompt_len) if args.prompt_len else base
    if args.cmd == "continue":
        return _continue(build_dir, w, ids)
    layers = list(range(args.layers))
    pf = Prefill(build_dir, w, layers)
    t0 = time.perf_counter()
    x = pf.prefill(ids)
    dt = time.perf_counter() - t0
    tms = {k: round(v, 3) for k, v in sorted(pf.times.items())}
    print(f"{len(ids)} tokens: {dt:.3f} s; host {tms}")
    import torch

    from .reference import Reference

    ref = Reference(w, layers)
    got = ref.logits(torch.from_numpy(x[-1]))
    want = ref.logits(ref.forward(ids)[-1])
    cos = float(torch.nn.functional.cosine_similarity(got, want, dim=0))
    a, b = int(got.argmax()), int(want.argmax())
    print(f"{len(ids)} tokens: logits cos {cos:.5f}; next token {a} vs ref {b}")
    ok = a == b and cos > 0.98
    print("PASS!" if ok else "failed.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
