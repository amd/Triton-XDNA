# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Qwen4's prefill on the NPU: the engine's forward with every projection on
`npu.NpuBackend`'s device, a 128-row chunk at a time and queued ahead of the
host's work, as mlir-air's `Qwen4Prefill` runs its own device: the mixers'
down and up, the Gated DeltaNet and attention projections and the shared
expert as dense GEMMs, the routed experts as expert GEMMs on resident
weights. The host keeps the mixers' arithmetic, the recurrence, the attention
core, the indexer, the router and the n-gram block.

It leaves the state the reference leaves, so `npu_decode.NpuDecode` takes a
prompt from it as it does from the host's forward.
"""

import ctypes
import math
import os
import threading
from pathlib import Path

import numpy as np
import torch
from ml_dtypes import bfloat16

from fp_superkernel import host as H

from . import engine as E
from . import host as QH
from . import npu as NPU

W, R = E.W, E.R
rmsnorm, rope, t = R.rmsnorm, R.rope, R.t
TM, TK = 32, 128
G4 = NPU.G4
THREADS = 16
_p, _i = ctypes.c_void_p, ctypes.c_int


def host_lib():
    """mlir-air's host C for this model (`kernels/q4_host.c`), built once."""
    from air_examples.llms.shared.fused_prefill import hostops as HO

    src = Path(E._Q4) / "kernels"
    out = Path(os.path.expanduser("~/.triton/cache/qwen4_host"))
    out.mkdir(parents=True, exist_ok=True)
    so = out / "libq4host.so"
    q35 = Path(E._Q4).parent / "qwen35_0_8b_q4nx" / "kernels" / "q35_host.c"
    HO.build_lib(src / "q4_host.c", so, THREADS, [q35, src / "attn_host.c"])
    q = ctypes.CDLL(str(so))
    q.gdn_chunk_z.argtypes = [_p, _i, _p, _i, _p, _i, _i] + [_p] * 9 + [_i]
    q.hc_norm_rows.argtypes = [_p] * 5 + [_i, ctypes.c_float, _i]
    q.hc_mix_rows.argtypes = [_p] * 3 + [_i, _i]
    q.hc_combine_rows.argtypes = [_p] * 3 + [_i, _i]
    q.router_logits.argtypes = [_p, _i, _i, _p, _i, _p, _i]
    q.attn_prefill.argtypes = [_p, _i, _p, _i, _p, _p] + [_i] * 4 + [_p, _p, _p, _i, _i]
    q.idx_select.argtypes = [_p] + [_i] * 5 + [_p, _p, _i]
    return q


def _f(v):
    return np.ascontiguousarray(v.numpy(), np.float32)


def ngram_embed(table, tokens, start, n):
    """`NGramTable.embed` for every position at once: emb [n, PLE_DIM]
    (float32) of positions start .. start + n - 1 of `tokens`."""
    tok = np.asarray(tokens, np.int64)
    pos = np.arange(start, start + n)
    eos = W.EOS
    m = [np.uint64(v & ((1 << 64) - 1)) for v in table.mult]
    ctx, cut = [tok[pos]], np.zeros(n, bool)
    for s in range(1, W.PLE_NGRAM):
        p = np.where(pos - s >= 0, tok[np.maximum(pos - s, 0)], -1)
        cut = cut | (p < 0) | (p == eos)
        ctx.append(np.where(cut, eos, p))
    rows = np.empty((n, W.PLE_HEADS), np.int64)
    mixed = ctx[0].astype(np.uint64) * m[0]
    for g in range(2, W.PLE_NGRAM + 1):
        mixed = mixed ^ (ctx[g - 1].astype(np.uint64) * m[g - 1])
        for h in range((g - 2) * W.PLE_PER_GRAM, (g - 1) * W.PLE_PER_GRAM):
            rows[:, h] = (mixed % np.uint64(table.vocab[h])).astype(
                np.int64
            ) + table.offset[h]
    assert rows.min() >= 0 and rows.max() < table.n_rows
    # (sorted: the memmap reads its pages in file order)
    flat = rows.ravel()
    o = np.argsort(flat, kind="stable")
    b = np.empty((flat.size, table.row_bytes), np.uint8)
    b[o] = table.read(flat[o])
    b = b.reshape(flat.size, W.PLE_ROW // 32, 34)
    d = b[..., :2].copy().view(np.float16).astype(np.float32)
    q = b[..., 2:].copy().view(np.int8).astype(np.float32)
    return np.ascontiguousarray((d * q).reshape(n, W.PLE_DIM))


class NpuEngine(E.Engine):
    """`Engine` with every site on the NPU backend `b`, a prompt's rows in
    chunks through each phase."""

    def __init__(self, w, b):
        super().__init__(w, dict.fromkeys(E.SITES, b))
        self.b = b
        self.q = host_lib()
        self.bufs = {}
        self._ple = None
        self.times = {}

    # ---- the device's GEMMs ----

    def _start(self, l, site, x):
        """Queue site's GEMM on x [n, k] (float32 numpy), every group."""
        b = self.b
        b._load(l)
        s = b.sites[site]
        groups = b.groups(x.shape[0])
        pend = []
        for g, r0, nr in groups:
            QH.tile_g(x[r0 : r0 + nr], b.a_group(s["k"], g), TM, TK)
            pend.append(b.start_g(site, g, nr))
        return s, groups, pend

    def _finish(self, started):
        """The queued GEMM's rows, float32 numpy [n, out]."""
        s, groups, pend = started
        n = groups[-1][1] + groups[-1][2]
        out = np.empty((n, s["n"]), np.float32)
        for (g, r0, nr), pd in zip(groups, pend):
            QH.c_f32(self.b.wait_g(pd, nr), out[r0 : r0 + nr], G4)
        return out

    def _buf(self, name, rows, width):
        k = (name, rows, width)
        if k not in self.bufs:
            self.bufs[k] = np.empty((rows, width), np.float32)
        return self.bufs[k]

    def _buf16(self, name, rows, width):
        k = (name, rows, width)
        if k not in self.bufs:
            self.bufs[k] = np.empty((rows, width), np.uint16)
        return self.bufs[k]

    # ---- hyper-connections ----

    def mix(self, m, res, key=None):
        """The mixer, chunk by chunk through each phase: norm and tile a
        chunk, queue its down; SiLU and tile each down's rows, queue the up;
        mix each up's rows."""
        if key is None:  # the head mixer
            return R.Reference.mix(self, m, res, key)
        norm, _, _, inject = m
        b = self.b
        l = key[0]
        b._load(l)
        r, L = _f(res), res.shape[0]
        nw = _f(norm)
        injw = None if inject is None else _f(inject)
        xn, lo = (self._buf(n, L, w) for n, w in (("xn", W.HCD), ("lo", W.HC_RANK)))
        x, inj = self._buf(f"x.{key[1]}", L, W.D), self._buf(f"inj.{key[1]}", L, W.HC)
        dn, up = f"{l}.{key[1]}.down", f"{l}.{key[1]}.up"
        sd, su = b.sites[dn], b.sites[up]
        groups = b.groups(L)
        pend = []
        for g, r0, nr in groups:
            QH.hc_norm_g(
                r[r0 : r0 + nr], nw, injw, xn[r0 : r0 + nr], inj[r0 : r0 + nr],
                b.a_group(sd["k"], g), W.EPS, TM, TK,
            )  # fmt: skip
            pend.append(b.start_g(dn, g, nr))
        for i, (g, r0, nr) in enumerate(groups):
            QH.hc_silu_g(
                b.wait_g(pend[i], nr), nr, lo[r0 : r0 + nr], b.a_group(su["k"], g),
                TM, TK,
            )  # fmt: skip
            pend[i] = b.start_g(up, g, nr)
        for i, (g, r0, nr) in enumerate(groups):
            QH.hc_mix_g(
                xn[r0 : r0 + nr], b.wait_g(pend[i], nr), nr, x[r0 : r0 + nr], G4
            )
        return t(x), (None if inject is None else t(inj))

    def combine(self, res, out, inj):
        # in place: the layer replaces res with the result (reference.layer)
        r = res.numpy()
        assert r.dtype == np.float32 and r.flags.c_contiguous and r.flags.writeable
        QH.hc_combine(r, _f(out), _f(inj))
        return t(r)

    # ---- the n-gram block: its products on a side thread from the start ----

    def forward(self, ids, collect=None, lm=True):
        self._ple = None
        if W.PLE_LAYER in self.layers:
            toks, p0, L = self.tokens + list(ids), self.pos, len(ids)
            key_w, value_w = self.weights(W.PLE_LAYER)["ple"][:2]
            box = {}

            def products():
                emb = t(ngram_embed(self.w.ngram, toks, p0, L))
                box["kv"] = (emb @ key_w.T, emb @ value_w.T)

            th = threading.Thread(target=products)
            th.start()
            self._ple = (th, box)
        threads = H.LAUNCH["num_cpu_threads"]
        H.LAUNCH["num_cpu_threads"] = THREADS  # the host kernels' row threads
        try:
            return R.Reference.forward(self, ids, collect, lm)
        finally:
            H.LAUNCH["num_cpu_threads"] = threads
            if self._ple is not None:
                self._ple[0].join()
            self._ple = None

    def ple_kv(self, l, L):
        if self._ple is None:
            return R.Reference.ple_kv(self, l, L)
        th, box = self._ple
        th.join()
        return box["kv"]

    def ple(self, l, res):
        """`Reference.ple` as two Triton CPU kernels (`host.ple`)."""
        _, _, conv_w, nk, nq, nc = self.weights(l)["ple"]
        L = res.shape[0]
        key, value = self.ple_kv(l, L)
        h0 = self.ple_hist.shape[0]
        hist = self._buf("ple_h", h0 + L, W.HCD)
        hist[:h0] = self.ple_hist.numpy()
        if ("ple_cw", l) not in self.bufs:
            self.bufs[("ple_cw", l)] = np.ascontiguousarray(_f(conv_w).T)
        out = np.empty((L, W.HCD), np.float32)
        QH.ple(
            _f(res), _f(key), _f(value), _f(nk), _f(nq), _f(nc),
            self.bufs[("ple_cw", l)], hist, self._buf("ple_g", L, W.HCD), out,
            W.EPS, W.PLE_NGRAM,
        )  # fmt: skip
        self.ple_hist = t(hist[-h0:].copy())
        return t(out)

    # ---- Gated DeltaNet ----

    def gdn(self, l, x):
        """Every chunk's input GEMM queued first; per chunk the host's conv,
        delta rule and gated norm (mlir-air's host C, on the device's bf16
        rows), then its output GEMM queued."""
        b = self.b
        conv_w, norm_w, a, dt = (_f(v) for v in self.weights(l)["mix"][5:])
        conv_w = np.ascontiguousarray(conv_w.T)  # [taps, QKV]
        xs = _f(x)
        L, nz = xs.shape[0], W.NVH * W.DV
        s_in, groups, pend = self._start(l, f"{l}.in", xs)
        so = b.sites[f"{l}.out"]
        al_w, be_w = self.weights(l)["mix"][3:5]  # 64 rows: the host's
        al, be = x @ al_w.T, x @ be_w.T
        ba = np.ascontiguousarray(torch.cat([be, al], 1).numpy().astype(bfloat16))
        ba = ba.view(np.uint16)
        hist = _f(self.conv.get(l, torch.zeros(W.CONV - 1, W.QKV))).copy()
        st = _f(self.state.get(l, torch.zeros(W.NVH, W.DK, W.DV))).copy()
        u = np.empty((128 + W.CONV - 1, W.QKV), np.float32)
        y = np.empty((128, W.QKV), np.float32)
        out = self._buf("gdn_o", L, nz)
        ld = s_in["npd"]
        po = []
        for (g, g0, gn), pd in zip(groups, pend):
            lz = self._buf16("gdn_z", G4 * 128, ld)
            QH.c_rows(b.wait_g(pd, gn), lz[:gn], G4)
            for r0 in range(g0, g0 + gn, 128):  # the recurrence, a chunk a call
                nr, z = min(128, g0 + gn - r0), lz[r0 - g0 :]
                self.q.gdn_chunk_z(
                    z.ctypes.data, ld, z[:, W.QKV :].ctypes.data, ld,
                    ba[r0:].ctypes.data, 2 * W.NVH, nr, hist.ctypes.data,
                    conv_w.ctypes.data, a.ctypes.data, dt.ctypes.data,
                    norm_w.ctypes.data, st.ctypes.data, u.ctypes.data, y.ctypes.data,
                    out[r0:].ctypes.data, THREADS,
                )  # fmt: skip
            QH.tile_g(out[g0 : g0 + gn], b.a_group(so["k"], g), TM, TK)
            po.append(b.start_g(f"{l}.out", g, gn))
        self.conv[l], self.state[l] = t(hist), t(st)
        return t(self._finish((so, groups, po)))

    # ---- attention ----

    def sel_keys(self, l, x, pos):
        """The indexer's selection as the host's attention takes it: (off
        int32 [L + 1], sel int32, td) with token t's keys sel[off[t] ..
        off[t + 1]), td the first token that selects (L if none)."""
        iq_w, ik_w, iqn, ikn = self.weights(l)["indexer"]
        raw = x @ ik_w.T  # [L, IDX_DH]
        if l in self.idx_raw:
            raw = torch.cat([self.idx_raw[l], raw])
        self.idx_raw[l] = raw
        L, P0 = len(pos), int(pos[0])
        off = np.zeros(L + 1, np.int32)
        nv = (pos + 1) // W.IDX_POOL  # complete pools each query sees
        if not bool((nv > W.IDX_TOPK).any()):
            return off, off, L
        npool = raw.shape[0] // W.IDX_POOL
        starts = torch.arange(npool) * W.IDX_POOL
        pools = raw[: npool * W.IDX_POOL].view(npool, W.IDX_POOL, W.IDX_DH).mean(1)
        pools = rope(rmsnorm(pools, ikn)[:, None], starts)[:, 0]
        iq = rope(rmsnorm((x @ iq_w.T).view(L, W.IDX_NH, W.IDX_DH), iqn), pos)
        score = torch.einsum("thd,bd->thb", iq, pools).relu().sum(1)
        score = np.ascontiguousarray((score / math.sqrt(W.IDX_DH)).numpy())
        sel = np.empty(L * (W.IDX_TOPK + 1) * W.IDX_POOL, np.int32)
        self.q.idx_select(
            score.ctypes.data, npool, P0, L, W.IDX_POOL, W.IDX_TOPK,
            off.ctypes.data, sel.ctypes.data, THREADS,
        )  # fmt: skip
        return off, sel, int(np.argmax(np.diff(off) > 0))

    def attention(self, l, x):
        """The projections on the device; q and k norms and RoPE, then the
        gated attention over every key or the indexer's selection, on the
        host (mlir-air's host C)."""
        qn, kn = self.weights(l)["mix"][5:]
        L = x.shape[0]
        pos = torch.arange(self.pos, self.pos + L)
        dq, dk = W.NQ * W.DH, W.NKV * W.DH
        y = t(self._finish(self._start(l, f"{l}.in", _f(x))))  # q | gate | k | v
        q = rope(rmsnorm(y[:, :dq].view(L, W.NQ, W.DH), qn), pos).contiguous()
        k = rope(rmsnorm(y[:, 2 * dq : 2 * dq + dk].view(L, W.NKV, W.DH), kn), pos)
        v = y[:, 2 * dq + dk :].reshape(L, W.NKV, W.DH)
        if l in self.kv:
            k = torch.cat([self.kv[l][0], k])
            v = torch.cat([self.kv[l][1], v])
        k, v = k.contiguous(), v.contiguous()
        self.kv[l] = (k, v)
        off, sel, td = self.sel_keys(l, x, pos)
        o = self._buf("attn_o", L, dq)
        self.q.attn_prefill(
            q.data_ptr(), dq, y[:, dq:].data_ptr(), y.shape[1], k.data_ptr(),
            v.data_ptr(), dk, self.pos, L, td, off.ctypes.data, sel.ctypes.data,
            o.ctypes.data, dq, THREADS,
        )  # fmt: skip
        return t(self._finish(self._start(l, f"{l}.out", o)))

    # ---- MoE ----

    def route(self, l, x):
        """Each row's TOP_K experts and their normalized weights (a Triton
        CPU kernel, `host.route`)."""
        if ("router", l) not in self.bufs:  # the router transposed, [D, E]
            w = self.weights(l)["router"][0].numpy()
            self.bufs[("router", l)] = np.ascontiguousarray(w.T, np.float32)
        return QH.route(_f(x), self.bufs[("router", l)], W.TOP_K)

    def moe(self, l, x):
        """The shared expert's GEMMs under the routed experts' host work: its
        gate | up queued before the router, its down once the routed experts'
        first runs are queued; its rows added to theirs at the end."""
        b = self.b
        if ("sgate", l) not in self.bufs:
            self.bufs[("sgate", l)] = _f(self.weights(l)["router"][1])
        xs = _f(x)
        s_gu, groups, pend = self._start(l, f"{l}.sgu", xs)
        idx, top = self.route(l, x)
        sdn = []
        sd = b.sites[f"{l}.sdn"]

        def shared_down():
            for (g, r0, nr), pd in zip(groups, pend):
                gu = b.wait_g(pd, nr)  # gate | up
                QH.glu_g(gu, nr, W.I_SHARED, b.a_group(sd["k"], g), TM, TK)
                sdn.append(b.start_g(f"{l}.sdn", g, nr))

        # (the experts' A tiles round the rows to bf16 as they read them)
        out = b.experts(l, xs, idx, top, shared_down)
        for (g, r0, nr), pd in zip(groups, sdn):
            QH.shared_add_g(
                out[r0 : r0 + nr], xs[r0 : r0 + nr], self.bufs[("sgate", l)],
                b.wait_g(pd, nr), nr, G4,
            )  # fmt: skip
        return t(out), (t(idx), t(top))
