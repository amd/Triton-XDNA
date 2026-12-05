# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The prefill on the device `build.py` makes, run chunk by chunk as mlir-air's
fused prefill (`dense.py` `DensePrefill`, `engine.py`) runs its own: 128-token
chunks, GEMMs on chunk pairs (2i, 2i + 1) from three chunks on, per-chunk A,
C, q and o buffers, a layer's KV records per attention group. Loading
(weight reads, config, B packing) is mlir-air's own code; it runs once. The
host side between the device's ops is `host.py`.

It keeps what `DensePrefill` keeps for a decode (each layer's roped K and raw
V, `kv_view`), so it stands where `DensePrefill` does.
"""

import json

import airsrc
import numpy as np
from ml_dtypes import bfloat16
from triton.backends.amd_triton_npu.npu_runner import (
    Device,
    sub_bo,
    sync_from,
    sync_to,
    view,
)

from . import host as H
from .build import op_name

airsrc.register_air_examples()
from air_examples.llms.shared.fused_prefill import dense as AD  # noqa: E402
from air_examples.llms.shared.fused_prefill import device as D  # noqa: E402
from air_examples.llms.shared.fused_prefill import models as AM  # noqa: E402
from air_examples.llms.shared.fused_prefill import packing as P  # noqa: E402

DESC = AM.MODELS["llama32_1b_q4nx"]
TM, TK, M = D.TM, D.TK, D.M


def gemm_rt(k, npd, act, wq, p):
    """The run-time ints of a GEMM op: its rounds, then one K loop's trip count
    and the drain of its mode (int4 or bf16 weights, paired or not, the
    activation or not), the other loops none."""
    ks, i4, pr = D.k_pad(k) // TK, wq == 1, p == 1
    return tuple(int(v) for v in (
        npd // D.NR, ks // 4 * (i4 and not pr), ks // 2 * (i4 and pr),
        ks // 4 * (not i4 and not pr), ks // 2 * (not i4 and pr),
        act, 1 - act, act * pr, (1 - act) * pr,
    ))  # fmt: skip


class Prefill:
    """prefill(ids) returns the last token's logits."""

    EMBED = "model.embed_tokens.weight"

    def __init__(self, dev_dir, desc=DESC):
        # what this prefill runs of DensePrefill's: the dense family, without
        # q / k / v bias, OLMo's norms or a padded head dim
        if (desc.family, desc.qkv_bias, desc.post_norm, desc.qk_norm_rows,
                desc.attn_dh) != ("dense", False, False, False, 0):  # fmt: skip
            raise ValueError(f"fp_superkernel does not run {desc}")
        self.desc = desc
        self.cfg = AM.spec(desc).CFG
        self.max_len = desc.max_len
        with open(f"{dev_dir}/dev.ops.json") as f:
            nargs = json.load(f)["nargs"]
        self.dev = Device(f"{dev_dir}/dev.xclbin", nargs, f"{dev_dir}/dev.txn.h")
        self.suspended = False
        self.kv = []
        self.current_context_length = 0
        self.abuf, self.sites = {}, {}
        self.chunk_bufs, self.chunk_runs, self.chunk_attn = {}, {}, {}
        self.n_chunks = 0
        self.held = set()
        self.rope_cache = {}
        self.q16 = None

    # ---- loading (mlir-air's) ----

    def load_weights(self, model=None):
        e = self.desc
        path = AD.resolve(e, model)
        self.eps, self.inv_freq, self.rot, self.rope_scale = AD.config(e, path)
        b = P.open_weights(P.codec(e, path), path)
        self.bundle = b
        dq, dk = e.heads * e.dh, e.kv_heads * e.dh
        self.norms = []
        for L in range(e.layers):
            # (DensePrefill's reader: it reads nothing of self but desc)
            w = AD.DensePrefill.layer_tensors(self, b, L)
            qkv = [np.concatenate(a) for a in zip(*w["qkv"])]
            self.gemm_site(f"{L}.qkv", e.d, dq + 2 * dk, P.pack_q4(*qkv), 1)
            for name, rows, k in (
                ("o", e.d, dq),
                ("gate", e.inter, e.d),
                ("up", e.inter, e.d),
                ("down", e.d, e.inter),
            ):
                self.gemm_site(f"{L}.{name}", k, rows, P.pack_q4(*w[name]), 1)
            self.norms.append(w["norms"])
        self.final_norm = b.bf16("model.norm.weight")
        self.lm = D.n_split(e.vocab)
        if e.tied:
            emb = b.bf16(self.EMBED)
            # pack_bf16 converts with hostops' bfp_rows, a C library this
            # prefill does not load: with host.bfp_rows instead
            bfp_rows, P.H.bfp_rows = P.H.bfp_rows, H.bfp_rows
            try:
                for i, (n0, n1) in enumerate(self.lm):
                    self.gemm_site(
                        f"lm.{i}", e.d, n1 - n0, P.pack_bf16(emb[n0:n1]), 0
                    )
            finally:
                P.H.bfp_rows = bfp_rows
        else:
            raw = b.q4nx("lm_head.weight", e.vocab, e.d)
            for i, (n0, n1) in enumerate(self.lm):
                packed = P.pack_q4(*(a[n0:n1] for a in raw))
                self.gemm_site(f"lm.{i}", e.d, n1 - n0, packed, 1)
        self.attn_setup()
        self.kvb = [self.kv_bo() for _ in range(e.layers)]
        self.warm("0.up")

    def gemm_site(self, site, k, n, packed, wq):
        npd = P.n_pad(n)
        if k not in self.abuf:
            a, am = self._a_buf(k, 1)
            self.abuf[k] = dict(a=a, am=am[:, : k // TK, 0])
        kp = packed.shape[1] * D.k_pad(k) // k
        packed = np.pad(packed, ((0, 0), (0, kp - packed.shape[1]), (0, 0)))
        w = self.dev.bo(packed.nbytes, 1)
        view(w, np.uint8, (packed.size,))[:] = packed.reshape(-1)
        sync_to(w)
        c = self.dev.bo(M * npd * 2, 2)
        self.sites[site] = dict(
            k=k, n=n, npd=npd, wq=wq, w=w, c=c, cm=view(c, bfloat16, (M, npd)), runs={}
        )

    # ---- GEMMs ----

    def _a_buf(self, k, chunks):
        dt, shape = P.a_layout("bfp16", k, chunks)
        a = self.dev.bo(int(np.prod(shape)), 0)
        am = view(a, dt, shape)
        am[:] = 0
        return a, am

    def _grt(self, s, act, p):
        return gemm_rt(s["k"], s["npd"], act, s["wq"], p)

    def _name(self, s, act, p):
        return op_name(s["k"], s["npd"], act, s["wq"], p)

    def mm(self, site, x, act=0):
        """x [t, k] f32 through site's GEMM on the unpaired A: [t, n] f32."""
        s, t = self.sites[site], x.shape[0]
        ab = self.abuf[s["k"]]
        H.tile_a(x, ab["am"], TM, TK)
        sync_to(ab["a"])
        if act not in s["runs"]:
            name = self._name(s, act, 0)
            s["runs"][act] = self.dev.launch(
                name, {0: ab["a"], 1: s["w"], 2: s["c"]}, self._grt(s, act, 0)
            )
        sync_to(s["c"], 64, 0)
        s["runs"][act].start()
        s["runs"][act].wait()
        sync_from(s["c"], t * s["npd"] * 2, 0)
        return H.bf16_to_f32(s["cm"], t, s["n"])

    def chunk_rows(self, n):
        chunks = [(r0, min(M, n - r0)) for r0 in range(0, n, M)]
        self.n_chunks = len(chunks)
        return chunks

    def _pair(self, c):
        if self.n_chunks < 3 or c | 1 >= self.n_chunks:
            return None
        return c // 2, c % 2

    def a_chunk(self, k, c):
        pr = self._pair(c)
        key = ("a", k, pr[0] if pr else c, pr is not None)
        if key not in self.chunk_bufs:
            self.chunk_bufs[key] = self._a_buf(k, 1 + (pr is not None))
        a, am = self.chunk_bufs[key]
        return a, am[:, : k // TK, pr[1] if pr else 0]

    def _chunk_run(self, site, c, act, role):
        s = self.sites[site]
        pr = self._pair(c)
        p = int(pr is not None)
        name = self._name(s, act, p)
        g = pr[0] if pr else c
        key = (name, role, g)
        if key not in self.chunk_runs:
            ck = ("c", role, s["npd"], g, p)
            if ck not in self.chunk_bufs:
                cb = self.dev.bo((1 + p) * M * s["npd"] * 2, 2)
                cm = view(cb, bfloat16, (1 + p, M, s["npd"]))
                self.chunk_bufs[ck] = (cb, cm)
            bos = {0: self.a_chunk(s["k"], c)[0], 1: s["w"], 2: self.chunk_bufs[ck][0]}
            la = self.dev.launch(name, bos, self._grt(s, act, p))
            self.chunk_runs[key] = (la, self.chunk_bufs[ck])
        return self.chunk_runs[key]

    def gemm_start(self, site, c, act=0):
        s = self.sites[site]
        tag = site.split(".")[-1]
        la, (cb, cm) = self._chunk_run(site, c, act, tag)
        pr = self._pair(c)
        slot = pr[1] if pr else 0
        if pr and slot == 0:
            self.held.add(la)
        else:
            self.held.discard(la)
            la.set_bo(1, s["w"])
            for part in range(len(cm)):
                sync_to(cb, 64, part * cm[0].nbytes)
            la.start()
        return la, cb, cm[slot], s["npd"], slot * cm[0].nbytes, tag

    def gemm_wait(self, pend, t):
        la, cb, cm, npd, off, tag = pend
        assert la not in self.held, f"{tag}: its pair was never started"
        la.wait()
        sync_from(cb, t * npd * 2, off)
        return cm

    def warm(self, site):
        self.gemm_wait(self.gemm_start(site, 0), 1)

    # ---- attention ----

    def attn_setup(self):
        # every op ("a", or "f" and "s") on the same two groups
        ops = D.attn_ops(self.cfg)
        self.groups = next(iter(ops.values()))
        assert all(g == self.groups for g in ops.values()), ops
        self.g = self.cfg.attn[self.groups[0]]
        self.hg = self.desc.heads // len(self.groups)
        self.rec = D.kv_rec(self.g) * 2  # bytes of one K block's record

    def attn_chunk(self, op, c):
        if (op, c) not in self.chunk_attn:
            g, hg, bos, parts = self.g, self.hg, {}, []
            for i, _ in enumerate(self.groups):
                n = hg * M * g.dh
                q = self.dev.bo(n * 9 // 8, 3 * i)
                o = self.dev.bo(n * 2, 3 * i + 2)
                qm = view(q, np.uint8, (hg, M * g.dh * 9 // 8))
                qm[:] = 0
                bos[3 * i], bos[3 * i + 2] = q, o
                parts.append(
                    dict(q=q, qm=qm, o=o, om=view(o, bfloat16, (hg, M, g.dh)), hg=hg)
                )
            la = self.dev.launch(op, bos, (1, 2 * self.rec, 0, 0, self._wb(op)))
            self.chunk_attn[(op, c)] = dict(parts=parts, run=la)
        return self.chunk_attn[(op, c)]

    def _wb(self, op):
        """The op's window in K blocks, as mlir-air's attention RTP."""
        win = (self.cfg.windows or {}).get(op) or D.NO_WINDOW
        return win // self.g.lkp

    def attn_start(self, op, kv, c, r0, t):
        ch, g = self.attn_chunk(op, c), self.g
        q0 = r0 // g.lkp
        nend = -(-(r0 + t) // g.lkp)
        # a sliding window's op reads the KV records from the window's first
        # block on, as mlir-air's engine does
        window = (self.cfg.windows or {}).get(op)
        k0 = max(0, q0 - window // g.lkp) if window else 0
        nkv = (nend - k0) + (nend - k0) % 2
        for i, (p, kp) in enumerate(zip(ch["parts"], kv)):
            sync_to(p["q"])
            if k0 not in kp["subs"]:
                kp["subs"][k0] = sub_bo(kp["bo"], k0 * self.rec) if k0 else kp["bo"]
            ch["run"].set_bo(3 * i + 1, kp["subs"][k0])
            sync_to(p["o"], 64, 0)
        # the K block pairs and the bytes of their records
        ch["run"].set_rt(nkv // 2, nkv * self.rec, q0, k0, self._wb(op))
        ch["run"].start()
        return ch

    def attn_wait(self, ch):
        ch["run"].wait()
        for p in ch["parts"]:
            sync_from(p["o"])
        return ch["parts"]

    def kv_bo(self):
        """One layer's KV records: per group, per KV head, a block per lkp
        tokens."""
        parts = []
        for i, a in enumerate(self.groups):
            g = self.cfg.attn[a]
            last = -(-self.max_len // g.lkp)
            nblk = g.max_blocks
            assert nblk > last, (nblk, g.lkp, self.max_len)
            bo = self.dev.bo(g.kv_heads * nblk * self.rec, 3 * i + 1)
            m = view(bo, np.uint8, (g.kv_heads, nblk, self.rec))
            m[:] = 0
            sync_to(bo)
            parts.append(dict(bo=bo, m=m, nblk=nblk, subs={}))
        return parts

    # ---- the model (as dense.py's) ----

    def _rope(self, op, r0, t):
        if (op, r0, t) not in self.rope_cache:
            ang = np.arange(r0, r0 + t)[:, None] * self.inv_freq[op][None, :]
            self.rope_cache[(op, r0, t)] = tuple(
                np.ascontiguousarray(AD._bf(f(ang) * self.rope_scale))
                for f in (np.cos, np.sin)
            )
        return self.rope_cache[(op, r0, t)]

    def prefill(self, ids, layer_hook=None):
        """The logits of the last of `ids`; each layer's K and V kept for
        `kv_view`. `layer_hook(L, x)` sees the residual after each layer."""
        ids = [int(t) for t in np.asarray(ids).reshape(-1)]
        n = len(ids)
        if not 0 < n <= self.max_len:
            raise ValueError(f"a {n}-token prompt: 1 to {self.max_len} tokens run")
        if self.suspended:
            self.dev.open()
            self.suspended = False
        self.kv = [([], []) for _ in range(self.desc.layers)]
        x = np.array(self.bundle.rows(self.EMBED, ids), np.float32, order="C")
        chunks = self.chunk_rows(n)
        for L in range(self.desc.layers):
            self._ffn_all(L, x, chunks, self._mix_all(L, x, chunks))
            if layer_hook:
                layer_hook(L, x)
        self.current_context_length = n
        return self._logits(x[-1:])[0]

    def _logits(self, x):
        h = H.rms(x, self.final_norm, self.eps)
        return np.concatenate(
            [self.mm(f"lm.{i}", h) for i in range(len(self.lm))], axis=1
        )

    def _mix_all(self, L, x, chunks):
        e, nm, eps = self.desc, self.norms[L], self.eps
        dq = e.heads * e.dh
        op = AM.layer_op(e, L)
        kvb = self.kvb[L]
        rows = [x[r0 : r0 + t] for r0, t in chunks]
        pend = []
        for c, (r0, t) in enumerate(chunks):
            a = self.a_chunk(e.d, c)
            H.rms_tile(rows[c], nm["input"], eps, a[1], TM, TK)
            sync_to(a[0])
            pend.append(self.gemm_start(f"{L}.qkv", c))
        att = []
        for c, (r0, t) in enumerate(chunks):
            qkv = self.gemm_wait(pend[c], t)
            self._qkv_post(L, kvb, c, r0, t, qkv, op)
            att.append(self.attn_start(op, kvb, c, r0, t))
        pend = []
        for c, (r0, t) in enumerate(chunks):
            a = self.a_chunk(dq, c)
            h0 = 0
            for p in self.attn_wait(att[c]):
                H.o_tile(p["om"], t, h0, dq, a[1], TM, TK, self.g.lkp)
                h0 += p["hg"]
            sync_to(a[0])
            pend.append(self.gemm_start(f"{L}.o", c))
        return pend

    def _ffn_all(self, L, x, chunks, pend):
        e, nm, eps = self.desc, self.norms[L], self.eps
        rows = [x[r0 : r0 + t] for r0, t in chunks]
        # Gemma: a norm after each sublayer, on its output, and its own norm
        # before the FFN
        post = nm["post_attn"] if e.gemma else None
        pre = nm["pre_ffn"] if e.gemma else nm["post_attn"]
        gu = []
        for c, (r0, t) in enumerate(chunks):
            o = self.gemm_wait(pend[c], t)
            a = self.a_chunk(e.d, c)
            H.add_rms_tile(rows[c], o, t, post, eps, pre, a[1], TM, TK)
            sync_to(a[0])
            gu.append(
                (self.gemm_start(f"{L}.gate", c, 1), self.gemm_start(f"{L}.up", c))
            )
        pend = []
        for c, (r0, t) in enumerate(chunks):
            g = self.gemm_wait(gu[c][0], t)
            u = self.gemm_wait(gu[c][1], t)
            a = self.a_chunk(e.inter, c)
            H.glu_tile(g, u, t, e.inter, a[1], TM, TK)
            sync_to(a[0])
            pend.append(self.gemm_start(f"{L}.down", c))
        post = nm["post_ffn"] if e.gemma else None
        for c, (r0, t) in enumerate(chunks):
            f = self.gemm_wait(pend[c], t)
            H.add_rms_tile(rows[c], f, t, post, eps, None, None, TM, TK)

    def _qkv_post(self, L, kvb, c, r0, t, qkv, op):
        e, eps = self.desc, self.eps
        # per-head RMSNorm of q and k before rope (qk_norm), else None
        qn, kn = self.norms[L].get("q_norm"), self.norms[L].get("k_norm")
        dq, dk, dh = e.heads * e.dh, e.kv_heads * e.dh, e.dh
        cs, sn = self._rope(op, r0, t)
        rope = (cs, sn, self.rot)
        ch = self.attn_chunk(op, c)
        h0 = 0
        for p in ch["parts"]:
            hg = p["hg"]
            if self.q16 is None:
                self.q16 = np.zeros((hg, M, dh), bfloat16)
            qm = self.q16
            H.head_post(
                qkv, t, h0 * dh, hg, dh, None, qn, eps, rope, 1.0, qm, M * dh, dh
            )
            if t < M:
                qm[:, t:] = 0
            H.q_bfp(qm, self.g.lkp, p["qm"])
            h0 += hg
        kb = np.empty((t, dk), bfloat16)
        vb = np.empty((t, dk), bfloat16)
        H.head_post(qkv, t, dq, e.kv_heads, dh, None, kn, eps, rope, 1.0, kb, dh, dk)
        H.head_post(
            qkv, t, dq + dk, e.kv_heads, dh, None, None, eps, None, 1.0, vb, dh, dk
        )
        self.kv[L][0].append(kb)
        self.kv[L][1].append(vb)
        h0 = 0
        for p, a in zip(kvb, self.groups):
            g = self.cfg.attn[a]
            b0 = r0 // g.lkp
            nb = -(-t // g.lkp)
            for h in range(g.kv_heads):
                H.kv_rec_bfp(kb, vb, (h0 + h) * dh, t, dh, g.lkp, p["m"][h, b0:])
                sync_to(p["bo"], nb * self.rec, (h * p["nblk"] + b0) * self.rec)
            h0 += g.kv_heads

    # ---- what a decode reads, and the device's context ----

    def kv_view(self, L):
        """Layer L's K (roped) and V of the last prompt, f32 [t, kv_heads *
        dh]."""
        return tuple(np.concatenate(a).astype(np.float32) for a in self.kv[L])

    def clear_context(self):
        self.current_context_length = 0
        self.kv = []

    def contexts(self):
        return [self.dev]

    def suspend(self):
        """Release the device's hardware context; the next prefill reopens
        it."""
        if not self.suspended:
            self.dev.close()
            self.suspended = True
