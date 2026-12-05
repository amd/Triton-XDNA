# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""A Gemma4 model's prefill on the devices `gemma4_triton_fused` builds, as a
Triton program: NPU kernels called on a `FusedProgram`'s buffers, the math
between them as host kernels (`host_kernels`, on triton-cpu), on weights read
from the bundle (`gemma4_weights`) and packed here.

A prompt runs in chunks of M rows. Each layer calls every chunk's GEMMs before
the host reads the first one's output, so the host work of one chunk overlaps
the device work of the others.
"""

import numpy as np
from ml_dtypes import bfloat16

import config as C
import gemma4_lm_gemv as LG
import gemma4_triton_fused as T
import host_kernels as H
from air_examples.llms.shared.fused_prefill import device as D
from air_examples.llms.shared.fused_prefill import packing as P
from fp_superkernel import attention as SA
from fp_superkernel import gemm as SG
from fp_superkernel import host as FH
from gemma4_weights import Gemma4Weights
from triton.backends.amd_triton_npu.fused_program import FusedProgram


def inv_freq(dh, sliding, freqs):
    """RoPE's inverse frequencies [dh / 2], f32."""
    half = dh // 2
    theta = C.ROPE_SLIDING_THETA if sliding else C.ROPE_GLOBAL_THETA
    inv = 1.0 / (theta ** (np.arange(0, half, dtype=np.float32) * 2.0 / dh))
    if not sliding and freqs is not None:
        inv = inv / freqs[:half]
    return np.ascontiguousarray(inv, np.float32)


def op_of(L):
    """Layer L's attention op."""
    return "s" if C.is_sliding(L) else "f"


def cache_layers():
    """The layers that write the KV cache come first; this is how many.

    From here on only the last position's row reaches anything -- the logits.
    """
    return next(
        L
        for L in range(C.N_LAYERS + 1)
        if not any(map(C.owns_kv, range(L, C.N_LAYERS)))
    )


class NpuPrefill:
    """`build_dir` holds the `fused_prefill` and `lm` devices.
    `kv_store(L, r0, k, v)` takes each owning layer's K and V rows (float32
    [t, dh], normed and roped).

    `cache_only`: only fill the KV cache -- the layers before `cache_layers()`,
    for every row -- and return no logits (unless a `tail` finishes the row),
    for a caller whose NPU decoder runs the prompt's last token instead.
    Neither the other layers' weights nor the head are loaded: on
    Gemma4-E4B, 3.11 -> 1.57 GiB of NPU buffers.
    """

    def __init__(self, build_dir, max_len=2048, kv_store=None, cache_only=False):
        self.max_len, self.kv_store = max_len, kv_store
        self.cache_only = cache_only
        self.fp = FusedProgram(build_dir, "fused_prefill")
        self.lm = None if cache_only else FusedProgram(build_dir, "lm")
        self.on_layer = None
        #: `tail(x, pli, n, L0)`: given, the layers from `L0` on -- those that
        #: write no cache -- and the head are left to it, for the last row
        #: alone: `x` [1, D] f32 entering layer `L0`, `pli` that row's per-layer
        #: inputs [N_LAYERS, PLI_D]. Returns the logits.
        self.tail = None
        self.a, self.ab, self.c, self.att = {}, {}, {}, {}
        # A tiles the host wrote since their bfp16 copy was made
        self.dirty = set()
        # one column's q heads, normed and roped, before they become bfp16
        self.qb = {}
        self.suspended = False

    def contexts(self):
        return [self.fp.device] + ([self.lm.device] if self.lm else [])

    def suspend(self):
        if not self.suspended:
            for d in self.contexts():
                d.close()
            self.suspended = True

    def resume(self):
        if self.suspended:
            for d in self.contexts():
                d.open()
            self.suspended = False

    # ---- weights

    def _site(self, site, k, n, packed, wq):
        kp = packed.shape[1] * D.k_pad(k) // k
        packed = np.pad(packed, ((0, 0), (0, kp - packed.shape[1]), (0, 0)))
        w = self.fp.empty(packed.shape, np.uint8)
        w.host(write=True)[...] = packed
        self.sites[site] = dict(k=k, npd=T.n_pad(n), wq=wq, w=w)

    def load_weights(self, model=None):
        w = self.w = Gemma4Weights(model)
        self.sites = {}
        n_layers = cache_layers() if self.cache_only else C.N_LAYERS
        for L in range(n_layers):
            for name, (q, s, mn) in w.projections(L).items():
                self._site(
                    f"{L}.{name}", q.shape[1], q.shape[0], P.pack_q4(q, s, mn), 1
                )
            ple = w.ple(L)
            for name, m in (("ple_gate", ple["gate"]), ("ple_proj", ple["proj"])):
                self._site(f"{L}.{name}", m.shape[1], m.shape[0], FH.pack_bf16(m), 0)
        mp = np.concatenate([w.ple(L)["model_proj"] for L in range(C.N_LAYERS)])
        self._site("mp", mp.shape[1], mp.shape[0], FH.pack_bf16(mp), 0)
        self.norms = [w.norms(L) for L in range(C.N_LAYERS)]
        self.final_norm, self.ple_norm = w.final_norm(), w.ple_proj_norm()
        freqs = w.rope_freqs()
        self.inv = {
            C.DH_SLIDING: inv_freq(C.DH_SLIDING, True, freqs),
            C.DH_GLOBAL: inv_freq(C.DH_GLOBAL, False, freqs),
        }
        self.embed_tbl, self.ple_tbl = w.embed_table(), w.ple_embed_table()
        # Per owning layer, each KV head's records.
        self.kv = {}
        for L in range(C.N_LAYERS):
            if C.owns_kv(L):
                k = T.KINDS[op_of(L)]
                # the cores read K blocks in pairs, so one past the last
                nblk = -(-self.max_len // k.lk) + 1
                self.kv[L] = [
                    self.fp.zeros((nblk, 2 * k.qt()), np.uint8)
                    for _ in range(C.N_KV_HEADS)
                ]
        if not self.cache_only:
            # The LM head device is LG.K deep; a wider model runs it on slices of
            # its K, the last zero-padded, and adds their outputs.
            self.lm_k = [(k0, min(k0 + LG.K, C.D)) for k0 in range(0, C.D, LG.K)]
            q, sc, mn = w.lm_head(0, C.VOCAB)
            self.lm_w, self.lm_x, self.lm_y = [], [], []
            for k0, k1 in self.lm_k:
                parts = [q, sc, mn] if C.D == LG.K else []
                for a, g in ((q, 1), (sc, 32), (mn, 32))[len(parts) :]:
                    part = np.zeros((a.shape[0], LG.K // g), a.dtype)
                    part[:, : (k1 - k0) // g] = a[:, k0 // g : k1 // g]
                    parts.append(part)
                lw = LG.pack(*parts)
                del parts
                self.lm_w.append(self.lm.empty(lw.shape, np.uint8))
                self.lm_w[-1].host(write=True)[...] = lw
                self.lm_x.append(self.lm.zeros(LG.K, bfloat16))
                self.lm_y.append(self.lm.empty(LG.V, bfloat16))
            del q, sc, mn
            self.logits = np.empty(LG.V, np.float32)

    # ---- device buffers, one set per chunk so the chunks can be in flight

    def am(self, k, c):
        """The A tiles of a K-deep GEMM of chunk c, bf16, for the host to
        write; the GEMM reads them as bfp16 (`a_bfp`)."""
        if (k, c) not in self.a:
            shape = (D.HR, D.k_pad(k) // D.TK, D.TM, D.TK)
            self.a[k, c] = self.fp.zeros(shape, bfloat16)
        self.dirty.add((k, c))
        return self.a[k, c]

    def a_bfp(self, k, c):
        """The A tiles of a K-deep GEMM of chunk c as the GEMM reads them."""
        if (k, c) not in self.ab:
            self.ab[k, c] = self.fp.zeros(P.a_layout("bfp16", k)[1], np.uint8)
        if (k, c) in self.dirty:
            FH.tiles_bfp(
                self.a[k, c].host(), D.M, self.ab[k, c].host(write=True)[:, :, 0]
            )
            self.dirty.discard((k, c))
        return self.ab[k, c]

    def out(self, role, npd, c):
        if (role, npd, c) not in self.c:
            self.c[role, npd, c] = self.fp.empty((D.M, npd), bfloat16)
        return self.c[role, npd, c]

    def gemm(self, site, c, act=0):
        """Call the GEMM of weights `site` on chunk c's A tiles; returns its
        output rows [M, npd] bf16."""
        s = self.sites[site]
        y = self.out(site.split(".")[-1], s["npd"], c)
        args, kw = T.gemm_call(
            self.a_bfp(s["k"], c), s["w"], y, s["k"], s["npd"], act, s["wq"]
        )
        SG.gemm[(1,)](*args, **kw)
        return y

    def attn_bufs(self, op, c):
        """Per column, in `GROUPS` order: op's q tiles and output for chunk
        c; the KV records are set per call."""
        if (op, c) not in self.att:
            k = T.KINDS[op]
            bufs = []
            for _ in T.GROUPS:
                q = self.fp.zeros(T.HG * D.M * k.dh * 9 // 8, np.uint8)
                o = self.fp.empty((T.HG, D.M, k.dh), bfloat16)
                bufs += [q, None, o]
            self.att[op, c] = bufs
        return self.att[op, c]

    def attention(self, op, kv, c, r0, t, q, q_norm, rope):
        """q: the q GEMM's output rows, normed, roped and scaled here.
        Returns the op's buffers."""
        k = T.KINDS[op]
        scale = float(np.sqrt(k.dh) * C.ATTN_SCALE)
        q0 = r0 // k.lk
        nend = -(-(r0 + t) // k.lk)
        w = T.WINDOWS.get(op)
        k0 = max(0, q0 - w // k.lk) if w else 0
        n = nend - k0
        bufs = self.attn_bufs(op, c)
        if k.dh not in self.qb:
            self.qb[k.dh] = np.zeros((T.HG, D.M, k.dh), bfloat16)
        qb = self.qb[k.dh]
        for i in range(len(T.GROUPS)):
            # column i takes q heads i HG.., in 8x8 blocks, which are the
            # groups of its bfp16 q tiles in order; and KV head i's records,
            # or the one KV head's, those the chunk attends to (so writing
            # later ones does not wait for it)
            H.q_post(q, q_norm, rope, qb, t, i * T.HG, scale, C.RMS_EPS)
            bufs[3 * i].host(write=True)[...] = FH.bfp_rows(qb.reshape(-1, 8)).reshape(
                -1
            )
            bufs[3 * i + 1] = kv[min(i, len(kv) - 1)][k0 : k0 + n]
        # the cores read K blocks in pairs; the one past the last is masked
        args, kw = T.attn_call(op, bufs, n + n % 2, q0, k0)
        SA.attn[(1,)](*args, **kw)
        return bufs

    def attn_out(self, op, bufs, t, dq, c):
        """The op's output into the A tiles of [t, heads * dh] of chunk c."""
        k = T.KINDS[op]
        a = self.a_bfp(dq, c).host(write=True)[:, :, 0]
        for i in range(len(T.GROUPS)):
            FH.o_tile(bufs[3 * i + 2].host(), t, i * T.HG, dq, a, D.TM, D.TK, k.lk)

    def kv_write(self, L, r0, t, k, v, k_norm, rope):
        """Layer L's KV heads from the k and v GEMMs' output rows; `kv_store`
        gets them as [t, heads * dh]."""
        k_ = T.KINDS[op_of(L)]
        dh, lk = k_.dh, k_.lk
        b0, nb = r0 // lk, -(-t // lk)
        kf = np.empty((C.N_KV_HEADS, t, dh), np.float32)
        vf = np.empty((C.N_KV_HEADS, t, dh), np.float32)
        for h, rec in enumerate(self.kv[L]):
            H.kv_post(
                k, v, k_norm, rope, kf[h], vf[h], None, t, lk, dh, C.RMS_EPS,
                col0=h * dh,
            )  # fmt: skip
            FH.kv_rec_bfp(
                kf[h].astype(bfloat16), vf[h].astype(bfloat16), 0, t, dh, lk,
                rec[b0 : b0 + nb].host(write=True),
            )  # fmt: skip
        if self.kv_store:
            self.kv_store(
                L,
                r0,
                kf.transpose(1, 0, 2).reshape(t, -1),
                vf.transpose(1, 0, 2).reshape(t, -1),
            )

    # ---- the model

    def prefill(self, ids, soft_embeds=None, soft_positions=None):
        """`soft_embeds` [k, D] (a vision tower's output) replace the token
        embeddings at `soft_positions`, where `ids` hold the pad token. The
        per-layer table is gathered with those ids; the per-layer projection
        reads the embeddings with the soft tokens in place."""
        self.resume()
        ids = np.asarray(ids).reshape(-1)
        n = len(ids)
        if n > self.max_len:
            raise ValueError(f"a {n}-token prompt exceeds max_len {self.max_len}")
        # the embedding gathers index the tables with these unchecked
        bad = ids[(ids < 0) | (ids >= C.VOCAB)]
        if bad.size:
            raise ValueError(f"token ids outside [0, {C.VOCAB}): {bad[:8].tolist()}")
        ids = np.ascontiguousarray(ids, np.int32)
        soft = None
        if soft_embeds is not None:
            pos = np.asarray(soft_positions, np.int64)
            if len(pos) != len(soft_embeds):
                raise ValueError(
                    f"{len(pos)} soft positions for {len(soft_embeds)} soft tokens"
                )
            soft = (pos, np.asarray(soft_embeds, np.float32))
        with self.fp:
            return self._prefill(ids, n, soft)

    def _prefill(self, ids, n, soft=None):
        eps = C.RMS_EPS
        x = np.empty((n, C.D), np.float32)
        H.embed(*self.embed_tbl, ids, x, C.EMBED_SCALE)
        if soft is not None:
            # Unscaled: the soft tokens are already in the scaled space.
            x[soft[0]] = soft[1]
        tbl = np.empty((n, C.N_LAYERS * C.PLI_D), np.float32)
        H.embed(*self.ple_tbl, ids, tbl)
        chunks = [(r0, min(D.M, n - r0)) for r0 in range(0, n, D.M)]
        proj = []
        for c, (r0, t) in enumerate(chunks):
            H.rms_tile(x[r0:], None, self.am(C.D, c), t, C.D, eps, norm=False)
            proj.append(self.gemm("mp", c))
        pli = np.empty((n, C.N_LAYERS, C.PLI_D), np.float32)
        for c, (r0, t) in enumerate(chunks):
            H.ple(
                proj[c], self.ple_norm, tbl[r0:], pli[r0:], t,
                C.PLE_MODEL_PROJ_SCALE, C.PLE_INPUT_SCALE, eps,
            )  # fmt: skip
        ropes = {}
        for dh, inv in self.inv.items():
            ropes[dh] = []
            for r0, _ in chunks:
                cs = np.empty((D.M, dh // 2), np.float32)
                sn = np.empty((D.M, dh // 2), np.float32)
                H.rope_table(inv, cs, sn, r0)
                ropes[dh].append((cs, sn))
        # Every row through the layers that write the cache. After them, only
        # the last position's row reaches anything -- the logits -- so the rest
        # run its chunk alone (it still attends every earlier key; the NPU
        # GEMMs take whole chunks, so one chunk a layer instead of all), or a
        # `tail` runs them, or nothing does under `cache_only`.
        shared_from = cache_layers()
        for L in range(shared_from):
            self.layer(L, x, pli, chunks, ropes)
            if self.on_layer:
                self.on_layer(L, x, pli)
        if self.tail is not None:
            return self.tail(x[-1:], pli[-1], n, shared_from)
        if self.cache_only:
            return None
        last = {dh: r[-1:] for dh, r in ropes.items()}
        for L in range(shared_from, C.N_LAYERS):
            self.layer(L, x, pli, chunks[-1:], last)
            if self.on_layer:
                self.on_layer(L, x, pli)
        if len(self.lm_k) == 1:
            H.rms_rows(x[-1:], self.final_norm, self.lm_x[0], eps)
        else:
            xn = np.empty(C.D, bfloat16)
            H.rms_rows(x[-1:], self.final_norm, xn, eps)
            for (k0, k1), xb in zip(self.lm_k, self.lm_x):
                xb.host(write=True)[: k1 - k0] = xn[k0:k1]
        with self.lm:
            for wb, xb, yb in zip(self.lm_w, self.lm_x, self.lm_y):
                LG.gemv_q4[(1,)](*LG.args(wb, xb, yb))
        y = self.lm_y[0]
        if len(self.lm_y) > 1:
            y = sum(np.asarray(yb.host(), np.float32) for yb in self.lm_y)
        tf = LG.TILES // LG.FLUSH
        H.softcap(y, self.logits, C.FINAL_LOGIT_SOFTCAP, LG.NR, tf, LG.FLUSH * LG.GN)
        return self.logits.copy()

    def layer(self, L, x, pli, chunks, ropes):
        nm = self.norms[L]
        eps = C.RMS_EPS
        dh = C.head_dim(L)
        dq = C.N_Q_HEADS * dh
        inter = C.mlp_inter(L)
        own = C.owns_kv(L)
        op = op_of(L)
        rows = [x[r0 : r0 + t] for r0, t in chunks]
        qkv = []
        for c, (r0, t) in enumerate(chunks):
            H.rms_tile(rows[c], nm["input"], self.am(C.D, c), t, C.D, eps)
            sites = ("q", "k", "v") if own else ("q",)
            qkv.append([self.gemm(f"{L}.{s}", c) for s in sites])
        kv = self.kv[C.kv_source_layer(L)]
        att = []
        for c, (r0, t) in enumerate(chunks):
            if own:
                _, k, v = qkv[c]
                self.kv_write(L, r0, t, k, v, nm["k_norm"], ropes[dh][c])
            q = qkv[c][0]
            att.append(self.attention(op, kv, c, r0, t, q, nm["q_norm"], ropes[dh][c]))
        o = []
        for c, (r0, t) in enumerate(chunks):
            self.attn_out(op, att[c], t, dq, c)
            o.append(self.gemm(f"{L}.o", c))
        gu = []
        for c, (r0, t) in enumerate(chunks):
            H.add_rms(
                rows[c], o[c], nm["post_attn"], t, eps,
                am=self.am(C.D, c), w2=nm["pre_ffn"],
            )  # fmt: skip
            gu.append((self.gemm(f"{L}.gate", c, 1), self.gemm(f"{L}.up", c)))
        down = []
        for c, (r0, t) in enumerate(chunks):
            H.mul_tile(gu[c][0], gu[c][1], self.am(inter, c), t, inter)
            down.append(self.gemm(f"{L}.down", c))
        pg = []
        for c, (r0, t) in enumerate(chunks):
            H.add_rms(rows[c], down[c], nm["post_ffn"], t, eps, am=self.am(C.D, c))
            pg.append(self.gemm(f"{L}.ple_gate", c, 1))
        pp = []
        for c, (r0, t) in enumerate(chunks):
            H.mul_tile(pg[c], pli[r0:, L], self.am(C.PLI_D, c), t, C.PLI_D)
            pp.append(self.gemm(f"{L}.ple_proj", c))
        for c, (r0, t) in enumerate(chunks):
            H.add_rms(rows[c], pp[c], nm["post_ple"], t, eps, scale=nm["out_scale"])
