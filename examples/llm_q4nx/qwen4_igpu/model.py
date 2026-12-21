# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Qwen4-35B-A3B on the iGPU: mlir-air's reference.py model (FastFlowLM's
forward) with every operator a Triton kernel (kernels.py) and the state on the
device.

Igpu(w).forward(ids) runs the new tokens `ids` after those already seen (the
KV cache, the indexer's keys and pools, the GDN layers' conv and recurrent
state and the n-gram block's history carry over) and returns the last one's
logits -- a prompt and a decode step are the same call.
"""

import numpy as np
import torch

from . import kernels as K


class Igpu:
    def __init__(self, w, W, layers=None, maxl=4096, device="cuda"):
        """w: the bundle (mlir-air's Qwen4Q4nx), W: its module (the model's
        constants)."""
        self.w, self.W, self.dev = w, W, device
        self.layers = list(range(W.N_LAYERS)) if layers is None else list(layers)
        self.maxl = maxl
        self.p = {l: self._load(l) for l in self.layers}
        self.head_mixer = self._mixer("model.hc_head.")
        D, V = W.D, W.VOCAB
        self.embed16 = torch.from_numpy(
            np.asarray(w.raw("model.embed_tokens.weight"))
            .view(np.int16)
            .reshape(V, D)
            .copy()
        ).to(device)
        self.lm = self._q("lm_head.weight", V, D)
        self.reset()

    # ---- weights ------------------------------------------------------------

    def _q(self, name, rows, Kd):
        return K.QTensor(self.w.blocks(name, rows, Kd), rows, Kd, self.dev)

    def _vec(self, name):
        return torch.from_numpy(np.ascontiguousarray(self.w.bf16(name))).to(self.dev)

    def _mixer(self, p):
        W = self.W
        inj = p + "inject.weight"
        return dict(
            norm=self._vec(p + "norm.weight"),
            down=self._q(p + "down.weight", W.HC_RANK, W.HCD),
            up=self._q(p + "up.weight", W.HCD, W.HC_RANK),
            # inject . xn / HC; HC is a power of 2, so the scaled bf16 is exact
            inject=(
                K.BTensor(self.w.bf16(inj) / W.HC, self.dev)
                if inj in self.w.hdr
                else None
            ),
        )

    def _load(self, l):
        W, n = self.W, (lambda part: f"model.layer.{l}.{part}")
        p = dict(hc_attn=self._mixer(n("hc_attn.")), hc_ffn=self._mixer(n("hc_ffn.")))
        if W.is_attention(l):
            sa = "self_attn."
            p["attn"] = dict(
                qg=self._q(n(sa + "q_proj.weight"), 2 * W.NQ * W.DH, W.D),
                k=self._q(n(sa + "k_proj.weight"), W.NKV * W.DH, W.D),
                v=self._q(n(sa + "v_proj.weight"), W.NKV * W.DH, W.D),
                o=self._q(n(sa + "o_proj.weight"), W.D, W.NQ * W.DH),
                qn=self._vec(n(sa + "q_norm.weight")),
                kn=self._vec(n(sa + "k_norm.weight")),
            )
            ix = sa + "indexer."
            p["indexer"] = dict(
                q=K.BTensor(self.w.bf16(n(ix + "q_proj.weight")), self.dev),
                k=K.BTensor(self.w.bf16(n(ix + "k_proj.weight")), self.dev),
                qn=self._vec(n(ix + "q_norm.weight")),
                kn=self._vec(n(ix + "k_norm.weight")),
            )
        else:
            la = "linear_attn."
            p["gdn"] = dict(
                qkv=self._q(n(la + "qkv_proj.weight"), W.QKV, W.D),
                z=self._q(n("self_attn.gate_proj.weight"), W.NVH * W.DV, W.D),
                out=self._q(n(la + "ssm_out_proj.weight"), W.D, W.NVH * W.DV),
                alpha=self._q(n(la + "ssm_alpha_proj.weight"), W.NVH, W.D),
                beta=self._q(n(la + "ssm_beta_proj.weight"), W.NVH, W.D),
                conv=torch.from_numpy(
                    np.ascontiguousarray(self.w.bf16(n(la + "ssm_conv1d.weight")).T)
                ).to(self.dev),
                norm=self._vec(n(la + "ssm_norm.weight")),
                a=self._vec(n(la + "ssm_a")),
                dt=self._vec(n(la + "ssm_dt.bias")),
            )
        if l == W.PLE_LAYER:
            pl = "ple."
            p["ple"] = dict(
                key=K.BTensor(self.w.bf16(n(pl + "key_proj.weight")), self.dev),
                value=K.BTensor(self.w.bf16(n(pl + "value_proj.weight")), self.dev),
                conv=torch.from_numpy(
                    np.ascontiguousarray(self.w.bf16(n(pl + "conv1d.weight")).T)
                ).to(self.dev),
                nk=self._vec(n(pl + "norm_key.weight")),
                nq=self._vec(n(pl + "norm_query.weight")),
                nc=self._vec(n(pl + "norm_conv.weight")),
            )
        m = "mlp."
        E = W.N_EXPERTS
        p["moe"] = dict(
            router=K.BTensor(self.w.bf16(n("moe_router.weight")).T, self.dev),
            sgate=K.BTensor(
                self.w.bf16(n("shared_expert_gate.weight"))[None], self.dev
            ),
            sg=self._q(n(m + "share_gate_exps_proj.weight"), W.I_SHARED, W.D),
            su=self._q(n(m + "share_up_exps_proj.weight"), W.I_SHARED, W.D),
            sd=self._q(n(m + "share_down_exps_proj.weight"), W.D, W.I_SHARED),
            **self._experts(l),
        )
        return p

    def _experts(self, l):
        """The routed experts' weights of layer l, as moe() takes them."""
        W, m, E = self.W, f"model.layer.{l}.mlp.", self.W.N_EXPERTS
        return dict(
            eg=self._q(m + "gate_exps_proj.weight", E * W.I_EXP, W.D),
            eu=self._q(m + "up_exps_proj.weight", E * W.I_EXP, W.D),
            ed=self._q(m + "down_exps_proj.weight", E * W.D, W.I_EXP),
        )

    # ---- state --------------------------------------------------------------

    def reset(self):
        W, dev, z = self.W, self.dev, torch.zeros
        self.pos = 0
        self.tokens = []
        self.state = {}
        for l in self.layers:
            if W.is_attention(l):
                self.state[l] = dict(
                    kc=z(self.maxl, W.NKV, W.DH, device=dev),
                    vc=z(self.maxl, W.NKV, W.DH, device=dev),
                    raw=z(self.maxl, W.IDX_DH, device=dev),
                    pools=z(self.maxl // W.IDX_POOL + 1, W.IDX_DH, device=dev),
                    npool=0,
                )
            else:
                self.state[l] = dict(
                    conv=z(W.CONV - 1, W.QKV, device=dev),
                    S=z(W.NVH, W.DK, W.DV, device=dev),
                )
        self.ple_hist = z((W.PLE_CONV - 1) * W.PLE_NGRAM, W.HCD, device=dev)

    # ---- blocks -------------------------------------------------------------

    def mix(self, m, res):
        """(x [L, D], inj [L, HC] or None) of mixer m over res [L, HCD]."""
        W = self.W
        L = res.shape[0]
        xn = K.rownorm(res.view(L * W.HC, W.D), m["norm"].view(W.HC, W.D), W.EPS).view(
            L, W.HCD
        )
        gate = m["up"](K.silu_scale(m["down"](xn), 1.0 / W.HC))
        x = K.hc_out(xn, gate, W.HC, W.D)
        inj = None if m["inject"] is None else m["inject"](xn)
        return x, inj

    def ple(self, l, res):
        W, p = self.W, self.p[l]["ple"]
        L = res.shape[0]
        emb = torch.from_numpy(
            np.ascontiguousarray(
                self.w.ngram.embed(self.tokens, self.pos, L), np.float32
            )
        ).to(self.dev)
        key, value = p["key"](emb), p["value"](emb)
        kn = K.rownorm(key.view(L * W.HC, W.D), p["nk"].view(W.HC, W.D), W.EPS)
        qn = K.rownorm(res.view(L * W.HC, W.D), p["nq"].view(W.HC, W.D), W.EPS)
        gated = K.ple_gate(kn, qn, value, W.HC, W.D)
        nrm = K.rownorm(gated.view(L * W.HC, W.D), p["nc"].view(W.HC, W.D), W.EPS).view(
            L, W.HCD
        )
        H = self.ple_hist.shape[0]
        hist = torch.cat([self.ple_hist, nrm])
        K.ple_conv(hist, p["conv"], res, gated, H, W.PLE_NGRAM)
        self.ple_hist = hist[-H:].clone()
        return res

    def gdn(self, l, x):
        W, p, st = self.W, self.p[l]["gdn"], self.state[l]
        L = x.shape[0]
        qkv, z = p["qkv"](x), p["z"](x)
        al, be = p["alpha"](x), p["beta"](x)
        conv = K.conv_silu(qkv, st["conv"], p["conv"])
        nqk = W.NK * W.DK
        q = K.rownorm(conv[:, :nqk].reshape(L, W.NK, W.DK), l2=True)
        k = K.rownorm(conv[:, nqk : 2 * nqk].reshape(L, W.NK, W.DK), l2=True)
        v = conv[:, 2 * nqk :].contiguous()
        g, beta = K.gdn_gates(al, be, p["a"], p["dt"])
        o = K.delta_rule(q, k, v, g, beta, st["S"], W.NVH, W.NK, W.DK, W.DV)
        o = K.norm_gate(o, p["norm"], z.view(L, W.NVH, W.DV), W.EPS)
        return p["out"](o.reshape(L, W.NVH * W.DV))

    def attention(self, l, x):
        W, p, ix, st = self.W, self.p[l]["attn"], self.p[l]["indexer"], self.state[l]
        L, P0 = x.shape[0], self.pos
        assert P0 + L <= self.maxl, (P0 + L, self.maxl)
        pos = torch.arange(P0, P0 + L, device=self.dev, dtype=torch.int32)
        qg = p["qg"](x)
        nq = W.NQ * W.DH
        q = K.rownorm(
            qg[:, :nq].reshape(L, W.NQ, W.DH),
            p["qn"],
            W.EPS,
            rope=W.ROPE_DIM,
            pos=pos,
            heads=W.NQ,
            theta=W.THETA,
        )
        gate = qg[:, nq:].reshape(L, W.NQ, W.DH)
        k = K.rownorm(
            p["k"](x).view(L, W.NKV, W.DH),
            p["kn"],
            W.EPS,
            rope=W.ROPE_DIM,
            pos=pos,
            heads=W.NKV,
            theta=W.THETA,
        )
        st["kc"][P0 : P0 + L] = k
        st["vc"][P0 : P0 + L] = p["v"](x).view(L, W.NKV, W.DH)
        # the indexer: raw keys, and the pools they complete
        P = W.IDX_POOL
        st["raw"][P0 : P0 + L] = ix["k"](x)
        n_pool = (P0 + L) // P
        if n_pool > st["npool"]:
            b0 = st["npool"]
            means = K.pool_mean(st["raw"][b0 * P : n_pool * P], P)
            starts = torch.arange(b0, n_pool, device=self.dev, dtype=torch.int32) * P
            st["pools"][b0:n_pool] = K.rownorm(
                means,
                ix["kn"],
                W.EPS,
                rope=W.ROPE_DIM,
                pos=starts,
                heads=1,
                theta=W.THETA,
            )
            st["npool"] = n_pool
        # a query sparse once it sees more than IDX_TOPK complete pools
        first_sparse = max(0, (W.IDX_TOPK + 1) * P - 1 - P0)
        nd = min(L, first_sparse)
        outs = []
        if nd:
            outs.append(K.attention(q[:nd], gate[:nd], st["kc"], st["vc"], pos[:nd]))
        if nd < L:
            ps = pos[nd:]
            iq = K.rownorm(
                ix["q"](x[nd:]).view(L - nd, W.IDX_NH, W.IDX_DH),
                ix["qn"],
                W.EPS,
                rope=W.ROPE_DIM,
                pos=ps,
                heads=W.IDX_NH,
                theta=W.THETA,
            )
            nv = ((ps + 1) // P).to(torch.int32)
            sel, nsel = K.select_keys(iq, st["pools"][:n_pool], nv, ps, W.IDX_TOPK, P)
            outs.append(
                K.attention(q[nd:], gate[nd:], st["kc"], st["vc"], ps, sel, nsel)
            )
        o = outs[0] if len(outs) == 1 else torch.cat(outs)
        return p["o"](o.reshape(L, nq))

    def moe(self, l, x):
        W, p = self.W, self.p[l]["moe"]
        L = x.shape[0]
        idx, top = K.route(p["router"](x), W.TOP_K)
        shared = p["sd"](K.glu(p["sg"](x), p["su"](x)))
        y = self.routed(l, x, idx, top)
        return K.moe_sum(y, top, shared, p["sgate"](x)), (idx, top)

    def routed(self, l, x, idx, top):
        """Each row's TOP_K experts' outputs [L TOP_K, D], slot-major."""
        W, p = self.W, self.p[l]["moe"]
        L = x.shape[0]
        xrow = torch.arange(L, device=self.dev, dtype=torch.int32).repeat_interleave(
            W.TOP_K
        )
        g = K.linear_experts(p["eg"], x, idx, xrow, W.I_EXP)
        u = K.linear_experts(p["eu"], x, idx, xrow, W.I_EXP)
        slots = torch.arange(L * W.TOP_K, device=self.dev, dtype=torch.int32)
        return K.linear_experts(p["ed"], K.glu(g, u), idx, slots, W.D)

    def layer(self, l, res, collect=None):
        W, p = self.W, self.p[l]
        if l == W.PLE_LAYER:
            res = self.ple(l, res)
        x, inj = self.mix(p["hc_attn"], res)
        mix = self.attention(l, x) if W.is_attention(l) else self.gdn(l, x)
        K.combine(res, mix, inj, W.HC, W.D)
        x, inj = self.mix(p["hc_ffn"], res)
        m, route = self.moe(l, x)
        K.combine(res, m, inj, W.HC, W.D)
        if collect is not None:
            collect[l] = dict(mix=mix.clone(), route=route, out=res.clone())
        return res

    @torch.no_grad()
    def forward(self, ids, collect=None, lm=True):
        W = self.W
        self.tokens += list(ids)
        res = K.embed(
            torch.tensor(list(ids), device=self.dev, dtype=torch.int32),
            self.embed16,
            W.D,
            W.HC,
        )
        for l in self.layers:
            res = self.layer(l, res, collect)
        self.pos += len(ids)
        if not lm:
            return res
        x, _ = self.mix(self.head_mixer, res[-1:].contiguous())
        return self.lm(x)[0]
