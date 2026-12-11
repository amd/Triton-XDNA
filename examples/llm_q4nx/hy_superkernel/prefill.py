# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Hy-Memory-30B-A3B prefill on fp_superkernel's ops, as mlir-air's
`HyPrefill` (hy_memory_30b_a3b_q4nx/prefill.py) runs it on its fused prefill
device: per layer the attention over the prompt's 128-token chunks (q | k | v
GEMM, q / k norm and RoPE on the host, attention, o GEMM), then the MoE over
every row: the router on the host, per expert its up | gate GEMM, the GLU on
the host and its down GEMM, the shared expert one more expert of every row.

The device (`build`): the q | k | v and o GEMMs (`gemm.gemm`, unpaired and
paired), the experts' up | gate and down GEMMs as `gemm.xgemm` on runs of NB
expert blocks (NB a power of two up to 32: a run of blocks is dispatched in
its binary digits), and attention, two groups of 16 heads on columns 0 and 7.
Every GEMM reads int4 packets: the Q4_K blocks converted on the host
(`host.q4k_as_q4`, the same weights to the bit).

    python -m hy_superkernel.prefill build OUT
"""

import json
import os
import sys
import time
import types

import numpy as np
import triton
import triton.language as tl
from ml_dtypes import bfloat16
from triton.backends.amd_triton_npu.npu_runner import (
    Device,
    sub_bo,
    sync_from,
    sync_to,
    view,
)

import airsrc
from fp_superkernel import build as B
from fp_superkernel import gemm as G
from fp_superkernel import host as H
from fp_superkernel import prefill as FP
from fp_superkernel.prefill import TK, TM, M

from . import geom as GE

airsrc.register_air_examples()
from air_examples.llms.hy_memory_30b_a3b_q4nx import fused_spec as S  # noqa: E402
from air_examples.llms.shared.fused_prefill import device as D  # noqa: E402
from air_examples.llms.shared.fused_prefill import packing as P  # noqa: E402

W = GE.W
MB = GE.MB
#: blocks of the experts' GEMM ops: a run of blocks goes as its binary digits
NBS = (32, 16, 8, 4, 2, 1)
GU, DN = "gu", "down"
#: dispatches of a layer's up | gate GEMMs (and of its down GEMMs), as
#: mlir-air's HyPrefill makes them
MOE_GROUPS = 8


def desc(max_len=S.max_len, layers=W.N_LAYERS):
    """What fp_superkernel's Prefill reads of a model's entry."""
    return types.SimpleNamespace(
        heads=W.NQ, kv_heads=W.NKV, dh=W.DH, d=W.D, layers=layers, window=0,
        max_len=max_len, qkv_bias=False,
    )  # fmt: skip


def gemm_shapes():
    """(k, n) of the dense GEMMs: q | k | v and o."""
    return [S.SHAPES["qkv"], S.SHAPES["o"]]


def x_shapes():
    """part -> (k, n) of the experts' GEMMs."""
    return {GU: S.SHAPES["gu"], DN: S.SHAPES["down"]}


def x_name(k, npd, nb):
    return f"x_{k}_{npd}_{nb}"


def x_constexprs(k, npd, nb):
    """xgemm's constexprs for K = k, N = npd on nb blocks; ES, an expert's
    bytes of packets (`pack_expert`)."""
    kw = B.gemm_constexprs(k, npd, 1, 0, "silu")
    es = kw["R"] * 6 * kw["KS"] * 5120
    return dict(R=kw["R"], KS=kw["KS"], S=kw["S"], NB=nb, ES=es)


def build(out, max_len=S.max_len):
    """Compile the device into `out`, as `FusedDevice.save` leaves it."""
    import json
    import shutil

    import torch
    from fp_superkernel import attention as A
    from triton.backends.amd_triton_npu.fused_device import FusedDevice

    out = os.path.abspath(out)
    proj = os.path.join(out, "proj")
    dev = FusedDevice("dev", proj)
    u8, bf = torch.uint8, torch.bfloat16
    cfg = S.config(max_len)
    e = desc(max_len)
    for op, groups in D.attn_ops(cfg).items():
        g = cfg.attn[groups[0]]
        kinds, rounds = B.attn_kinds(e, g)
        args = (
            *[torch.empty(1, dtype=t) for t in (u8, u8, bf) * 2],
            *([1] * 4),
            *A.runtime(kinds, rounds, B.attn_windows(cfg, op)),
        )
        kw = dict(
            A.constexprs(groups, kinds, rounds, g.kv_heads, g.max_blocks, B.ATTN_S),
            enable_fp_fusion=False,
        )
        dev.add_air(op, B.superkernel_air(A.attn, args, kw, os.path.join(proj, op)))
    bufs = (
        torch.empty(1, dtype=u8),
        torch.empty(1, dtype=u8),
        torch.empty(1, dtype=bf),
    )
    for k, n in gemm_shapes():
        npd = P.n_pad(n)
        for p in (0, 1):
            name = B.op_name(k, npd, 0, 1, p)
            kw = B.gemm_constexprs(k, npd, 1, p, cfg.act)
            air = B.superkernel_air(
                G.gemm, (*bufs, *([1] * 9)), kw, os.path.join(proj, name)
            )
            dev.add_air(name, air)
    for k, n in x_shapes().values():
        npd = P.n_pad(n)
        for nb in NBS:
            name = x_name(k, npd, nb)
            args = (*bufs, *([1] * 11), *([0] * G.XMAX))
            air = B.superkernel_air(
                G.xgemm, args, x_constexprs(k, npd, nb), os.path.join(proj, name)
            )
            dev.add_air(name, air)
    B.compile_device(dev)
    dev.save(out)
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump(dict(max_len=max_len), f)
    shutil.rmtree(proj, ignore_errors=True)


def fused_prefill(max_len=S.max_len, cache_root=None):
    """Build (or reuse) the device for prompts of up to `max_len` tokens,
    cached as `fp_superkernel.build.fused_prefill` caches the dense models'.
    Returns ``build_dir`` and ``cached``."""
    from pathlib import Path

    import triton_fused_build as TB

    params = ["hy-memory-30b-a3b", max_len, list(B.AIRCC_ARGS), B.STACK]
    sources = (*B.SOURCES, os.path.abspath(__file__), S.__file__)
    tree = Path(D.__file__).parent  # mlir-air's device and packing
    name = f"hy-memory-30b-a3b-fp_superkernel_{TB.fingerprint(params, sources, [tree])}"
    return TB.cached_build(
        name, lambda out: build(out, max_len), B.complete, cache_root
    )


# ---- weights ----

BB = MB.BB


def packets(blocks, rows, k, out=None):
    """Q4_K matrices as xgemm's and gemm's int4 packets [m, npd / 64,
    k_pad(k) / 128, 5120] (`host.q4k_packets`): rows [m, npd / 32, 2] the
    (array of blocks, row block) of each 32 rows, (-1, -1) zero rows."""
    m, nrb, _ = rows.shape
    if out is None:
        out = np.empty((m, nrb // 2, D.k_pad(k) // TK, 5120), np.uint8)
    return H.q4k_packets(blocks, rows, k, out)


def dense_rows(nbr):
    """The rows of one matrix of nbr row blocks, padded to whole rounds."""
    rows = np.full((1, P.n_pad(nbr * 32) // 32, 2), -1, np.int64)
    rows[0, :nbr] = np.stack([np.zeros(nbr), np.arange(nbr)], -1)
    return rows


def expert_rows():
    """The rows of a layer's expert slots (the routed experts, then the
    shared one) by part. Up | gate over the arrays (up, gate, shared up,
    shared gate): up and gate in turns of 128 rows, as the decode's WE holds
    them (moe_block.interleave), so that the GLU reads u and g in turns of
    128 columns. Down over (down, shared down)."""
    E, I_, D_ = MB.E, MB.I, MB.D
    rb_i, rb_d = I_ // 32, D_ // 32
    ob = np.arange(2 * rb_i)
    rg = ob // 4
    gate = rg % 2
    within = rg // 2 * 4 + ob % 4
    gu = np.empty((E + 1, P.n_pad(2 * I_) // 32, 2), np.int64)
    assert gu.shape[1] == 2 * rb_i
    gu[:E, :, 0] = gate
    gu[:E, :, 1] = np.arange(E)[:, None] * rb_i + within
    gu[E, :, 0] = 2 + gate
    gu[E, :, 1] = within
    dn = np.full((E + 1, P.n_pad(D_) // 32, 2), -1, np.int64)
    dn[:E, :rb_d, 0] = 0
    dn[:E, :rb_d, 1] = np.arange(E)[:, None] * rb_d + np.arange(rb_d)
    dn[E, :rb_d] = np.stack([np.ones(rb_d), np.arange(rb_d)], -1)
    return {GU: gu, DN: dn}


@triton.jit
def _route(H, R, B, TI, TV, n, ld, scale, D: tl.constexpr, E: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BD: tl.constexpr):  # fmt: skip
    # BM rows a program: their scores s = sigmoid(h R) [BM, E], then K times
    # the expert of the largest s + bias, its unbiased s kept; the kept
    # scores renormalized and scaled
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    live = rows < n
    e = tl.arange(0, E)
    acc = tl.zeros([BM, E], tl.float32)
    for d0 in range(0, D, BD):
        d = d0 + tl.arange(0, BD)
        hv = tl.load(H + rows[:, None] * D + d[None, :], mask=live[:, None], other=0.0)
        acc = tl.dot(hv, tl.load(R + d[:, None] * E + e[None, :]), acc)
    s = tl.div_rn(1.0, 1.0 + tl.exp(-acc))
    sel = s + tl.load(B + e)[None, :]
    tot = tl.zeros([BM], tl.float32)
    for k in tl.static_range(K):
        i = tl.argmax(sel, 1)
        hit = e[None, :] == i[:, None]
        v = tl.sum(tl.where(hit, s, 0.0), 1)
        tl.store(TI + rows * ld + k, i.to(tl.int64), mask=live)
        tl.store(TV + rows * ld + k, v, mask=live)
        tot += v
        sel = tl.where(hit, -float("inf"), sel)
    for k in tl.static_range(K):
        v = tl.load(TV + rows * ld + k, mask=live)
        tl.store(TV + rows * ld + k, tl.div_rn(v, tot + 1e-20) * scale, mask=live)


#: CPU threads of the router's kernel (its product is the prefill's
#: largest host work)
ROUTE_THREADS = 16


def route(h, router, bias, top_i, top_v):
    """The router on h [n, D] (float32): top_i / top_v [n, >= TOP_K], their
    first TOP_K columns the experts and their weights (HYV3TopKRouter)."""
    n, d = h.shape
    e = router.shape[1]
    assert top_i.dtype == np.int64 and top_v.dtype == np.float32
    assert top_i.shape == top_v.shape and top_i.flags.c_contiguous
    bm = 16
    if n:
        H.launch(_route, (-(-n // bm),), H.Ptr(np.ascontiguousarray(h, np.float32)),
            H.Ptr(router), H.Ptr(bias), H.Ptr(top_i), H.Ptr(top_v), n,
            top_i.shape[1], float(W.ROUTER_SCALE), D=d, E=e, K=W.TOP_K, BM=bm,
            BD=64, threads=ROUTE_THREADS)  # fmt: skip


class HyPrefill(FP.Prefill):
    """prefill(ids) returns the residual after the last layer, float32 [n,
    D], as mlir-air's HyPrefill; `layer_hook(j, x)` sees it after each
    layer, and `kv_view(j)` gives layer j's K (normed, roped) and V. The
    experts are converted a layer at a time before its MoE (`we="stream"`)
    or all at load."""

    def __init__(self, dev_dir, w, layers=None, we="stream"):
        with open(f"{dev_dir}/manifest.json") as f:
            max_len = json.load(f)["max_len"]
        with open(f"{dev_dir}/dev.ops.json") as f:
            nargs = json.load(f)["nargs"]
        self.w = w
        self.layers = list(range(W.N_LAYERS)) if layers is None else list(layers)
        if we not in ("stream", "resident"):
            raise ValueError(f"we is 'stream' or 'resident', not {we!r}")
        self.stream = we == "stream"
        self.desc = desc(max_len, len(self.layers))
        self.cfg = S.config(max_len)
        self.max_len = max_len
        self.dev = Device(f"{dev_dir}/dev.xclbin", nargs, f"{dev_dir}/dev.txn.h")
        self.suspended = False
        self.kv = []
        self.current_context_length = 0
        self.abuf, self.sites = {}, {}
        self.chunk_bufs, self.chunk_runs, self.chunk_attn = {}, {}, {}
        self.n_chunks = 0
        self.held = set()
        self.q16 = None
        self.times = {}
        self._load()

    # ---- loading ----

    def _raw(self, L, part, ncb):
        return np.asarray(self.w.raw(W.name(L, part))).reshape(-1, ncb, BB)

    def _load(self):
        w, sa = self.w, "self_attn."
        self.eps, self.rot = W.EPS, W.DH
        # mlir-air's rotary angles: float64, then cos / sin to float32
        inv = 1.0 / W.THETA ** (np.arange(0, W.DH, 2) / W.DH)
        ang = np.arange(self.max_len)[:, None] * inv[None]
        self.cs = np.ascontiguousarray(np.cos(ang), np.float32)
        self.sn = np.ascontiguousarray(np.sin(ang), np.float32)
        self.norms, self.routers = [], []
        for j, L in enumerate(self.layers):
            qkv = np.concatenate(
                [self._raw(L, sa + f"{n}_proj.weight", MB.NCB_X) for n in "qkv"]
            )
            k, n = S.SHAPES["qkv"]
            self.gemm_site(
                f"{j}.qkv", k, n, packets([qkv], dense_rows(len(qkv)), k)[0], 1
            )
            k, n = S.SHAPES["o"]
            o = self._raw(L, sa + "o_proj.weight", k // 256)
            self.gemm_site(f"{j}.o", k, n, packets([o], dense_rows(len(o)), k)[0], 1)
            n1, n2 = w.norms(L)
            vec = lambda part: np.ascontiguousarray(
                w.vec(L, part), np.float32
            )  # noqa: E731
            self.norms.append(
                dict(
                    input=np.asarray(n1, np.float32),
                    post_attn=np.asarray(n2, np.float32),
                    q_norm=vec(sa + "q_norm.weight"),
                    k_norm=vec(sa + "k_norm.weight"),
                )
            )
            router = None
            if not W.is_dense(L):
                r, b = w.router(L)
                # [D, E] and [E], float32 (r is the weights transposed)
                router = (
                    np.ascontiguousarray(r.T, np.float32),
                    np.ascontiguousarray(b, np.float32),
                )
            self.routers.append(router)
        self.attn_setup()
        self.kvb = [self.kv_bo() for _ in self.layers]
        self._experts_setup()
        self.warm("0.qkv")

    def _experts_setup(self):
        """Per part: the xgemm ops' A and C buffers, a block (one chunk of an
        expert's rows) each, and the experts' packets: every layer's, or one
        layer's buffer the stream refills."""
        e = self.cfg.experts
        # blocks a prompt can take: a chunk per slot, and the rows
        cap = self.max_len * S.ROW_SLOTS // M + e.experts
        self.parts = {}
        self.expert_rows = expert_rows()
        for part, (k, n) in x_shapes().items():
            npd = P.n_pad(n)
            kw = x_constexprs(k, npd, 1)
            dt, shape = P.a_layout("bfp16", k, 1)
            a = self.dev.bo(cap * int(np.prod(shape)), 0)
            am = view(a, dt, (cap, *shape))
            am[:] = 0
            sync_to(a)
            c = self.dev.bo(cap * M * npd * 2, 2)
            held = 1 if self.stream else len(self.layers)
            wb = self.dev.bo(held * e.experts * kw["ES"], 1)
            self.parts[part] = dict(
                k=k, npd=npd, ks=k // TK, ks_pad=kw["KS"], R=kw["R"], es=kw["ES"], a=a, am=am,
                abytes=am[0].nbytes, c=c, cm=view(c, bfloat16, (cap, M, npd)),
                cbytes=M * npd * 2, w=wb, wm=view(wb, np.uint8, (wb.size(),)),
                wsub={}, runs={},
            )  # fmt: skip
        if not self.stream:
            for j, L in enumerate(self.layers):
                self._put_experts(j, L)

    def _put_experts(self, j, L):
        """Layer L's expert packets into the parts' weight buffers (at layer
        slot j unless streamed), converted in place."""
        slot = 0 if self.stream else j
        gate, up, dn, (sg, su, sd) = self.w.ffn_blocks(L)
        arrays = {GU: [up, gate, su, sg], DN: [dn, sd]}
        for part, rows in self.expert_rows.items():
            g = self.parts[part]
            lb = len(rows) * g["es"]
            dst = g["wm"][slot * lb : (slot + 1) * lb]
            packets(
                arrays[part],
                rows,
                g["k"],
                dst.reshape(len(rows), -1, g["ks_pad"], 5120),
            )
            sync_to(g["w"], lb, slot * lb)

    def _wsub(self, g, j):
        slot = 0 if self.stream else j
        if slot not in g["wsub"]:
            lb = self.cfg.experts.experts * g["es"]
            g["wsub"][slot] = sub_bo(g["w"], slot * lb) if slot else g["w"]
        return g["wsub"][slot]

    # ---- a prompt ----

    def _t(self, k, t0):
        self.times[k] = self.times.get(k, 0.0) + time.perf_counter() - t0

    def _rope(self, op, r0, t):
        return self.cs[r0 : r0 + t], self.sn[r0 : r0 + t]

    def prefill(self, ids, layer_hook=None):
        """The prompt's residual after the last layer, float32 [n, D]."""
        ids = [int(t) for t in np.asarray(ids).reshape(-1)]
        n = len(ids)
        if not 0 < n <= self.max_len:
            raise ValueError(f"a {n}-token prompt: 1 to {self.max_len} tokens run")
        if self.suspended:
            self.dev.open()
            self.suspended = False
        x = np.ascontiguousarray(self.w.embed(ids), np.float32)
        chunks = self.chunk_rows(n)
        self.kv = [([], []) for _ in self.layers]
        for j in range(len(self.layers)):
            t0 = time.perf_counter()
            pend = self._mix_all(j, x, chunks)
            self._t("attn", t0)
            self._moe(j, x, chunks, pend)
            if layer_hook:
                layer_hook(j, x)
        self.current_context_length = n
        return x

    def kv_rows(self):
        """The last prompt's K and V a layer: two lists, layer by layer, of
        bf16 bits (uint16) [n, DK], as the decode's cache takes them."""
        k = [np.concatenate(kj).view(np.uint16) for kj, _ in self.kv]
        v = [np.concatenate(vj).view(np.uint16) for _, vj in self.kv]
        return k, v

    # ---- MoE ----

    def _moe(self, j, x, chunks, pend):
        """The attention's residual add, then the MoE, in place on x."""
        for c, (r0, t) in enumerate(chunks):
            o = self.gemm_wait(pend[c], t)
            H.add_rms_tile(x[r0 : r0 + t], o, t, None, self.eps, None, None, TM, TK)
        if self.stream:
            t0 = time.perf_counter()
            self._put_experts(0, self.layers[j])
            self._t("stream", t0)
        t0 = time.perf_counter()
        h = H.round_bf16(H.rms(x, self.norms[j]["post_attn"], self.eps))
        n = h.shape[0]
        top_i = np.empty((n, S.ROW_SLOTS), np.int64)
        top_v = np.ones((n, S.ROW_SLOTS), np.float32)
        # every row's last slot: the shared expert (a dense layer's chunk 8)
        top_i[:, W.TOP_K] = MB.E
        if self.routers[j] is None:  # a dense layer: chunks 0-7, weight 1
            top_i[:, : W.TOP_K] = np.arange(W.TOP_K)
        else:
            self._route(j, h, top_i, top_v)
        self._t("router", t0)
        # "experts" is what of _experts is not its own "experts_host": the
        # dispatches and the waits on them, so the profile's rows are disjoint
        host = self.times.get("experts_host", 0.0)
        t0 = time.perf_counter()
        x += self._experts(j, h, top_i, top_v)
        self._t("experts", t0)
        self.times["experts"] -= self.times.get("experts_host", 0.0) - host

    def _route(self, j, h, top_i, top_v):
        """Layer j's router on h [n, D] into top_i / top_v's first TOP_K
        columns: transformers' HYV3TopKRouter, as mlir-air's prefill runs it
        (in torch): float32 sigmoid scores, the top k by score + bias, their
        unbiased scores renormalized and scaled. A Triton CPU kernel."""
        router, bias = self.routers[j]
        route(h, router, bias, top_i, top_v)

    def _dispatch(self, part, j, s, i0, es):
        """Start part's xgemm on blocks [i0, i0 + len(es)) of its A and C,
        block i0 + b by expert es[b], as runs of NBS blocks; dispatch slot s
        (a slot's runs are not reused before they are waited on)."""
        g = self.parts[part]
        wsub = self._wsub(g, j)
        rt = B.gemm_rt(g["k"], g["npd"], 0, 1, 0)
        for b in range(len(es)):
            sync_to(g["c"], 64, (i0 + b) * g["cbytes"])
        runs, off, n = [], 0, len(es)
        for nb in NBS:
            r = 0
            while n - off >= nb:
                key = (nb, s, r)
                e32 = [*es[off : off + nb], *[0] * (G.XMAX - nb)]
                art = (nb * g["R"], *rt[1:], i0 + off, i0 + off, *e32)
                la = g["runs"].get(key)
                if la is None:
                    name = x_name(g["k"], g["npd"], nb)
                    bos = {0: g["a"], 1: wsub, 2: g["c"]}
                    la = g["runs"][key] = self.dev.launch(name, bos, art)
                else:
                    la.set_bo(1, wsub)
                    la.set_rt(*art)
                la.start()
                runs.append(la)
                off += nb
                r += 1
        return runs

    @staticmethod
    def _collect(runs):
        for la in runs:
            la.wait()

    def _experts(self, j, h, top_i, top_v):
        """The routed experts' weighted sum of h [n, D], as mlir-air's
        HyPrefill._experts adds it up: the experts' blocks busiest first, in
        groups of about equal rows, each group's up | gate, GLU, down and
        sum in turn, the GLU of a group beside the next one's up | gate. A
        block is one chunk (mlir-air's pairs are two blocks here: the same
        rows' sums in the same order)."""
        n = h.shape[0]
        out = np.zeros((n, S.D_MODEL), np.float32)
        zero = np.zeros(S.D_MODEL, np.float32)
        blocks = []  # (expert, rows, weights)
        flat = top_i.ravel()
        counts = np.bincount(flat, minlength=S.SLOTS)
        by_e = np.argsort(flat, kind="stable")
        first = np.concatenate([[0], np.cumsum(counts)])
        for e in np.argsort(-counts, kind="stable"):
            if counts[e] == 0:
                break
            f = by_e[first[e] : first[e + 1]]
            rows = f // top_i.shape[1]
            wt = top_v.ravel()[f]
            for r0 in range(0, len(rows), M):
                blocks.append((int(e), rows[r0 : r0 + M], wt[r0 : r0 + M]))
        cut = np.cumsum([len(b[1]) for b in blocks])
        ng = max(1, min(MOE_GROUPS, len(blocks)))
        edges = np.searchsorted(cut, cut[-1] * np.arange(1, ng) / ng, "right")
        bounds = list(zip([0, *edges], [*edges, len(blocks)]))
        bounds = [(a, b) for a, b in bounds if b > a]
        gu, dn = self.parts[GU], self.parts[DN]
        assert len(blocks) <= len(gu["am"]), (len(blocks), len(gu["am"]))

        def a_view(g, i):
            return g["am"][i][:, : g["ks"], 0]

        def start_gu(gi):
            a, b = bounds[gi]
            t0 = time.perf_counter()
            H.tile_a_rows_n(
                h, [(blocks[i][1], a_view(gu, i)) for i in range(a, b)], TM, TK
            )
            sync_to(gu["a"], (b - a) * gu["abytes"], a * gu["abytes"])
            self._t("experts_host", t0)
            return self._dispatch(GU, j, gi % 2, a, [blocks[i][0] for i in range(a, b)])

        def start_dn(gi):
            a, b = bounds[gi]
            t0 = time.perf_counter()
            sync_from(gu["c"], (b - a) * gu["cbytes"], a * gu["cbytes"])
            jobs = []
            for i in range(a, b):
                t = len(blocks[i][1])
                jobs.append((gu["cm"][i][:t], t, a_view(dn, i)))
            H.glu_tile_a_n(jobs, S.I, TM, TK)
            sync_to(dn["a"], (b - a) * dn["abytes"], a * dn["abytes"])
            self._t("experts_host", t0)
            return self._dispatch(DN, j, gi % 2, a, [blocks[i][0] for i in range(a, b)])

        def finish_dn(gi, runs):
            self._collect(runs)
            a, b = bounds[gi]
            t0 = time.perf_counter()
            sync_from(dn["c"], (b - a) * dn["cbytes"], a * dn["cbytes"])
            jobs = [
                (dn["cm"][i][: len(blocks[i][1])], blocks[i][1], blocks[i][2])
                for i in range(a, b)
            ]
            H.scatter_add_rows_n(out, jobs, zero, S.D_MODEL)
            self._t("experts_host", t0)

        # device order: gu 0, gu 1, dn 0, gu 2, dn 1, ...: the host's GLU of
        # group g runs while the device does gu g + 1
        gus = {0: start_gu(0)}
        prev = None
        for gi in range(len(bounds)):
            if gi + 1 < len(bounds):
                gus[gi + 1] = start_gu(gi + 1)
            self._collect(gus.pop(gi))
            d = start_dn(gi)
            if prev is not None:
                finish_dn(*prev)
            prev = (gi, d)
        finish_dn(*prev)
        return out


def main():
    os.environ.setdefault("AMD_TRITON_NPU_TARGET", "npu2")
    if len(sys.argv) >= 3 and sys.argv[1] == "build":
        build(sys.argv[2])
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
