# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Qwen4-35B-A3B's prefill with its GEMMs on the NPU, fp_superkernel's ops:

  - the dense projections (`gemm.gemm`, a matrix each): each mixer's down
    and up, a GDN layer's qkv, z and out, an attention layer's q | gate, k, v
    and o, the shared expert's gate, up and down. The bundle's Q8_0
    matrices go in as two Q4 matrices stacked along K against [x | x]
    (mlir-air's q35_weights.q8_as_q4), the weights to the bit;
  - the routed experts' gate | up and down (`gemm.xgemm` on runs of expert
    blocks, as hy_superkernel/prefill.py runs Hy-Memory's), their Q4_K blocks
    converted to int4 packets a layer at a time.

Everything else -- the hyper-connections' mixing, the n-gram block, the GDN
recurrence, attention and its indexer, the router -- is qwen4_igpu's Triton
kernels on the CPU (Triton's cpu backend), the same kernels the iGPU runs.

    python -m qwen4_npu.prefill build OUT
"""

import json
import os
import sys
import time

import numpy as np
import torch
from ml_dtypes import bfloat16
from triton.backends.amd_triton_npu.npu_runner import Device, sync_from, sync_to, view

import airsrc
from fp_superkernel import build as B
from fp_superkernel import gemm as G
from fp_superkernel import host as H
from fp_superkernel import prefill as FP
from fp_superkernel.prefill import TK, TM, M

airsrc.register_air_examples()
from air_examples.llms.qwen35_0_8b_q4nx.q35_weights import q8_as_q4  # noqa: E402
from air_examples.llms.shared.fused_prefill import device as D  # noqa: E402
from air_examples.llms.shared.fused_prefill import packing as P  # noqa: E402

sys.path.insert(0, str(airsrc.air_llms_root() / "qwen4_35b_a3b_q4nx"))
import qwen4_35b_a3b_q4nx_weights as W  # noqa: E402

#: blocks of the experts' GEMM ops: a run of blocks goes as its binary digits
NBS = (32, 16, 8, 4, 2, 1)
GU, DN = "gu", "down"
#: dispatches of a layer's experts, in groups of about equal rows
MOE_GROUPS = 8
#: prompts up to this many tokens
MAX_LEN = 4096


def dense_shapes():
    """(K on the device, N) of every dense projection, each its own GEMM: a
    Q8 matrix [N, K'] at twice its depth K = 2 K'. A mixer's down and up; a
    GDN layer's qkv, z and out; an attention layer's q | gate, k, v and o;
    the shared expert's gate, up and down."""
    return sorted(
        {
            (2 * W.HCD, W.HC_RANK),
            (2 * W.HC_RANK, W.HCD),
            (2 * W.D, W.QKV),
            (2 * W.D, W.NVH * W.DV),
            (2 * W.D, 2 * W.NQ * W.DH),
            (2 * W.D, W.NKV * W.DH),
            (2 * W.NVH * W.DV, W.D),
            (2 * W.NQ * W.DH, W.D),
            (2 * W.D, W.I_SHARED),
            (2 * W.I_SHARED, W.D),
        }
    )


def x_shapes():
    """part -> (K, N) of the routed experts' GEMMs (Q4_K)."""
    return {GU: (W.D, 2 * W.I_EXP), DN: (W.I_EXP, W.D)}


def x_name(k, npd, nb):
    return f"x_{k}_{npd}_{nb}"


def x_constexprs(k, npd, nb):
    """xgemm's constexprs for K = k, N = npd on nb blocks; ES, an expert's
    bytes of packets."""
    kw = B.gemm_constexprs(k, npd, 1, 0, "silu")
    es = kw["R"] * 6 * kw["KS"] * 5120
    return dict(R=kw["R"], KS=kw["KS"], S=kw["S"], NB=nb, ES=es)


def build(out, max_len=MAX_LEN):
    """Compile the device into `out`, as `FusedDevice.save` leaves it."""
    import shutil

    from triton.backends.amd_triton_npu.fused_device import FusedDevice

    out = os.path.abspath(out)
    proj = os.path.join(out, "proj")
    dev = FusedDevice("dev", proj)
    u8, bf = torch.uint8, torch.bfloat16
    bufs = (
        torch.empty(1, dtype=u8),
        torch.empty(1, dtype=u8),
        torch.empty(1, dtype=bf),
    )
    for k, n in dense_shapes():
        npd = P.n_pad(n)
        name = B.op_name(k, npd, 0, 1, 0)
        kw = B.gemm_constexprs(k, npd, 1, 0, "silu")
        dev.add_air(
            name,
            B.superkernel_air(
                G.gemm, (*bufs, *([1] * 9)), kw, os.path.join(proj, name)
            ),
        )
    for k, n in x_shapes().values():
        npd = P.n_pad(n)
        for nb in NBS:
            name = x_name(k, npd, nb)
            args = (*bufs, *([1] * 11), *([0] * G.XMAX))
            dev.add_air(
                name,
                B.superkernel_air(
                    G.xgemm, args, x_constexprs(k, npd, nb), os.path.join(proj, name)
                ),
            )
    B.compile_device(dev)
    dev.save(out)
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump(dict(max_len=max_len), f)
    shutil.rmtree(proj, ignore_errors=True)


def fused_prefill(max_len=MAX_LEN, cache_root=None):
    """Build (or reuse) the device, cached by a digest of what it is made
    from, as fp_superkernel caches the dense models'. Returns ``build_dir``
    and ``cached``."""
    from pathlib import Path

    import triton_fused_build as TB

    params = ["qwen4-35b-a3b", max_len, list(B.AIRCC_ARGS), B.STACK]
    sources = (*B.SOURCES, os.path.abspath(__file__))
    tree = Path(D.__file__).parent  # mlir-air's device and packing
    name = f"qwen4-35b-a3b-fp_superkernel_{TB.fingerprint(params, sources, [tree])}"
    return TB.cached_build(
        name, lambda out: build(out, max_len), B.complete, cache_root
    )


def expert_rows(nrb_gu, nrb_dn):
    """The rows of a layer's routed expert slots by part. Up | gate over the
    arrays (up, gate), in turns of 128 rows (4 row blocks), so that the GLU
    reads u and g in turns of 128 columns; down over (down,). (-1, -1):
    padding rows."""
    E, I_, D_ = W.N_EXPERTS, W.I_EXP, W.D
    rb_i, rb_d = I_ // 32, D_ // 32
    ob = np.arange(2 * rb_i)
    rg = ob // 4
    gate = rg % 2
    within = rg // 2 * 4 + ob % 4
    gu = np.full((E, nrb_gu, 2), -1, np.int64)
    gu[:, : 2 * rb_i, 0] = gate
    gu[:, : 2 * rb_i, 1] = np.arange(E)[:, None] * rb_i + within
    dn = np.full((E, nrb_dn, 2), -1, np.int64)
    dn[:, :rb_d, 0] = 0
    dn[:, :rb_d, 1] = np.arange(E)[:, None] * rb_d + np.arange(rb_d)
    return {GU: gu, DN: dn}


class Gemms(FP.Prefill):
    """The device and its GEMM sites; `mm(site, x)` (fp_superkernel's) runs
    one 128-row chunk, `linear(site, x)` any number of rows."""

    def __init__(self, dev_dir):
        with open(f"{dev_dir}/manifest.json") as f:
            self.max_len = json.load(f)["max_len"]
        with open(f"{dev_dir}/dev.ops.json") as f:
            nargs = json.load(f)["nargs"]
        self.dev = Device(f"{dev_dir}/dev.xclbin", nargs, f"{dev_dir}/dev.txn.h")
        self.suspended = False
        self.kv, self.current_context_length = [], 0
        self.abuf, self.sites = {}, {}
        self.chunk_bufs, self.chunk_runs, self.chunk_attn = {}, {}, {}
        self.n_chunks, self.held = 0, set()
        self.times = {}

    def q8_site(self, site, w, names, K):
        """Q8 matrices `names` (each [rows, K], whole row blocks) stacked by
        rows as one site."""
        q, sc = zip(*(w.q8(n, w.shape(n)[0] * 32, K) for n in names))
        self.gemm_site(
            site,
            2 * K,
            sum(a.shape[0] for a in q),
            P.pack_q4(*q8_as_q4(np.concatenate(q), np.concatenate(sc))),
            1,
        )

    def linear(self, site, x, q8=True):
        """x [t, K] float32 (numpy) -> [t, n] float32 through site's GEMM, in
        chunks of M rows; a Q8 site takes [x | x]."""
        if q8:
            x = np.concatenate([x, x], 1)
        n = self.sites[site]["n"]
        out = np.empty((x.shape[0], n), np.float32)
        for r0 in range(0, x.shape[0], M):
            out[r0 : r0 + M] = self.mm(site, np.ascontiguousarray(x[r0 : r0 + M]))
        return out


class Experts:
    """The routed experts' xgemm parts on `g`'s device: every layer's packets
    in its own weight buffers, converted once (`layers`), or one layer's at a
    time (layers None)."""

    def __init__(self, g, w, max_len, layers=None):
        self.g, self.w = g, w
        self.resident = list(layers) if layers is not None else []
        self.parts = {}
        cap = max_len * W.TOP_K // M + W.N_EXPERTS
        rows = None
        for part, (k, n) in x_shapes().items():
            npd = P.n_pad(n)
            kw = x_constexprs(k, npd, 1)
            dt, shape = P.a_layout("bfp16", k, 1)
            a = g.dev.bo(cap * int(np.prod(shape)), 0)
            am = view(a, dt, (cap, *shape))
            am[:] = 0
            sync_to(a)
            c = g.dev.bo(cap * M * npd * 2, 2)
            wb = {
                l: g.dev.bo(W.N_EXPERTS * kw["ES"], 1)
                for l in (self.resident or [None])
            }
            self.parts[part] = dict(
                k=k, npd=npd, ks=k // TK, ks_pad=kw["KS"], R=kw["R"], es=kw["ES"], a=a, am=am,
                abytes=am[0].nbytes, c=c, cm=view(c, bfloat16, (cap, M, npd)), cbytes=M * npd * 2,
                w=wb, runs={},
            )  # fmt: skip
        self.rows = expert_rows(
            self.parts[GU]["npd"] // 32, self.parts[DN]["npd"] // 32
        )
        self.layer = None
        for l in self.resident:
            self._convert(l, l)

    def put(self, l):
        """Layer l's expert packets into the weight buffers: the resident
        ones, or converted into the one set."""
        if self.resident:
            self.layer = l
            return
        if self.layer != l:
            self._convert(l, None)
            self.layer = l

    def _convert(self, l, slot):
        m = f"model.layer.{l}.mlp."
        raw = lambda part, ncb: np.asarray(self.w.raw(m + part)).reshape(
            -1, ncb, 4736
        )  # noqa: E731
        arrays = {
            GU: [
                raw("up_exps_proj.weight", W.D // 256),
                raw("gate_exps_proj.weight", W.D // 256),
            ],
            DN: [raw("down_exps_proj.weight", W.I_EXP // 256)],
        }
        for part, rows in self.rows.items():
            g = self.parts[part]
            wb = g["w"][slot]
            dst = view(wb, np.uint8, (wb.size(),))[: len(rows) * g["es"]]
            H.q4k_packets(
                arrays[part],
                rows,
                g["k"],
                dst.reshape(len(rows), -1, g["ks_pad"], 5120),
            )
            sync_to(wb)

    def _dispatch(self, part, s, i0, es):
        g = self.parts[part]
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
                wb = g["w"][self.layer if self.resident else None]
                la = g["runs"].get(key)
                if la is None:
                    bos = {0: g["a"], 1: wb, 2: g["c"]}
                    la = g["runs"][key] = self.g.dev.launch(
                        x_name(g["k"], g["npd"], nb), bos, art
                    )
                else:
                    la.set_bo(1, wb)
                    la.set_rt(*art)
                la.start()
                runs.append(la)
                off += nb
                r += 1
        return runs

    def __call__(self, l, h, idx):
        """Each row's TOP_K experts' outputs, unweighted, float32 [n TOP_K, D]
        (slot-major), for h [n, D] and idx [n, TOP_K]: the experts' blocks
        busiest first, in groups of about equal rows; a group's GLU on the
        host beside the next group's gate | up on the device."""
        self.put(l)
        n, k = idx.shape
        out = np.zeros((n * k, W.D), np.float32)
        zero = np.zeros(W.D, np.float32)
        blocks = []  # (expert, rows of h, output slots)
        flat = idx.ravel()
        counts = np.bincount(flat, minlength=W.N_EXPERTS)
        by_e = np.argsort(flat, kind="stable")
        first = np.concatenate([[0], np.cumsum(counts)])
        for e in np.argsort(-counts, kind="stable"):
            if counts[e] == 0:
                break
            f = by_e[first[e] : first[e + 1]]
            for r0 in range(0, len(f), M):
                blocks.append((int(e), f[r0 : r0 + M] // k, f[r0 : r0 + M]))
        cut = np.cumsum([len(b[1]) for b in blocks])
        ng = max(1, min(MOE_GROUPS, len(blocks)))
        edges = np.searchsorted(cut, cut[-1] * np.arange(1, ng) / ng, "right")
        bounds = [(a, b) for a, b in zip([0, *edges], [*edges, len(blocks)]) if b > a]
        gu, dn = self.parts[GU], self.parts[DN]
        assert len(blocks) <= len(gu["am"]), (len(blocks), len(gu["am"]))
        ones = np.ones(M, np.float32)

        def a_view(g, i):
            return g["am"][i][:, : g["ks"], 0]

        def start_gu(gi):
            a, b = bounds[gi]
            H.tile_a_rows_n(
                h, [(blocks[i][1], a_view(gu, i)) for i in range(a, b)], TM, TK
            )
            sync_to(gu["a"], (b - a) * gu["abytes"], a * gu["abytes"])
            return self._dispatch(GU, gi % 2, a, [blocks[i][0] for i in range(a, b)])

        def start_dn(gi):
            a, b = bounds[gi]
            sync_from(gu["c"], (b - a) * gu["cbytes"], a * gu["cbytes"])
            jobs = [
                (gu["cm"][i][: len(blocks[i][1])], len(blocks[i][1]), a_view(dn, i))
                for i in range(a, b)
            ]
            H.glu_tile_a_n(jobs, W.I_EXP, TM, TK)
            sync_to(dn["a"], (b - a) * dn["abytes"], a * dn["abytes"])
            return self._dispatch(DN, gi % 2, a, [blocks[i][0] for i in range(a, b)])

        def finish_dn(gi, runs):
            for la in runs:
                la.wait()
            a, b = bounds[gi]
            sync_from(dn["c"], (b - a) * dn["cbytes"], a * dn["cbytes"])
            jobs = [
                (
                    dn["cm"][i][: len(blocks[i][2])],
                    blocks[i][2],
                    ones[: len(blocks[i][2])],
                )
                for i in range(a, b)
            ]
            H.scatter_add_rows_n(out, jobs, zero, W.D)

        gus = {0: start_gu(0)}
        prev = None
        for gi in range(len(bounds)):
            if gi + 1 < len(bounds):
                gus[gi + 1] = start_gu(gi + 1)
            for la in gus.pop(gi):
                la.wait()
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
