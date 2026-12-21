# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Qwen4's dense matrix products on the NPU, as `fp_superkernel`'s GEMM.

The device is `pgemm.gemm` at this model's shapes (three 128-row chunks a
dispatch) and `pgemm.xgemm` for the routed experts, on all 32 cores, built
from Triton on first use and cached. A Q8_0 matrix goes to it as bfp16
packets, w = d q rounded on the host (mlir-air's cores round the same product
to bfp16, `gemm_rs.cc` rs_dq8): the cores multiply it as it arrives.
"""

import json
import os
import shutil

import numpy as np
import torch
from ml_dtypes import bfloat16

import airsrc
from fp_superkernel import build as B
from fp_superkernel import host as H
from fp_superkernel import prefill as FP
from triton.backends.amd_triton_npu.npu_runner import sync_from, sync_to, view

from . import engine as E
from . import host as QH
from . import pgemm as PG

airsrc.register_air_examples()

W = E.W
DQ, DK = W.NQ * W.DH, W.NKV * W.DH
#: site kind -> (the matrix's depth, its width)
SHAPES = {
    "hc_down": (W.HCD, W.HC_RANK),
    "hc_up": (W.HC_RANK, W.HCD),
    "gdn_in": (W.D, W.QKV + W.NVH * W.DV),  # q | k | v, then z
    "attn_in": (W.D, 2 * DQ + 2 * DK),  # q | gate, k, v
    "out": (W.NVH * W.DV, W.D),  # ssm_out, o_proj
    "sgu": (W.D, 2 * W.I_SHARED),  # the shared expert's gate | up
    "sdn": (W.I_SHARED, W.D),
}


#: part -> (k, n) of the routed experts' GEMMs
GU, DN = "gu", "down"
X_SHAPES = {GU: (W.D, 2 * W.I_EXP), DN: (W.I_EXP, W.D)}
#: blocks of the experts' GEMM ops: a run of blocks goes as its binary digits
NBS = (32, 16, 8, 4, 2, 1)


#: a round's output columns (the herd's 8 columns of 64)
NR = PG.NC.value * 64
#: chunks a dense dispatch takes
G4 = 3


def n_pad(n):
    """A GEMM's width on the device: whole rounds."""
    return -(-n // NR) * NR


def ops():
    """(k, npd) of the device's dense GEMM ops."""
    return sorted({(k, n_pad(n)) for k, n in SHAPES.values()})


def x_ops():
    """(k, npd) of the experts' GEMM ops."""
    return sorted({(k, n_pad(n)) for k, n in X_SHAPES.values()})


def op_name(k, npd):
    return f"g_{k}_{npd}"


def x_name(k, npd, nb):
    return f"x_{k}_{npd}_{nb}"


def constexprs(k, npd):
    return dict(R=npd // NR, KS=k // TK, S=B.GEMM_S)


def x_constexprs(k, npd, nb):
    """xgemm's constexprs for K = k, N = npd on nb blocks; ES, an expert's
    bytes of packets."""
    kw = constexprs(k, npd)
    return dict(kw, NB=nb, ES=kw["R"] * PG.NC.value * kw["KS"] * 5120)


def build(out):
    """Compile the device into `out`, as `FusedDevice.save` leaves it."""
    from triton.backends.amd_triton_npu.fused_device import FusedDevice

    out = os.path.abspath(out)
    proj = os.path.join(out, "proj")
    dev = FusedDevice("dev", proj)
    bufs = (
        torch.empty(1, dtype=torch.uint8),
        torch.empty(1, dtype=torch.uint8),
        torch.empty(1, dtype=torch.bfloat16),
    )
    for k, npd in ops():
        name = op_name(k, npd)
        air = B.superkernel_air(
            PG.gemm, (*bufs, *([1] * 6)), constexprs(k, npd), os.path.join(proj, name)
        )
        dev.add_air(name, air)
    for k, npd in x_ops():
        for nb in NBS:
            name = x_name(k, npd, nb)
            args = (*bufs, *([1] * 8), *([0] * PG.XMAX))
            air = B.superkernel_air(
                PG.xgemm, args, x_constexprs(k, npd, nb), os.path.join(proj, name)
            )
            dev.add_air(name, air)
    B.compile_device(dev)
    dev.save(out)
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump(dict(ops=ops(), x_ops=x_ops()), f)
    shutil.rmtree(proj, ignore_errors=True)


def device(cache_root=None):
    """Build (or reuse) the device. Returns ``build_dir`` and ``cached``."""
    from pathlib import Path

    import triton_fused_build as TB
    from air_examples.llms.shared.fused_prefill import device as D

    params = ["qwen4-35b-a3b", ops(), x_ops(), NBS, list(B.AIRCC_ARGS), B.STACK]
    sources = (*B.SOURCES, os.path.abspath(__file__), PG.__file__)
    name = "qwen4-35b-a3b-fp_superkernel_" + TB.fingerprint(
        params, sources, [Path(D.__file__).parent]
    )
    return TB.cached_build(name, build, B.complete, cache_root)


def col_order(npd):
    """The 64-column tiles of a padded output in the order the device reads
    them: a column's tiles of every round together ([column][round]), the
    tile of round rd and column c being tile rd NC + c of the matrix."""
    nc, r = PG.NC.value, npd // NR
    return (np.arange(r)[None, :] * nc + np.arange(nc)[:, None]).ravel()


def expert_rows():
    """The rows of a layer's experts by part, as `host.q4k_packets` takes
    them. Up | gate over the arrays (up, gate): up and gate in turns of 128
    rows, so that the GLU reads u and g in turns of 128 columns. Down over
    (down,). Rows past the matrix (to whole rounds) are zero."""
    ne, rb_i, rb_d = W.N_EXPERTS, W.I_EXP // 32, W.D // 32
    ob = np.arange(2 * rb_i)
    rg = ob // 4
    gu = np.full((ne, n_pad(2 * W.I_EXP) // 32, 2), -1, np.int64)
    gu[:, : 2 * rb_i, 0] = rg % 2
    gu[:, : 2 * rb_i, 1] = np.arange(ne)[:, None] * rb_i + rg // 2 * 4 + ob % 4
    dn = np.full((ne, n_pad(W.D) // 32, 2), -1, np.int64)
    dn[:, :rb_d, 0] = 0
    dn[:, :rb_d, 1] = np.arange(ne)[:, None] * rb_d + np.arange(rb_d)

    def order(rows):  # (two 32-row blocks a tile)
        o = col_order(rows.shape[1] * 32)
        return np.ascontiguousarray(
            rows.reshape(ne, -1, 2, 2)[:, o].reshape(rows.shape)
        )

    return {GU: order(gu), DN: order(dn)}


#: dispatches of a layer's up | gate GEMMs (and of its down GEMMs)
MOE_GROUPS = 8
#: with `host_experts`: an expert of up to XCPU_ROWS rows (a power of two)
#: runs on the host, from its resident packets, beside the device's stream of
#: the busier ones (an expert costs the device its whole weight stream
#: whatever its rows), the device's dispatches then XCPU_GROUPS a layer (the
#: host's work fits their longer waits) and the host's threads XCPU_THREADS.
XCPU_ROWS = 2
XCPU_GROUPS = 2
XCPU_THREADS = 16
M, TM, TK = FP.M, FP.TM, FP.TK


class NpuBackend(FP.Prefill):
    """The engine's dense hooks on the device. A layer's sites are packed and
    made resident the first time the layer runs."""

    def __init__(self, w, dev_dir=None, host_experts=False):
        from triton.backends.amd_triton_npu.npu_runner import Device

        self.x_rows = XCPU_ROWS if host_experts else 0
        self.x_groups = XCPU_GROUPS if host_experts else MOE_GROUPS
        self.xhc = None

        dev_dir = dev_dir or device()["build_dir"]
        with open(f"{dev_dir}/dev.ops.json") as f:
            nargs = json.load(f)["nargs"]
        self.w = w
        self.dev = Device(f"{dev_dir}/dev.xclbin", nargs, f"{dev_dir}/dev.txn.h")
        self.suspended = False
        self.sites = {}
        self.chunk_bufs, self.chunk_runs, self.chunk_attn = {}, {}, {}
        self.n_chunks = 0
        self.held = set()
        self.loaded = set()
        self.head = None
        self.parts = None

    # ---- weights ----

    def _site(self, name, kind, parts):
        """A Q8 site from the stacked matrices `parts` (tensor names)."""
        w = self.w
        q, sc = [], []
        for p in parts:
            nbi, nbj, _ = w.shape(p)
            a, b = w.q8(p, nbi * 32, nbj * 256)
            q.append(a)
            sc.append(b)
        q, sc = np.concatenate(q), np.concatenate(sc)
        k, n = SHAPES[kind]
        assert q.shape == (n, k), (name, q.shape, k, n)
        wf = q.reshape(n, k // 32, 32) * sc.reshape(n, k // 32, 1).astype(np.float32)
        self.gemm_site(name, k, n, H.pack_bf16(wf.reshape(n, k).astype(bfloat16)), 0)

    def gemm_site(self, site, k, n, packed, wq):
        """A site's weights resident: packed [tiles of 64 columns][K halves]
        [5120], zero tiles to whole rounds."""
        npd = n_pad(n)
        full = np.zeros((npd // 64, *packed.shape[1:]), np.uint8)
        nt = min(len(packed), npd // 64)
        full[:nt] = packed[:nt]
        full = np.ascontiguousarray(full[col_order(npd)])
        w = self.dev.bo(full.nbytes, 1)
        view(w, np.uint8, (full.size,))[:] = full.reshape(-1)
        sync_to(w)
        self.sites[site] = dict(k=k, n=n, npd=npd, wq=wq, w=w)

    # ---- a prompt's chunks, G4 a dispatch ----

    def a_chunk(self, k, c):
        """Chunk c's A of depth k: its group's buffer and the chunk's tiles
        [4 rows][K steps][4608]."""
        g, slot = divmod(c, G4)
        key = ("a", k, g)
        if key not in self.chunk_bufs:
            ks = k // TK
            a = self.dev.bo(4 * ks * G4 * 4608, 0)
            am = view(a, np.uint8, (4, ks, G4, 4608))
            am[:] = 0
            self.chunk_bufs[key] = (a, am)
        a, am = self.chunk_bufs[key]
        return a, am[:, :, slot]

    def gemm_start(self, site, c):
        """Chunk c of site's GEMM: its group's dispatch starts with the
        group's last chunk."""
        s = self.sites[site]
        tag = site.split(".")[-1]
        g, slot = divmod(c, G4)
        name = op_name(s["k"], s["npd"])
        key = (name, tag, g)
        if key not in self.chunk_runs:
            cb = self.dev.bo(G4 * M * s["npd"] * 2, 2)
            cm = view(cb, bfloat16, (G4, M, s["npd"]))
            bos = {0: self.a_chunk(s["k"], c)[0], 1: s["w"], 2: cb}
            rt = (s["npd"] // NR, 0, s["k"] // TK // 2, 1, 1, 0)
            self.chunk_runs[key] = (self.dev.launch(name, bos, rt), cb, cm)
        la, cb, cm = self.chunk_runs[key]
        if slot == G4 - 1 or c == self.n_chunks - 1:
            self.held.discard(la)
            la.set_bo(1, s["w"])
            sync_to(self.a_chunk(s["k"], c)[0])  # the group's A, once
            for part in range(slot + 1):
                sync_to(cb, 64, part * cm[0].nbytes)
            la.start()
        else:
            self.held.add(la)
        return la, cb, cm[slot], s["npd"], slot * cm[0].nbytes, tag

    def groups(self, n):
        """n rows as the dense GEMM's dispatches: (group, first row, rows),
        G4 chunks of 128 rows a group."""
        self.chunk_rows(n)
        return [
            (g, r0, min(G4 * M, n - r0)) for g, r0 in enumerate(range(0, n, G4 * M))
        ]

    def a_group(self, k, g):
        """Group g's A of depth k: uint8 [4 row tiles][K steps][G4][4608]."""
        self.a_chunk(k, g * G4)
        return self.chunk_bufs[("a", k, g)][1]

    def start_g(self, site, g, nr):
        """Start site's GEMM on group g (nr rows, its A written)."""
        for c in range(g * G4, g * G4 + -(-nr // M)):
            self.gemm_start(site, c)
        s = self.sites[site]
        la, cb, cm = self.chunk_runs[
            (op_name(s["k"], s["npd"]), site.split(".")[-1], g)
        ]
        return la, cb, cm.reshape(-1).view(np.uint16), s["npd"]

    def wait_g(self, pend, nr):
        """The started group's C, as the device's columns send it (`pgemm.
        gemm`: uint16 [NC][rounds][G4][128][64]), and its rounds."""
        la, cb, cm, npd = pend
        la.wait()
        sync_from(cb)
        return cm, npd // NR

    def _load(self, l):
        if l in self.loaded:
            return
        nm = lambda p: self.w.name(l, p)  # noqa: E731
        for m in ("hc_attn", "hc_ffn"):
            self._site(f"{l}.{m}.down", "hc_down", [nm(f"{m}.down.weight")])
            self._site(f"{l}.{m}.up", "hc_up", [nm(f"{m}.up.weight")])
        if W.is_attention(l):
            sa = "self_attn."
            self._site(
                f"{l}.in", "attn_in", [nm(sa + n + "_proj.weight") for n in "qkv"]
            )
            self._site(f"{l}.out", "out", [nm(sa + "o_proj.weight")])
        else:
            la = "linear_attn."
            self._site(
                f"{l}.in",
                "gdn_in",
                [nm(la + "qkv_proj.weight"), nm("self_attn.gate_proj.weight")],
            )
            self._site(f"{l}.out", "out", [nm(la + "ssm_out_proj.weight")])
        mp = "mlp.share_"
        self._site(
            f"{l}.sgu",
            "sgu",
            [nm(mp + "gate_exps_proj.weight"), nm(mp + "up_exps_proj.weight")],
        )
        self._site(f"{l}.sdn", "sdn", [nm(mp + "down_exps_proj.weight")])
        self.loaded.add(l)

    def load_all(self, layers, max_len=4096):
        """Every layer's sites and experts resident, and the experts' buffers
        for prompts of up to max_len tokens: what a first prompt would
        otherwise do layer by layer."""
        if self.parts is None:
            self._x_setup(max_len * W.TOP_K // M + W.N_EXPERTS)
        for l in layers:
            self._load(l)
            self._x_load(l)

    # ---- the routed experts ----

    def _x_setup(self, cap):
        """Per part: the xgemm ops' A and C buffers for `cap` blocks (a
        block: up to 128 rows of one expert)."""
        self.parts, self.xrows, self.xcap = {}, expert_rows(), cap
        for part, (k, n) in X_SHAPES.items():
            npd, ks = n_pad(n), k // TK
            kw = x_constexprs(k, npd, 1)
            ab = 4 * ks * 4608  # a block's A: [4 rows][K steps][4608]
            a = self.dev.bo(cap * ab, 0)
            view(a, np.uint8, (a.size(),))[:] = 0
            sync_to(a)
            c = self.dev.bo(cap * M * npd * 2, 2)
            self.parts[part] = dict(
                k=k, npd=npd, ks=ks, R=kw["R"], es=kw["ES"], a=a, abytes=ab, c=c,
                cbytes=M * npd * 2, w={}, wv={}, runs={},
                am8=view(a, np.uint8, (a.size(),)), cm8=view(c, np.uint8, (c.size(),)),
            )  # fmt: skip

    def _x_load(self, l):
        """Layer l's experts as int4 packets (`host.q4k_packets`: the Q4_K
        weights to the bit), resident from the layer's first use."""
        if l in self.parts[GU]["w"]:
            return
        raw = lambda n, ncb: np.asarray(  # noqa: E731
            self.w.raw(self.w.name(l, f"mlp.{n}_exps_proj.weight"))
        ).reshape(-1, ncb, W.UNIT)
        arrays = {
            GU: [raw("up", W.D // 256), raw("gate", W.D // 256)],
            DN: [raw("down", W.I_EXP // 256)],
        }
        for part, rows in self.xrows.items():
            g = self.parts[part]
            wb = self.dev.bo(len(rows) * g["es"], 1)
            out = view(wb, np.uint8, (len(rows), g["npd"] // 64, g["ks"], 5120))
            H.q4k_packets(arrays[part], rows, g["k"], out)
            sync_to(wb)
            g["w"][l], g["wv"][l] = wb, out

    def _x_dispatch(self, part, l, s, i0, es):
        """Start part's xgemm on blocks [i0, i0 + len(es)) of its A and C,
        block i0 + b by expert es[b], as runs of NBS blocks; dispatch slot s
        (a slot's runs are not reused before they are waited on)."""
        g = self.parts[part]
        wb = g["w"][l]
        for b in range(len(es)):
            sync_to(g["c"], 64, (i0 + b) * g["cbytes"])
        runs, off, n = [], 0, len(es)
        for nb in NBS:
            r = 0
            while n - off >= nb:
                key = (nb, s, r)
                e32 = [*es[off : off + nb], *[0] * (PG.XMAX - nb)]
                art = (nb * g["R"], g["ks"] // 4, 0, 1, 0, 0, i0 + off, i0 + off, *e32)
                la = g["runs"].get(key)
                if la is None:
                    name = x_name(g["k"], g["npd"], nb)
                    bos = {0: g["a"], 1: wb, 2: g["c"]}
                    la = g["runs"][key] = self.dev.launch(name, bos, art)
                else:
                    la.set_bo(1, wb)
                    la.set_rt(*art)
                la.start()
                runs.append(la)
                off += nb
                r += 1
        return runs

    def experts(self, l, h, top_i, top_v, queued=None):
        """The routed experts' weighted sum of h [n, D] (float32 numpy, bf16
        values): top_i / top_v [n, TOP_K] each row's experts and weights. The
        experts' blocks (up to 128 rows of one expert) busiest first, in
        groups of about equal rows, each group's up | gate, GLU (the
        host's), down and sum in turn, the GLU of a group beside the next
        one's up | gate (`hy_superkernel.prefill`). `queued()` runs once the
        first runs are on the device."""
        n, k = top_i.shape
        cap = n * k // M + W.N_EXPERTS
        if self.parts is None or self.xcap < cap:
            self._x_setup(cap)
        self._x_load(l)
        gu, dn = self.parts[GU], self.parts[DN]
        out = np.zeros((n, W.D), np.float32)
        # the (row, slot) entries by expert, the experts busiest first, each
        # one's entries cut into blocks
        flat = top_i.ravel()
        counts = np.bincount(flat, minlength=W.N_EXPERTS)
        by_e = np.argsort(flat, kind="stable")
        rows = np.ascontiguousarray(by_e // k)
        wts = np.ascontiguousarray(top_v.ravel()[by_e])
        first = np.cumsum(counts) - counts
        eo = np.argsort(-counts, kind="stable")
        eo = eo[counts[eo] > 0]
        nbe = (counts[eo] + M - 1) // M
        be = np.repeat(eo, nbe)  # each block's expert
        j = np.arange(len(be)) - np.repeat(np.cumsum(nbe) - nbe, nbe)
        b0 = (first[be] + j * M).astype(np.int64)  # its first entry
        bt = np.minimum(M, counts[be] - j * M).astype(np.int32)  # its rows
        # the device's blocks [0, nd), the host's (few-row experts) after
        nd = len(be)
        if self.x_rows:
            if self.xhc is None:  # the host's blocks' C
                self.xhc = np.empty(W.N_EXPERTS * dn["cbytes"], np.uint8)
            nd = max(1, int(np.searchsorted(-counts[be], -self.x_rows, "left")))
        cut = np.cumsum(bt[:nd])
        ng = max(1, min(self.x_groups, nd))
        edges = np.searchsorted(cut, cut[-1] * np.arange(1, ng) / ng, "right")
        bounds = [(int(a), int(b)) for a, b in zip([0, *edges], [*edges, nd]) if b > a]
        es = be.tolist()
        blk = np.arange(len(be), dtype=np.int64)
        ga, gc = blk * gu["abytes"], blk * gu["cbytes"]
        da, dc = blk * dn["abytes"], blk * dn["cbytes"]
        gks = np.full(len(be), gu["ks"], np.int64)
        dks = np.full(len(be), dn["ks"], np.int64)
        one = np.ones(len(be), np.int64)
        P_ = H.Ptr
        hp, rp, wp = P_(h), P_(rows), P_(wts)
        gam, gcm, dam, dcm = (P_(g[x_]) for g in (gu, dn) for x_ in ("am8", "cm8"))

        def items(a, b, ks):
            ij, irs = H._items(bt[a:b], ks)
            return ij.size, P_(ij), P_(irs)

        def start_gu(gi):
            a, b = bounds[gi]
            ni, ij, irs = items(a, b, gu["ks"])
            H.launch(H._tile_a_rows_n, (ni,), hp, W.D, rp, P_(b0[a:b]), P_(bt[a:b]),
                ij, irs, gam, P_(ga[a:b]), P_(gks[a:b]), P_(one[a:b]), KS=gu["ks"],
                TM=TM, TK=TK)  # fmt: skip
            sync_to(gu["a"], (b - a) * gu["abytes"], a * gu["abytes"])
            return self._x_dispatch(GU, l, gi % 2, a, es[a:b])

        def start_dn(gi):
            a, b = bounds[gi]
            sync_from(gu["c"], (b - a) * gu["cbytes"], a * gu["cbytes"])
            ni, ij, irs = items(a, b, dn["ks"])
            H.launch(QH._xglu_n, (ni,), gcm, P_(gc[a:b]), P_(bt[a:b]), ij, irs, dam,
                P_(da[a:b]), P_(dks[a:b]), P_(one[a:b]), KS=dn["ks"], TM=TM, TK=TK,
                NC=PG.NC.value, R=gu["R"])  # fmt: skip
            sync_to(dn["a"], (b - a) * dn["abytes"], a * dn["abytes"])
            return self._x_dispatch(DN, l, gi % 2, a, es[a:b])

        def host_blocks(a, b):
            # blocks [a, b) here: gate | up, then GLU and down into the
            # host's own C, a block as the device would leave it
            nb, rb = b - a, self.x_rows
            i = np.arange(rb)
            live = i < bt[a:b, None]
            br = np.zeros((nb, rb), np.int64)
            br[live] = rows[(b0[a:b, None] + i)[live]]
            ntg, ntd = gu["npd"] // 64, dn["npd"] // 64
            y = np.empty((nb, rb, ntg * 64), np.float32)
            tp = P_(bt[a:b])
            H.launch(QH._xcpu_gu, (nb * ntg,), hp, W.D, P_(br), tp,
                P_(be[a:b] * gu["es"]), P_(gu["wv"][l]), P_(y), threads=XCPU_THREADS,
                KS=gu["ks"], NT=ntg, R=gu["R"], NC=PG.NC.value, RB=rb)  # fmt: skip
            H.launch(QH._xcpu_dn, (nb * ntd,), P_(y), ntg * 64, tp,
                P_(be[a:b] * dn["es"]), P_(dn["wv"][l]),
                P_(self.xhc[(a - nd) * dn["cbytes"] :].view(np.uint16)),
                threads=XCPU_THREADS, KS=dn["ks"], NT=ntd, RB=rb)  # fmt: skip

        def finish_dn(gi, runs):
            for la in runs:
                la.wait()
            a, b = bounds[gi]
            sync_from(dn["c"], (b - a) * dn["cbytes"], a * dn["cbytes"])
            scatter(a, b, dcm, 0)

        def scatter(a, b, cm, c0):
            # the blocks' entries by output row: o += w y, y the entry's row
            # of its block's C
            bl = bt[a:b]
            blk_of = np.repeat(np.arange(a, b), bl)
            within = np.arange(len(blk_of)) - np.repeat(np.cumsum(bl) - bl, bl)
            ent = b0[blk_of] + within
            r = rows[ent]
            o = np.argsort(r, kind="stable")
            rs = r[o]
            new = np.flatnonzero(np.concatenate([[True], rs[1:] != rs[:-1]]))
            urow = np.ascontiguousarray(rs[new])
            st = np.append(new, len(rs)).astype(np.int64)
            H.launch(QH._xscatter_n, (urow.size,), P_(out), W.D, cm, P_(urow), P_(st),
                P_(np.ascontiguousarray((dc[blk_of] - c0)[o])),
                P_(np.ascontiguousarray(within[o], np.int64)),
                P_(np.ascontiguousarray(wts[ent][o])), N=W.D, NC=PG.NC.value,
                R=dn["R"])  # fmt: skip

        # device order: gu 0, gu 1, dn 0, gu 2, dn 1, ...: the host's GLU of
        # group g runs while the device does gu g + 1
        gus = {0: start_gu(0)}
        # the host's blocks in as many slices as the device has groups
        hb = np.linspace(nd, len(be), len(bounds) + 1).astype(int).tolist()
        prev = None
        for gi in range(len(bounds)):
            if gi + 1 < len(bounds):
                gus[gi + 1] = start_gu(gi + 1)
            if gi == 0 and queued:
                queued()
            if hb[gi + 1] > hb[gi]:  # (while the device does its groups)
                host_blocks(hb[gi], hb[gi + 1])
            for la in gus.pop(gi):
                la.wait()
            d = start_dn(gi)
            if prev is not None:
                finish_dn(*prev)
            prev = (gi, d)
        finish_dn(*prev)
        if nd < len(be):
            scatter(nd, len(be), P_(self.xhc), nd * dn["cbytes"])
        return out

    # ---- the GEMMs ----

    def _mm(self, l, site, x):
        """x [t, k] (float32 torch) through site's GEMM: float32 torch [t, n]."""
        self._load(l)
        x = np.ascontiguousarray(x.numpy(), np.float32)
        s = self.sites[site]
        groups = self.groups(x.shape[0])
        pend = []
        for g, r0, nr in groups:  # every group queued, then read
            QH.tile_g(x[r0 : r0 + nr], self.a_group(s["k"], g), FP.TM, FP.TK)
            pend.append(self.start_g(site, g, nr))
        out = np.empty((x.shape[0], s["n"]), np.float32)
        for (g, r0, nr), pd in zip(groups, pend):
            QH.c_f32(self.wait_g(pd, nr), out[r0 : r0 + nr], G4)
        return torch.from_numpy(out)

    # ---- the engine's hooks ----

    def hc_down(self, key, m, xn):
        return self._mm(key[0], f"{key[0]}.{key[1]}.down", xn)

    def hc_up(self, key, m, lo):
        return self._mm(key[0], f"{key[0]}.{key[1]}.up", lo)

    def gdn_in(self, l, x, ref):
        y = self._mm(l, f"{l}.in", x)
        al_w, be_w = ref.weights(l)["mix"][3:5]  # 64 rows: the host's
        return y[:, : W.QKV], y[:, W.QKV :], x @ al_w.T, x @ be_w.T

    def attn_in(self, l, x, ref):
        y = self._mm(l, f"{l}.in", x)
        return (
            y[:, :DQ],
            y[:, DQ : 2 * DQ],
            y[:, 2 * DQ : 2 * DQ + DK],
            y[:, 2 * DQ + DK :],
        )

    def out_proj(self, l, o):
        return self._mm(l, f"{l}.out", o)

    def shared_gu(self, l, x):
        y = self._mm(l, f"{l}.sgu", x)
        return y[:, : W.I_SHARED], y[:, W.I_SHARED :]

    def shared_down(self, l, h):
        return self._mm(l, f"{l}.sdn", h)

    def lm_head(self, x):
        """x [1, D] (the head mixer's output): the logits [VOCAB], float32.
        `lm_head.lm_head`, an ELF of its own, resident from its first use."""
        from triton.backends.amd_triton_npu.config import config_context
        from triton.backends.amd_triton_npu.driver_scope import driver_scope

        from hy_superkernel.host import as_f32, bf16_tensor

        from . import lm_head as LH

        xb = bf16_tensor(x.numpy().reshape(-1))
        with (
            config_context(bf16_emulation=False, output_format="elf"),
            driver_scope("npu"),
        ):
            if self.head is None:
                wl = LH.pack_weights(self.w.raw("lm_head.weight"))
                wl = torch.from_numpy(wl.view(np.int8).reshape(-1))
                y = torch.zeros(LH.NCOL * LH.NRD * LH.NROW * LH.RB).bfloat16()
                s = os.path.join(
                    os.path.dirname(B.__file__), "..", "gemma4_superkernel"
                )
                kern = LH.lm_head[(1,)](
                    xb, wl, y, 0, S=os.path.join(s, "proj_aie2p.mlir")
                )
                self.head = kern.run.launch.resident(xb, wl, y, 0)
            self.head.tensors[0].copy_(xb)
            self.head.run(0, to=[0], back=[2])
        return torch.from_numpy(LH.unpack_logits(as_f32(self.head.tensors[2])).copy())
