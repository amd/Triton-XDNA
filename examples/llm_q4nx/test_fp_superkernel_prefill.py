#!/usr/bin/env python3
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""What the dense prefill's pieces (`fp_superkernel`) must agree on, checked
without an NPU or weights, for Llama-3.2-1B and for Gemma3-4B (a sliding
window's two attention ops, GELU):

- the ops `prefill.Prefill` launches are ops `build.build` puts on the device,
  and every GEMM shape and attention op the device holds is launched;
- an attention op's run-time ints are `attention.attn`'s, in its parameter
  order, its window in K blocks among them;
- the run-time ints `build.gemm_rt` gives a GEMM op are what `gemm.gemm`
  takes in that parameter order: per round, as many A tiles and weight
  packets as the host sends, and one C tile out per chunk;
- `host.launch` reuses a compiled kernel only for arguments Triton would
  compile the same way, and an argument converted for a launch lives
  through it.

The device and the weights are stand-ins: build compiles nothing, the
prefill's ops run nothing, at a one-layer model with a short vocabulary.
Needs mlir-air's sources (`utils/fetch_mlir_air_src.py`).

    python test_fp_superkernel_prefill.py
"""

import contextlib
import json
import sys
import tempfile
import weakref

import numpy as np
import triton
import triton.language as tl
from ml_dtypes import bfloat16

import airsrc

airsrc.register_air_examples()
from air_examples.llms.shared.fused_prefill import dense as AD  # noqa: E402
from air_examples.llms.shared.fused_prefill import device as D  # noqa: E402
from air_examples.llms.shared.fused_prefill import models as AM  # noqa: E402
from air_examples.llms.shared.fused_prefill import packing as P  # noqa: E402
from fp_superkernel import attention as A  # noqa: E402
from fp_superkernel import build as B  # noqa: E402
from fp_superkernel import gemm as G  # noqa: E402
from fp_superkernel import host as H  # noqa: E402
from fp_superkernel import prefill as PF  # noqa: E402
from host_kernels import Ptr  # noqa: E402
from triton.backends.amd_triton_npu import fused_device  # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(
        f"  {'ok  ' if ok else 'FAIL'} {name}{': ' + detail if detail and not ok else ''}"
    )
    if not ok:
        fails.append(name)


# one layer, and a vocabulary of one widest LM-head slice and a narrower one;
# Gemma3 with six layers, so that both its attention ops run
DESC = PF.DESC._replace(layers=1, vocab=D.MAX_N + 500)
GEMMA3 = AM.MODELS["gemma3_4b_q4nx"]._replace(layers=6, vocab=D.MAX_N + 500)
# Qwen2.5-3B: q / k / v bias, split scores, an untied head
QWEN25 = AM.MODELS["qwen25_3b_q4"]._replace(layers=1, vocab=D.MAX_N + 500)


# ---- the device build puts together, compiling nothing ----


class _Built:
    def __init__(self, name, proj):
        self.ops = {}

    def add_air(self, name, text):
        self.ops[name] = text

    def compile(self, **kw):
        pass

    def save(self, out):
        pass


def built_ops(desc):
    """{op name: the kernel and constexprs build lowers it from}."""
    dev = {}

    def fake(name, proj):
        dev["d"] = _Built(name, proj)
        return dev["d"]

    saved = fused_device.FusedDevice, B.superkernel_air, B.TB.toolchain_env
    fused_device.FusedDevice = fake
    B.superkernel_air = lambda kernel, args, kw, proj: (kernel, kw)
    B.TB.toolchain_env = contextlib.nullcontext
    try:
        with tempfile.TemporaryDirectory() as out:
            B.build(out, desc)
    finally:
        fused_device.FusedDevice, B.superkernel_air, B.TB.toolchain_env = saved
    return dev["d"].ops


# ---- the prefill on a device that runs nothing ----


class _Bo:
    def __init__(self, n):
        self.buf = bytearray(n)

    def map(self):
        return self.buf

    def sync(self, *a):
        pass


class _Run:
    def __init__(self, log, name, bos, rt):
        self.log, self.name, self.rt = log, name, tuple(rt)
        self.bos = dict(bos)

    def set_bo(self, i, bo):
        self.bos[i] = bo

    def set_rt(self, *rt):
        self.rt = tuple(rt)

    def start(self):
        self.log.append((self.name, self.rt, dict(self.bos)))

    def wait(self):
        pass


class _Device:
    log = []

    def __init__(self, xclbin, nargs, txn_h):
        pass

    def bo(self, nbytes, group):
        return _Bo(nbytes)

    def launch(self, name, bos, rt):
        return _Run(self.log, name, bos, rt)


class _Sub:
    """npu_runner.sub_bo's buffer: bo from byte offset on."""

    def __init__(self, bo, offset):
        self.bo, self.offset = bo, offset


class _Bundle:
    """Weights of the right shapes: zero Q4 weights, unit norms, a random
    embedding."""

    def __init__(self, e):
        rng = np.random.default_rng(0)
        self.emb = (rng.standard_normal((e.vocab, e.d)) * 0.02).astype(bfloat16)
        self.d = e.d

    def q4nx(self, name, rows, k):
        z = np.zeros((rows, k // 32), bfloat16)
        return np.zeros((rows, k), np.uint8), z, z

    def bf16(self, name):
        return self.emb if name == PF.Prefill.EMBED else np.ones(self.d, bfloat16)

    def rows(self, name, ids):
        return self.emb[ids].astype(np.float32)


def launched_ops(e, n):
    """(op name, run-time ints, bound buffers) of every op an n-token prefill
    starts, and the prefill."""
    rot = e.dh
    inv = 1.0 / 500000.0 ** (np.arange(0, rot, 2) / rot)
    ops = D.attn_ops(AM.spec(e).CFG)
    saved = PF.Device, PF.sub_bo, AD.resolve, AD.config, P.codec, P.open_weights
    PF.Device, PF.sub_bo = _Device, _Sub
    AD.resolve = lambda desc, model=None: "weights"
    AD.config = lambda desc, path, context=None: (
        1e-5,
        {op: inv for op in ops},
        rot,
        1.0,
    )
    P.codec = lambda desc, path: "q4nx"
    P.open_weights = lambda codec, path: _Bundle(e)
    try:
        with tempfile.TemporaryDirectory() as d:
            with open(f"{d}/dev.ops.json", "w") as f:
                json.dump(dict(nargs={}), f)
            pf = PF.Prefill(d, e)
            pf.load_weights()
            del _Device.log[:]
            logits = pf.prefill(np.arange(n) % e.vocab)
    finally:
        PF.Device, PF.sub_bo, AD.resolve, AD.config, P.codec, P.open_weights = saved
    assert logits.shape == (e.vocab,), logits.shape
    return list(_Device.log), pf


def ops_agree(e, tag):
    print(f"ops the prefill launches against the ops build makes ({tag})")
    cfg = AM.spec(e).CFG
    built = built_ops(e)
    attn = set(D.attn_ops(cfg))
    # three chunks: the first two run paired, the last unpaired
    launched, _ = launched_ops(e, 2 * D.M + 44)
    names = {name for name, _, _ in launched}
    check("launched ops are built", names <= set(built), str(names - set(built)))
    check("every attention op launched", names & attn == attn, str(attn - names))
    shapes = {
        B.op_name(k, P.n_pad(n), act, wq, 0)[:-2] for k, n, act, wq in B.gemm_shapes(e)
    }
    gemms = {n[:-2] for n in names - attn}
    check("every GEMM shape launched", shapes == gemms, str(shapes ^ gemms))
    check(
        "paired and unpaired GEMMs launched",
        {n[-1] for n in names - attn} == {"0", "1"},
    )
    # a GEMM op's rounds are its compiled R, its drain the model's activation
    for name, rt, _ in launched:
        if name not in attn:
            kernel, kw = built[name]
            if kernel is not G.gemm or rt[0] != kw["R"]:
                check(f"{name} rounds", False, f"{rt[0]} != R {kw['R']}")
                return
            if kw["ACT"] != cfg.act:
                check(f"{name} activation", False, f"ACT {kw['ACT']}, {cfg.act}")
                return
    check("GEMM rounds == R, drain the model's activation", True)
    # attention: attn()'s ints, in order; the window its op's, in K blocks
    ints = [p.name for p in A.attn.params if not p.is_constexpr][6:]
    want_ints = ["nk2", "kvn", "q0", "k0", "nr0", "wb0", "nr1", "wb1"]
    check("attn()'s ints", ints == want_ints, str(ints))
    for name, rt, _ in launched:
        if name in attn:
            g = cfg.attn[D.attn_ops(cfg)[name][0]]
            win = (cfg.windows or {}).get(name) or D.NO_WINDOW
            rt = dict(zip(ints, rt))
            # one kind: a head a round, the op's window, no second kind
            ok = (rt["nr0"], rt["wb0"], rt["nr1"], rt["wb1"]) == (
                e.heads // 2,
                win // g.lkp,
                0,
                0,
            ) and rt["kvn"] == 2 * rt["nk2"] * D.kv_rec(g) * 2
            if not ok:
                check(f"{name} ints", False, str(rt))
                return
    check(
        "attention ints: rounds, window in K blocks, kvn the K block pairs' records",
        True,
    )
    # each attention op's cores: the model's head dim, block and split scores
    for op in attn:
        g = cfg.attn[D.attn_ops(cfg)[op][0]]
        kind = built[op][1]["KINDS"][0]
        check(
            f"attention op {op}: kind (dh, lk, split) the model's",
            (kind[0], kind[1], kind[5]) == (g.dh, g.lkp, int(g.split_scores)),
            str(kind),
        )


# ---- gemm_rt against gemm's parameters ----

#: per trip of each K loop of gemm_core: (A tiles, weight packets) it takes
#: from gA2L1 and gB2L1
TRIP = dict(kq=(4, 4), kp=(4, 2), kb=(4, 8), kbp=(4, 4))
#: per trip of each drain: (chunk, SiLU) of the C tile it puts on gC2L2
DRAIN = dict(actp=(0, 1), plain=(0, 0), actp2=(1, 1), plain2=(1, 0))


def gemm_rt_agrees():
    print("gemm_rt against gemm()'s run-time parameters")
    ints = [p.name for p in G.gemm.params if not p.is_constexpr][3:]
    check(
        "gemm()'s ints are do_not_specialize",
        set(ints) == set(G.gemm.do_not_specialize),
    )
    check("gemm()'s ints are the loops and drains", ints == ["nr", *TRIP, *DRAIN])
    for k, n, act, wq in B.gemm_shapes(PF.DESC):
        npd = P.n_pad(n)
        ks = D.k_pad(k) // D.TK
        for p in (0, 1):
            rt = dict(zip(ints, B.gemm_rt(k, npd, act, wq, p)))
            tag = B.op_name(k, npd, act, wq, p)
            a = sum(rt[x] * TRIP[x][0] for x in TRIP)
            b = sum(rt[x] * TRIP[x][1] for x in TRIP)
            # gemm(): per round KS * P A tiles a row, KS * (2 - WQ) packets
            # a column
            ok = rt["nr"] == npd // D.NR and (a, b) == (ks * (p + 1), ks * (2 - wq))
            out = sorted(DRAIN[x] for x in DRAIN for _ in range(rt[x]))
            ok &= out == [(c, act) for c in range(p + 1)]
            if not ok:
                check(tag, False, str(rt))
                return
    check("every GEMM op's rounds, K trips and drains", True)


# ---- host.launch's compiled-kernel reuse ----


@triton.jit
def _gather(X, Y, n, s, a, BLOCK: tl.constexpr):
    """Y[i] = a * X[i * s], i < n."""
    i = tl.arange(0, BLOCK)
    m = i < n
    tl.store(Y + i, tl.load(X + i * s, mask=m) * a, mask=m)


def launch_reuses():
    print("host.launch compiles once per specialization")
    rng = np.random.default_rng(1)
    x = rng.standard_normal(4096).astype(np.float32)
    H._compiled.clear()

    def run(x, n, s, a, block=64):
        y = np.zeros(block, x.dtype)
        H.launch(_gather, (1,), Ptr(x), Ptr(y), n, s, a, BLOCK=block)
        want = np.zeros(block, x.dtype)
        want[:n] = x[: n * s : s] * x.dtype.type(a)
        return np.array_equal(y, want)

    cases = [
        ("stride 1", x, 40, 1, 2.0, 64, 1),
        ("stride 3", x, 40, 3, 2.0, 64, 2),
        ("stride 5, other n and a", x, 31, 5, -1.5, 64, 2),
        ("stride 16", x, 40, 16, 2.0, 64, 3),
        ("stride 32", x, 40, 32, 2.0, 64, 3),
        ("n 1", x, 1, 3, 2.0, 64, 4),
        ("n 16", x, 16, 3, 2.0, 64, 5),
        ("pointer 4 bytes past 16-aligned", x[1:], 40, 3, 2.0, 64, 6),
        ("float16", x.astype(np.float16), 40, 3, 2.0, 64, 7),
        ("other BLOCK", x, 20, 3, 2.0, 32, 8),
    ]
    for name, xs, n, s, a, block, compiled in cases:
        ok = run(xs, n, s, a, block)
        check(name, ok and len(H._compiled) == compiled, f"{len(H._compiled)} compiled")
    big = 2**33
    check("int past 32 bits keyed", H._spec(big) != H._spec(16))
    # an argument converted for the call has no other owner than its Ptr
    conv = H._f32(np.ones(64, bfloat16))
    alive = weakref.ref(conv)
    p = Ptr(conv)
    del conv
    check("a Ptr keeps its array alive", alive() is not None)
    del p


def window_agrees():
    print("Gemma3 past its sliding window: each attention launch's KV origin")
    e = GEMMA3
    cfg = AM.spec(e).CFG
    g = cfg.attn[D.attn_ops(cfg)["s"][0]]
    wblk = cfg.windows["s"] // g.lkp
    n = cfg.windows["s"] + 3 * D.M + 20  # chunks past the window, one partial
    launched, pf = launched_ops(e, n)
    rec = D.kv_rec(g) * 2
    ints = [p.name for p in A.attn.params if not p.is_constexpr][6:]
    # attention launches in order: per layer, per chunk
    layers = [AM.layer_op(e, L) for L in range(e.layers)]
    chunks = [(r0, min(D.M, n - r0)) for r0 in range(0, n, D.M)]
    want = [(L, op, r0, t) for L, op in enumerate(layers) for r0, t in chunks]
    got = [(name, dict(zip(ints, rt)), bos) for name, rt, bos in launched]
    got = [x for x in got if x[0] in ("f", "s")]
    check("one attention launch per layer and chunk", len(got) == len(want))
    bad, shifted = [], 0
    for (L, op, r0, t), (name, rt, bos) in zip(want, got):
        q0, nend = r0 // g.lkp, -(-(r0 + t) // g.lkp)
        k0 = max(0, q0 - wblk) if op == "s" else 0
        nkv = (nend - k0) + (nend - k0) % 2
        for i in (0, 1):
            kv = bos[3 * i + 1]
            off = kv.offset if isinstance(kv, _Sub) else 0
            base = kv.bo if isinstance(kv, _Sub) else kv
            ok = (
                name == op
                and (rt["q0"], rt["k0"], rt["nk2"], rt["kvn"])
                == (q0, k0, nkv // 2, nkv * rec)
                and off == k0 * rec
                and base is pf.kvb[L][i]["bo"]
            )
            if not ok:
                bad.append((op, r0, name, rt, off))
        shifted += k0 > 0
    check("sliding op's KV from the window's first block, the full op's from 0",
          not bad, str(bad[:2]))  # fmt: skip
    check("a launch starts past block 0", shifted > 0)


# ---- attention's kinds against mlir-air's device and kernel ----


def attention_kinds_agree():
    import math
    from pathlib import Path

    sys.path.insert(1, str(Path(__file__).resolve().parent.parent / "gemma4_e2b_q4nx"))
    import gemma4_triton_fused as GT
    from fp_superkernel import attention as SA

    print("attention kinds against mlir-air's")
    # attn_bfp16.cc's SCALE, log2(e) / sqrt(dh) cast to bf16
    for dh in (64, 128, 256, 512):
        want = float(bfloat16(math.log2(math.e) / math.sqrt(dh)))
        check(f"scale dh {dh}", SA.scale(dh) == want, f"{SA.scale(dh)} != {want}")
    llama = PF.AM.spec(PF.DESC).CFG.attn
    gemma = {k: D.Attn(col=0, dh=a.dh, lkp=a.lk) for k, a in GT.KINDS.items()}
    for name, g in [*llama.items(), *gemma.items()]:
        k = SA.Kind(g.dh, g.lkp)
        check(
            f"{name}: q tile, K block and sum lanes",
            (k.qt(), k.sum_lanes()) == (D.q_tile(g) * 2, D.sum_lanes(g.dh))
            and 2 * k.qt() == D.kv_rec(g) * 2,
        )
    # Gemma4's cores as mlir-air's hold them: five 9216-byte tiles, an
    # 8192-element output and 48 floats of maxima and sums; the stack gets the
    # rest of the data memory
    kinds = list(GT.KINDS.values())
    qt, ot, mlb = SA.sizes(kinds)
    check("Gemma4 core buffers", (qt, ot, mlb) == (9216, 8192, 192), str((qt, ot, mlb)))
    kw = SA.constexprs(GT.GROUPS, kinds, GT.attn_rounds("f"), 1, 0, "s")
    used = 5 * qt + 2 * ot + mlb + kw["STACK"]
    check("Gemma4 core fits its data memory", used <= SA.DM - SA.DM_OTHER, str(used))
    # the run-time rounds and windows mlir-air's device passes each op
    window = GT.WINDOWS["s"] // GT.KINDS["s"].lk
    for op, want in (("f", (8, 65536, 0, 32768)), ("s", (0, 65536, 4, window))):
        got = GT.attn_call(op, [None] * 6, 2, 0, 0)[0][-4:]
        check(f"Gemma4 op {op} rounds and windows", got == want, str(got))


def q_blocks_are_q_tiles():
    """Gemma4's q heads in 8x8 blocks, converted group by group, are the bfp16
    q tiles of the heads' rows (host.q_bfp)."""
    from fp_superkernel import host as FH

    print("q in 8x8 blocks against q_bfp")
    rng = np.random.default_rng(2)
    for dh, tq in ((256, 32), (512, 16)):
        q = rng.standard_normal((2, D.M, dh)).astype(bfloat16)
        blocks = q.reshape(2, D.M // 8, 8, dh // 8, 8).swapaxes(2, 3)
        tiles = np.empty(q.size * 9 // 8, np.uint8)
        FH.q_bfp(q, tq, tiles)
        got = FH.bfp_rows(np.ascontiguousarray(blocks).reshape(-1, 8)).reshape(-1)
        check(f"dh {dh}, tq {tq}", np.array_equal(got, tiles))


def main():
    gemm_rt_agrees()
    launch_reuses()
    ops_agree(DESC, "Llama-3.2-1B")
    ops_agree(GEMMA3, "Gemma3-4B")
    ops_agree(QWEN25, "Qwen2.5-3B")
    window_agrees()
    attention_kinds_agree()
    q_blocks_are_q_tiles()
    if fails:
        print(f"FAIL: {len(fails)}: {', '.join(fails)}")
        return 1
    print("all passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
