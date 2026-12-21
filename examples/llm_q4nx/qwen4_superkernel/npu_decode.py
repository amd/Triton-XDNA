# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A token of Qwen4 on the NPU: the layers as `wave.decode` dispatches, the
LM head as `lm_head.lm_head`.

The layers are one dispatch, ten waves of four, the n-gram block (layer 1's)
on its core from the records the host makes of its history. The Gated
DeltaNet states, the conv histories and the KV caches stay on the device
between tokens; the engine keeps the tokens, the position and the n-gram
block's history. Every key is attended: contexts up to the indexer's dense
reach, and to the cache the decoder was built with.
"""

import os
import time

import numpy as np
import torch
from ml_dtypes import bfloat16

from . import engine as E
from . import wave as V
from . import wave_pack as P

import hc_host as H  # noqa: E402

W = E.W
D, HC, REC = V.D, V.HC, V.REC


def _check_memlock(nbytes):
    """Decline (the harness's skip) where the locked-memory limit is below a
    resident buffer: the experts are one buffer of 18.6 GB, and the device
    could not map it."""
    import resource

    from harness import ExampleUnavailable

    limit = resource.getrlimit(resource.RLIMIT_MEMLOCK)[0]
    if limit != resource.RLIM_INFINITY and limit < nbytes:
        raise ExampleUnavailable(
            f"the NPU decode keeps a {nbytes / 2**30:.1f} GiB buffer resident; "
            f"the locked-memory limit is {limit / 2**30:.1f} GiB (ulimit -l)"
        )


#: (a wave's kinds, first layer, waves, the layer the n-gram block is ahead of)
PARTS = (("0001", 0, 10, W.PLE_LAYER),)
WE_, WD_, X_, HCR_, C_, ST_, RW_, KV_, PLR_ = range(9)

_i16 = lambda a: torch.from_numpy(
    np.ascontiguousarray(a).reshape(-1).view(np.int16)
)  # noqa: E731
_f32 = lambda a: torch.from_numpy(
    np.ascontiguousarray(a, np.float32).reshape(-1)
)  # noqa: E731


def _bf(a):
    a = np.ascontiguousarray(a).reshape(-1).view(np.uint16)
    return torch.from_numpy(a.copy()).view(torch.bfloat16)


def _dispatch(rs, rt, to, back, under=None):
    """`Resident.run` (buffers `to` the device, the dispatch, buffers `back`),
    with `under()` the host's work while the device runs."""
    from triton.backends.amd_triton_npu.npu_runner import sync_from, sync_to

    for i in to:
        sync_to(rs.bos[i])
    rs.launch.set_rt(*(int(v) for v in rt))
    rs.launch.start()
    if under is not None:
        under()
    rs.launch.wait()
    for i in back:
        sync_from(rs.bos[i])


def _wave(tag):
    """`wave` and its `array`, modules of their own: a configuration is
    their globals, and a kernel is built against one."""
    import importlib.util

    mods = []
    for name in ("array", "wave"):
        spec = importlib.util.spec_from_file_location(
            f"{__package__}.{name}_{tag}",
            os.path.join(os.path.dirname(__file__), f"{name}.py"),
        )
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        mods.append(m)
    mods[1].A = mods[0]
    return mods[1]


class NpuDecode:
    def __init__(self, engine, kvrows=64):
        assert kvrows % 16 == 0
        self.e, self.kvrows = engine, kvrows
        self.parts = None
        self.seeded = None  # the engine's token list the state was taken from
        self.head = None
        self.pending = None  # the n-gram block's row of the last token
        self.mixer = None  # the head mixer's norm, down and up
        self.times = {}

    # ---- build ----

    def _scope(self):
        from contextlib import ExitStack

        from triton.backends.amd_triton_npu.config import config_context
        from triton.backends.amd_triton_npu.driver_scope import driver_scope

        st = ExitStack()
        # a full ELF each: an xclbin's dispatch that follows another device's
        # pays for the change of device (2.9 ms of the layers' 57)
        st.enter_context(config_context(bf16_emulation=False, output_format="elf"))
        st.enter_context(driver_scope("npu"))
        return st

    def build(self):
        """Each part's kernel, its weights resident."""
        from qwen4_host.decode import _parallel_reader

        P.blas_threads(4)  # (the process's: see `wave_pack.blas_threads`)
        e, w = self.e, self.e.w
        # a token's n-gram rows asked for together (mostly cold on disk), not
        # page-faulted one at a time through the memmap: the host's records
        # before each dispatch, 7 ms -> 1 ms
        _parallel_reader(w.ngram)
        sk = os.path.join(os.path.dirname(__file__), "..", "gemma4_superkernel")
        sk = os.path.abspath(sk)
        self.parts = []
        for kinds, l0, reps, ple in PARTS:
            kk = tuple(int(c) for c in kinds)
            v = _wave(kinds)
            pw, ng, na = v.configure(kk, self.kvrows, reps, ple)
            layers = list(range(l0, l0 + pw))
            assert all(
                int(W.is_attention(l)) == kk[i % len(kk)] for i, l in enumerate(layers)
            )
            gdn = [l for l in layers if not W.is_attention(l)]
            att = [l for l in layers if W.is_attention(l)]
            args = (
                _i16(np.concatenate([P.experts(w, l) for l in layers])),
                _i16(np.stack([P.dense(w, l) for l in layers])),
                _f32(np.zeros((2 + (ple > 0), HC, REC), np.float32)),
                _f32(np.stack([P.hc_records(e, l) for l in layers])),
                _bf(np.stack([P.conv_row(w, l) for l in gdn])),
                _f32(np.zeros((len(gdn), V.SROW), np.float32)),
                _bf(np.zeros((max(len(att), 1), 3 * W.DH), bfloat16)),
                _bf(np.zeros((max(len(att), 1), 2, self.kvrows, V.T.DK), bfloat16)),
                _f32(np.zeros((V.K.N_PLE + HC if ple else 1, REC), np.float32)),
                0,
            )
            kw = dict(NW=1, CFG=f"{kinds}k{self.kvrows}r{reps}p{ple}",
                      S=f"{sk}/proj_aie2p.mlir", SM=f"{sk}/attn_aie2p.mlir")  # fmt: skip
            _check_memlock(max(a.numel() * a.element_size() for a in args[:-1]))
            with self._scope():
                k = v.decode[(1,)](*args, **kw)
                rs = k.run.launch.resident(*args)
            del args
            # the RoPE rows' norm weights: only the angles change with a token
            rw = np.stack([P.rope_row(w, l, 0) for l in att]) if att else None
            self.parts.append(dict(rs=rs, gdn=gdn, att=att, rw=rw, ple=ple))
            # the first dispatch is a second long (the weights' pages): one
            # here, on zeros (`seed` writes every buffer it leaves changed)
            with self._scope():
                _dispatch(rs, (0,), [], [])

    # ---- state ----

    def _check(self, pos):
        """A token at `pos` fits the cache, and the indexer still selects
        every key (past its dense reach the model attends a selection)."""
        if pos + 1 > self.kvrows or pos >= W.IDX_POOL * W.IDX_TOPK:
            raise RuntimeError(f"position {pos}: past the decoder's cache")

    def seed(self):
        """The layers' state from the engine, as the prompt left it."""
        e, w = self.e, self.e.w
        self._check(e.pos)
        for p in self.parts:
            t = p["rs"].tensors
            c = np.stack([P.conv_row(w, l, e.conv[l].numpy()) for l in p["gdn"]])
            t[C_].copy_(_bf(c))
            t[ST_].copy_(
                _f32(P.states([P.state_row(e.state[l].numpy()) for l in p["gdn"]]))
            )
            kv = np.zeros((max(len(p["att"]), 1), 2, self.kvrows, V.T.DK), bfloat16)
            for i, l in enumerate(p["att"]):
                kv[i, 0, : e.pos] = e.kv[l][0].reshape(e.pos, -1).numpy()
                kv[i, 1, : e.pos] = e.kv[l][1].reshape(e.pos, -1).numpy()
            t[KV_].copy_(_bf(kv))
            p["stale"] = [C_, ST_, KV_]
        self.seeded = e.tokens

    # ---- a token ----

    def _run(self, p, res, pos):
        """A part's layers on the streams res [HC, D]."""
        t = p["rs"].tensors
        e, tm = self.e, self.times
        t0 = time.perf_counter()
        ns = 2 + (p["ple"] > 0)
        t[X_].view(ns, HC, REC)[0, :, :D] = torch.from_numpy(res)
        to = [X_] + p.pop("stale", [])
        if p["ple"]:
            plr, value, mv = P.ple_records(e)
            t[PLR_].copy_(_f32(plr))
            to.append(PLR_)
        if p["att"]:
            rd = W.ROPE_DIM
            ang = pos / (W.THETA ** (np.arange(0, rd, 2) / rd))
            p["rw"][:, : rd // 2], p["rw"][:, rd // 2 : rd] = np.cos(ang), np.sin(ang)
            t[RW_].copy_(_bf(p["rw"]))
            to.append(RW_)
        t1 = time.perf_counter()
        _dispatch(p["rs"], (pos,), to, [X_], self._warm)
        tm["host records"] = tm.get("host records", 0) + t1 - t0
        tm["dispatch"] = tm.get("dispatch", 0) + time.perf_counter() - t1
        x = t[X_].view(ns, HC, REC)
        if p["ple"]:  # the gates as the device took them: `_advance`
            self.pending = (value, mv, x[1, :, D + 8].numpy().copy())
        return x[ns - 1, :, :D].numpy()

    def _warm(self):
        """The head mixer's weights read once more, under the layers'
        dispatch: the n-gram block's GEMV (84 MB) has put them out of the
        cache, and the mixer is between the token's two dispatches."""
        for a in self.mixer or ():
            a.sum()

    def _advance(self):
        """The last token's row joins the n-gram block's history (the host's
        work under the LM head's dispatch, or ahead of the next token)."""
        if self.pending is not None:
            P.ple_advance(self.e, *self.pending)
            self.pending = None

    def layers(self, tok):
        """The streams [1, HCD] (float32 tensor) after token `tok`."""
        e = self.e
        self._advance()
        if self.parts is None:
            self.build()
        if self.seeded is not e.tokens:
            self.seed()
        pos = e.pos
        self._check(pos)
        e.tokens += [int(tok)]
        tm = self.times
        t0 = time.perf_counter()
        res = np.tile(
            np.asarray(e.w.embed([int(tok)]), np.float32).reshape(1, D), (HC, 1)
        )
        with self._scope():
            for i, p in enumerate(self.parts):
                t1 = time.perf_counter()
                res = self._run(p, np.ascontiguousarray(res, np.float32), pos)
                tm[f"part {i}"] = tm.get(f"part {i}", 0) + time.perf_counter() - t1
        tm["layers"] = tm.get("layers", 0) + time.perf_counter() - t0
        tm["n"] = tm.get("n", 0) + 1
        e.pos += 1
        return torch.from_numpy(res.reshape(1, HC * D).copy())

    def head_mix(self, res):
        """The head mixer on the last layer's streams res [HC, D]: the LM
        head's input [D] (float32 numpy; `Reference.mix`, in numpy)."""
        if self.mixer is None:
            norm, down, up, _ = self.e.w.mixer(None, None)
            self.mixer = (
                np.ascontiguousarray(norm, np.float32).reshape(HC, D),
                np.ascontiguousarray(down, np.float32),
                np.ascontiguousarray(up, np.float32),
            )
        norm, down, up = self.mixer
        xn = H.rms(np.asarray(res, np.float32)) * norm
        lo = down @ xn.reshape(-1) / HC
        gate = up @ (lo / (1 + np.exp(-lo)))
        return (xn / (1 + np.exp(-gate.reshape(HC, D)))).mean(0)

    def lm_head(self, x):
        """x [D] (the head mixer's output): the logits [VOCAB], float32
        numpy. `lm_head.lm_head`, a device of its own."""
        from hy_superkernel.host import as_f32, bf16_tensor

        from . import lm_head as LH

        xb = bf16_tensor(np.asarray(x).reshape(-1))
        with self._scope():
            if self.head is None:
                wl = LH.pack_weights(self.e.w.raw("lm_head.weight"))
                wl = torch.from_numpy(wl.view(np.int8).reshape(-1))
                y = torch.zeros(LH.NCOL * LH.NRD * LH.NROW * LH.RB).bfloat16()
                s = os.path.join(os.path.dirname(__file__), "..", "gemma4_superkernel")
                kern = LH.lm_head[(1,)](
                    xb, wl, y, 0, S=os.path.join(s, "proj_aie2p.mlir")
                )
                self.head = kern.run.launch.resident(xb, wl, y, 0)
            self.head.tensors[0].copy_(xb)
            # (the history's row made under the dispatch)
            _dispatch(self.head, (0,), [0], [2], self._advance)
        return LH.unpack_logits(as_f32(self.head.tensors[2])).copy()

    def step(self, tok):
        """The logits [VOCAB] (float32 numpy) after token `tok`."""
        res = self.layers(tok)
        t0 = time.perf_counter()
        x = self.head_mix(res.numpy().reshape(HC, D))
        t1 = time.perf_counter()
        out = self.lm_head(x)
        tm = self.times
        tm["head mixer"] = tm.get("head mixer", 0) + t1 - t0
        tm["lm head"] = tm.get("lm head", 0) + time.perf_counter() - t1
        return out
