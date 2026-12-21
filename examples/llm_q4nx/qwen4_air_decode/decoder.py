# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""`SuperkernelDecoder`: the Qwen4 decode as mlir-air's Q4Decoder runs it
(qwen4_35b_a3b_q4nx_decode.py), behind the interface of the other models'
superkernel decoders (constructor `(model=, max_L=)`, `head`, `dispatch`,
`close`; see `registry.ModelSpec.superkernel_decoder`), with `seed` for the
prompt's state (Q4Decoder.seed's: the attention layers' K / V rows and the
indexer's raw keys, the GDN layers' conv histories and states, the n-gram
block's tokens and history).

Per token: the n-gram records (`qwen4_host.decode.Ple`), the 40 layers in one
dispatch (`decode.decode_sk`, 10 waves) with the host answering each
attention layer while it runs (`qwen4_host.attend.Attend`), the n-gram
history advanced, the head mixer, the LM head (`hy_superkernel.lm_head` at
Qwen4's geometry). The layers' and the LM head's ELFs keep their buffers on
the device; the conv caches' and states' in and out buffers swap after each
token, as mlir-air's.
"""

import contextlib
import os

import numpy as np
import torch

from hy_superkernel import lm_head as LH

from . import decode as DC
from . import gdn
from . import layer as L
from . import weights as WT

_SK = os.path.join(os.path.dirname(os.path.dirname(__file__)), "gemma4_superkernel")
PROJ = os.path.join(_SK, "proj_aie2p.mlir")
# buffer arguments of decode_sk
(
    B_WE,
    B_X,
    B_WD,
    B_M,
    B_HCR,
    B_CWI,
    B_SI,
    B_ATT,
    B_CWO,
    B_SO,
    B_IXO,
    B_CMD,
    B_OB,
    B_TAB,
    B_PLR,
) = range(15)


@contextlib.contextmanager
def _npu():
    from triton.backends.amd_triton_npu.config import config_context
    from triton.backends.amd_triton_npu.driver_scope import driver_scope

    with config_context(bf16_emulation=False, output_format="elf"):
        with driver_scope("npu"):
            yield


def _cpu():
    from triton.backends.amd_triton_npu.driver_scope import driver_scope

    return driver_scope("cpu")


def _bits(a):
    """float32 (numpy or torch) -> bf16 bits, int16 (round to nearest even)."""
    t = torch.as_tensor(np.asarray(a, np.float32))
    return t.to(torch.bfloat16).view(torch.int16)


class SuperkernelDecoder:
    """The 40 layers and the LM head for sequences of up to `max_L` tokens,
    built and made resident on construction."""

    def __init__(self, model=None, max_L=None, verbose=True):
        from qwen4_host import decode as HD
        from qwen4_host.attend import Attend

        self.Q, self.W = Q, W = WT.decode_modules()
        self.HD = HD
        # the host's threads as mlir-air's host side (hc_host.HOST_THREADS):
        # the default (every core) oversubscribes the CPU beside the dispatch
        # and scatters a token's time (77 -> 77..240 ms)
        torch.set_num_threads(DC.NT)
        self.w = w = W.Qwen4Q4nx(model)
        self.layers = layers = list(range(W.N_LAYERS))
        self.nw = nw = len(layers) // DC.PW
        self.natt, self.ng = nw, nw * DC.NG
        self.rows = rows = max(int(max_L or 128), 1)
        self.maxL = self.ATTN_MAXL = rows
        self.fresh = 1  # the next dispatch is the ELF's first (layer.gate_core)
        wd = np.stack(
            [WT.pack_dense(Q.dense_units(w, l), W.is_attention(l)) for l in layers]
        )
        we = WT.experts(w, Q, layers)
        m = np.stack([Q.misc_row(w, l) for l in layers])
        hcr = np.stack([Q.hc_records(w, l) for l in layers])
        self.conv_w = [
            np.asarray(w.gdn(l)[5], np.float32).T
            for l in layers
            if not W.is_attention(l)
        ]
        t_ = lambda a: torch.from_numpy(np.ascontiguousarray(a))  # noqa: E731
        tb = lambda a: t_(np.asarray(a).view(np.uint16)).view(
            torch.bfloat16
        )  # noqa: E731
        cw0 = np.stack(
            [Q.conv_cache(np.zeros((3, Q.QKV), np.float32), c) for c in self.conv_w]
        )
        ns = self.ng * (DC.NV // 2) * 2 * Q.R * DC.HD * 32
        self.n_ple = int(L.N_PLE_)
        args = [
            t_(we.reshape(-1).view(np.int8)), torch.zeros((nw + 1) * DC.PW * DC.HC * DC.REC, dtype=torch.float32),
            t_(wd.reshape(-1).view(np.int8)), tb(m), t_(hcr), tb(cw0), torch.zeros(ns, dtype=torch.float32),
            torch.zeros(nw * (DC.DQ + 2 * DC.DK), dtype=torch.bfloat16), tb(cw0), torch.zeros(ns, dtype=torch.float32),
            torch.zeros(nw * 1024, dtype=torch.bfloat16), torch.zeros(32, dtype=torch.int32),
            torch.zeros(2 * DC.DQ, dtype=torch.bfloat16), tb(np.pad(gdn.softplus_table(), (0, 8192 - 512))),
            torch.zeros(nw * DC.PW * self.n_ple * DC.REC, dtype=torch.float32), 1, 1,
        ]  # fmt: skip
        del we, wd
        # the LM head: x and its norm weight, the Q8_0 blocks, the logits
        self.nrd = LH.rounds(W.VOCAB)
        wl = t_(
            LH.pack_weights(w.raw("lm_head.weight"), W.VOCAB, W.D)
            .view(np.int8)
            .reshape(-1)
        )
        lm_args = [torch.zeros(W.D, dtype=torch.bfloat16), torch.zeros(W.D, dtype=torch.bfloat16), wl,
                   torch.zeros(LH.NCOL * self.nrd * LH.NROW * LH.RB, dtype=torch.bfloat16), 0]  # fmt: skip
        lm_kw = dict(S=PROJ, D=W.D, NRD=self.nrd, EPS=1e-6, RM="downward")
        with _npu():
            # the first launch builds it; CMD already the last wave's, so that
            # no issuer waits for the host
            a = list(args)
            a[B_CMD] = a[B_CMD].clone()
            a[B_CMD][0] = (nw - 1) * DC.PW + 1
            self.dec = DC.decode_sk[(1,)](*a, NW=nw, PLE=1, S=PROJ).run.launch.resident(
                *args
            )
            self.lm = LH.lm_head[(1,)](*lm_args, **lm_kw).run.launch.resident(*lm_args)
        T = self.dec.tensors
        # the host's caches, each attention layer's: KV bf16 bits, the
        # indexer's pools and unfinished pool
        self.kc = torch.zeros(self.natt, rows, DC.DK, dtype=torch.int16)
        self.vc = torch.zeros(self.natt, rows, DC.DK, dtype=torch.int16)
        self.pools = torch.zeros(
            self.natt, rows // W.IDX_POOL + 1, W.IDX_DH, dtype=torch.float32
        )
        self.pend = torch.zeros(self.natt, W.IDX_POOL, W.IDX_DH, dtype=torch.float32)
        self.npend = torch.zeros(self.natt, dtype=torch.int32)
        self.attends, self.ikn = [], []
        for i in range(self.natt):
            lyr = layers[i * DC.PW + DC.NG]
            attn, ix = w.attn(lyr), w.indexer(lyr)
            norms = [
                torch.from_numpy(np.ascontiguousarray(t, np.float32))
                for t in (attn[5], attn[6], *ix[2:])
            ]
            self.ikn.append(norms[3])
            self.attends.append(Attend(self.kc[i], self.vc[i], self.pools[i], self.pend[i], self.npend[i : i + 1],
                                       norms, W.EPS, W.THETA, W.IDX_TOPK, DC.NT))  # fmt: skip
        # the host's attention kernels compiled now, not inside a dispatch
        # (whose cores wait for the answer a bounded time: decode.ANSWER_SAFE)
        with _cpu():
            self.attends[0].warmup()
        self.ple = HD.Ple.from_weights(w, W, self.n_ple, DC.REC, 8)
        norm, down, up, _ = w.mixer(None, None)
        f32 = lambda a: torch.from_numpy(
            np.ascontiguousarray(a, np.float32)
        )  # noqa: E731
        self.mix = (f32(norm), f32(down), f32(up))
        self.embed = w.embed_table  # (a cached property: the table, bf16 [VOCAB, D])
        self.att = T[B_ATT].view(nw, DC.DQ + 2 * DC.DK)
        self.ixo = T[B_IXO].view(nw, 2 * 512)
        self.xmap = T[B_X].view(nw + 1, DC.PW, DC.HC, DC.REC)
        self.plmap = T[B_PLR].view(nw, DC.PW, self.n_ple, DC.REC)
        self.pos = 0
        if verbose:
            print(f"[qwen4-superkernel] decode built for {rows} positions", flush=True)

    # ---- the prompt's state ------------------------------------------------------

    def seed(self, kv, conv, state, ple_tokens, ple_hist, idx_raw):
        """The prompt's state, as mlir-air's Q4Decoder.seed takes it: per
        attention layer its K and V rows [n, DK] (normed, roped), per GDN
        layer its last three conv inputs [3, QKV] and its state [NV, 128,
        128], the n-gram tokens and history, per attention layer its raw
        indexer keys [n, IDX_DH]."""
        from triton.backends.amd_triton_npu.npu_runner import sync_to

        W, Q, n = self.W, self.Q, len(ple_tokens)
        if n > self.rows:
            raise ValueError(f"{n} positions do not fit a {self.rows}-row cache")
        T = self.dec.tensors
        cw = T[B_CWI].view(torch.int16).view(self.ng, DC.NCH, 7 * DC.HD)
        si = T[B_SI].view(self.ng, DC.NV, Q.R, DC.HD * 32)
        for i, (k, v) in enumerate(kv):
            self.kc[i, :n] = _bits(np.asarray(k)[:n])
            self.vc[i, :n] = _bits(np.asarray(v)[:n])
        with _cpu():
            for i, raw in enumerate(idx_raw):
                raw = torch.as_tensor(np.asarray(raw, np.float32))[:n]
                nv = n // W.IDX_POOL
                self.pools[i, :nv] = self.HD.idx_pools(
                    raw, self.ikn[i], W.EPS, W.THETA, W.ROPE_DIM, W.IDX_POOL
                )
                self.npend[i] = n - W.IDX_POOL * nv
                self.pend[i, : n - W.IDX_POOL * nv] = raw[W.IDX_POOL * nv : n]
        for g, (h, st) in enumerate(zip(conv, state)):
            cw[g] = torch.from_numpy(
                Q.conv_cache(np.asarray(h, np.float32), self.conv_w[g]).view(np.int16)
            )
            si[g] = torch.from_numpy(Q.state_chunks(st))
        for i in (B_CWI, B_SI):
            sync_to(self.dec.bos[i])
        self.ple.tokens = [int(t) for t in ple_tokens]
        self.ple.hist = torch.as_tensor(np.asarray(ple_hist, np.float32)).clone()
        self.pos = n

    # ---- a token -----------------------------------------------------------------

    def head(self, x, p=0):
        """The logits [VOCAB] (float32) of the head mixer's x [D] (float32)."""
        with _cpu():
            xb, nw = self.HD.lm_inputs(
                torch.as_tensor(np.asarray(x, np.float32)), self.W.EPS
            )
        T = self.lm.tensors
        T[0].copy_(xb)
        T[1].copy_(nw)
        with _npu():
            self.lm.run(0, to=[0, 1], back=[3])
        y = T[3].view(torch.int16).numpy().view(np.uint16)
        return (LH.unpack_logits(y, self.W.VOCAB).astype(np.uint32) << 16).view(
            np.float32
        )

    def head_mix(self, res):
        """The head mixer on the last layer's streams res [HC, D]."""
        with _cpu():
            return self.HD.head_mix(
                *self.mix, torch.as_tensor(np.asarray(res, np.float32)), self.W.EPS
            ).numpy()

    def dispatch(self, tok, p=None):
        """Token `tok` at position p (default: the next) through the 40
        layers, the host answering the attention layers; returns the logits
        [VOCAB] (float32)."""
        from triton.backends.amd_triton_npu.npu_runner import sync_from, sync_to

        p = self.pos if p is None else p
        if not 0 <= p < self.rows:
            raise ValueError(f"position {p} is outside [0, {self.rows - 1}]")
        L_, dec, T, B = p + 1, self.dec, self.dec.tensors, self.dec.bos
        xin = self.xmap[0, DC.PW - 1]
        xin.zero_()
        xin[:, : self.W.D] = torch.from_numpy(self.embed[[tok]].astype(np.float32))
        with _cpu():
            self.plmap[0, self.W.PLE_LAYER] = self.ple.records(int(tok))
        a16, x16 = self.att.view(torch.int16), self.ixo.view(torch.int16)
        a16[:, [0, -1]] = DC.SENT - 65536
        x16[:, [512, -1]] = DC.SENT - 65536
        T[B_CMD].zero_()
        # what the host wrote: the input row of X, the n-gram layer's records
        # (wave 0's), the sentinels, CMD
        rec = DC.HC * DC.REC * 4
        sync_to(B[B_X], rec, (DC.PW - 1) * rec)
        prec = self.n_ple * DC.REC * 4
        sync_to(B[B_PLR], prec, self.W.PLE_LAYER * prec)
        for i in (B_ATT, B_IXO, B_CMD):
            sync_to(B[i])
        with _npu():
            dec.launch.set_rt(1, self.fresh)
            dec.launch.start()
            late = []
            for i in range(self.natt):
                late.append(DC.answer(self.attends[i], B, self.att[i], self.ixo[i], T[B_OB], T[B_CMD], L_,
                                      i * DC.PW + 1))  # fmt: skip
            dec.launch.wait()
        if max(late) > DC.ANSWER_SAFE:
            # the layer may have gone on with its previous attention output:
            # this token's results are not to be trusted
            i = int(np.argmax(late))
            raise RuntimeError(
                f"attention layer {i}'s host answer took {late[i] * 1e3:.0f} ms (> {DC.ANSWER_SAFE * 1e3:.0f} ms): "
                "the decode's cores may have gone on without it"
            )
        self.fresh = 0
        # the two layers' outputs the host reads (the n-gram layer's input,
        # the last layer's), as mlir-air's step syncs them
        rec = DC.HC * DC.REC * 4
        for wv, j in ((0, 0), (self.nw - 1, DC.PW - 1)):
            sync_from(B[B_X], rec, ((wv + 1) * DC.PW + j) * rec)
        xo = self.xmap[1:, :, :, : self.W.D]
        with _cpu():
            self.ple.advance(xo[0, 0].clone())
        logits = self.head(self.head_mix(xo[-1, -1].numpy()))
        self._swap()
        self.pos = p + 1
        return logits

    def _swap(self):
        """The conv caches' and states' outputs become the next token's
        inputs (mlir-air's _swap: the buffers change places)."""
        launch, bos, T = self.dec.launch, self.dec.bos, self.dec.tensors
        for a, b in ((B_CWI, B_CWO), (B_SI, B_SO)):
            bos[a], bos[b] = bos[b], bos[a]
            T[a], T[b] = T[b], T[a]
            launch.set_bo(a, bos[a])
            launch.set_bo(b, bos[b])

    def close(self):
        self.dec = self.lm = None
