# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The host's side of `wave.decode`: a layer's weights and state in the
layouts its buffers take."""

import functools
import os

import numpy as np
from ml_dtypes import bfloat16

from hy_superkernel.q4k import pack_block

from . import attn as T
from . import wave as V

import hc_host as H  # noqa: E402
from .q8u import pack_units

W = V.W
D, HC, NV, HD, NCH, R, VC = V.D, V.HC, V.NV, V.HD, V.NCH, V.R, V.VC
UNIT = 4736


def _raw(w, l, name, shape):
    return np.asarray(w.raw(w.name(l, name))).view(np.uint8).reshape(shape)


def _q8(w, l, name, rows, cols):
    """A Q8 projection's units [column, rounds x units, row, unit]."""
    u = pack_units(_raw(w, l, name, (rows // 32, cols // 256, 8704)))
    u = u.reshape(rows // 512, 4, 4, cols // 128, UNIT).transpose(1, 0, 3, 2, 4)
    return u.reshape(4, -1, 4, UNIT)


def _bf(m):
    """A bf16 matrix of up to 256 rows by D as the array's bf16 units: core
    b's 16 rows, column-major."""
    a = np.zeros((256, D), np.float32)
    a[: len(m)] = m
    ru = np.zeros((16, 16, UNIT), np.uint8)
    ru[:, :, :4096] = (a.reshape(16, 16, 16, 128).transpose(0, 2, 3, 1)
                       .astype(bfloat16).reshape(16, 16, 2048).view(np.uint8))  # fmt: skip
    return ru.reshape(4, 4, 16, UNIT).transpose(0, 2, 1, 3)


def _mixer(w, l, m):
    """A mixer's down projection (two phases, a stream a column, scaled by
    1 / HC) and its up projection."""
    out = np.zeros((4, V.N_MIXB, 4, UNIT), np.uint8)
    du = pack_units(_raw(w, l, m + ".down.weight", (8, 32, 8704)), 1.0 / HC)
    for p in range(2):
        for c in range(4):
            s = 2 * p + c % 2
            for r in range(4):
                out[c, p * 16 : p * 16 + 16, r] = du[
                    (c // 2) * 4 + r, s * 8 : s * 8 + 8
                ].reshape(16, UNIT)
    uu = pack_units(_raw(w, l, m + ".up.weight", (256, 1, 8704)))
    uu = uu.reshape(HC, 16, 4, 2, UNIT).transpose(0, 1, 3, 2, 4)
    out[:, 32:] = uu.reshape(4, V.RG_HU * 2, 4, UNIT)
    return out


def dense(w, l):
    """Layer l's dense units [column][NWD][4][unit] (uint8)."""
    out = np.zeros((4, V.NWD, 4, UNIT), np.uint8)
    out[:, : V.N_MIXB] = _mixer(w, l, "hc_attn")
    la, sa = "linear_attn.", "self_attn."
    if W.is_attention(l):
        qg = _raw(w, l, sa + "q_proj.weight", (-1, 8, 8704))
        kvq = np.concatenate([
            _raw(w, l, sa + "k_proj.weight", (-1, 8, 8704)),
            _raw(w, l, sa + "v_proj.weight", (-1, 8, 8704)),
            qg[: T.DQ // 32],
        ])  # fmt: skip
        sub = []
        for rows in (kvq, qg[T.DQ // 32 :]):
            rg = len(rows) // 16
            u = pack_units(rows).reshape(rg, 4, 4, 16, UNIT).transpose(1, 0, 3, 2, 4)
            sub.append(u.reshape(4, rg * 16, 4, UNIT))
        sub.append(_q8(w, l, sa + "o_proj.weight", D, V.N))
    else:
        g = w.gdn(l)
        sub = [
            _bf(np.concatenate([np.asarray(g[3]), np.asarray(g[4])])),
            _q8(w, l, la + "qkv_proj.weight", V.QKV, D),
            _q8(w, l, sa + "gate_proj.weight", V.N, D),
            _q8(w, l, la + "ssm_out_proj.weight", D, V.N),
        ]
    sub = np.concatenate(sub, 1)
    out[:, V.N_MIXB : V.N_MIXB + sub.shape[1]] = sub
    b = V.N_MIXB + sub.shape[1]
    out[:, b : b + V.N_MIXB] = _mixer(w, l, "hc_ffn")
    b += V.N_MIXB
    out[:, b : b + 16] = _bf(np.asarray(w.router(l)[0], np.float32))
    b += 16
    for p, rg, nu in (("share_gate_exps_proj", 1, 16), ("share_up_exps_proj", 1, 16),
                      ("share_down_exps_proj", V.RG_SDN, 4)):  # fmt: skip
        u = pack_units(_raw(w, l, f"mlp.{p}.weight", (rg * 16, nu // 2, 8704)))
        u = u.reshape(rg, 4, 4, nu, UNIT).transpose(1, 0, 3, 2, 4)
        out[:, b : b + rg * nu] = u.reshape(4, rg * nu, 4, UNIT)
        b += rg * nu
    assert b == (V.NWA if W.is_attention(l) else V.NWD)
    return out


@functools.lru_cache(maxsize=None)
def _experts_cache_dir(path):
    return _experts_cache_for(path)


def _experts_cache(w):
    return _experts_cache_dir(str(w.path))


def _experts_cache_for(path):
    """The directory of `w`'s packed experts: in the Triton cache, by the
    weights file and the packing's sources."""
    import hashlib

    from triton.language.extra.npu.fused_prefill import default_cache_root

    from hy_superkernel import q4k

    st = os.stat(path)
    h = hashlib.sha256(
        f"{os.path.abspath(path)}:{st.st_size}:{st.st_mtime_ns}".encode()
    )
    for f in (__file__, q4k.__file__):
        with open(f, "rb") as fh:
            h.update(fh.read())
    return os.path.join(
        os.path.dirname(default_cache_root()), "qwen4_experts", h.hexdigest()[:16]
    )


def experts(w, l):
    """Layer l's experts [expert][G_EXP][4][block] (uint8): up / gate row
    groups interleaved, then down (mlir-air's). Packed once a weights file,
    then read back from the Triton cache (`_experts_cache`)."""
    path = os.path.join(_experts_cache(w), f"layer{l}.npy")
    if os.path.exists(path):
        return np.load(path)
    out = _pack_experts(w, l)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "wb") as f:
        np.save(f, out)
    os.replace(tmp, path)
    return out


def _pack_experts(w, l):
    ne, ncb = V.NE, D // 256
    raw = lambda p, n: _raw(w, l, f"mlp.{p}.weight", n)  # noqa: E731
    up = raw("up_exps_proj", (ne, 4, 4, ncb, UNIT)).transpose(0, 1, 3, 2, 4)
    gate = raw("gate_exps_proj", (ne, 4, 4, ncb, UNIT)).transpose(0, 1, 3, 2, 4)
    gu = np.stack([up, gate], 2).reshape(ne, V.RG_GU * ncb, 4, UNIT)
    dn = raw("down_exps_proj", (ne, V.RG_DN, 4, 2, UNIT)).transpose(0, 1, 3, 2, 4)
    return pack_block(np.concatenate([gu, dn.reshape(ne, V.RG_DN * 2, 4, UNIT)], 1))


def hc_records(eng, l):
    """Layer l's HC records [2 N_MIX][REC] (float32): each mixer's."""
    p = eng.weights(l)
    wsg = np.asarray(eng.w.router(l)[1], np.float32)
    return np.concatenate([
        H.mixer_records(np.asarray(p[m][0], np.float32), np.asarray(p[m][3], np.float32), wsg)
        for m in ("hc_attn", "hc_ffn")
    ])  # fmt: skip


def conv_row(w, l, hist=None):
    """A DeltaNet layer's conv cache [1 + NCH][7 HD] (bf16): [A | dt | norm
    weight], then per chunk the last three inputs hist [3, QKV] and the four
    taps."""
    g = [np.asarray(a) for a in w.gdn(l)]
    conv_w, nw, a, dt = g[5], g[6], g[7], g[8]
    hist = np.zeros((3, V.QKV), np.float32) if hist is None else hist
    t = np.concatenate([hist, conv_w.T]).astype(bfloat16)
    out = np.zeros((NCH + 1, 7 * HD), bfloat16)
    out[1:] = t.reshape(7, NCH, HD).transpose(1, 0, 2).reshape(NCH, 7 * HD)
    out.view(np.uint16)[0, : 4 * NV] = (
        np.concatenate([a, dt]).astype(np.float32).view(np.uint16)
    )
    out[0, 4 * NV : 4 * NV + HD] = nw.astype(bfloat16)
    return out


def conv_hist(row):
    """The last three inputs [3, QKV] (float32) of a conv cache row."""
    t = row[1:, : 3 * HD].reshape(NCH, 3, HD).transpose(1, 0, 2)
    return t.reshape(3, V.QKV).astype(np.float32)


def state_row(s):
    """A DeltaNet layer's state [NV, DK, DV] as its buffer's [NV][R][DK x VC]."""
    return np.ascontiguousarray(
        np.asarray(s, np.float32).reshape(NV, HD, R, VC).transpose(0, 2, 1, 3)
    ).reshape(-1)


def states(rows):
    """The layers' states (`state_row` each) as the wave's buffer [chunk
    pair][layer][NV][2][DK x VC]: a pair of chunks a host channel."""
    a = np.stack(rows).reshape(len(rows), NV, 2, -1)
    return np.ascontiguousarray(a.transpose(2, 0, 1, 3)).reshape(-1)


def states_of(buf, n):
    """`states`'s rows [n][...] back."""
    a = np.asarray(buf).reshape(2, n, NV, -1)
    return np.ascontiguousarray(a.transpose(1, 2, 0, 3)).reshape(n, -1)


def state_of(row):
    return row.reshape(NV, R, HD, VC).transpose(0, 2, 1, 3).reshape(NV, HD, HD)


def rope_row(w, l, pos):
    """An attention layer's RoPE weights at pos [3 DH] (bf16)."""
    qn, kn = (np.asarray(a) for a in w.attn(l)[5:7])
    dh, rd = W.DH, W.ROPE_DIM
    rw = np.zeros(3 * dh, np.float32)
    inv = 1.0 / (W.THETA ** (np.arange(0, rd, 2) / rd))
    rw[: rd // 2], rw[rd // 2 : rd] = np.cos(pos * inv), np.sin(pos * inv)
    rw[dh : 2 * dh], rw[2 * dh :] = qn, kn
    return rw.astype(bfloat16)


def blas_threads(n):
    """numpy's OpenBLAS at n threads, where it is found. At its default,
    every hardware thread, the n-gram block's GEMV (84 MB, bound by memory)
    takes 6 ms beside torch's pool and slows the host work after it; at 4
    threads 1.6 ms."""
    import ctypes

    try:
        with open("/proc/self/maps") as f:
            libs = {ln.split()[-1] for ln in f if "openblas" in ln}
    except OSError:
        return
    for lib in libs:
        d = ctypes.CDLL(lib)
        for name in ("scipy_openblas_set_num_threads64_", "scipy_openblas_set_num_threads",
                     "openblas_set_num_threads64_", "openblas_set_num_threads"):  # fmt: skip
            if hasattr(d, name):
                getattr(d, name)(n)
                break


def _ple_static(eng):
    """What `ple_records` reads that no token changes, made once: the key
    and value projections as one contiguous matrix (their products are one
    GEMV), the gates' norm factor, and the records with the taps in."""
    from . import hcore as K

    c = getattr(eng, "_ple_static", None)
    if c is not None:
        return c
    l, hc, pch, pc = W.PLE_LAYER, W.HC, K.PCH, K.PC
    key_w, value_w, conv_w, nk, nq, nc = (
        np.asarray(a, np.float32) for a in eng.weights(l)["ple"]
    )
    assert conv_w.shape == (hc * D, 4)
    rec = np.zeros((hc, 2 + pch, H.REC), np.float32)
    ch = rec[:, 2:, : 9 * pc].reshape(hc, pch, 9, pc)  # (a view)
    assert np.shares_memory(ch, rec)
    ch[:, :, 1] = nc.reshape(hc, pch, pc)
    ch[:, :, 2:6] = conv_w.T.reshape(4, hc, pch, pc).transpose(1, 2, 0, 3)
    rec[:, :, H.REC - 1] = 1.0
    c = dict(kv=np.ascontiguousarray(np.concatenate([key_w, value_w])),
             nkq=nk.reshape(hc, D) * nq.reshape(hc, D) / np.sqrt(D), rec=rec, ch=ch)  # fmt: skip
    eng._ple_static = c
    return c


def ple_records(eng):
    """The n-gram block's records [N_PLE + HC][REC] (float32) for the engine's
    last token (at eng.pos, the history as the tokens before it left it), a
    stream's blank record (the stream's way to the block), its gate record
    [a_s | mean(value^2)] ahead of its chunks' ([value, nc_s, the taps w0 ..
    w3, n_s at P - 9, P - 6, P - 3], PC columns each); and the token's value
    and its mean square, for `ple_advance`. The records are one buffer, the
    next call's too."""
    from . import hcore as K

    hc, pch, pc = W.HC, K.PCH, K.PC
    c = _ple_static(eng)
    emb = np.asarray(eng.w.ngram.embed(eng.tokens, eng.pos, 1), np.float32).reshape(-1)
    kv = c["kv"] @ emb
    key, value = kv[: hc * D].reshape(hc, D), kv[hc * D :]
    mv = float((value.astype(np.float64) ** 2).mean())
    rec, ch = c["rec"], c["ch"]
    rec[:, 1, :D], rec[:, 1, D] = H.rms(key) * c["nkq"], mv
    h = eng.ple_hist.numpy().reshape(-1, hc, pch, pc)
    ch[:, :, 0] = value.reshape(pch, pc)
    ch[:, :, 6], ch[:, :, 7], ch[:, :, 8] = h[0], h[3], h[6]
    return rec.reshape(-1, H.REC), value, mv


def ple_advance(eng, value, mv, g):
    """The token's normed row joins the engine's n-gram history: g [HC] the
    streams' gates as the device took them."""
    import torch

    nc = np.asarray(eng.weights(W.PLE_LAYER)["ple"][5], np.float32).reshape(W.HC, D)
    g = np.asarray(g, np.float64)
    ns = g / np.sqrt(g * g * mv + W.EPS)
    n = (value[None] * ns[:, None]).astype(np.float32) * nc
    eng.ple_hist = torch.cat([eng.ple_hist[1:], torch.from_numpy(n.reshape(1, -1))])
