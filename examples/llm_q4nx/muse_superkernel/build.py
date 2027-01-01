# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Muse Glimmer's prefill devices, every one from a Triton superkernel, and the program that runs them.

Per half size M (attention.GMS) an xclbin of the layer's four GEMMs (gemm.build: a kernel each, its PDI and TXN
builder), and per kernel a prompt takes (attention.variants) a full ELF of the flash attention (attention.build),
configured by control packets. `build` puts them in a directory with `muse.ops.json`, which a `FusedProgram`
loads: each device, and per op its device, sequence and the call of `gemm.gemm` / `attention.flash_attn` that
runs it.

The layer's GEMMs (GEMMS: op -> (kind, K, N)): q | gate | k | v, o, up | gate and down. The up | gate GEMM's
columns are units of GU_UNIT gate columns then the same up columns (whole Q4_K block rows and whole N tiles), an
even number of them, run in GU_SPLIT column chunks of at most MAX_GROUPS column groups each (a dispatch's
instruction stream's buffer descriptors), so that the host gates one chunk while the device computes the next.
"""

import json
import time
from pathlib import Path

import torch

from . import attention as TA
from . import gemm as TG
from . import model as M

NAME = "muse"

GU_UNIT = (
    224  # an up | gate column unit: whole Q4_K block rows (32) and whole N tiles (112)
)
MAX_GROUPS = 18  # the most column groups an up | gate dispatch takes


def _gu_units():
    """(units, chunks): the fewest column chunks of at most MAX_GROUPS groups (two units each), and the units
    padded with zero columns to the same number of groups a chunk."""
    groups = -(-M.I // (2 * GU_UNIT))
    chunks = -(-groups // MAX_GROUPS)
    return -(-groups // chunks) * chunks * 2, chunks


GU_UNITS, GU_SPLIT = _gu_units()
DQ, DK = M.NQ * M.DH, M.NKV * M.DH
GEMMS = {
    "qgkv": ("rt_qkv", M.D, 2 * DQ + 2 * DK),
    "o": ("rt_o", DQ, M.D),
    "gu": ("rt_gu", M.D, 2 * GU_UNIT * GU_UNITS),
    "dn": ("rt_dn", M.I, M.D),
}
# (kind, K piece, N padded, K) of each GEMM
KINDS = tuple((k, TG.RT_KP, TG.padded_n(n), kk) for k, kk, n in GEMMS.values())
GLU_KT = M.I // 64  # the down GEMM's K tiles


def gemm_call(m, kind):
    """The call of `gemm.gemm` that runs GEMM `kind` on half size m: (its buffers, its constexprs)."""
    _, KP, N, K = next(k for k in KINDS if k[0] == kind)
    return TG.kernel_args(TG.Config(m, KP, N), m, N, K)


def gemm_op(M, kind):
    return f"gemm_m{M}_{kind}"


def attn_call(v):
    """The constexprs of `attention.flash_attn` for variant v ((seq, window, q0, q1, rows))."""
    kw = TA.config(v[0], M.NQ, M.NKV, M.DH, *v[1:])
    return dict(kw, S=TA.SCHEDULE)


def build(out_dir):
    """Every device, then `out_dir/muse.ops.json`."""
    from triton.backends.amd_triton_npu.fused_device import ProgramSpec

    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    spec = ProgramSpec()
    for m in TA.GMS:
        t0 = time.time()
        xclbin = TG.build(out / "gemm", m, KINDS)
        kmap = json.loads(xclbin.with_suffix(".kernels.json").read_text())
        seqs = {
            kind: (kmap[kind], out / "gemm" / f"gemm_m{m}_{kind}.txn.h", "seg_gemm")
            for kind, *_ in KINDS
        }
        spec.xclbin(f"gemm_m{m}", xclbin, 3, seqs)
        for kind, *_ in KINDS:
            bufs, kw = gemm_call(m, kind)
            spec.op(
                gemm_op(m, kind),
                f"gemm_m{m}",
                kind,
                (TG.gemm, (*bufs, 0, 0, 0, 0, 0), kw, ("C",)),
            )
        print("built", xclbin, f"{time.time() - t0:.0f} s", flush=True)
    for v in TA.variants():
        t0 = time.time()
        elf = TA.build(out / "fa", *v)
        nm = TA.name(*v)
        seq = (out / "fa" / f"{nm}.kernel").read_text().split(":", 1)[1]
        spec.elf(nm, elf, out / "fa" / f"work_{nm}", 3)
        rows = v[4] or v[0]
        i8 = torch.int8
        qp = torch.empty(M.NQ * rows // 64 * 2 * TA.BW.value, dtype=i8)
        kvp = torch.empty(M.NKV * rows // 64 * 4 * TA.BW.value, dtype=i8)
        pa = torch.empty(rows * M.NQ * M.DH * 9 // 8, dtype=i8)
        spec.op(nm, nm, seq, (TA.flash_attn, (qp, kvp, pa), attn_call(v), ("pa",)))
        print("built", elf, f"{time.time() - t0:.0f} s", flush=True)
    spec.save(out, NAME)
    return out / f"{NAME}.ops.json"


def complete(build_dir):
    """Whether `build_dir` holds a whole build (its program, written last)."""
    return (Path(build_dir) / f"{NAME}.ops.json").is_file()


def fused_prefill(cache_root=None):
    """Build (or reuse) every device, cached under a digest of what they are made of: the sources the builds
    read (this module, the superkernels and their schedules, the model's shapes), mlir-air's generators, and the
    compiler stack. Returns ``build_dir`` and ``cached``."""
    import triton_fused_build as TB

    here = Path(__file__).parent
    sources = sorted(
        p
        for p in here.iterdir()
        if p.suffix == ".mlir"
        or p.name in ("build.py", "attention.py", "gemm.py", "model.py")
    )
    params = ["muse-glimmer15-30b", TA.MAX_LEN]
    name = f"muse-glimmer15-30b_{TB.fingerprint(params, sources, [TG.GENERATORS])}"
    return TB.cached_build(name, build, complete, cache_root)
