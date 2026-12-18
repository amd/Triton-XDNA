# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The prefill's device: every GEMM the model runs (`gemm.py`, one op per
shape, unpaired and paired) and attention (`attention.py`), each lowered to
AIR as a superkernel, linked into one device and compiled once.

An op is named as `prefill.Prefill` launches it: `g_{k}_{n}_{act}_{wq}_{p}`
for a GEMM of K = k, N = n (padded), activation act, int4 (wq 1) or bf16
weights, paired p; "a" (or a sliding-window model's "f" and "s") for
attention.

`fused_prefill` builds it once per digest of what it is made from (the
model, these sources, the toolchain) into the prefill cache.

    python -m fp_superkernel.build OUT [MODEL_KEY]
"""

import json
import os
import shutil
import sys
from pathlib import Path

import triton_fused_build as TB

HERE = os.path.dirname(os.path.abspath(__file__))
GEMM_S = os.path.join(HERE, "gemm.mlir")
ATTN_S = os.path.join(HERE, "attention.mlir")

#: the cores' compiler flags: as the superkernels compile (feeds unrolled,
#: contiguous ones merged); opt moving a GEP's constant offset out of the
#: varying index before and after its O1 pipeline, so that accesses near one
#: base take immediate offsets; llc without its global pointer-modifier
#: search (it does not finish on these cores)
AIRCC_ARGS = (
    "--unroll-feed-loops",
    "--merge-contiguous-feeds",
    "-Xopt=--passes=function(separate-const-offset-from-gep),default<O1>",
    "-Xopt=--passes-ep-optimizer-last=function(separate-const-offset-from-gep,"
    "early-cse)",
    "-Xllc=--aie-global-ptr-mod-opt=false",
)
#: the device's stack size; attention's herds carry their own
STACK = 4096


def compile_device(dev):
    """Compile `dev`, a FusedDevice of these superkernels."""
    with TB.toolchain_env():
        dev.compile(
            runtime_loop_tiling_sizes=(), extra_args=AIRCC_ARGS, stack_size=STACK
        )


def gemm_shapes(desc):
    """(k, n, act, wq) of every GEMM the model runs: per layer qkv, o, gate
    (the activation), up and down with int4 weights; the LM head in slices,
    bf16 (the embedding) if tied, else int4."""
    from air_examples.llms.shared.fused_prefill import device as D

    e = desc
    dq, dk = e.heads * e.dh, e.kv_heads * e.dh
    shapes = [
        (e.d, dq + 2 * dk, 0, 1),
        (dq, e.d, 0, 1),
        (e.d, e.inter, 1, 1),
        (e.d, e.inter, 0, 1),
        (e.inter, e.d, 0, 1),
    ]
    if e.family == "lfm2":  # a ShortConv layer's in-projection
        shapes.append((e.d, 3 * e.d, 0, 1))
    shapes += [(e.d, n1 - n0, 0, int(not e.tied)) for n0, n1 in D.n_split(e.vocab)]
    return list(dict.fromkeys(shapes))


def attn_kinds(desc, g):
    """The attention op's one kind (`attention.Kind`) and its rounds, a head
    each."""
    from . import attention as A

    return [A.Kind(g.dh, g.lkp, g.split_scores)], [desc.heads // 2]


def attn_windows(cfg, op):
    """The windows, in tokens, of attention op `op`'s kinds: its own, if the
    model has one for it."""
    win = (cfg.windows or {}).get(op)
    return (win,) if win else ()


def op_name(k, npd, act, wq, p):
    return f"g_{k}_{npd}_{act}_{wq}_{p}"


def gemm_rt(k, npd, act, wq, p):
    """The run-time ints of a GEMM op: its rounds, then one K loop's trip count
    and the drain of its mode (int4 or bf16 weights, paired or not, with the
    activation or not), the other loops none."""
    from air_examples.llms.shared.fused_prefill import device as D

    ks, i4, pr = D.k_pad(k) // D.TK, wq == 1, p == 1
    return tuple(int(v) for v in (
        npd // D.NR, ks // 4 * (i4 and not pr), ks // 2 * (i4 and pr),
        ks // 4 * (not i4 and not pr), ks // 2 * (not i4 and pr),
        act, 1 - act, act * pr, (1 - act) * pr,
    ))  # fmt: skip


def gemm_constexprs(k, npd, wq, p, act):
    """A GEMM op's constexprs: rounds, K steps, schedule, chunks, weight
    format and the activation of its drain ("silu" or "gelu")."""
    from air_examples.llms.shared.fused_prefill import device as D

    return dict(R=npd // D.NR, KS=D.k_pad(k) // D.TK, S=GEMM_S, P=p + 1, WQ=wq, ACT=act)


def superkernel_air(kernel, args, kw, proj):
    """`kernel`'s superkernel at these arguments, as AIR text."""
    from triton.backends.amd_triton_npu.config import config_context
    from triton.backends.amd_triton_npu.driver_scope import driver_scope
    from triton.backends.amd_triton_npu.superkernel_jit import read

    with driver_scope("npu"), config_context(compile_only=True):
        c = kernel.warmup(*args, grid=(1,), **kw)
    ttir = c.asm["ttsharedir"]
    ttir = ttir.decode() if isinstance(ttir, bytes) else ttir
    sk = read(ttir, proj, c.metadata.enable_fp_fusion)[0]
    return sk.module_text(int(sk.backend["stack_size"]))


def build(out, desc):
    """Compile the device into `out`, as `FusedDevice.save` leaves it."""
    import torch
    from air_examples.llms.shared.fused_prefill import device as D
    from air_examples.llms.shared.fused_prefill import models as AM
    from air_examples.llms.shared.fused_prefill import packing as P
    from triton.backends.amd_triton_npu.fused_device import FusedDevice

    from . import attention as A
    from . import gemm as G

    out = os.path.abspath(out)
    proj = os.path.join(out, "proj")
    dev = FusedDevice("dev", proj)
    u8, bf = torch.uint8, torch.bfloat16
    cfg = AM.spec(desc).CFG
    if cfg.act not in ("silu", "gelu"):
        raise ValueError(f"gemm.py has no {cfg.act} drain")
    # an attention op per entry of mlir-air's op table: "a", or a sliding
    # window model's full ("f") and sliding ("s") ops, which differ only in
    # the window, a run-time value (prefill.py's attn_start passes it)
    for op, groups in D.attn_ops(cfg).items():
        g = cfg.attn[groups[0]]
        kinds, rounds = attn_kinds(desc, g)
        args = (
            *[torch.empty(1, dtype=t) for t in (u8, u8, bf) * 2],
            *([1] * 4),
            *A.runtime(kinds, rounds, attn_windows(cfg, op)),
        )
        kw = dict(
            A.constexprs(groups, kinds, rounds, g.kv_heads, g.max_blocks, ATTN_S),
            enable_fp_fusion=False,
        )
        dev.add_air(op, superkernel_air(A.attn, args, kw, os.path.join(proj, op)))
    for k, n, act, wq in gemm_shapes(desc):
        npd = P.n_pad(n)
        for p in (0, 1):
            name = op_name(k, npd, act, wq, p)
            args = (
                torch.empty(1, dtype=u8),
                torch.empty(1, dtype=u8),
                torch.empty(1, dtype=bf),
                *([1] * 9),
            )
            kw = gemm_constexprs(k, npd, wq, p, cfg.act)
            dev.add_air(
                name, superkernel_air(G.gemm, args, kw, os.path.join(proj, name))
            )
    compile_device(dev)
    dev.save(out)
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump(dict(max_len=desc.max_len), f)
    shutil.rmtree(proj, ignore_errors=True)


#: what a complete build holds
FILES = ("dev.xclbin", "dev.txn.h", "dev.ops.json", "manifest.json")
SOURCES = (
    *(os.path.join(HERE, f) for f in ("gemm.py", "attention.py", "build.py")),
    GEMM_S,
    ATTN_S,
)


def complete(build_dir):
    return all((Path(build_dir) / f).is_file() for f in FILES)


def fused_prefill(model, desc, cache_root=None):
    """Build (or reuse) the device for `model`, `desc` its entry in mlir-air's
    model table (`max_len` the longest prompt). Returns ``build_dir`` and
    ``cached``."""
    from air_examples.llms.shared.fused_prefill import models as AM

    params = [model, desc._asdict(), AIRCC_ARGS, STACK]
    # mlir-air's model table and device, which set the ops' shapes
    shared = Path(AM.__file__).parent
    name = f"{model}-fp_superkernel_{TB.fingerprint(params, SOURCES, [shared])}"
    return TB.cached_build(name, lambda out: build(out, desc), complete, cache_root)


def main():
    import airsrc

    airsrc.register_air_examples()
    from air_examples.llms.shared.fused_prefill import models as AM

    os.environ.setdefault("AMD_TRITON_NPU_TARGET", "npu2")
    key = sys.argv[2] if len(sys.argv) > 2 else "llama32_1b_q4nx"
    build(sys.argv[1], AM.MODELS[key])


if __name__ == "__main__":
    main()
