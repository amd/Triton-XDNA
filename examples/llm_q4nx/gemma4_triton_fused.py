# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""A Gemma4 model's fused one-device NPU prefill, every op from Triton.

Every op of a chunk runs on one device, the ops of mlir-air's fused prefill
device (`fp_superkernel`): each GEMM shape from `fp_superkernel.gemm` with
its GELU drain, and both attention ops from `fp_superkernel.attention`,
linked into one module by `FusedDevice`, a runtime sequence per op. The LM
head is `gemma4_lm_gemv.gemv_q4` on a device of its own. `gemma4_npu_prefill`
runs both from a `FusedProgram`, with the math between the ops on the host.

The ops and their calls are defined here, for both the build and the runner:
- a GEMM `gemm_name(k, n, act, wq)` is called as `gemm_call` gives, on A
  as bfp16 tiles, the weight packets and C;
- attention op `attn_name(op)` is called as `attn_call` gives, on each
  column's q tiles, KV records and output; each column's cores hold both
  ops' kinds of attention and run the op's.
"""

import shutil
from pathlib import Path

import airsrc
import config as C
import gemma4_lm_gemv as LG
import triton_fused_build as TB
from fp_superkernel import attention as SA
from fp_superkernel import build as FB
from fp_superkernel import gemm as SG

airsrc.register_air_examples()

HERE = Path(__file__).resolve().parent
LM_SCHEDULE = HERE / "transform_gemma4_lm_gemv_aie2p.mlir"
#: What aircc builds the LM head with, beyond the defaults.
LM_AIRCC_ARGS = ("--air-channel-multiplexing=L1", "--omit-ping-pong-transform=L1")
#: The files that make the devices, beyond the NPU backend.
_SOURCES = (*FB.SOURCES, HERE / "gemma4_lm_gemv.py", LM_SCHEDULE, Path(__file__))
#: What a complete build holds.
FILES = tuple(
    f"{d}.{x}" for d in ("fused_prefill", "lm") for x in ("xclbin", "txn.h", "ops.json")
)

#: Rows of a chunk.
M = 128
HEADS = C.N_Q_HEADS
#: The kinds of attention, full and sliding-window, each the op of that name.
#: Each op splits its heads over columns 0 and 7, whose cores run both
#: kinds: a column's group is named after the groups of both ops it holds.
KINDS = {"f": SA.Kind(C.DH_GLOBAL, 16), "s": SA.Kind(C.DH_SLIDING, 32)}
GROUPS = ("f0s0", "f1s1")
WINDOWS = {"s": C.SLIDING_WINDOW}
#: q heads of one column
HG = HEADS // len(GROUPS)
#: Bytes of one LM head weight packet.
LM_PKT = LG.GN * LG.GK // 2 + 2 * 2 * (LG.GK // 32) * LG.GN

if C.N_KV_HEADS not in (1, len(GROUPS)):
    # Each column takes one KV head and that head's q heads, so a group reads
    # one head's records.
    raise NotImplementedError(f"{C.N_KV_HEADS} KV heads")


def n_pad(n):
    """n padded to whole GEMM rounds."""
    from air_examples.llms.shared.fused_prefill import packing as P

    return P.n_pad(n)


def gemm_name(k, n, act, wq):
    """The op of a GEMM k deep and n wide (padded to whole rounds)."""
    return f"g_{k}_{n_pad(n)}_{act}_{wq}"


def gemm_call(a, w, c, k, n, act, wq):
    """`fp_superkernel.gemm`'s arguments and constexprs for the GEMM (k, n,
    act, wq), n padded, on A tiles `a`, weight packets `w` and rows `c`."""
    args = (a, w, c, *FB.gemm_rt(k, n, act, wq, 0))
    return args, FB.gemm_constexprs(k, n, wq, 0, "gelu")


def attn_name(op):
    return f"attn_{op}"


def attn_rounds(op):
    """Rounds of each kind an attention op runs: a head's q tiles over a
    column's cores, for each of the column's heads."""
    return [HG * k.subrounds() if o == op else 0 for o, k in KINDS.items()]


def attn_call(op, bufs, nk, q0, k0):
    """`fp_superkernel.attention.attn`'s arguments and constexprs for op
    `op` on `bufs`, each column's q tiles, KV records and output: nk K blocks
    of the records from block k0, the chunk's first q block q0."""
    kinds = list(KINDS.values())
    k = KINDS[op]
    windows = [WINDOWS.get(o, SA.NO_WINDOW) if o == op else SA.NO_WINDOW for o in KINDS]
    rt = SA.runtime(kinds, attn_rounds(op), windows)
    args = (*bufs, nk // 2, nk * 2 * k.qt(), q0, k0, *rt)
    # one KV head a column: its records' span is not needed
    return args, SA.constexprs(GROUPS, kinds, attn_rounds(op), 1, 0, FB.ATTN_S)


def gemm_shapes():
    """(k, n, act, wq) of every Gemma4 prefill GEMM: act 1 drains through
    GELU, wq 1 reads int4 weights (else bf16)."""
    d, s = C.D, set()
    for dh in (C.DH_SLIDING, C.DH_GLOBAL):
        dq = C.N_Q_HEADS * dh
        s |= {(d, dq, 0, 1), (d, dh * C.N_KV_HEADS, 0, 1), (dq, d, 0, 1)}
    for inter in {C.mlp_inter(L) for L in range(C.N_LAYERS)}:
        s |= {(d, inter, 1, 1), (d, inter, 0, 1), (inter, d, 0, 1)}
    s |= {(d, C.PLI_D, 1, 0), (C.PLI_D, d, 0, 0), (d, C.N_LAYERS * C.PLI_D, 0, 0)}
    return sorted((k, n_pad(n), act, wq) for k, n, act, wq in s)


def _model():
    """The model dimensions the devices are built for."""
    return dict(
        name=C.MODEL_NAME,
        d=C.D,
        heads=[C.N_Q_HEADS, C.N_KV_HEADS, C.DH_SLIDING, C.DH_GLOBAL],
        inter=[C.mlp_inter(L) for L in range(C.N_LAYERS)],
        pli=C.PLI_D,
        vocab=C.VOCAB,
        window=C.SLIDING_WINDOW,
    )


def fingerprint():
    """Digest of what the devices are made from; see
    `triton_fused_build.fingerprint`."""
    from air_examples.llms.shared.fused_prefill import device as D

    params = [_model(), FB.AIRCC_ARGS, FB.STACK, LM_AIRCC_ARGS]
    # mlir-air's device and packing, which set the ops' shapes
    return TB.fingerprint(params, _SOURCES, [Path(D.__file__).parent])


def build_lm(out):
    """The LM head, device `lm` in `out`: `gemma4_lm_gemv.gemv_q4` on the
    weight stream (`gemma4_lm_gemv.pack`), x bf16 [K] and the logits' output
    (`gemma4_lm_gemv.unpack_y`)."""
    import torch
    from triton.backends.amd_triton_npu.fused_device import FusedDevice

    w = torch.zeros(LG.NC, LG.TILES * LG.KC * LG.NR * LM_PKT, dtype=torch.uint8)
    x = torch.zeros(LG.K, dtype=torch.bfloat16)
    y = torch.zeros(LG.V, dtype=torch.bfloat16)
    dev = FusedDevice("lm", str(Path(out) / "work" / "lm"))
    dev.add("lm", LG.gemv_q4, (1,), LG.args(w, x, y), transform_script=str(LM_SCHEDULE))
    with TB.toolchain_env():
        dev.compile(
            runtime_loop_tiling_sizes=(),
            bf16_emulation=False,
            extra_args=LM_AIRCC_ARGS,
        )
    dev.save(out)


def add_attention(dev, op):
    """Add attention op `op` to `dev`."""
    import torch

    u8, bf = torch.uint8, torch.bfloat16
    bufs = [torch.empty(1, dtype=t) for t in (u8, u8, bf) * len(GROUPS)]
    args, kw = attn_call(op, bufs, 2, 0, 0)
    proj = str(Path(dev.proj) / attn_name(op))
    air = FB.superkernel_air(SA.attn, args, dict(kw, enable_fp_fusion=False), proj)
    dev.add_air(attn_name(op), air, call=(SA.attn, args, kw, ("O0", "O1")))


def add_gemm(dev, k, n, act, wq):
    """Add the GEMM op for (k, n, act, wq), n padded."""
    import torch

    u8, bf = torch.uint8, torch.bfloat16
    a, w, c = (
        torch.empty(1, dtype=u8),
        torch.empty(1, dtype=u8),
        torch.empty(1, dtype=bf),
    )
    args, kw = gemm_call(a, w, c, k, n, act, wq)
    name = gemm_name(k, n, act, wq)
    air = FB.superkernel_air(SG.gemm, args, kw, str(Path(dev.proj) / name))
    dev.add_air(name, air, call=(SG.gemm, args, kw, ("C",)))


def build(out):
    """Build the device and its LM head into `out`."""
    from triton.backends.amd_triton_npu.fused_device import FusedDevice

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    build_lm(out)
    dev = FusedDevice("fused_prefill", str(out / "proj"))
    for op in KINDS:
        add_attention(dev, op)
    for shape in gemm_shapes():
        add_gemm(dev, *shape)
    FB.compile_device(dev)
    dev.save(out)
    for scratch in ("proj", "work"):
        shutil.rmtree(out / scratch, ignore_errors=True)


def complete(build_dir):
    return all((Path(build_dir) / f).is_file() for f in FILES)


def triton_fused_prefill(cache_root=None):
    """Build (or reuse) the devices. Returns ``build_dir`` and ``cached``."""
    return TB.cached_build(
        f"{C.MODEL_NAME}-triton_{fingerprint()}", build, complete, cache_root
    )
