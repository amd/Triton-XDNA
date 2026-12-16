# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""The flash-attention template. Each Triton program is one `air.launch`
iteration. Its herd is one column of BLOCK_M / 32 cores, each computing 32
query rows, with the head's K and V blocks broadcast to them through the
memtile. A program's q block and key window reach the cores in a parameter
block: a herd's run-time parameters would race across launch iterations.

Q is scaled by sm_scale * log2(e) on the host, in f32 before the bfp16
encoding, so the cores use a scale of 1 and their exp2 matches the kernel's.
The cores also return their running maxima and sums (ml), from which
M = m + log2(l)."""

import importlib.util
import json
import os

import numpy as np
import torch

from .toolchain import (  # noqa: E402
    AIRCC_ARGS,
    build_key,
    cache_dir,
    dispatch,
    opened,
    schedule,
    toolchain_env,
)

ATTN_S = schedule("attention.mlir")
GEN = cache_dir("gen")
DEV_ROOT = cache_dir("dev", "attention")
LOG2E = 1.4426950408889634

_mods = {}

PROG = '''

@triton.jit
def _attn_exp2(t):
    """2^t, t f32 (a bf16 value): the cores' exp2 is exact only at
    integers; 2^f by _sl_exp2_core's polynomial, |f| <= 1/2."""
    n = (t + 12582912.0) - 12582912.0
    f = t - n
    p = f * 0.0096435546875 + 0.0555041
    p = f * p + 0.2402265
    p = f * p + 0.6931472
    p = f * p + 1.0
    return tl.exp2(n) * p

@triton.jit
def attn_core_prog(NKB: tl.constexpr):
    """A core of a program's herd: its 32 q rows and, after them, the
    program's parameters (its first q block, the window in blocks), then the
    head's NKB K / V blocks in pairs, then its output tile and its ml."""
    tx = air.herd_id(0)
    ty = air.herd_id(1)
    qbuf = air.alloc([QTP], tl.int8, memory_space=air.L1)
    k0 = air.alloc([KT], tl.int8, memory_space=air.L1)
    k1 = air.alloc([KT], tl.int8, memory_space=air.L1)
    v0 = air.alloc([KT], tl.int8, memory_space=air.L1)
    v1 = air.alloc([KT], tl.int8, memory_space=air.L1)
    # the output record: the tile (bf16), then ml (one channel out a core:
    # a column's memtile takes 6 inbound, 4 cores x 2 is 8)
    ob = air.alloc([OREC], tl.int8, memory_space=air.L1)
    gp = ob.to(tl.pointer_type(tl.bfloat16), bitcast=True)
    M = gp + OT
    L = (ob.to(tl.pointer_type(tl.float32), bitcast=True) + OT // 2) + ML_SUMS
    Q = bfp16(qbuf, "rows", tl.float32)
    K0 = bfp16(k0, "rows", tl.float32)
    K1 = bfp16(k1, "rows", tl.float32)
    V0 = bfp16(v0, "rows", tl.float32)
    V1 = bfp16(v1, "rows", tl.float32)
    air.ChannelGet("aQ2L1", qbuf, indices=[ty], sizes=[QTP])
    # (a scalar load from an L1 buffer is a ptr-dialect op the bfp16
    # rewrite's parser does not take)
    # (the block: the program's first q block, then zeros -- read as its
    # sum: the cores' i32 vector select does not lower, nor their i32 vector
    # max (aievec makes it an arith.cmpf))
    pp = qbuf.to(tl.pointer_type(tl.int32), bitcast=True) + QT // 4
    qb = tl.sum(tl.load(pp + tl.arange(0, 16))) + ty
    wb = 1 << 14  # no window
    _attn_init(gp, M, L)
    for blk in range(NKB // 2):
        air.ChannelGet("aKV2L1", k0, indices=[tx, ty], sizes=[KT])
        air.ChannelGet("aKV2L1", v0, indices=[tx, ty], sizes=[KT])
        _attn_blk(Q, K0, V0, gp, M, L, qb, blk * 2, wb)
        air.ChannelGet("aKV2L1", k1, indices=[tx, ty], sizes=[KT])
        air.ChannelGet("aKV2L1", v1, indices=[tx, ty], sizes=[KT])
        _attn_blk(Q, K1, V1, gp, M, L, qb, blk * 2 + 1, wb)
    _attn_fin(gp, L)
    air.ChannelPut("aGp2L2", ob, indices=[ty], sizes=[OREC])


@triton.jit
def attn_prog(Q, KV, O, NM: tl.constexpr, NQ: tl.constexpr, NKB: tl.constexpr, S: tl.constexpr):
    """Launched on (NM, Z H): program (m, h) the q rows [32 NQ m, 32 NQ (m + 1))
    of head h. Q [program][NQ][QTP]: a core's bfp16 q tile (q_bfp's), then the
    program's parameters (16 int32); KV records [h][NKB][REC] (kv_rec_bfp);
    O [program][NQ][OREC] bytes: a core's tile bf16 [DH/8][4][8][8], then
    its ml."""
    air.backend(stack_size=8192)
    hz = tl.program_id(1)
    pl = tl.program_id(0) + NM * hz
    air.Channel("aQIn", size=[1])
    air.Channel("aQ2L1", size=[NQ])
    air.Channel("aKVIn", size=[1])
    air.Channel("aKV2L1", size=[1, 1], broadcast_shape=[1, NQ])
    air.Channel("aGp2L2", size=[NQ])
    air.Channel("aGpOut", size=[1])
    # DDR: the program's q records, the head's K / V records (KT-byte rows:
    # a buffer descriptor moves at most 16383 words in a dimension)
    air.ChannelPut("aQIn", Q, indices=[0], offsets=[pl * (NQ * QTP)], sizes=[NQ * QTP], strides=[1])
    air.ChannelPut("aKVIn", KV, indices=[0], offsets=[0, hz * (NKB * REC)], sizes=[2 * NKB, KT], strides=[KT, 1])
    # memtile: q to the cores, K and V broadcast
    ql2 = air.alloc([NQ * QTP], tl.int8, memory_space=air.L2, memtile_col=0)
    kl2 = air.alloc([KT], tl.int8, memory_space=air.L2, memtile_col=0)
    vl2 = air.alloc([KT], tl.int8, memory_space=air.L2, memtile_col=0)
    air.ChannelGet("aQIn", ql2, indices=[0], offsets=[0], sizes=[NQ * QTP])
    for i in tl.static_range(NQ):
        air.ChannelPut("aQ2L1", ql2, indices=[i], offsets=[i * QTP], sizes=[QTP])
    air.ChannelGet("aKVIn", kl2, indices=[0], offsets=[0], sizes=[KT])
    air.ChannelPut("aKV2L1", kl2, indices=[0, 0], offsets=[0], sizes=[KT])
    air.ChannelGet("aKVIn", vl2, indices=[0], offsets=[0], sizes=[KT])
    air.ChannelPut("aKV2L1", vl2, indices=[0, 0], offsets=[0], sizes=[KT])
    air.herd(attn_core_prog, (NKB,), (1, NQ), S, name="aattn", at=(0, 2))
    ol2 = air.alloc([NQ * OREC], tl.int8, memory_space=air.L2, memtile_col=0)
    for i in tl.static_range(NQ):
        air.ChannelGet("aGp2L2", ol2, indices=[i], offsets=[i * OREC], sizes=[OREC])
    air.ChannelPut("aGpOut", ol2, indices=[0], offsets=[0], sizes=[NQ * OREC])
    air.ChannelGet("aGpOut", O, indices=[0], offsets=[pl * (NQ * OREC)], sizes=[NQ * OREC], strides=[1])
'''


def module(dh):
    """The attention module (schedules/attention_kernel.py.txt) with head dim
    dh and SCALE 1 (q pre-scaled),
    its attn_core / attn replaced by the per-program ones."""
    if dh in _mods:
        return _mods[dh]
    src = open(schedule("attention_kernel.py.txt")).read()
    a = "DH, LK, NQT = tl.constexpr(64), tl.constexpr(32), tl.constexpr(4)"
    assert src.count(a) == 1
    src = src.replace(
        a, f"DH, LK, NQT = tl.constexpr({dh}), tl.constexpr(32), tl.constexpr(4)"
    )
    a = "SCALE = tl.constexpr(float(bfloat16(1.4426950408889634 / 8.0)))"
    assert src.count(a) == 1
    src = src.replace(
        a, "SCALE = tl.constexpr(1.0)  # (q pre-scaled by sm_scale log2(e) on the host)"
    )
    # the cores' exp2 is exact only at integers: 2^x as 2^n (exp2 of the
    # nearest integer) times 2^f by the slicer's polynomial (_sl_exp2_core's)
    assert src.count("tl.exp2(") == 2
    src = src.replace("tl.exp2(", "_attn_exp2(")
    src = src[: src.index("@triton.jit\ndef attn_core(")]
    src += "QTP = tl.constexpr(QT.value + 64)  # a core's q record: its q tile, the program's parameters\n"
    src += (
        "OREC = tl.constexpr(OT.value * 2 + MLB.value)  # a core's output record: its tile (bf16), its ml\n"
        + PROG
    )
    os.makedirs(GEN, exist_ok=True)
    path = os.path.join(GEN, f"attn_d{dh}.py")
    open(path, "w").write(src)
    spec = importlib.util.spec_from_file_location(f"attn_d{dh}", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    _mods[dh] = m
    return m


_devs = {}
STATS = {}


def _device(dh, NM, NQ, NKB, HZ):
    """The attention device for these shapes, built once (FusedDevice)."""
    from triton.backends.amd_triton_npu.npu_runner import Device

    tag = build_key()
    out = os.path.join(DEV_ROOT, f"a_d{dh}_m{NM}_q{NQ}_k{NKB}_h{HZ}_{tag}")
    if not os.path.exists(os.path.join(out, "dev.xclbin")):
        from triton.backends.amd_triton_npu.config import config_context
        from triton.backends.amd_triton_npu.driver_scope import driver_scope
        from triton.backends.amd_triton_npu.fused_device import FusedDevice
        from triton.backends.amd_triton_npu.superkernel_jit import read

        m = module(dh)
        os.makedirs(out, exist_ok=True)
        proj = os.path.join(out, "proj")
        u8 = lambda: torch.empty(1, dtype=torch.int8)  # noqa: E731
        kw = dict(
            Q=u8(),
            KV=u8(),
            O=u8(),
            NM=NM,
            NQ=NQ,
            NKB=NKB,
            S=ATTN_S,
            enable_fp_fusion=False,
        )
        g = (NM, HZ, 1)
        with driver_scope("npu"), config_context(compile_only=True):
            c = m.attn_prog.warmup(grid=g, **kw)
        ttir = c.asm["ttsharedir"]
        ttir = ttir.decode() if isinstance(ttir, bytes) else ttir
        sk = read(ttir, os.path.join(proj, "a"), c.metadata.enable_fp_fusion, g)[0]
        dev = FusedDevice("dev", proj)
        dev.add_air("a", sk.module_text(int(sk.backend["stack_size"])))
        with toolchain_env():
            dev.compile(
                runtime_loop_tiling_sizes=(), stack_size=8192, extra_args=AIRCC_ARGS
            )
        dev.save(out)
    with open(os.path.join(out, "dev.ops.json")) as f:
        nargs = json.load(f)["nargs"]
    return Device(
        os.path.join(out, "dev.xclbin"), nargs, os.path.join(out, "dev.txn.h")
    )


def attn_npu(q, k, v, sm_scale, causal, block_m):
    """Flash attention's forward on the NPU, a program a launch iteration: o
    fp16 [Z, H, N, D] and M f32 [Z, H, N] (m + log2 l, log2 units)."""
    import ml_dtypes
    from triton.backends.amd_triton_npu.npu_runner import sync_from, sync_to, view
    from .host_bfp import kv_rec_bfp, q_bfp

    Z, H, N, D = q.shape
    HZ, NQ, NM, NKB = Z * H, block_m // 32, N // block_m, N // 32
    if N % 64 or block_m % 32 or N % block_m or D not in (64, 128):
        raise ValueError(f"attention template: N {N}, BLOCK_M {block_m}, D {D}")
    m = module(D)
    QT, QTP, REC, OT, _, OREC = (
        m.QT.value,
        m.QTP.value,
        m.REC.value,
        m.OT.value,
        m.MLB.value,
        m.OREC.value,
    )
    key = (D, NM, NQ, NKB, HZ)
    if key not in _devs:
        dev = _device(*key)
        P = NM * HZ
        sz = [P * NQ * QTP, HZ * NKB * REC, P * NQ * OREC]
        bos = [dev.bo(n, i) for i, n in enumerate(sz)]
        _devs[key] = dict(dev=dev, bos=bos, run=None)
    Dv = _devs[key]
    bos = Dv["bos"]
    bf = (
        lambda t: t.contiguous().view(torch.int16).numpy().view(ml_dtypes.bfloat16)
    )  # noqa: E731
    qs = bf((q.reshape(HZ, N, D).float() * (sm_scale * LOG2E)).to(torch.bfloat16))
    # a core's record: its q tile (q_bfp's, per head its N / 32 tiles in
    # order: program (m, h) has head h's tiles NQ m ...), then the program's
    # parameters
    qt = np.empty(HZ * (N // 32) * QT, np.uint8)
    q_bfp(qs, 32, qt)
    rec = view(bos[0], np.uint8, (NM * HZ, NQ, QTP))
    rec[:, :, :QT] = qt.reshape(NM * HZ, NQ, QT)
    par = np.zeros((NM * HZ, 16), np.int32)
    # (full: a first q block past every key block, so all are kept)
    par[:, 0] = (np.arange(NM * HZ) % NM) * NQ if causal else NKB
    rec[:, :, QT:] = par.view(np.uint8)[:, None, :]
    kb, vb = bf(k.reshape(HZ, N, D).to(torch.bfloat16)), bf(
        v.reshape(HZ, N, D).to(torch.bfloat16)
    )
    kv = view(bos[1], np.uint8, (HZ, NKB * REC))
    for h in range(HZ):
        kv_rec_bfp(kb[h], vb[h], 0, N, D, 32, kv[h])
    for i in (0, 1):
        sync_to(bos[i])
    if Dv["run"] is None:
        Dv["run"] = opened(Dv["dev"]).launch("a", dict(enumerate(bos)), ())
    import time

    t0 = time.perf_counter()
    dispatch(Dv["dev"], Dv["run"])
    STATS["npu"] = time.perf_counter() - t0
    sync_from(bos[2])
    P = NM * HZ
    rec = view(bos[2], np.uint8, (P, NQ, OREC)).copy()
    o = torch.from_numpy(rec[:, :, : OT * 2].copy().view(np.int16)).view(torch.bfloat16)
    o = o.reshape(P, NQ, D // 8, 4, 8, 8).permute(0, 1, 3, 4, 2, 5).reshape(HZ, N, D)
    ml = rec[:, :, OT * 2 :]
    mx = (
        torch.from_numpy(ml[:, :, :64].view(np.int16).copy())
        .view(torch.bfloat16)
        .float()
        .reshape(HZ, N)
    )
    ls = torch.from_numpy(
        ml[:, :, m.ML_SUMS.value * 4 :].view(np.float32).copy()
    ).reshape(P, NQ, 32, 8)[..., 0]
    M = mx + torch.log2(ls.reshape(HZ, N))
    return o.reshape(Z, H, N, D).to(torch.float16), M.reshape(Z, H, N)
