# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""The GEMM template: a kernel whose programs accumulate `tl.dot` products
over K. Each Triton program is one `air.launch` iteration. Its herd is
(BN/64) x (BM/32) cores, each computing a 32 x 64 tile of C in f32 from bfp16
A tiles (32 x 128) and B packets (64 x 64), with the K loop in time; A tiles
are broadcast along a row of cores and B packets along a column, through the
memtiles. The host gathers each program's operand tiles (bounds, masks and
the program-to-block mapping stay on the host) and packs them per program."""

import json
import os

import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra import air
from triton.language.extra.air import bfp16

from .toolchain import (  # noqa: E402
    AIRCC_ARGS,
    build_key,
    cache_dir,
    dispatch,
    opened,
    schedule,
    toolchain_env,
)


@triton.jit
def _half(A, H: tl.constexpr):
    """K half H (64 columns) of A's tile, from its bfp16 buffer, exact in f32:
    what one bf16 weight packet multiplies."""
    return tl.load(
        A + tl.arange(0, 32)[:, None] * 128 + (H * 64 + tl.arange(0, 64))[None, :]
    )


@triton.jit
def _packet(B):
    """A bf16 weight packet in its buffer: B^T [64 N, 64 K] in bfp16 blocks,
    the K half of a 64 x 128 tile of mlir-air's packing, exact in f32."""
    return tl.load(B + tl.arange(0, 64)[:, None] * 128 + tl.arange(0, 64)[None, :])


@triton.jit
def _blocks(cb, x):
    # (kb mode only here: bf16 weights, one chunk. An f32 drain is x + 0.0, which no fold drops (-0.0 + 0.0 is +0.0): an
    # elementwise op the schedule vectorizes as the bf16 drains, not a copy
    # of one core buffer to another)
    """x [32 M, 64 N] stored at cb in 8x8 blocks [8 nb][4 mb][8][8], which the
    memtile's write spreads to rows."""
    cb4 = (
        tl.arange(0, 8)[:, None, None, None] * 256
        + tl.arange(0, 4)[None, :, None, None] * 64
        + tl.arange(0, 8)[None, None, :, None] * 8
        + tl.arange(0, 8)[None, None, None, :]
    )
    tl.store(cb + cb4, x.reshape(4, 8, 8, 8).permute(2, 0, 1, 3))


GEMM_S = schedule("gemm.mlir")
DEV_ROOT = cache_dir("dev", "gemm")
STATS = {}
_devs = {}


@triton.jit
def gemm_core_prog(KS: tl.constexpr, TM: tl.constexpr):
    """A core of a program's herd: its TM 32 x 64 C tiles in turn (rows
    past the herd's in time), each the program's K in chunks of 128 (an A
    tile, then a B packet a K half), out as f32."""
    col = air.herd_id(0)
    row = air.herd_id(1)
    a0 = air.alloc([4608], tl.int8, memory_space=air.L1)
    p0 = air.alloc([5120], tl.int8, memory_space=air.L1)
    p1 = air.alloc([5120], tl.int8, memory_space=air.L1)
    cb = air.alloc([2048], tl.float32, memory_space=air.L1)
    A0 = bfp16(a0, "air_tiles", tl.float32)
    B0 = bfp16(p0, "air_b_packets", tl.float32)
    B1 = bfp16(p1, "air_b_packets", tl.float32)
    for mt in range(TM):
        acc = tl.zeros((32, 64), tl.float32)
        for t in range(KS):
            air.ChannelGet("gA2L1", a0, indices=[col, row], sizes=[4608])
            air.ChannelGet("gB2L1", p0, indices=[col, row], sizes=[5120])
            acc = tl.dot(_half(A0, 0), tl.trans(_packet(B0)), acc)
            air.ChannelGet("gB2L1", p1, indices=[col, row], sizes=[5120])
            acc = tl.dot(_half(A0, 1), tl.trans(_packet(B1)), acc)
        _blocks(cb, acc + 0.0)
        air.ChannelPut("gC2L2", cb, indices=[col, row], sizes=[2048])


@triton.jit
def gemm_prog(
    A,
    W,
    C,
    MR: tl.constexpr,
    NC: tl.constexpr,
    KS: tl.constexpr,
    TM: tl.constexpr,
    G0: tl.constexpr,
    G1: tl.constexpr,
    S: tl.constexpr,
):
    """Launched on the kernel's grid: program l's C [TM MR 32, NC 64] f32 =
    its A row tiles (A bfp16 [program TM MR][KS][4608], a_tiles) times its B
    packets (W [program NC][KS][2][5120], b_packets); C [program][NC][TM MR 32][64].
    A herd of NC x MR cores (MR <= 4, the device's rows of cores), row tile
    mt MR + i of the program on row i in pass mt."""
    air.backend(stack_size=4096)
    l = tl.program_id(0) + G0 * (tl.program_id(1) + G1 * tl.program_id(2))
    air.Channel("gAIn", size=[MR])
    air.Channel("gBIn", size=[NC])
    air.Channel("gA2L1", size=[1, MR], broadcast_shape=[NC, MR])
    air.Channel("gB2L1", size=[NC, 1], broadcast_shape=[NC, MR])
    air.Channel("gC2L2", size=[NC, MR])
    air.Channel("gCOut", size=[NC])
    # DDR: the program's A row tiles and B packets (a tile / packet a row of
    # a 2-D transfer: a descriptor moves at most 16383 words in a dimension)
    for i in tl.static_range(MR):
        air.ChannelPut(
            "gAIn",
            A,
            indices=[i],
            offsets=[0, 0, (l * TM * MR + i) * (KS * 4608)],
            sizes=[TM, KS, 4608],
            strides=[MR * KS * 4608, 4608, 1],
        )
    for c in tl.static_range(NC):
        # (the column's packets once a pass)
        air.ChannelPut(
            "gBIn",
            W,
            indices=[c],
            offsets=[0, 0, (l * NC + c) * (KS * 2 * 5120)],
            sizes=[TM, KS * 2, 5120],
            strides=[0, 5120, 1],
        )
    # memtiles: B per column of cores (its column's), A per row (in the
    # columns past the herd's: a memtile takes 6 inbound flows, and a herd
    # column's has its B and its MR C tiles), two buffers a relay
    for i in tl.static_range(MR):
        ta0 = air.alloc([4608], tl.int8, memory_space=air.L2, memtile_col=NC + i)
        ta1 = air.alloc([4608], tl.int8, memory_space=air.L2, memtile_col=NC + i)
        air.ChannelGet("gAIn", ta0, indices=[i], offsets=[0], sizes=[4608])
        air.ChannelGet("gAIn", ta1, indices=[i], offsets=[0], sizes=[4608])
        air.ChannelPut("gA2L1", ta0, indices=[0, i], offsets=[0], sizes=[4608])
        air.ChannelPut("gA2L1", ta1, indices=[0, i], offsets=[0], sizes=[4608])
    for c in tl.static_range(NC):
        tb0 = air.alloc([5120], tl.int8, memory_space=air.L2, memtile_col=c)
        tb1 = air.alloc([5120], tl.int8, memory_space=air.L2, memtile_col=c)
        air.ChannelGet("gBIn", tb0, indices=[c], offsets=[0], sizes=[5120])
        air.ChannelGet("gBIn", tb1, indices=[c], offsets=[0], sizes=[5120])
        air.ChannelPut("gB2L1", tb0, indices=[c, 0], offsets=[0], sizes=[5120])
        air.ChannelPut("gB2L1", tb1, indices=[c, 0], offsets=[0], sizes=[5120])
    air.herd(gemm_core_prog, (KS, TM), (NC, MR), S, name="gemm", at=(0, 2))
    for c in tl.static_range(NC):
        tc = air.alloc([TM * MR * 2048], tl.float32, memory_space=air.L2, memtile_col=c)
        # a core's blocks [8 nb][4 mb][8][8] to its rows [32][64], pass by pass
        for mt in tl.static_range(TM):
            for rr in tl.static_range(MR):
                air.ChannelGet(
                    "gC2L2",
                    tc,
                    indices=[c, rr],
                    offsets=[0, (mt * MR + rr) * 4, 0, 0],
                    sizes=[8, 4, 8, 8],
                    strides=[8, 512, 64, 1],
                )
        air.ChannelPut("gCOut", tc, indices=[c], offsets=[0], sizes=[TM * MR * 2048])
        air.ChannelGet(
            "gCOut",
            C,
            indices=[c],
            offsets=[(l * NC + c) * (TM * MR * 2048)],
            sizes=[TM * MR * 2048],
            strides=[1],
        )


def _device(MR, NC, KS, TM, g):
    from triton.backends.amd_triton_npu.npu_runner import Device

    tag = build_key()
    out = os.path.join(
        DEV_ROOT, f"g_m{MR}_n{NC}_k{KS}_t{TM}_g{g[0]}x{g[1]}x{g[2]}_{tag}"
    )
    if not os.path.exists(os.path.join(out, "dev.xclbin")):
        from triton.backends.amd_triton_npu.config import config_context
        from triton.backends.amd_triton_npu.driver_scope import driver_scope
        from triton.backends.amd_triton_npu.fused_device import FusedDevice
        from triton.backends.amd_triton_npu.superkernel_jit import read

        os.makedirs(out, exist_ok=True)
        proj = os.path.join(out, "proj")
        u8 = lambda: torch.empty(1, dtype=torch.int8)  # noqa: E731
        kw = dict(
            A=u8(),
            W=u8(),
            C=torch.empty(1),
            MR=MR,
            NC=NC,
            KS=KS,
            TM=TM,
            G0=g[0],
            G1=g[1],
            S=GEMM_S,
        )
        with driver_scope("npu"), config_context(compile_only=True):
            c = gemm_prog.warmup(grid=g, **kw)
        ttir = c.asm["ttsharedir"]
        ttir = ttir.decode() if isinstance(ttir, bytes) else ttir
        sk = read(ttir, os.path.join(proj, "g"), c.metadata.enable_fp_fusion, g)[0]
        dev = FusedDevice("dev", proj)
        dev.add_air("g", sk.module_text(int(sk.backend["stack_size"])))
        with toolchain_env():
            dev.compile(
                runtime_loop_tiling_sizes=(), stack_size=4096, extra_args=AIRCC_ARGS
            )
        dev.save(out)
    with open(os.path.join(out, "dev.ops.json")) as f:
        nargs = json.load(f)["nargs"]
    return Device(
        os.path.join(out, "dev.xclbin"), nargs, os.path.join(out, "dev.txn.h")
    )


def _up(x, m):
    return -(-x // m) * m


def gemm_programs(Ta, Tb, g):
    """Per program l: C_l [BM, BN] f32 = sum_k Ta[l, k] @ Tb[l, k] on the NPU,
    a program a launch iteration of grid g. Ta [nprog, n, BM, BK], Tb [nprog,
    n, BK, BN] (the gathered tiles)."""
    import time
    from . import pack as pack217
    from triton.backends.amd_triton_npu.npu_runner import sync_from, sync_to, view

    t0 = time.perf_counter()
    if not (Ta.is_floating_point() and Tb.is_floating_point()):
        # (the template packs its operands as bfp16 blocks: exact for no
        # integer type)
        raise ValueError(
            f"GEMM template: {Ta.dtype} x {Tb.dtype} operands; the template is "
            "floating point"
        )
    P, n, BM, BK = Ta.shape
    BN = Tb.shape[3]
    K = n * BK
    Kp, BMp, BNp = _up(K, 128), _up(BM, 32), _up(BN, 64)
    MR, NC, KS = BMp // 32, BNp // 64, Kp // 128
    # (rows of cores: 4; row tiles past them in passes)
    TM = -(-MR // 4)
    if MR % TM or NC > 4:
        raise ValueError(f"GEMM template: a {BM} x {BN} block")
    MR //= TM
    if NC + MR > 8:
        raise ValueError(f"GEMM template: {NC} + {MR} memtiles")
    A = torch.zeros(P, BMp, Kp, dtype=torch.bfloat16)
    A[:, :BM, :K] = Ta.permute(0, 2, 1, 3).reshape(P, BM, K).to(torch.bfloat16)
    Bt = torch.zeros(P, BNp, Kp, dtype=torch.bfloat16)
    Bt[:, :BN, :K] = Tb.permute(0, 3, 1, 2).reshape(P, BN, K).to(torch.bfloat16)
    a_pk = pack217.a_tiles(A.reshape(P * BMp, Kp)).reshape(-1)
    w_pk = pack217.b_packets(Bt.reshape(P * BNp, Kp)).reshape(-1)
    t1 = time.perf_counter()
    key = (MR, NC, KS, TM, tuple(g))
    if key not in _devs:
        dev = _device(MR, NC, KS, TM, tuple(g))
        bos = [
            dev.bo(a_pk.nbytes, 0),
            dev.bo(w_pk.nbytes, 1),
            dev.bo(P * NC * TM * MR * 2048 * 4, 2),
        ]
        _devs[key] = dict(dev=dev, bos=bos, run=None)
    D = _devs[key]
    bos = D["bos"]
    view(bos[0], np.uint8, a_pk.shape)[:] = a_pk
    view(bos[1], np.uint8, w_pk.shape)[:] = w_pk
    sync_to(bos[0])
    sync_to(bos[1])
    if D["run"] is None:
        D["run"] = opened(D["dev"]).launch("g", dict(enumerate(bos)), ())
    t2 = time.perf_counter()
    dispatch(D["dev"], D["run"])
    sync_from(bos[2])
    t3 = time.perf_counter()
    C = torch.from_numpy(view(bos[2], np.float32, (P, NC, TM * MR * 32, 64)).copy())
    C = C.permute(0, 2, 1, 3).reshape(P, TM * MR * 32, NC * 64)[:, :BM, :BN]
    STATS.update(pack_s=t1 - t0, upload_s=t2 - t1, npu_s=t3 - t2)
    return C
