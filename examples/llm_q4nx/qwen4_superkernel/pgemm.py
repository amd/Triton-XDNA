# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The prefill's GEMMs for Qwen4, on the dataflow of `fp_superkernel.gemm`
(A broadcast along a row of cores and B along a column through the memtiles,
C gathered per column) at this model's two modes, on all 32 cores (8 x 4):

- `gemm`: three 128-row chunks against one pass over bfp16 weight packets (a
  Q8_0 matrix rounded on the host): 384 rows a dispatch. The streams bound a
  dense GEMM: per K step a column's weights (10 KB) and a row's A tiles (4.6
  KB a chunk) each through one channel, so more chunks a pass serve more
  rows per byte until A's channel is the slower. Four accumulators do not
  fit a core's memory beside the experts' dequant.
- `xgemm`: `fp_superkernel.gemm.xgemm`, NB expert blocks of 128 rows against
  int4 packets, the expert of each block a run-time index.

A core keeps one accumulator a chunk and reads A's tiles through two buffers
in turn."""

import triton
import triton.language as tl
from triton.language.extra import air
from triton.language.extra.air import bfp16

from fp_superkernel.gemm import XMAX, _blocks, _dq, _half, _packet, _tile

NC = tl.constexpr(8)  # the herd's columns


@triton.jit
def core(nr, kq, kb, d1, d3, z):
    """A core of both GEMMs: per round, kq trips of four int4 K steps on one
    chunk, or kb trips of two bf16 K steps on three chunks; then its C tile (d1 = 1), and
    with d3 the other two chunks', as bf16."""
    col = air.herd_id(0)
    row = air.herd_id(1)
    a0 = air.alloc([4608], tl.int8, memory_space=air.L1)
    a1 = air.alloc([4608], tl.int8, memory_space=air.L1)
    p0 = air.alloc([5120], tl.int8, memory_space=air.L1)
    p1 = air.alloc([5120], tl.int8, memory_space=air.L1)
    cb = air.alloc([2048], tl.bfloat16, memory_space=air.L1)
    A0 = bfp16(a0, "air_tiles", tl.float32)
    A1 = bfp16(a1, "air_tiles", tl.float32)
    P0 = p0.to(tl.pointer_type(tl.int16), bitcast=True)
    P1 = p1.to(tl.pointer_type(tl.int16), bitcast=True)
    B0 = bfp16(p0, "air_b_packets", tl.float32)
    B1 = bfp16(p1, "air_b_packets", tl.float32)
    for r in range(nr):
        acc = tl.zeros((32, 64), tl.float32)
        acc2 = tl.zeros((32, 64), tl.float32)
        acc3 = tl.zeros((32, 64), tl.float32)
        for t in range(kq):
            air.ChannelGet("gA2L1", a0, indices=[col, row], sizes=[4608])
            air.ChannelGet("gB2L1", p0, indices=[col, row], sizes=[5120])
            acc = tl.dot(_tile(A0), _dq(P0), acc)
            air.ChannelGet("gA2L1", a1, indices=[col, row], sizes=[4608])
            air.ChannelGet("gB2L1", p1, indices=[col, row], sizes=[5120])
            acc = tl.dot(_tile(A1), _dq(P1), acc)
            air.ChannelGet("gA2L1", a0, indices=[col, row], sizes=[4608])
            air.ChannelGet("gB2L1", p0, indices=[col, row], sizes=[5120])
            acc = tl.dot(_tile(A0), _dq(P0), acc)
            air.ChannelGet("gA2L1", a1, indices=[col, row], sizes=[4608])
            air.ChannelGet("gB2L1", p1, indices=[col, row], sizes=[5120])
            acc = tl.dot(_tile(A1), _dq(P1), acc)
        # (no trip, z = 0: a loop of its own for the third accumulator. A
        # loop takes one accumulator straight from the zero tensor; another
        # would start from a copy of it, which the schedule leaves unpacked)
        for t in range(z):
            acc3 = tl.dot(_half(A0, 0), tl.trans(_packet(B0)), acc3)
        for t in range(kb):
            # two K steps a trip: A's tiles through a0 and a1 in turn
            air.ChannelGet("gB2L1", p0, indices=[col, row], sizes=[5120])
            air.ChannelGet("gB2L1", p1, indices=[col, row], sizes=[5120])
            air.ChannelGet("gA2L1", a0, indices=[col, row], sizes=[4608])
            acc = tl.dot(_half(A0, 0), tl.trans(_packet(B0)), acc)
            acc = tl.dot(_half(A0, 1), tl.trans(_packet(B1)), acc)
            air.ChannelGet("gA2L1", a1, indices=[col, row], sizes=[4608])
            acc2 = tl.dot(_half(A1, 0), tl.trans(_packet(B0)), acc2)
            acc2 = tl.dot(_half(A1, 1), tl.trans(_packet(B1)), acc2)
            air.ChannelGet("gA2L1", a0, indices=[col, row], sizes=[4608])
            acc3 = tl.dot(_half(A0, 0), tl.trans(_packet(B0)), acc3)
            acc3 = tl.dot(_half(A0, 1), tl.trans(_packet(B1)), acc3)
            air.ChannelGet("gB2L1", p0, indices=[col, row], sizes=[5120])
            air.ChannelGet("gB2L1", p1, indices=[col, row], sizes=[5120])
            air.ChannelGet("gA2L1", a1, indices=[col, row], sizes=[4608])
            acc = tl.dot(_half(A1, 0), tl.trans(_packet(B0)), acc)
            acc = tl.dot(_half(A1, 1), tl.trans(_packet(B1)), acc)
            air.ChannelGet("gA2L1", a0, indices=[col, row], sizes=[4608])
            acc2 = tl.dot(_half(A0, 0), tl.trans(_packet(B0)), acc2)
            acc2 = tl.dot(_half(A0, 1), tl.trans(_packet(B1)), acc2)
            air.ChannelGet("gA2L1", a1, indices=[col, row], sizes=[4608])
            acc3 = tl.dot(_half(A1, 0), tl.trans(_packet(B0)), acc3)
            acc3 = tl.dot(_half(A1, 1), tl.trans(_packet(B1)), acc3)
        for t in range(d1):
            _blocks(cb, acc.to(tl.bfloat16))
            air.ChannelPut("gC2L2", cb, indices=[col, row], sizes=[2048])
        for t in range(d3):
            _blocks(cb, acc2.to(tl.bfloat16))
            air.ChannelPut("gC2L2", cb, indices=[col, row], sizes=[2048])
            _blocks(cb, acc3.to(tl.bfloat16))
            air.ChannelPut("gC2L2", cb, indices=[col, row], sizes=[2048])


@triton.jit(do_not_specialize=["nr", "kq", "kb", "d1", "d3", "z"])
def gemm(
    A, W, C, nr, kq, kb, d1, d3, z, R: tl.constexpr, KS: tl.constexpr, S: tl.constexpr
):
    """C (bf16 [8 columns][R rounds][3 chunks][128 rows][64], a column's tiles
    as they leave it: one transfer a column) = A (three chunks of 128 rows, K = KS 128, bfp16
    tiles [4 rows][KS][3 chunks][4608]) times the bfp16 packets W [8 columns]
    [R][KS 2][5120], a packet a K half. Run with (R, 0, KS / 2, 1, 1, 0)."""
    air.backend(stack_size=4096)
    air.Channel("gAIn", size=[4])
    air.Channel("gBIn", size=[NC])
    air.Channel("gA2L1", size=[1, 4], broadcast_shape=[NC, 4])
    air.Channel("gB2L1", size=[NC, 1], broadcast_shape=[NC, 4])
    air.Channel("gC2L2", size=[NC, 4])
    air.Channel("gCOut", size=[NC])
    for wave in range(1):
        for i in tl.static_range(4):
            air.ChannelPut(
                "gAIn",
                A,
                indices=[i],
                offsets=[0, i * KS * 3 * 4608],
                sizes=[R, KS * 3 * 4608],
                strides=[0, 1],
            )
        # (a column's packets of every round in one transfer)
        for c in tl.static_range(NC):
            air.ChannelPut(
                "gBIn",
                W,
                indices=[c],
                offsets=[c * R * KS * 2 * 5120],
                sizes=[R * KS * 2 * 5120],
            )
        for i in tl.static_range(4):
            ta0 = air.alloc([4608], tl.int8, memory_space=air.L2, memtile_col=i + 2)
            ta1 = air.alloc([4608], tl.int8, memory_space=air.L2, memtile_col=i + 2)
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
        air.herd(core, (nr, kq, kb, d1, d3, z), (NC, 4), S, name="gemm", at=(0, 2))
        for c in tl.static_range(NC):
            # a core's blocks [8 nb][4 mb][8][8] to its rows [32][64]; two
            # buffers in turn, so a round's tiles arrive while the last
            # round's leave
            tc0 = air.alloc([8192], tl.bfloat16, memory_space=air.L2, memtile_col=c)
            tc1 = air.alloc([8192], tl.bfloat16, memory_space=air.L2, memtile_col=c)
            for rr in tl.static_range(4):
                air.ChannelGet(
                    "gC2L2",
                    tc0,
                    indices=[c, rr],
                    offsets=[0, rr * 4, 0, 0],
                    sizes=[8, 4, 8, 8],
                    strides=[8, 512, 64, 1],
                )
            for rr in tl.static_range(4):
                air.ChannelGet(
                    "gC2L2",
                    tc1,
                    indices=[c, rr],
                    offsets=[0, rr * 4, 0, 0],
                    sizes=[8, 4, 8, 8],
                    strides=[8, 512, 64, 1],
                )
            air.ChannelPut("gCOut", tc0, indices=[c], offsets=[0], sizes=[8192])
            air.ChannelPut("gCOut", tc1, indices=[c], offsets=[0], sizes=[8192])
        for c in tl.static_range(NC):
            air.ChannelGet(
                "gCOut",
                C,
                indices=[c],
                offsets=[c, 0],
                sizes=[1, R * 3 * 128 * 64],
                strides=[R * 3 * 128 * 64, 1],
            )


@triton.jit(
    do_not_specialize=["nr", "kq", "kb", "d1", "d3", "z", "a0", "c0"]
    + [f"e{i}" for i in range(XMAX)]
)
def xgemm(
    A, W, C, nr, kq, kb, d1, d3, z, a0, c0,
    e0, e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12, e13, e14, e15,
    e16, e17, e18, e19, e20, e21, e22, e23, e24, e25, e26, e27, e28, e29, e30, e31,
    R: tl.constexpr, KS: tl.constexpr, S: tl.constexpr, NB: tl.constexpr,
    ES: tl.constexpr,
):  # fmt: skip
    """`fp_superkernel.gemm.xgemm` on this herd: block b is A's block a0 + b
    (bfp16 tiles [4][KS][4608]) times expert e_b's int4 packets (W's bytes
    from e_b ES, [8 columns][R][KS][5120] an expert), into C's block c0 + b (bf16
    [8 columns][R rounds][128 rows][64]: a column's tiles as they leave it,
    one transfer a column; a host transfer with strides is one of 128 bytes
    a row). Run with (NB R, KS / 4, 0, 1, 0, 0)."""
    air.backend(stack_size=4096)
    air.Channel("gAIn", size=[4])
    air.Channel("gBIn", size=[NC])
    air.Channel("gA2L1", size=[1, 4], broadcast_shape=[NC, 4])
    air.Channel("gB2L1", size=[NC, 1], broadcast_shape=[NC, 4])
    air.Channel("gC2L2", size=[NC, 4])
    air.Channel("gCOut", size=[NC])
    es = (e0, e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12, e13, e14, e15,
          e16, e17, e18, e19, e20, e21, e22, e23, e24, e25, e26, e27, e28, e29,
          e30, e31)  # fmt: skip
    for wave in range(1):
        for b in tl.static_range(NB):
            for i in tl.static_range(4):
                air.ChannelPut(
                    "gAIn",
                    A,
                    indices=[i],
                    offsets=[0, ((a0 + b) * 4 + i) * KS * 4608],
                    sizes=[R, KS * 4608],
                    strides=[0, 1],
                )
            for c in tl.static_range(NC):
                air.ChannelPut(
                    "gBIn",
                    W,
                    indices=[c],
                    offsets=[es[b] * ES + c * R * KS * 5120],
                    sizes=[R * KS * 5120],
                )
        for i in tl.static_range(4):
            ta0 = air.alloc([4608], tl.int8, memory_space=air.L2, memtile_col=i + 2)
            ta1 = air.alloc([4608], tl.int8, memory_space=air.L2, memtile_col=i + 2)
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
        air.herd(core, (nr, kq, kb, d1, d3, z), (NC, 4), S, name="gemm", at=(0, 2))
        for c in tl.static_range(NC):
            # a core's blocks [8 nb][4 mb][8][8] to its rows [32][64]; two
            # buffers in turn, so a round's tiles arrive while the last
            # round's leave
            tc0 = air.alloc([8192], tl.bfloat16, memory_space=air.L2, memtile_col=c)
            tc1 = air.alloc([8192], tl.bfloat16, memory_space=air.L2, memtile_col=c)
            for rr in tl.static_range(4):
                air.ChannelGet(
                    "gC2L2",
                    tc0,
                    indices=[c, rr],
                    offsets=[0, rr * 4, 0, 0],
                    sizes=[8, 4, 8, 8],
                    strides=[8, 512, 64, 1],
                )
            for rr in tl.static_range(4):
                air.ChannelGet(
                    "gC2L2",
                    tc1,
                    indices=[c, rr],
                    offsets=[0, rr * 4, 0, 0],
                    sizes=[8, 4, 8, 8],
                    strides=[8, 512, 64, 1],
                )
            air.ChannelPut("gCOut", tc0, indices=[c], offsets=[0], sizes=[8192])
            air.ChannelPut("gCOut", tc1, indices=[c], offsets=[0], sizes=[8192])
        for b in tl.static_range(NB):
            for c in tl.static_range(NC):
                air.ChannelGet(
                    "gCOut",
                    C,
                    indices=[c],
                    offsets=[c0 + b, c, 0],
                    sizes=[1, 1, R * 128 * 64],
                    strides=[128 * R * NC * 64, R * 128 * 64, 1],
                )
