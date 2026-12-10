# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Every GEMM of the prefill as one superkernel, on the dataflow of mlir-air's
fused prefill (`device.py` `_gemm`): channels gAIn/gBIn/gA2L1/gB2L1/gC2L2/
gCOut, a 6x4 herd at (1, 2), A broadcast along a row of cores and B along a
column through the memtiles, C gathered per column. The loop counts are
run-time values, so one compiled op serves each shape's modes.

The cores' compute is plain Triton: A's tile read from its bfp16 L1 buffer
(`air.bfp16`), an int4 packet dequantized in f32, `tl.dot`, the accumulator
stored as bf16 in 8x8 block order."""

import triton
import triton.language as tl
from ml_dtypes import bfloat16
from triton.language.extra import air
from triton.language.extra.air import bfp16


def _c(x):
    return float(bfloat16(x))


# the fused prefill's SiLU drain constants, as bf16
L2E_HI = tl.constexpr(_c(-1.4453125))
L2E_LO = tl.constexpr(_c(0.002617459))
SC0 = tl.constexpr(_c(1.434497))
SC1 = tl.constexpr(_c(-0.666678))
SC2 = tl.constexpr(_c(0.225742))


@triton.jit
def exp2_fit(t):
    """2^t for f32 t, as bf16, as the cores form it: aie2p's exp2 returns
    2^n (1 + f) for 2^(n + f), scaled here by the quadratic fit of
    2^f / (1 + f) in its mantissa 1 + f (the fused prefill's drains)."""
    bf = tl.bfloat16
    e = tl.exp2(t).to(bf)
    bits = e.to(tl.int16, bitcast=True)
    m = ((bits & 0x7F) | 0x3F80).to(tl.int16).to(bf, bitcast=True)
    m32 = m.to(tl.float32)
    c = tl.fma(m32, SC2, SC1).to(bf)
    c = tl.fma(c.to(tl.float32), m32, SC0).to(bf)
    return e * c


@triton.jit
def _silu(acc):
    # SiLU as the fused prefill's drain computes it: on bf16 values,
    # rounding where its bf16 vectors round
    bf = tl.bfloat16
    g = acc.to(bf)
    a_ = tl.abs(g)
    tv = tl.extra.cuda.libdevice.tanh((a_ * 0.5).to(tl.float32)).to(bf)
    sp = (tv + 1.0) * 0.5
    # products of bf16 values are exact in f32, so a fused multiply-add
    # rounds as a multiply and an add do
    a32 = a_.to(tl.float32)
    e = exp2_fit(tl.fma(a32, L2E_LO, a32 * L2E_HI))
    # (against a bf16 zero: the compare stays bf16, as the cores' vector
    # compares are)
    sig = tl.where(g < tl.zeros_like(g), e * sp, sp)
    return g * sig


# the fused prefill's GELU drain constants, as bf16
GC = tl.constexpr(_c(0.7978845608))
GBETA = tl.constexpr(_c(0.044715))


@triton.jit
def _gelu(acc):
    # GELU-tanh as the fused prefill's drain computes it: every product on
    # bf16 values, rounding to bf16, only the tanh's argument widened to f32.
    # Two selects that pass the value through (a NaN stays NaN) keep the
    # kernel's roundings: beta g^3 is rounded before the add (else the GEMM's
    # fp fusion, which its dequant needs, fuses the two), and the f32 of the
    # bf16 product C * poly is that product rounded (else it folds to the
    # unrounded product, which the cores' tanh then truncates)
    bf = tl.bfloat16
    g = acc.to(bf)
    g3 = g * g * g
    bg3 = tl.where(g3 != g3, g3, g3 * GBETA)
    poly = g + bg3
    inner = tl.where(poly != poly, poly, poly * GC)
    tv = tl.extra.cuda.libdevice.tanh(inner.to(tl.float32)).to(bf)
    return (g * 0.5) * (tv + 1.0)


@triton.jit
def _act(acc, ACT: tl.constexpr):
    if ACT == "gelu":
        return _gelu(acc)
    else:
        return _silu(acc)


@triton.jit
def _dq(P16):
    """B [128 K, 64 N] in f32 from one int4 packet (mlir-air's packing) in L1,
    read as i16 words, 32 a row: rows 0-63 the nibbles, 64-71 the scales,
    72-79 the mins. w = s (128 + q) + (m - 128 s)."""
    o32 = tl.arange(0, 32)
    q = tl.load(P16 + tl.arange(0, 64)[:, None] * 32 + o32[None, :])
    s = tl.load(P16 + 2048 + tl.arange(0, 8)[:, None] * 32 + o32[None, :])
    mn = tl.load(P16 + 2304 + tl.arange(0, 8)[:, None] * 32 + o32[None, :])
    # q words [nb, kb, nn, w], word w holding K 4 w .. 4 w + 3 of block
    # (nb, kb), column nn: nb = (nh, nbl), kb = (g, kbm, kbl)
    q = q.reshape(2, 4, 4, 2, 2, 8, 2, 1)
    sh = (tl.arange(0, 4) * 4).to(tl.int16).reshape(1, 1, 1, 1, 1, 1, 1, 4)
    nib = (q >> sh) & 0xF
    # scale and min [g, n], n = (nh, nbl, nn); bf16 bits
    s = s.reshape(4, 2, 4, 8).permute(1, 2, 0, 3)
    mn = mn.reshape(4, 2, 4, 8).permute(1, 2, 0, 3)
    s9 = (
        s[:, :, :, None, None, :, None, None]
        .to(tl.bfloat16, bitcast=True)
        .to(tl.float32)
    )
    m9 = (
        mn[:, :, :, None, None, :, None, None]
        .to(tl.bfloat16, bitcast=True)
        .to(tl.float32)
    )
    # 0x4300 | v is 128 + v
    x = (nib | 0x4300).to(tl.bfloat16, bitcast=True)
    b = x.to(tl.float32) * s9 + (m9 - 128.0 * s9)  # nh nbl g kbm kbl nn w i
    return b.permute(2, 3, 4, 6, 7, 0, 1, 5).reshape(128, 64)


@triton.jit
def _tile(A):
    """A's 32 x 128 tile, from its bfp16 buffer, exact in f32."""
    return tl.load(A + tl.arange(0, 32)[:, None] * 128 + tl.arange(0, 128)[None, :])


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
    """x [32 M, 64 N] stored at cb in 8x8 blocks [8 nb][4 mb][8][8], which the
    memtile's write spreads to rows."""
    cb4 = (
        tl.arange(0, 8)[:, None, None, None] * 256
        + tl.arange(0, 4)[None, :, None, None] * 64
        + tl.arange(0, 8)[None, None, :, None] * 8
        + tl.arange(0, 8)[None, None, None, :]
    )
    tl.store(cb + cb4, x.reshape(4, 8, 8, 8).permute(2, 0, 1, 3))


@triton.jit
def _gemm_core(nr, kq, kp, kb, kbp, actp, plain, actp2, plain2, ACT: tl.constexpr):
    """A core of every GEMM the device runs: per round, the K loop of the
    op's mode (the others run no trip: int4 kq or paired kp, bf16 weights kb
    or paired kbp), then its C tile (and the second chunk's when paired) out
    as bf16, through the activation ACT when actp or actp2."""
    col = air.herd_id(0)
    row = air.herd_id(1)
    a0 = air.alloc([4608], tl.int8, memory_space=air.L1)
    a1 = air.alloc([4608], tl.int8, memory_space=air.L1)
    a2 = air.alloc([4608], tl.int8, memory_space=air.L1)
    a3 = air.alloc([4608], tl.int8, memory_space=air.L1)
    p0 = air.alloc([5120], tl.int8, memory_space=air.L1)
    p1 = air.alloc([5120], tl.int8, memory_space=air.L1)
    cb = air.alloc([2048], tl.bfloat16, memory_space=air.L1)
    A0 = bfp16(a0, "air_tiles", tl.float32)
    A1 = bfp16(a1, "air_tiles", tl.float32)
    A2 = bfp16(a2, "air_tiles", tl.float32)
    A3 = bfp16(a3, "air_tiles", tl.float32)
    # the packet buffers: int4 packets read as words, bf16 ones as bfp16
    # blocks (a packet a K half)
    P0 = p0.to(tl.pointer_type(tl.int16), bitcast=True)
    P1 = p1.to(tl.pointer_type(tl.int16), bitcast=True)
    B0 = bfp16(p0, "air_b_packets", tl.float32)
    B1 = bfp16(p1, "air_b_packets", tl.float32)
    for r in range(nr):
        acc = tl.zeros((32, 64), tl.float32)
        acc2 = tl.zeros((32, 64), tl.float32)
        for t in range(kq):
            air.ChannelGet("gA2L1", a0, indices=[col, row], sizes=[4608])
            air.ChannelGet("gB2L1", p0, indices=[col, row], sizes=[5120])
            acc = tl.dot(_tile(A0), _dq(P0), acc)
            air.ChannelGet("gA2L1", a1, indices=[col, row], sizes=[4608])
            air.ChannelGet("gB2L1", p1, indices=[col, row], sizes=[5120])
            acc = tl.dot(_tile(A1), _dq(P1), acc)
            air.ChannelGet("gA2L1", a2, indices=[col, row], sizes=[4608])
            air.ChannelGet("gB2L1", p0, indices=[col, row], sizes=[5120])
            acc = tl.dot(_tile(A2), _dq(P0), acc)
            air.ChannelGet("gA2L1", a3, indices=[col, row], sizes=[4608])
            air.ChannelGet("gB2L1", p1, indices=[col, row], sizes=[5120])
            acc = tl.dot(_tile(A3), _dq(P1), acc)
        for t in range(kp):
            air.ChannelGet("gB2L1", p0, indices=[col, row], sizes=[5120])
            b = _dq(P0)
            air.ChannelGet("gA2L1", a0, indices=[col, row], sizes=[4608])
            acc = tl.dot(_tile(A0), b, acc)
            air.ChannelGet("gA2L1", a1, indices=[col, row], sizes=[4608])
            acc2 = tl.dot(_tile(A1), b, acc2)
            air.ChannelGet("gB2L1", p1, indices=[col, row], sizes=[5120])
            b = _dq(P1)
            air.ChannelGet("gA2L1", a2, indices=[col, row], sizes=[4608])
            acc = tl.dot(_tile(A2), b, acc)
            air.ChannelGet("gA2L1", a3, indices=[col, row], sizes=[4608])
            acc2 = tl.dot(_tile(A3), b, acc2)
        for t in range(kb):
            air.ChannelGet("gA2L1", a0, indices=[col, row], sizes=[4608])
            air.ChannelGet("gB2L1", p0, indices=[col, row], sizes=[5120])
            acc = tl.dot(_half(A0, 0), tl.trans(_packet(B0)), acc)
            air.ChannelGet("gB2L1", p1, indices=[col, row], sizes=[5120])
            acc = tl.dot(_half(A0, 1), tl.trans(_packet(B1)), acc)
            air.ChannelGet("gA2L1", a1, indices=[col, row], sizes=[4608])
            air.ChannelGet("gB2L1", p0, indices=[col, row], sizes=[5120])
            acc = tl.dot(_half(A1, 0), tl.trans(_packet(B0)), acc)
            air.ChannelGet("gB2L1", p1, indices=[col, row], sizes=[5120])
            acc = tl.dot(_half(A1, 1), tl.trans(_packet(B1)), acc)
            air.ChannelGet("gA2L1", a2, indices=[col, row], sizes=[4608])
            air.ChannelGet("gB2L1", p0, indices=[col, row], sizes=[5120])
            acc = tl.dot(_half(A2, 0), tl.trans(_packet(B0)), acc)
            air.ChannelGet("gB2L1", p1, indices=[col, row], sizes=[5120])
            acc = tl.dot(_half(A2, 1), tl.trans(_packet(B1)), acc)
            air.ChannelGet("gA2L1", a3, indices=[col, row], sizes=[4608])
            air.ChannelGet("gB2L1", p0, indices=[col, row], sizes=[5120])
            acc = tl.dot(_half(A3, 0), tl.trans(_packet(B0)), acc)
            air.ChannelGet("gB2L1", p1, indices=[col, row], sizes=[5120])
            acc = tl.dot(_half(A3, 1), tl.trans(_packet(B1)), acc)
        for t in range(kbp):
            air.ChannelGet("gA2L1", a0, indices=[col, row], sizes=[4608])
            air.ChannelGet("gA2L1", a1, indices=[col, row], sizes=[4608])
            air.ChannelGet("gB2L1", p0, indices=[col, row], sizes=[5120])
            acc = tl.dot(_half(A0, 0), tl.trans(_packet(B0)), acc)
            acc2 = tl.dot(_half(A1, 0), tl.trans(_packet(B0)), acc2)
            air.ChannelGet("gB2L1", p1, indices=[col, row], sizes=[5120])
            acc = tl.dot(_half(A0, 1), tl.trans(_packet(B1)), acc)
            acc2 = tl.dot(_half(A1, 1), tl.trans(_packet(B1)), acc2)
            air.ChannelGet("gA2L1", a2, indices=[col, row], sizes=[4608])
            air.ChannelGet("gA2L1", a3, indices=[col, row], sizes=[4608])
            air.ChannelGet("gB2L1", p0, indices=[col, row], sizes=[5120])
            acc = tl.dot(_half(A2, 0), tl.trans(_packet(B0)), acc)
            acc2 = tl.dot(_half(A3, 0), tl.trans(_packet(B0)), acc2)
            air.ChannelGet("gB2L1", p1, indices=[col, row], sizes=[5120])
            acc = tl.dot(_half(A2, 1), tl.trans(_packet(B1)), acc)
            acc2 = tl.dot(_half(A3, 1), tl.trans(_packet(B1)), acc2)
        for t in range(actp):
            _blocks(cb, _act(acc, ACT))
            air.ChannelPut("gC2L2", cb, indices=[col, row], sizes=[2048])
        for t in range(plain):
            _blocks(cb, acc.to(tl.bfloat16))
            air.ChannelPut("gC2L2", cb, indices=[col, row], sizes=[2048])
        for t in range(actp2):
            _blocks(cb, _act(acc2, ACT))
            air.ChannelPut("gC2L2", cb, indices=[col, row], sizes=[2048])
        for t in range(plain2):
            _blocks(cb, acc2.to(tl.bfloat16))
            air.ChannelPut("gC2L2", cb, indices=[col, row], sizes=[2048])


@triton.jit
def gemm_core(nr, kq, kp, kb, kbp, actp, plain, actp2, plain2):
    _gemm_core(nr, kq, kp, kb, kbp, actp, plain, actp2, plain2, "silu")


@triton.jit
def gemm_core_gelu(nr, kq, kp, kb, kbp, actp, plain, actp2, plain2):
    _gemm_core(nr, kq, kp, kb, kbp, actp, plain, actp2, plain2, "gelu")


@triton.jit
def _gemm_herd(nr, kq, kp, kb, kbp, actp, plain, actp2, plain2, S: tl.constexpr, ACT: tl.constexpr):  # fmt: skip
    """The GEMM's 6 x 4 herd of cores, whose drain applies ACT ("silu" or
    "gelu") where its rounds ask for the activation."""
    if ACT == "gelu":
        air.herd(gemm_core_gelu, (nr, kq, kp, kb, kbp, actp, plain, actp2, plain2),
                 (6, 4), S, name="gemm", at=(1, 2))  # fmt: skip
    else:
        air.herd(gemm_core, (nr, kq, kp, kb, kbp, actp, plain, actp2, plain2),
                 (6, 4), S, name="gemm", at=(1, 2))  # fmt: skip


@triton.jit(
    do_not_specialize=[
        "nr",
        "kq",
        "kp",
        "kb",
        "kbp",
        "actp",
        "plain",
        "actp2",
        "plain2",
    ]
)
def gemm(
    A,
    W,
    C,
    nr,
    kq,
    kp,
    kb,
    kbp,
    actp,
    plain,
    actp2,
    plain2,
    R: tl.constexpr,
    KS: tl.constexpr,
    S: tl.constexpr,
    P: tl.constexpr = 1,
    WQ: tl.constexpr = 1,
    ACT: tl.constexpr = "silu",
):
    """C [P 128, R 384] bf16 = A [P 128, KS 128] (bfp16 tiles [4][KS][P][4608])
    times the packets W [R 6][KS][5120] (int4, WQ = 1) or [R 6][KS 2][5120]
    (bf16 weights as bfp16, a packet per K half, WQ = 0), for P chunks of 128
    rows (P = 2: two chunks against one pass over the weights). ACT ("silu"
    or "gelu") is the activation of the drains that apply one."""
    air.backend(stack_size=4096)
    air.Channel("gAIn", size=[4])
    air.Channel("gBIn", size=[6])
    air.Channel("gA2L1", size=[1, 4], broadcast_shape=[6, 4])
    air.Channel("gB2L1", size=[6, 1], broadcast_shape=[6, 4])
    air.Channel("gC2L2", size=[6, 4])
    air.Channel("gCOut", size=[6])
    for wave in range(1):
        # host: a row of A's tiles each round, a column's packets each round
        for i in tl.static_range(4):
            air.ChannelPut(
                "gAIn",
                A,
                indices=[i],
                offsets=[0, i * KS * P * 4608],
                sizes=[R, KS * P * 4608],
                strides=[0, 1],
            )
        for rd in range(R):
            for c in tl.static_range(6):
                air.ChannelPut(
                    "gBIn",
                    W,
                    indices=[c],
                    offsets=[(rd * 6 + c) * KS * (2 - WQ) * 5120],
                    sizes=[KS * (2 - WQ) * 5120],
                )
        # memtiles: A per row, B per column, C per column (two buffers a
        # relay, taken in turn: one fills while the other goes on to the
        # cores)
        for i in tl.static_range(4):
            ta0 = air.alloc([4608], tl.int8, memory_space=air.L2, memtile_col=i + 1)
            ta1 = air.alloc([4608], tl.int8, memory_space=air.L2, memtile_col=i + 1)
            air.ChannelGet("gAIn", ta0, indices=[i], offsets=[0], sizes=[4608])
            air.ChannelGet("gAIn", ta1, indices=[i], offsets=[0], sizes=[4608])
            air.ChannelPut("gA2L1", ta0, indices=[0, i], offsets=[0], sizes=[4608])
            air.ChannelPut("gA2L1", ta1, indices=[0, i], offsets=[0], sizes=[4608])
        for c in tl.static_range(6):
            tb0 = air.alloc([5120], tl.int8, memory_space=air.L2, memtile_col=c + 1)
            tb1 = air.alloc([5120], tl.int8, memory_space=air.L2, memtile_col=c + 1)
            air.ChannelGet("gBIn", tb0, indices=[c], offsets=[0], sizes=[5120])
            air.ChannelGet("gBIn", tb1, indices=[c], offsets=[0], sizes=[5120])
            air.ChannelPut("gB2L1", tb0, indices=[c, 0], offsets=[0], sizes=[5120])
            air.ChannelPut("gB2L1", tb1, indices=[c, 0], offsets=[0], sizes=[5120])
        _gemm_herd(nr, kq, kp, kb, kbp, actp, plain, actp2, plain2, S, ACT)
        for c in tl.static_range(6):
            tc = air.alloc([8192], tl.bfloat16, memory_space=air.L2, memtile_col=c + 1)
            # a core's blocks [8 nb][4 mb][8][8] to its rows [32][64]
            for rr in tl.static_range(4):
                air.ChannelGet(
                    "gC2L2",
                    tc,
                    indices=[c, rr],
                    offsets=[0, rr * 4, 0, 0],
                    sizes=[8, 4, 8, 8],
                    strides=[8, 512, 64, 1],
                )
            air.ChannelPut("gCOut", tc, indices=[c], offsets=[0], sizes=[8192])
        for c in tl.static_range(6):
            air.ChannelGet(
                "gCOut",
                C,
                indices=[c],
                offsets=[0, 0, 0, c * 64],
                sizes=[R, P, 128, 64],
                strides=[384, 128 * R * 384, R * 384, 1],
            )


#: the expert blocks an xgemm dispatch takes at most (one run-time expert
#: index each)
XMAX = 32


@triton.jit(
    do_not_specialize=[
        "nr",
        "kq",
        "kp",
        "kb",
        "kbp",
        "actp",
        "plain",
        "actp2",
        "plain2",
        "a0",
        "c0",
    ]
    + [f"e{i}" for i in range(XMAX)]
)
def xgemm(
    A,
    W,
    C,
    nr,
    kq,
    kp,
    kb,
    kbp,
    actp,
    plain,
    actp2,
    plain2,
    a0,
    c0,
    e0,
    e1,
    e2,
    e3,
    e4,
    e5,
    e6,
    e7,
    e8,
    e9,
    e10,
    e11,
    e12,
    e13,
    e14,
    e15,
    e16,
    e17,
    e18,
    e19,
    e20,
    e21,
    e22,
    e23,
    e24,
    e25,
    e26,
    e27,
    e28,
    e29,
    e30,
    e31,
    R: tl.constexpr,
    KS: tl.constexpr,
    S: tl.constexpr,
    NB: tl.constexpr,
    ES: tl.constexpr,
    ACT: tl.constexpr = "silu",
):
    """The GEMM on NB expert blocks of 128 rows (mlir-air's fused prefill "x"
    op, a block a chunk): block b is A's block a0 + b (bfp16 tiles
    [4][KS][4608] a block) times expert e_b's packets, W's bytes from
    e_b ES (int4 packets [R 6][KS][5120] an expert), into C's block c0 + b
    ([128, R 384] bf16 a block). nr is NB R: the cores run the blocks'
    rounds one after another, as gemm's."""
    air.backend(stack_size=4096)
    air.Channel("gAIn", size=[4])
    air.Channel("gBIn", size=[6])
    air.Channel("gA2L1", size=[1, 4], broadcast_shape=[6, 4])
    air.Channel("gB2L1", size=[6, 1], broadcast_shape=[6, 4])
    air.Channel("gC2L2", size=[6, 4])
    air.Channel("gCOut", size=[6])
    es = (e0, e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12, e13, e14, e15,
          e16, e17, e18, e19, e20, e21, e22, e23, e24, e25, e26, e27, e28, e29,
          e30, e31)  # fmt: skip
    for wave in range(1):
        # host: each block's A tiles a row each round, its expert's packets
        # a column each round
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
            for rd in range(R):
                for c in tl.static_range(6):
                    air.ChannelPut(
                        "gBIn",
                        W,
                        indices=[c],
                        offsets=[es[b] * ES + (rd * 6 + c) * KS * 5120],
                        sizes=[KS * 5120],
                    )
        for i in tl.static_range(4):
            ta0 = air.alloc([4608], tl.int8, memory_space=air.L2, memtile_col=i + 1)
            ta1 = air.alloc([4608], tl.int8, memory_space=air.L2, memtile_col=i + 1)
            air.ChannelGet("gAIn", ta0, indices=[i], offsets=[0], sizes=[4608])
            air.ChannelGet("gAIn", ta1, indices=[i], offsets=[0], sizes=[4608])
            air.ChannelPut("gA2L1", ta0, indices=[0, i], offsets=[0], sizes=[4608])
            air.ChannelPut("gA2L1", ta1, indices=[0, i], offsets=[0], sizes=[4608])
        for c in tl.static_range(6):
            tb0 = air.alloc([5120], tl.int8, memory_space=air.L2, memtile_col=c + 1)
            tb1 = air.alloc([5120], tl.int8, memory_space=air.L2, memtile_col=c + 1)
            air.ChannelGet("gBIn", tb0, indices=[c], offsets=[0], sizes=[5120])
            air.ChannelGet("gBIn", tb1, indices=[c], offsets=[0], sizes=[5120])
            air.ChannelPut("gB2L1", tb0, indices=[c, 0], offsets=[0], sizes=[5120])
            air.ChannelPut("gB2L1", tb1, indices=[c, 0], offsets=[0], sizes=[5120])
        _gemm_herd(nr, kq, kp, kb, kbp, actp, plain, actp2, plain2, S, ACT)
        for c in tl.static_range(6):
            tc = air.alloc([8192], tl.bfloat16, memory_space=air.L2, memtile_col=c + 1)
            for rr in tl.static_range(4):
                air.ChannelGet(
                    "gC2L2",
                    tc,
                    indices=[c, rr],
                    offsets=[0, rr * 4, 0, 0],
                    sizes=[8, 4, 8, 8],
                    strides=[8, 512, 64, 1],
                )
            air.ChannelPut("gCOut", tc, indices=[c], offsets=[0], sizes=[8192])
        for b in tl.static_range(NB):
            for c in tl.static_range(6):
                air.ChannelGet(
                    "gCOut",
                    C,
                    indices=[c],
                    offsets=[c0 + b, 0, 0, c * 64],
                    sizes=[1, R, 128, 64],
                    strides=[128 * R * 384, 384, R * 384, 1],
                )
