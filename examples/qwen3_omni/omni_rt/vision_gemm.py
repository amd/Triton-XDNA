"""The vision encoder's GEMMs on the NPU: one Triton superkernel for all four
linears of a ViT block (qkv, attention output, fc1, fc2), and the host-side
packing of their operands.

The superkernel runs a herd of 8 x 4 cores. A pass computes a 512 x 512 block
of C: core (c, r) owns rows c 64 .. +64 and columns r 128 .. +128, as four
[32, 64] accumulators. Per K step of 64, A is one "air_tiles" bfp16 tile and W
two "air_b_packets" packets. A run-time flag picks the output:

  FL 0: C as bf16 tiles (qkv, the attention output, the fc2 chunks)
  FL 1: bias + GELU, stored as bfp16 "air_tiles" in the layout the next GEMM
        reads as A (fc1, whose output fc2 reads in place)

fc2 (K = 4304) runs as 4 chunks of K = 1152 that read fc1's output at an
offset; their partial sums are added on the iGPU. Every op has the same core
program and segment, so `NpuVision` builds them as ops of one device, and the
shape lives only in each op's runtime sequence (constexprs PM, PN, A_LD, A_K0).

Layouts (bytes):
  A  [PM][8 c][A_LD k][4608]: K step k of column c, rows pm 512 + c 64 .. +64,
     as one [32, 128] "air_tiles" tile T, T[i, h 64 + kk] = A[.. + h 32 + i, k 64 + kk]
  W  [PN][4 r][NK k][9344]: per K step two 4608-byte packets, then 128 bytes of
     bias (even steps: columns 0..63 of the core's 128, odd: 64..127)
  C  [PN][PM][8 c][4 r][4 u][4608]: unit u (c00, c01, c10, c11) a bf16 [32, 64]
     tile as [8 nb][4 mb][8][8], then 512 unused bytes
  Q  [PM][8 c][N / 64 + 2][4608]: fc1's output in A's layout, 2 spare K steps
"""

import struct

import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra import air
from triton.language.extra.air import bfp16

# logical [K, N] of each GEMM; fc2 is run as 4 chunks of K = 1152
SHAPES = {
    "qkv": (1152, 3456),
    "o": (1152, 1152),
    "fc1": (1152, 4304),
    "fc2": (1152, 1152),
}
TK = 64  # K step
K0 = 0.7978845608028654  # sqrt(2 / pi)


@triton.jit
def _kstep(A, B0, B1, c00, c01, c10, c11):
    """One K step: A's two K halves (row halves h) against W^T's two packets
    (column halves j). The two dots of a packet are adjacent, so that its loads
    are CSE'd into one decode."""
    r32 = tl.arange(0, 32)
    r64 = tl.arange(0, 64)
    c00 = tl.dot(
        tl.load(A + r32[:, None] * 128 + r64[None, :]),
        tl.trans(tl.load(B0 + r64[:, None] * 128 + r64[None, :])),
        c00,
    )
    c10 = tl.dot(
        tl.load(A + r32[:, None] * 128 + (64 + r64)[None, :]),
        tl.trans(tl.load(B0 + r64[:, None] * 128 + r64[None, :])),
        c10,
    )
    c01 = tl.dot(
        tl.load(A + r32[:, None] * 128 + r64[None, :]),
        tl.trans(tl.load(B1 + r64[:, None] * 128 + r64[None, :])),
        c01,
    )
    c11 = tl.dot(
        tl.load(A + r32[:, None] * 128 + (64 + r64)[None, :]),
        tl.trans(tl.load(B1 + r64[:, None] * 128 + r64[None, :])),
        c11,
    )
    return c00, c01, c10, c11


def _b(c):
    """c rounded to bf16 (round to nearest even), as a Python float."""
    b = struct.unpack("<I", struct.pack("<f", c))[0]
    b = (b + 0x7FFF + ((b >> 16) & 1)) >> 16 << 16
    return struct.unpack("<f", struct.pack("<I", b))[0]


# GELU constants, exact in bf16: a product with one is a single bf16 x bf16 MAC
C0 = tl.constexpr(_b(-2.0 * 1.4426950408889634 * K0))
C1 = tl.constexpr(_b(-2.0 * 1.4426950408889634 * K0 * 0.044715))
P0 = tl.constexpr(_b(0.240227))
P1 = tl.constexpr(_b(0.0555041))
P2 = tl.constexpr(_b(0.693147))
R0 = tl.constexpr(_b(-0.80406353))
R1 = tl.constexpr(_b(0.32740728))
R2 = tl.constexpr(_b(0.98604342))


@triton.jit
def _bf(x):
    return x.to(tl.bfloat16)


@triton.jit
def _f(x):
    return x.to(tl.float32)


@triton.jit
def _gelu(xa, mone, z):
    """GELU (tanh form) of f32 `xa` from bf16 x bf16 -> f32 steps, accurate to
    about bf16 (the cores' native exp2 and tanh are not): x = xh + xl (bf16
    parts), u = sigma(-2|t|) with t = x (K0 + K1 x^2); 2^w by adding 192 and
    taking the bits, 2^f by a cubic, 1 / (1 + v) by a quadratic and one Newton
    step; GELU = x - x u for x >= 0, x u otherwise.

    `mone` is a run-time bf16 -1 and `z` a run-time int16 0: without them the
    compiler folds extf(truncf(x)) back to x, and x - f32(bf16(x)) to 0."""
    xh = _bf(xa)
    xhr = (xh.to(tl.int16, bitcast=True) + z).to(tl.bfloat16, bitcast=True)
    xl = _bf(xa - _f(xhr))
    # |x| clamped at 5.5 on the bits (positive bf16 bits are monotonic); the
    # mask takes a run-time 0, since a constant sign-bit clear becomes an fabs
    # that is scalarized lane by lane
    xb = xh.to(tl.int16, bitcast=True)
    ax = tl.minimum(xb & (0x7FFF + z), tl.full(xh.shape, 0x40B0, tl.int16)).to(
        tl.bfloat16, bitcast=True
    )
    q = _bf(C0 + _f(_bf(_f(ax) * _f(ax))) * C1)
    macc = _f(ax) * _f(q) + 192.0
    m = _bf(macc)
    mr = (m.to(tl.int16, bitcast=True) + z).to(tl.bfloat16, bitcast=True)
    f = _bf(macc - _f(mr))
    p = _bf(P0 + _f(f) * P1)
    p = _bf(P2 + _f(p) * _f(f))
    p = _bf(1.0 + _f(p) * _f(f))
    mi = m.to(tl.int16, bitcast=True)
    # (127 + n) << 7, the bf16 bits of 2^n, as a 64-lane int16 multiply (a
    # 64-lane int16 shift does not legalize)
    eb = (mi - tl.full(xh.shape, 17089, tl.int16)) * tl.full(xh.shape, 128, tl.int16)
    v = _bf(_f(p) * _f(eb.to(tl.bfloat16, bitcast=True)))  # e^{-2|t|}
    d = _bf(_f(v) + 1.0)
    r1 = _bf(R0 + _f(v) * R1)
    rr = _bf(R2 + _f(r1) * _f(v))
    e = _bf(1.0 - _f(d) * _f(rr))
    rr = _bf(_f(rr) + _f(rr) * _f(e))
    u = _bf(_f(v) * _f(rr))
    xu = _f(xh) * _f(u) + _f(xl) * _f(u)
    neg = xb < tl.zeros(xh.shape, tl.int16)  # the sign bit
    return tl.where(neg, _bf(xu), _bf(xa - xu))


@triton.jit
def core(npass, nk2, ONE, FL):
    """A core's program: `npass` passes of `nk2` pairs of K steps; A and W
    arrive on channels cA / cW, the output leaves on cO in 4608-byte units."""
    col = air.herd_id(0)
    row = air.herd_id(1)
    a0 = air.alloc([4608], tl.int8, memory_space=air.L1)
    a1 = air.alloc([4608], tl.int8, memory_space=air.L1)
    p0 = air.alloc([5120], tl.int8, memory_space=air.L1)
    p1 = air.alloc([5120], tl.int8, memory_space=air.L1)
    q0 = air.alloc([5120], tl.int8, memory_space=air.L1)
    q1 = air.alloc([5120], tl.int8, memory_space=air.L1)
    ob = air.alloc([4608], tl.int8, memory_space=air.L1)  # the output unit (both modes)
    QB = bfp16(
        ob, "air_tiles", tl.bfloat16
    )  # FL 1: one fc2 A tile, stored as bfp16 blocks
    # FL 0: a [32, 64] bf16 tile's bits in ob's first 4096 bytes; the backend
    # leaves an integer view of a bfp16 buffer alone
    ob16 = ob.to(tl.pointer_type(tl.int16), bitcast=True)
    bb8 = air.alloc(
        [256], tl.int8, memory_space=air.L1
    )  # this core's 128 biases, as bytes
    bb = bb8.to(tl.pointer_type(tl.bfloat16), bitcast=True)
    A0 = bfp16(a0, "air_tiles", tl.float32)
    A1 = bfp16(a1, "air_tiles", tl.float32)
    P0 = bfp16(p0, "air_b_packets", tl.float32)
    P1 = bfp16(p1, "air_b_packets", tl.float32)
    Q0 = bfp16(q0, "air_b_packets", tl.float32)
    Q1 = bfp16(q1, "air_b_packets", tl.float32)
    # an accumulator [32, 64] as its 8x8 blocks [8 nb][4 mb][8][8]
    cb4 = (
        tl.arange(0, 8)[:, None, None, None] * 256
        + tl.arange(0, 4)[None, :, None, None] * 64
        + tl.arange(0, 8)[None, None, :, None] * 8
        + tl.arange(0, 8)[None, None, None, :]
    )
    for p in range(npass):
        c00 = tl.zeros((32, 64), tl.float32)
        c01 = tl.zeros((32, 64), tl.float32)
        c10 = tl.zeros((32, 64), tl.float32)
        c11 = tl.zeros((32, 64), tl.float32)
        for t in range(nk2):
            air.ChannelGet("cA", a0, indices=[col, row], sizes=[4608])
            air.ChannelGet("cW", p0, indices=[col, row], sizes=[4608])
            air.ChannelGet("cW", p1, indices=[col, row], sizes=[4736])
            tl.store(
                bb8 + tl.arange(0, 128), tl.load(p1 + 4608 + tl.arange(0, 128))
            )  # biases 0..63
            c00, c01, c10, c11 = _kstep(A0, P0, P1, c00, c01, c10, c11)
            air.ChannelGet("cA", a1, indices=[col, row], sizes=[4608])
            air.ChannelGet("cW", q0, indices=[col, row], sizes=[4608])
            air.ChannelGet("cW", q1, indices=[col, row], sizes=[4736])
            tl.store(
                bb8 + 128 + tl.arange(0, 128), tl.load(q1 + 4608 + tl.arange(0, 128))
            )  # 64..127
            c00, c01, c10, c11 = _kstep(A1, Q0, Q1, c00, c01, c10, c11)
        if FL == 0:
            tl.store(
                ob16 + cb4,
                c00.to(tl.bfloat16)
                .reshape(4, 8, 8, 8)
                .permute(2, 0, 1, 3)
                .to(tl.int16, bitcast=True),
            )
            air.ChannelPut("cO", ob, indices=[col, row], sizes=[4608])
            tl.store(
                ob16 + cb4,
                c01.to(tl.bfloat16)
                .reshape(4, 8, 8, 8)
                .permute(2, 0, 1, 3)
                .to(tl.int16, bitcast=True),
            )
            air.ChannelPut("cO", ob, indices=[col, row], sizes=[4608])
            tl.store(
                ob16 + cb4,
                c10.to(tl.bfloat16)
                .reshape(4, 8, 8, 8)
                .permute(2, 0, 1, 3)
                .to(tl.int16, bitcast=True),
            )
            air.ChannelPut("cO", ob, indices=[col, row], sizes=[4608])
            tl.store(
                ob16 + cb4,
                c11.to(tl.bfloat16)
                .reshape(4, 8, 8, 8)
                .permute(2, 0, 1, 3)
                .to(tl.int16, bitcast=True),
            )
            air.ChannelPut("cO", ob, indices=[col, row], sizes=[4608])
        else:
            mone = (-ONE).to(tl.bfloat16)  # run-time -1 and 0 for _gelu
            z = (ONE - 1).to(tl.int16)
            b0 = tl.load(bb + tl.arange(0, 64)).to(tl.float32).reshape(1, 1, 8, 8)
            b1 = tl.load(bb + 64 + tl.arange(0, 64)).to(tl.float32).reshape(1, 1, 8, 8)
            r32 = tl.arange(0, 32)[:, None]
            c64 = tl.arange(0, 64)[None, :]
            # the fc2 A tile for K step 2 r: T[i, h 64 + kk] = out[h 32 + i, kk]; then K step 2 r + 1
            tl.store(
                QB + r32 * 128 + c64,
                _gelu(c00.reshape(4, 8, 8, 8) + b0, mone, z)
                .reshape(32, 64)
                .to(tl.bfloat16),
            )
            tl.store(
                QB + r32 * 128 + 64 + c64,
                _gelu(c10.reshape(4, 8, 8, 8) + b0, mone, z)
                .reshape(32, 64)
                .to(tl.bfloat16),
            )
            air.ChannelPut("cO", ob, indices=[col, row], sizes=[4608])
            tl.store(
                QB + r32 * 128 + c64,
                _gelu(c01.reshape(4, 8, 8, 8) + b1, mone, z)
                .reshape(32, 64)
                .to(tl.bfloat16),
            )
            tl.store(
                QB + r32 * 128 + 64 + c64,
                _gelu(c11.reshape(4, 8, 8, 8) + b1, mone, z)
                .reshape(32, 64)
                .to(tl.bfloat16),
            )
            air.ChannelPut("cO", ob, indices=[col, row], sizes=[4608])
            # both modes put 4 units a pass, so that the segment is the same
            air.ChannelPut("cO", ob, indices=[col, row], sizes=[4608])
            air.ChannelPut("cO", ob, indices=[col, row], sizes=[4608])


@triton.jit(do_not_specialize=["npass", "nk2", "ONE", "FL"])
def vision_gemm(
    A,
    W,
    C,
    Q,
    npass,
    nk2,
    ONE,
    FL,
    PM: tl.constexpr,
    PN: tl.constexpr,
    NKC: tl.constexpr,
    STK: tl.constexpr,
    OUT: tl.constexpr,
    A_LD: tl.constexpr,
    A_K0: tl.constexpr,
    QLD: tl.constexpr,
    S: tl.constexpr,
):
    """PM x PN passes, pn outer. A row of A has A_LD K steps, NKC of them used
    from A_K0. OUT 0 writes C, OUT 1 writes Q (QLD K steps a row). The segment
    holds no shape: its loops have fixed trip counts, so every op of the
    device shares it, and the transfers of A run in a loop of 2 so that their
    L2 buffers are ping-ponged."""
    air.backend(stack_size=STK, channel_multiplexing="L1")
    NAC: tl.constexpr = NKC * 4608  # a column's A per pass
    NWR: tl.constexpr = NKC * 9344  # a row's W per column block
    air.Channel("dA", size=[8])
    air.Channel("dW", size=[4])
    air.Channel("cA", size=[8, 1], broadcast_shape=[8, 4])
    air.Channel("cW", size=[1, 4], broadcast_shape=[8, 4])
    air.Channel("cO", size=[8, 4])
    air.Channel("dO", size=[8])
    for wave in range(1):
        # DDR side: W per column block per row; A per (column block, stripe) per column
        for lj in range(PN):
            for r in tl.static_range(4):
                air.ChannelPut(
                    "dW", W, indices=[r], offsets=[(lj * 4 + r) * NWR], sizes=[NWR]
                )
        for g in range(PN * PM):
            for c in tl.static_range(8):
                air.ChannelPut(
                    "dA",
                    A,
                    indices=[c],
                    offsets=[(((g % PM) * 8 + c) * A_LD + A_K0) * 4608],
                    sizes=[NAC],
                )
        # L2: a column block's W (168 KB, single-buffered) lands once and is sent to the PM stripes
        w0 = air.alloc([NWR], tl.int8, memory_space=air.L2, memtile_col=0)
        w1 = air.alloc([NWR], tl.int8, memory_space=air.L2, memtile_col=1)
        w2 = air.alloc([NWR], tl.int8, memory_space=air.L2, memtile_col=2)
        w3 = air.alloc([NWR], tl.int8, memory_space=air.L2, memtile_col=3)
        ws = (w0, w1, w2, w3)
        for r in tl.static_range(4):
            air.ChannelGet("dW", ws[r], indices=[r], offsets=[0], sizes=[NWR])
        for r in tl.static_range(4):
            for s in range(PM):
                air.ChannelPut("cW", ws[r], indices=[0, r], offsets=[0], sizes=[NWR])
        x0 = air.alloc([NAC], tl.int8, memory_space=air.L2, memtile_col=0)
        x1 = air.alloc([NAC], tl.int8, memory_space=air.L2, memtile_col=1)
        x2 = air.alloc([NAC], tl.int8, memory_space=air.L2, memtile_col=2)
        x3 = air.alloc([NAC], tl.int8, memory_space=air.L2, memtile_col=3)
        x4 = air.alloc([NAC], tl.int8, memory_space=air.L2, memtile_col=4)
        x5 = air.alloc([NAC], tl.int8, memory_space=air.L2, memtile_col=5)
        x6 = air.alloc([NAC], tl.int8, memory_space=air.L2, memtile_col=6)
        x7 = air.alloc([NAC], tl.int8, memory_space=air.L2, memtile_col=7)
        xs = (x0, x1, x2, x3, x4, x5, x6, x7)
        for g in range(2):
            for c in tl.static_range(8):
                air.ChannelGet("dA", xs[c], indices=[c], offsets=[0], sizes=[NAC])
            for c in tl.static_range(8):
                air.ChannelPut("cA", xs[c], indices=[c, 0], offsets=[0], sizes=[NAC])
        air.herd(core, (npass, nk2, ONE, FL), (8, 4), S, name="gemm")
        # L2 output: a column's 4 cores' 4 units a pass
        for c in tl.static_range(8):
            to = air.alloc([16 * 4608], tl.int8, memory_space=air.L2, memtile_col=c)
            for r in tl.static_range(4):
                for u in tl.static_range(4):
                    air.ChannelGet(
                        "cO",
                        to,
                        indices=[c, r],
                        offsets=[(r * 4 + u) * 4608],
                        sizes=[4608],
                    )
            air.ChannelPut("dO", to, indices=[c], offsets=[0], sizes=[16 * 4608])
        if OUT == 0:
            for c in tl.static_range(8):
                air.ChannelGet(
                    "dO",
                    C,
                    indices=[c],
                    offsets=[0, 0, c * 16 * 4608],
                    sizes=[PN, PM, 16 * 4608],
                    strides=[PM * 8 * 16 * 4608, 8 * 16 * 4608, 1],
                )
        else:
            # pass (pn, pm), column c: core r's unit u is K step pn 8 + 2 r + u of rows pm 512 + c 64 .. +64
            for c in tl.static_range(8):
                for pn in range(PN):
                    air.ChannelGet(
                        "dO",
                        Q,
                        indices=[c],
                        offsets=[0, 0, 0, (c * QLD + pn * 8) * 4608],
                        sizes=[PM, 4, 4, 4608],
                        strides=[8 * QLD * 4608, 2 * 4608, 4608, 1],
                    )


def bfp_rows(x):
    """Rows of 8 values -> (shared exponent bytes, int8 mantissas), as bf16
    values pack into bfp16ebs8."""
    mx = np.abs(x).max(-1)
    e = np.where(mx > 0, np.floor(np.log2(np.where(mx > 0, mx, 1))), -127)
    m = np.rint(x / np.exp2(e - 6)[..., None])
    up = (m > 127).any(-1)
    e = np.where(up, e + 1, e)
    m = np.clip(np.rint(x / np.exp2(e - 6)[..., None]), -128, 127)
    return np.where(mx > 0, e + 127, 0).astype(np.uint8), m.astype(np.int8)


def blocks_bytes(t):
    """t [..., 8, 8] f32 -> [..., 72] bytes."""
    eb, m = bfp_rows(t)
    out = np.empty(t.shape[:-1] + (9,), np.uint8)
    out[..., 0] = eb
    out[..., 1:] = m.view(np.uint8)
    return out.reshape(t.shape[:-2] + (72,))


def decode_blocks(b):
    b = b.reshape(b.shape[:-1] + (8, 9))
    return (
        b[..., 1:].view(np.int8).astype(np.float32)
        * np.exp2(b[..., 0].astype(np.float32) - 133)[..., None]
    )


class GemmShape:
    """One GEMM of the device: `gemm` (a key of SHAPES) on `rows` rows of A,
    padded to the pass size. Packs and unpacks its operands."""

    def __init__(self, gemm, rows):
        kl, nl = SHAPES[gemm]
        self.gemm, self.ML, self.KL, self.NL = gemm, rows, kl, nl
        self.M = -(-rows // 512) * 512
        self.K = -(-kl // 128) * 128
        self.N = -(-nl // 512) * 512
        self.NK = self.K // TK
        self.PM, self.PN = self.M // 512, self.N // 512
        self.FL = 1 if gemm == "fc1" else 0
        assert self.NK % 2 == 0

    def pack_a(self, a):
        """A [M, K] -> [PM][8 c][NK][4608]; a tile's blocks [2 rbp][16 cb][2 pair]."""
        PM, NK = self.PM, self.NK
        t = (
            a.reshape(PM, 8, 2, 32, NK, 64)
            .transpose(0, 1, 4, 3, 2, 5)
            .reshape(PM, 8, NK, 32, 128)
        )
        t = t.reshape(PM, 8, NK, 2, 2, 8, 16, 8).transpose(0, 1, 2, 3, 6, 4, 5, 7)
        return blocks_bytes(t).reshape(PM, 8, NK, 4608)

    def unpack_a(self, ap):
        PM, NK = self.PM, self.NK
        t = decode_blocks(ap.reshape(PM, 8, NK, 2, 16, 2, 72))
        t = t.transpose(0, 1, 2, 3, 5, 6, 4, 7).reshape(PM, 8, NK, 32, 2, 64)
        return t.transpose(0, 1, 4, 3, 2, 5).reshape(self.M, self.K)

    def pack_w(self, w):
        """W [K, N] -> [PN][4 r][NK][2 j][4608]: packet (pn, r, k, j) holds W^T
        rows pn 512 + r 128 + j 64 .. +64 and columns k 64 .. +64, blocks
        [4 rbp][8 cb][2 pair]."""
        wt = w.T.reshape(self.PN, 4, 2, 4, 2, 8, self.NK, 8, 8)
        t = wt.transpose(0, 1, 6, 2, 3, 7, 4, 5, 8)
        return blocks_bytes(t).reshape(self.PN, 4, self.NK, 2, 4608)

    def pack_wb(self, w, bias):
        """[PN][4 r][NK][9344]: per K step a row's 2 packets, then half k % 2
        of its 128 columns' biases (64 bf16)."""
        PN, NK = self.PN, self.NK
        wp = self.pack_w(w).reshape(PN, 4, NK, 2 * 4608)
        bb = (
            torch.from_numpy(bias.astype(np.float32))
            .to(torch.bfloat16)
            .view(torch.int16)
            .numpy()
            .view(np.uint8)
        )
        pieces = bb.reshape(PN, 4, 2, 128)
        return np.concatenate([wp, pieces[:, :, np.arange(NK) % 2, :]], axis=3)

    def unpack_w(self, wp):
        t = decode_blocks(wp.reshape(self.PN, 4, self.NK, 2, 4, 8, 2, 72))
        return t.transpose(0, 1, 3, 4, 6, 7, 2, 5, 8).reshape(self.N, self.K).T

    def unpack_c(self, cb):
        """C bytes -> [M, N] f32."""
        PN, PM = self.PN, self.PM
        x = (
            cb.reshape(PN, PM, 8, 4, 4, 4608)[..., :4096]
            .copy()
            .view(np.uint16)
            .astype(np.uint32)
            << 16
        )
        x = x.view(np.float32).reshape(PN, PM, 8, 4, 2, 2, 8, 4, 8, 8)
        return x.transpose(1, 2, 4, 7, 8, 0, 3, 5, 6, 9).reshape(self.M, self.N)

    def unpack_q(self, qb):
        """Q bytes -> [M, N] f32."""
        PM, N = self.PM, self.N
        nq = N // 64 + 2
        t = decode_blocks(qb.reshape(PM, 8, nq, 2, 16, 2, 72)[:, :, : N // 64])
        t = t.transpose(0, 1, 2, 3, 5, 6, 4, 7).reshape(PM, 8, N // 64, 32, 2, 64)
        return t.transpose(0, 1, 4, 3, 2, 5).reshape(self.M, N)


def gelu(x):
    return 0.5 * x * (1 + np.tanh(K0 * (x + 0.044715 * x**3)))
