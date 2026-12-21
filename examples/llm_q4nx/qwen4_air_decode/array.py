# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The Qwen4 decode's GEMV array (mlir-air's shared/decode/array.py MvmArray
as qwen4_35b_a3b_q4nx_decode.py builds it: shared_x, row blocks of 32,
4736-byte units): columns 0, 1, 6, 7 of 4 cores, each column's weights
from its shim on two channels through its memtile (shim channel h carries
the units of rows 2h and 2h + 1), every x broadcast to all 16 cores from the
assemble memtile (2), a round of 512 rows gathered through the column
memtiles and the assemble memtile behind the first core's packet header,
which names the core the round is for (OutY).

A layer's projections are phases, in order. A core takes a phase's units
in pairs, into its two uint8 weight buffers in turn, as mlir-air's; unit
kinds (KIND): Q8 (mvm.cc q8h_step: a column block is a pair, h = 0, 1;
q8h.pack_pair), RT (the router logits, mvm.cc bf16_step16: a column block
is a pair; bf16q.pack_rt), Q4K (q4k_step: a unit is a column block;
hy_superkernel.q4k.pack_block), BF16 (bf16_step, the indexer's: a column
block is four units, two RT-like pairs of 16 rows; bf16q.pack_quad). Per phase: its pairs, column blocks per
row block, kind, the round's consumer (dest), x's offset in column c, xa
(c % 2) (a mixer's down projection, mvm.cc q8h_step_p), a Q4K phase's x in
xq at xq, whether a row ends as sigmoid(bf16(sum)) (sig: a mixer's up
projection, q8h_step_sig). Each x (DQ wide) serves a run of phases, an x
group (a channel get under a run-time branch does not lower to a
conditional transfer); a group first prepares column blocks of Q4K x
(q4k.q4k_prep) from x + c times an offset into xq (the experts' gate/up
read the x of the router's group, their down projection column c's
expert's input, at 512 c: mvm.cc q4k_step_s). `program` makes the tables;
`programs` those of layers of different kinds (a GDN and an attention layer).

Channels (the superkernel's): WEx [4, 2], WL1 [4, 4], XB [1, 1] broadcast
to [4, 4], and as packet channels OutA [4, 4], ToMain [4], OutY [1, 1]
broadcast to [1, consumers]."""

import triton
import triton.language as tl
from triton.language.extra import air

from hy_superkernel import q4k
from hy_superkernel.q4k import ones

from . import bf16q, q8h
from .f32m import bfr, sigmoid_native

UNIT_ = tl.constexpr(q8h.UNIT)
DQ_ = tl.constexpr(4096)  # every x the array takes, padded to one width
XQ_ = tl.constexpr(2048 + 512)  # Q4K x: the experts' gate/up's, then a down's
Q8, RT, Q4K, BF16 = 0, 1, 2, 3


def program(phases, groups):
    """`programs` of one program, every layer's."""
    return programs([(phases, groups)], ())


def programs(progs, layer_progs):
    """mvm_core's tables: progs a layer kind's [(phases, groups)] each,
    phases [(pairs, column blocks, kind, dest, xa, xq, sig)], x groups
    [(first phase, phases, prep column blocks, prep x offset per column,
    prep xq offset)]; layer_progs the program of each layer (empty: all the
    first). A word per phase and per group (a lookup is a compare and select
    per entry: one per table, not one per field, keeps the cores' code
    small), as a constexpr (phase words, group words, groups a program,
    layer programs). Phase word: pairs (bits 0-7), column blocks (8-12),
    kind (13-14), dest (15-17), sig (18), xa / 2048 (19), xq / 2048 (20).
    Group word: first phase, of all programs' (0-5), phases (6-8), prep
    column blocks (9-12), prep x offset / 512 (13), prep xq offset / 2048
    (14)."""
    val = lambda v: int(getattr(v, "value", v))  # noqa: E731 (ints or constexprs)
    ng = len(progs[0][1])
    assert all(len(g) == ng for _, g in progs), "every program as many x groups"
    ph_words, x_words = [], []
    for phases, groups in progs:
        base = len(ph_words)
        for ph in phases:
            np_, ncb, kind, dest, xa, xq, sig = map(val, ph)
            # a row block ends on a pair's second unit (mvm_core flushes there)
            assert kind != Q4K or ncb % 2 == 0
            assert (
                np_ < 256
                and ncb < 32
                and dest < 8
                and xa in (0, 2048)
                and xq in (0, 2048)
                and sig in (0, 1)
            )
            ph_words.append(
                np_
                | ncb << 8
                | kind << 13
                | dest << 15
                | sig << 18
                | (xa // 2048) << 19
                | (xq // 2048) << 20
            )
        for g in groups:
            first, n, prep, pxb, pq = map(val, g)
            assert n < 8 and prep < 16 and pxb in (0, 512) and pq in (0, 2048)
            x_words.append(
                base + first
                | n << 6
                | prep << 9
                | (pxb // 512) << 13
                | (pq // 2048) << 14
            )
    # mvm_core's words: phases at 0, groups at 64, the layers' programs at 128
    assert len(ph_words) <= 64 and len(x_words) <= 64 and len(layer_progs) <= 16
    assert all(0 <= k < len(progs) for k in layer_progs)
    return tl.constexpr((tuple(ph_words), tuple(x_words), ng, tuple(layer_progs)))


@triton.jit
def _field(w, LO: tl.constexpr, BITS: tl.constexpr):
    """Bits LO .. LO + BITS - 1 of the int32 w, by unsigned // and % (a
    scalar >> lowers to vector shifts here, whose bits LLVM then reads as a
    bit vector that does not legalize)."""
    return ((w.to(tl.uint32, bitcast=True) // (1 << LO)) % (1 << BITS)).to(
        tl.int32, bitcast=True
    )


@triton.jit
def unit_step(kind, xs, xqs, sxs, w, acc, t, p, c, k1):
    """One unit at w (uint8) of a row block, its sums: Q8 and RT / BF16
    (half of a pair, into c, against x at xs: q8h.q8h_unit, bf16q.bf16_unit),
    Q4K (a column block, into acc, against its prepared x at xqs, sxs). acc
    (96 f32), c (288 f32), t (32 f32), p (64 f32) the kernels' sums and
    scratch. (The pairs' starts and ends are mvm_core's, once: this runs at
    each of the two weight buffers, its code twice; Triton's noinline does
    not keep it out of line in a superkernel.)"""
    one = ones(k1, 32)
    w16 = w.to(tl.pointer_type(tl.int16), bitcast=True)
    for _ in range(tl.where(kind == 0, 1, 0)):
        q8h.q8h_unit(xs, w, c, one)
    for _ in range(tl.where((kind == 1) | (kind == 3), 1, 0)):
        bf16q.bf16_unit(xs, w16, c)
    for _ in range(tl.where(kind == 2, 1, 0)):
        q4k.q4k_block(xqs, w16, acc, t, p, sxs, one)


@triton.jit
def mvm_core(k1, CX0: tl.constexpr, NL: tl.constexpr, A: tl.constexpr):
    """A core of the array, array column CX0 + its herd column: NL layers of
    the phases of A (`program`'s words). One weight buffer fills while the
    other is read; after a row block's last unit, its 32 rows go on to the
    phase's consumer, behind the header slot. One loop over the phases, so
    that the block's code is in the program once."""
    PH, XG, NG, LK = A[0], A[1], A[2], A[3]
    tx = CX0 + air.herd_id(0)
    ty = air.herd_id(1)
    x = air.alloc([DQ_], tl.bfloat16, memory_space=air.L1)
    w0 = air.alloc([UNIT_], tl.int8, memory_space=air.L1)
    w1 = air.alloc([UNIT_], tl.int8, memory_space=air.L1)
    acc = air.alloc([96], tl.float32, memory_space=air.L1)
    c = air.alloc([288], tl.float32, memory_space=air.L1)
    y = air.alloc([64], tl.bfloat16, memory_space=air.L1)
    xq = air.alloc([XQ_], tl.bfloat16, memory_space=air.L1)
    sx = air.alloc([XQ_ // 32], tl.float32, memory_space=air.L1)
    tab = air.alloc([256], tl.int16, memory_space=air.L1)
    t = air.alloc([32], tl.float32, memory_space=air.L1)
    p = air.alloc([64], tl.float32, memory_space=air.L1)
    words = air.alloc([144], tl.int32, memory_space=air.L1)
    one = ones(k1, 32)
    r = tl.arange(0, 32)
    q4k.q4k_shift_table(tab)
    q4k.q4k_zero(acc)
    # the tables' words in L1, read by index (air.table's compare-and-select
    # chains take more code); plus a run-time 0 (k1 - 1), or LLVM, knowing
    # the words, turns their fields back into bit-vector lookups, which do
    # not legalize
    for i in tl.static_range(len(PH)):
        tl.store(words + i, PH[i] + (k1 - 1))
    for i in tl.static_range(len(XG)):
        tl.store(words + 64 + i, XG[i] + (k1 - 1))
    for i in tl.static_range(len(LK)):
        tl.store(words + 128 + i, LK[i] * NG + (k1 - 1))
    for lyr in range(NL):
        # the layer's program's first group
        g0 = 0
        if len(LK) > 0:
            g0 = tl.load(words + 128 + lyr)
        for xg in range(NG):
            xw = tl.load(words + 64 + g0 + xg)
            air.ChannelGet("XB", x, indices=[tx, ty], offsets=[0], sizes=[DQ_])
            for b in range(_field(xw, 9, 4)):
                qo = _field(xw, 14, 1) * 2048 + b * 256
                q4k.q4k_prep(
                    x + _field(xw, 13, 1) * 512 * tx + b * 256,
                    xq + qo,
                    sx + qo // 32,
                    tab,
                )
            for sub in range(_field(xw, 6, 3)):
                pw = tl.load(words + _field(xw, 0, 6) + sub)
                kind = _field(pw, 13, 2)
                ncb = _field(pw, 8, 5)
                dest = _field(pw, 15, 3)
                sig = _field(pw, 18, 1)
                # units a column block: a Q8 / RT pair, one Q4K block, two
                # BF16 pairs (each half of x a pair's unit h % 2)
                upc = tl.where(kind == 2, 1, tl.where(kind == 3, 4, 2))
                xs = x + _field(pw, 19, 1) * 2048 * (tx % 2)
                xqo = _field(pw, 20, 1) * 2048
                for k in range(_field(pw, 0, 8)):
                    u0 = 2 * k
                    cb = (u0 // upc) % ncb
                    h = u0 % upc
                    air.ChannelGet("WL1", w0, indices=[tx, ty], sizes=[UNIT_])
                    # a Q8 / RT / BF16 pair starts at the first buffer's unit
                    for _ in range(tl.where(kind != 2, 1, 0)):
                        q8h.q8h_begin(c)
                    unit_step(kind, xs + cb * 256 + (h % 2) * 128, xq + xqo + cb * 256, sx + xqo // 32 + cb * 8,
                              w0, acc, t, p, c, k1)  # fmt: skip
                    cb = ((u0 + 1) // upc) % ncb
                    h = (u0 + 1) % upc
                    done = tl.where(cb == ncb - 1, 1, 0) * tl.where(h == upc - 1, 1, 0)
                    air.ChannelGet("WL1", w1, indices=[tx, ty], sizes=[UNIT_])
                    unit_step(kind, xs + cb * 256 + (h % 2) * 128, xq + xqo + cb * 256, sx + xqo // 32 + cb * 8,
                              w1, acc, t, p, c, k1)  # fmt: skip
                    # and ends at the second's
                    for _ in range(tl.where(kind == 0, 1, 0)):
                        q8h.q8h_end(acc, c, cb)
                    for _ in range(tl.where((kind == 1) | (kind == 3), 1, 0)):
                        bf16q.bf16_end(acc, c, cb, (h // 2) * 16)
                    for _ in range(done):
                        for _ in range(tl.where(kind == 1, 1, 0)):
                            bf16q.bf16_hilo(acc, c)
                        for _ in range(sig):
                            tl.store(
                                acc + r, sigmoid_native(bfr(tl.load(acc + r)), one)
                            )
                        q4k.q4k_flush(acc, y)
                        q4k.q4k_zero(acc)
                        air.ChannelPut(
                            "OutA",
                            y,
                            indices=[tx, ty],
                            offsets=[30],
                            sizes=[34],
                            dest=dest,
                        )


@triton.jit
def feed(NBLK: tl.constexpr):
    """The column memtiles: NBLK units a core, one L2 buffer each; a
    column's shim channel h carries the units of its rows 2h and 2h + 1."""
    for i in tl.static_range(4):
        lw0 = air.alloc(
            [UNIT_], tl.int8, memory_space=air.L2, memtile_col=i + (i // 2) * 4
        )
        lw1 = air.alloc(
            [UNIT_], tl.int8, memory_space=air.L2, memtile_col=i + (i // 2) * 4
        )
        lw2 = air.alloc(
            [UNIT_], tl.int8, memory_space=air.L2, memtile_col=i + (i // 2) * 4
        )
        lw3 = air.alloc(
            [UNIT_], tl.int8, memory_space=air.L2, memtile_col=i + (i // 2) * 4
        )
        for b in range(NBLK):
            air.ChannelGet("WEx", lw0, indices=[i, 0], offsets=[0], sizes=[UNIT_])
            air.ChannelGet("WEx", lw1, indices=[i, 0], offsets=[0], sizes=[UNIT_])
            air.ChannelGet("WEx", lw2, indices=[i, 1], offsets=[0], sizes=[UNIT_])
            air.ChannelGet("WEx", lw3, indices=[i, 1], offsets=[0], sizes=[UNIT_])
            air.ChannelPut("WL1", lw0, indices=[i, 0], offsets=[0], sizes=[UNIT_])
            air.ChannelPut("WL1", lw1, indices=[i, 1], offsets=[0], sizes=[UNIT_])
            air.ChannelPut("WL1", lw2, indices=[i, 2], offsets=[0], sizes=[UNIT_])
            air.ChannelPut("WL1", lw3, indices=[i, 3], offsets=[0], sizes=[UNIT_])


@triton.jit
def gather(NRD: tl.constexpr):
    """NRD rounds through the column memtiles and the assemble memtile (2)
    to the egress; only the first piece of a gather carries its header."""
    for rd in range(NRD):
        for i in tl.static_range(4):
            g = air.alloc(
                [2 + 128],
                tl.bfloat16,
                memory_space=air.L2,
                memtile_col=i + (i // 2) * 4,
            )
            air.ChannelGet("OutA", g, indices=[i, 0], offsets=[0], sizes=[34])
            for r in tl.static_range(1, 4):
                air.ChannelGet(
                    "OutA", g, indices=[i, r], offsets=[2 + r * 32], sizes=[32]
                )
            air.ChannelPut("ToMain", g, indices=[i], offsets=[0], sizes=[130])
        m = air.alloc([2 + 512], tl.bfloat16, memory_space=air.L2, memtile_col=2)
        air.ChannelGet("ToMain", m, indices=[0], offsets=[0], sizes=[130])
        for i in tl.static_range(1, 4):
            air.ChannelGet("ToMain", m, indices=[i], offsets=[2 + i * 128], sizes=[128])
        air.ChannelPut("OutY", m, indices=[0, 0], offsets=[0], sizes=[514])
