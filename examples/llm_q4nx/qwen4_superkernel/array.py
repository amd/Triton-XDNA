# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The Qwen4 decode's GEMV array: `hy_superkernel.layer`'s (columns 0, 1, 6,
7, four cores each; weights through the column memtiles, x broadcast down
each column, a round of 512 rows gathered through the assemble memtile behind
the packet header that names its consumer), its cores taking Q8_0 units
(`q8u`, every dense projection) and Q4_K blocks (the routed experts) alike.

A phase is `rounds` rounds of 512 rows on one x: each core's row block of a
round is `units` units in turn (a Q8 row block's 2 a column block, a Q4_K
one's 1), then on to the phase's consumer. `set_phases(...)` makes the tables
`mvm_core` reads; a row block's units are an even number.
"""

import triton
import triton.language as tl
from triton.language.extra import air

from hy_superkernel.q4k import (
    WORDS,
    ones,
    q4k_block,
    q4k_flush,
    q4k_prep,
    q4k_shift_table,
    q4k_zero,
)

from fp_superkernel.gemm import L2E_HI, L2E_LO, exp2_fit

from .q8u import q8_prep, q8_shift_table, q8_unit

Q4K, Q8, BF = 0, 1, 2
XW = 4096  # the x buffer: the widest x (an output projection's)
BW_ = tl.constexpr(WORDS)
XW_ = tl.constexpr(XW)


@triton.jit
def sigmoid_bf(g):
    """sigmoid of bf16 g, as `fp_superkernel.gemm._silu` forms it."""
    bf = tl.bfloat16
    a_ = tl.abs(g)
    tv = tl.extra.cuda.libdevice.tanh((a_ * 0.5).to(tl.float32)).to(bf)
    sp = (tv + 1.0) * 0.5
    a32 = a_.to(tl.float32)
    e = exp2_fit(tl.fma(a32, L2E_LO, a32 * L2E_HI))
    return tl.where(g < tl.zeros_like(g), e * sp, sp)


@triton.jit
def bf_unit(x, w, acc):
    """acc[16 rows] += a bf16 unit (16 rows x 128 columns, column-major, its
    bits in the int16 words) times the 128 x at x."""
    r = tl.arange(0, 16)
    for j in range(8):
        a = tl.load(acc + r)
        for s in tl.static_range(16):
            c = j * 16 + s
            wv = tl.load(w + c * 16 + r).to(tl.bfloat16, bitcast=True).to(tl.float32)
            a += wv * tl.full([16], tl.load(x + c), tl.bfloat16).to(tl.float32)
        tl.store(acc + r, a)


@triton.jit
def bf_flush(acc, y, one):
    """A bf16 phase's 16 rows, each float32 sum as two bf16 limbs: the high
    ones at y + 32, the low ones at y + 48 (the consumer adds them)."""
    r = tl.arange(0, 16)
    a = tl.load(acc + r)
    hi = a.to(tl.bfloat16)
    tl.store(y + 32 + r, hi)
    tl.store(y + 48 + r, (a - hi.to(tl.float32) * one).to(tl.bfloat16))


def set_phases(ph):
    """One layer program: `set_layers([ph], (0,))`."""
    return set_layers([ph], (0,))


def set_layers(programs, order):
    """The array's programs, each a layer's phases [(rounds, units, kind,
    consumer[, colx[, sig[, fresh[, p4[, xqr[, again]]]]]])], and which of
    them each layer of a herd's launch runs (`order`): the tables `mvm_core`
    reads (module constants, as a jitted function takes them), set before
    the first build. A table is code in the core's program memory, a compare
    and a constant an entry (a small constant is the cheaper): a phase is
    four small numbers, and the programs, which differ in one stretch of
    phases and have the same x's, are there once but for that stretch.

    With colx a Q8 phase's x is two vectors of D, the odd array columns
    reading the second (a mixer's down projection, a stream a column); with
    sig its rows leave as their sigmoids (a mixer's up projection). A phase
    that is not fresh runs on its predecessor's x. A Q4_K phase reads x as
    its prep left it in region xqr; with again it makes none (the region
    holds an earlier phase's: a Q8 phase with p4 preps its x for Q4_K into
    region 1 as well, the routed experts' x made while the shared expert
    still has it). Returns the egress's rounds and a core's blocks, of the
    layers in `order`."""
    global T_RG, T_NU, T_KD, T_FL, LKT, NLK, NX, D0, D1, NPH, NS_LO, NS_HI
    progs, tot = [], []
    for ph in programs:
        ph = [tuple(p) + (0, 0, 1, 0, 0, 0)[len(p) - 4 :] for p in ph]
        assert ph[0][6] == 1 and all(p[1] % 2 == 0 for p in ph)
        # the x's: the get of an x is in the loop over them, around its
        # phases (their count in its first's word): the core's buffer goes
        # back to the DMA at the end of the loop body that holds the get
        first = [i for i, p in enumerate(ph) if p[6]] + [len(ph)]
        words = []
        for i, (rg, nu, kind, dest, colx, sig, f, p4, xqr, again) in enumerate(ph):
            assert kind < 4 and dest < 8
            assert not f or first[first.index(i) + 1] - i < 8
            words.append((rg, nu, kind | dest << 2,
                          colx | sig << 1 | p4 << 2 | xqr << 3 | again << 4))  # fmt: skip
        progs.append((words, [b - a for a, b in zip(first, first[1:])]))
        tot.append((sum(p[0] for p in ph), sum(p[0] * p[1] for p in ph)))
    base, ns = progs[0]
    assert all(len(w) == len(base) and n == ns for w, n in progs)
    nx = len(ns)
    # each x's phases, 3 bits an x, in two words of 10
    assert nx <= 20
    NS_LO = tl.constexpr(sum(n << 3 * i for i, n in enumerate(ns[:10])))
    NS_HI = tl.constexpr(sum(n << 3 * i for i, n in enumerate(ns[10:])))
    diff = [i for i in range(len(base)) if any(w[i] != base[i] for w, _ in progs)]
    d0, d1 = (diff[0], diff[-1] + 1) if diff else (0, 0)
    tab = base + [x for w, _ in progs[1:] for x in w[d0:d1]]
    T_RG, T_NU, T_KD, T_FL = (tl.constexpr(tuple(c)) for c in zip(*tab))
    LKT, NLK = tl.constexpr(tuple(order)), tl.constexpr(len(order))
    NX, D0, D1, NPH = (tl.constexpr(v) for v in (nx, d0, d1, len(base)))
    return sum(tot[k][0] for k in order), sum(tot[k][1] for k in order)


@triton.jit
def mvm_core(pos, CX0: tl.constexpr, PW: tl.constexpr):
    """A core of the array, array column CX0 + its herd column: each phase's
    x, then its row block of each of the phase's rounds, unit by unit, one
    weight buffer filling while the other is read."""
    tx = CX0 + air.herd_id(0)
    ty = air.herd_id(1)
    x = air.alloc([XW_], tl.bfloat16, memory_space=air.L1)
    w0 = air.alloc([BW_], tl.int16, memory_space=air.L1)
    w1 = air.alloc([BW_], tl.int16, memory_space=air.L1)
    acc = air.alloc([64], tl.float32, memory_space=air.L1)
    y = air.alloc([64], tl.bfloat16, memory_space=air.L1)
    t = air.alloc([32], tl.float32, memory_space=air.L1)
    p = air.alloc([64], tl.float32, memory_space=air.L1)
    # the phase's x as the preps leave it, and its groups' sums
    xqa = air.alloc([2 * XW_], tl.bfloat16, memory_space=air.L1)
    sxa = air.alloc([2 * XW_ // 32], tl.float32, memory_space=air.L1)
    tab4 = air.alloc([256], tl.int16, memory_space=air.L1)
    tab8 = air.alloc([256], tl.int16, memory_space=air.L1)
    q4k_shift_table(tab4)
    q8_shift_table(tab8)
    # 1.0 from a run-time int (pos >= 0): see q4k.ones
    one = ones((pos >= 0).to(tl.int32), 32)
    one16 = ones((pos >= 0).to(tl.int32), 16)
    q4k_zero(acc)
    for lyr in range(PW):
        k = air.table(LKT, lyr % NLK)  # (`order` is the layers' period)
        ph = 0
        for xi in range(NX):
            air.ChannelGet("XB", x, indices=[tx, ty], offsets=[0], sizes=[XW_])
            nsub = tl.where(xi < 10, NS_LO >> (3 * xi), NS_HI >> (3 * (xi - 10))) & 7
            for sub in range(nsub):
                i = ph + sub
                # program k's phase i: its own stretch behind the first's
                j = tl.where(
                    (k > 0) & (i >= D0) & (i < D1),
                    NPH + (k - 1) * (D1 - D0) + i - D0,
                    i,
                )
                rg = air.table(T_RG, j)
                nu = air.table(T_NU, j)
                kd = air.table(T_KD, j)
                fl = air.table(T_FL, j)
                q8 = kd & 3
                dest = kd >> 2
                sig = (fl >> 1) & 1
                p4 = (fl >> 2) & 1
                again = fl >> 4
                # the Q4_K blocks' x: region xqr; a Q8 phase's own stays in 0
                at = ((fl >> 3) & 1) * XW_
                xq = xqa + at
                sx = sxa + at // 32
                # a Q8 phase's x in this core's column
                xo = (fl & 1) * (tx % 2) * 2048
                for kb in range(rg * nu // 2):
                    u = (2 * kb) % nu
                    air.ChannelGet("WL1", w0, indices=[tx, ty], sizes=[BW_])
                    # x's part of the products, in the phase's first row block:
                    # both of the pair's blocks here (the prep is in the
                    # program once); a Q8 phase with p4 its even units' column
                    # blocks, into region 1
                    cb = tl.where(q8 == 0, u, u // 2)
                    pat = p4 * XW_ + at
                    do = tl.where(
                        (2 * kb < nu) & ((q8 == 0) & (again == 0) | (p4 == 1)), 1, 0
                    )
                    for h in range(do * tl.where(q8 == 0, 2, 1)):
                        c = cb + h
                        q4k_prep(
                            x + c * 256,
                            xqa + pat + c * 256,
                            sxa + pat // 32 + c * 8,
                            tab4,
                        )
                    # (u is even here: units come in twos)
                    for _ in range(tl.where((2 * kb < nu) & (q8 == 1), 1, 0)):
                        q8_prep(
                            x + xo + u * 128,
                            xqa + xo + u * 128,
                            sxa + xo // 32 + u * 4,
                            tab8,
                        )
                    for _ in range(tl.where(q8 == 0, 1, 0)):
                        q4k_block(xq + u * 256, w0, acc, t, p, sx + u * 8, one)
                    for _ in range(tl.where(q8 == 1, 1, 0)):
                        q8_unit(
                            xqa + xo + u * 128, w0, acc, t, sxa + xo // 32 + u * 4, one
                        )
                    for _ in range(tl.where(q8 == 2, 1, 0)):
                        bf_unit(x + u * 128, w0, acc)
                    # (a row block ends on its second buffer: units come in twos)
                    u = (2 * kb + 1) % nu
                    air.ChannelGet("WL1", w1, indices=[tx, ty], sizes=[BW_])
                    for _ in range(tl.where(q8 == 0, 1, 0)):
                        q4k_block(xq + u * 256, w1, acc, t, p, sx + u * 8, one)
                    for _ in range(tl.where(q8 == 1, 1, 0)):
                        q8_unit(
                            xqa + xo + u * 128, w1, acc, t, sxa + xo // 32 + u * 4, one
                        )
                    for _ in range(tl.where(q8 == 2, 1, 0)):
                        bf_unit(x + u * 128, w1, acc)
                    for _ in range(tl.where(u == nu - 1, 1, 0)):
                        for _ in range(tl.where(q8 == 2, 1, 0)):
                            bf_flush(acc, y, one16)
                        for _ in range(tl.where(q8 == 2, 0, 1)):
                            q4k_flush(acc, y)
                        for _ in range(tl.where(sig == 1, 1, 0)):
                            r32 = tl.arange(0, 32)
                            tl.store(y + 32 + r32, sigmoid_bf(tl.load(y + 32 + r32)))
                        q4k_zero(acc)
                        air.ChannelPut(
                            "OutA",
                            y,
                            indices=[tx, ty],
                            offsets=[30],
                            sizes=[34],
                            dest=dest,
                        )
            ph += nsub
