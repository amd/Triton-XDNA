# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""mlir-air's run-time shape bfp16 GEMM (its rt_gemm, the GEMM of Muse Glimmer's prefill) as a Triton superkernel,
following rt_gemm's design at the mlir-air commit utils/mlir-air-hash.txt pins.

C = A B with A and B in bfp16ebs8 and C bf16, on a 4 x 8 herd: each core owns a tm x tn tile of C and walks K in
steps of 64, calling the microkernel gemm_stripe (an AIE2P assembly function that mlir-air's generator
air.generators.g2 writes, called through tl.extra.air.extern) once per K step. B is held in the memtiles per column group (in nch
chunks), A streams through a ring of na buffers per memtile, the columns are staggered; the dispatch's K steps
(ks), column groups (gn), first row group (mr), first column group (nb) and first K step (kb) are run-time ints.
The transfers below are those of rt_gemm's `emit`, in its order.

The schedule's numbers (the tile, the columns' offsets, the B chunks) are mlir-air's `Config`
(air.generators.gemm_config), computed on the host from M, K and N. A K deeper than RT_KP runs as K pieces
(k_pieces), each a dispatch into a C buffer of its own; N is padded to whole column groups (padded_n).
"""

import contextlib
import os
from pathlib import Path

import air.generators as airgen
import triton
import triton.language as tl
from air.generators.gemm_config import Config
from air.generators.assemble import assemble_g2
from triton.language.extra import air

GENERATORS = Path(airgen.__file__).resolve().parent


TM, TN, TK = 64, 112, 64
GROUP = 8 * TN  # a column group: one N tile per herd column
RT_KP = 3584  # the largest K piece: the K steps of B a memtile holds beside a bf16 C


def padded_n(n):
    """N padded to whole column groups."""
    return -(-n // GROUP) * GROUP


def k_pieces(steps, chunk):
    """A K of `steps` K steps in pieces of at most `chunk` (even) steps, each even: [(first step, steps)]."""
    n = -(-steps // chunk)
    pairs = steps // 2
    out, k = [], 0
    for i in range(n):
        s = 2 * (pairs // n + (i < pairs % n))
        out.append((k, s))
        k += s
    return out


@contextlib.contextmanager
def peano_env():
    """$PEANO_INSTALL_DIR, which the generators assemble with, set to the Peano aircc compiles the cores with
    (toolchain_key's) while in the block."""
    from triton.backends.amd_triton_npu.driver import find_peano_root

    old = os.environ.get("PEANO_INSTALL_DIR")
    os.environ["PEANO_INSTALL_DIR"] = find_peano_root()
    try:
        yield
    finally:
        if old is None:
            del os.environ["PEANO_INSTALL_DIR"]
        else:
            os.environ["PEANO_INSTALL_DIR"] = old


def gen_stripe(out):
    """air.generators.g2's microkernel gemm_stripe and its cast gemm_stripe_cast for the TM x TN C tile."""
    with peano_env():
        return str(
            assemble_g2(
                Path(out) / "kernel.o",
                "--m",
                TM,
                "--k",
                TK,
                "--n",
                TN,
                "--half",
                TM * TN // 2,
                "--max-bundles",
                3000,
                "--sim",
            )
        )


def toolchain_key():
    """The Peano a generated object is assembled by (its llvm-aie version and where it is): a cached object is
    reused only from the same one."""
    import importlib.metadata

    from triton.backends.amd_triton_npu.driver import find_peano_root

    try:
        version = importlib.metadata.version("llvm-aie")
    except importlib.metadata.PackageNotFoundError:
        version = ""
    return version, os.path.realpath(find_peano_root())


def sources_key(paths):
    """The content of the generator sources `paths` (none, or one missing, is an
    error: a key without them would keep an object across a change of them)."""
    import hashlib

    paths = list(paths)
    if not paths or not all(Path(p).is_file() for p in paths):
        raise FileNotFoundError(f"generator sources missing: {paths}")
    h = hashlib.sha256()
    for p in paths:
        h.update(Path(p).read_bytes())
    return h.hexdigest()[:16]


OBJ = air.objects(
    "gemm_stripe",
    gen_stripe,
    key=(
        TM,
        TN,
        TK,
        sources_key([GENERATORS / "g2.py", GENERATORS / "sim3.py"]),
        toolchain_key(),
    ),
)
A_STRIP = TM * TK * 9 // 8  # bytes of A per K step (bfp16: 9 bytes per 8 values)
B_TILE = TN * TK * 9 // 8
C_TILE = TM * TN
STRIPE = tl.constexpr(
    air.extern(
        "gemm_stripe",
        OBJ,
        [
            air.buffer(A_STRIP, tl.int8),
            air.buffer(B_TILE, tl.int8),
            air.buffer(C_TILE * 4, tl.int8),
            tl.int32,
            tl.int32,
            tl.int32,
        ],
        no_lock_acquires=True,
        spread_operands_across_banks=True,
    )
)
CAST = tl.constexpr(
    air.extern(
        "gemm_stripe_cast",
        OBJ,
        [air.buffer(C_TILE * 4, tl.int8), air.buffer(C_TILE * 4, tl.int8), tl.int32],
        no_lock_acquires=True,
    )
)


@triton.jit
def core(
    ks,
    gn,
    GM: tl.constexpr,
    CT: tl.constexpr,
    BT: tl.constexpr,
    AS: tl.constexpr,
    NHALF: tl.constexpr,
):
    """A core: per pass, (ks // 2) * 2 K steps of one B tile and one A strip into the f32 C tile (the first K step
    writes it), then the tile cast to bf16 in place and its first half sent."""
    tx = air.herd_id(0)
    ty = air.herd_id(1)
    acc = air.alloc([CT * 4], tl.int8, memory_space=air.L1)
    for _p in range(gn * GM):
        # one A and one B buffer per K step; an even run-time trip count, so AIR's ping-pong doubles them
        for kk in range((ks // 2) * 2):
            b1 = air.alloc([BT], tl.int8, memory_space=air.L1)
            a1 = air.alloc([AS], tl.int8, memory_space=air.L1)
            air.ChannelGet("Bin", b1, indices=[tx, ty], sizes=[BT])
            air.ChannelGet("Ain", a1, indices=[tx, ty], sizes=[AS])
            air.call(STRIPE, a1, b1, acc, 0, NHALF, (kk == 0).to(tl.int32))
        air.call(CAST, acc, acc, CT)
        air.ChannelPut("Cout", acc, indices=[tx, ty], sizes=[CT * 2])


@triton.jit
def _b_chunks(ks, q: tl.constexpr, NCH: tl.constexpr):
    """Held B chunk q's K steps: ks // nch, + 1 for the first ks % nch chunks."""
    return (ks + (NCH - 1 - q)) // NCH


@triton.jit
def _load(
    l2b,
    ks,
    n,
    OFF: tl.constexpr,
    OFFS: tl.constexpr,
    HN: tl.constexpr,
    NCH: tl.constexpr,
    BT: tl.constexpr,
):
    """rt_gemm.emit's load(n) for the columns of offset OFF: their chunks of one column group from DDR, then sent
    to the n passes the group serves."""
    for x in tl.static_range(HN):
        if OFFS[x] == OFF:
            for q in tl.static_range(NCH):
                air.ChannelGet(
                    "BinL2",
                    l2b[x * NCH + q],
                    indices=[x],
                    offsets=[0, 0],
                    sizes=[_b_chunks(ks, q, NCH), BT],
                    strides=[BT, 1],
                )
    for _i in range(n):
        for x in tl.static_range(HN):
            if OFFS[x] == OFF:
                for q in tl.static_range(NCH):
                    air.ChannelPut(
                        "Bin",
                        l2b[x * NCH + q],
                        indices=[x, 0],
                        offsets=[0, 0],
                        sizes=[_b_chunks(ks, q, NCH), BT],
                        strides=[BT, 1],
                    )


@triton.jit
def _window(
    A,
    B,
    C,
    ks,
    mr,
    nb,
    kb,
    w,
    nxt,
    LAST: tl.constexpr,
    OFFS: tl.constexpr,
    HN: tl.constexpr,
    HM: tl.constexpr,
    GM: tl.constexpr,
    KT: tl.constexpr,
    AS: tl.constexpr,
    BT: tl.constexpr,
    CR: tl.constexpr,
    MG: tl.constexpr,
):
    """rt_gemm.emit's window(w, nxt, last): the window's C drains, each column's next B group, the window's A."""
    for x in tl.static_range(HN):
        for v in range(GM - OFFS[x]):
            air.ChannelGet(
                "CoutL3",
                C,
                indices=[x],
                offsets=[nb + w, x, mr + v, 0],
                sizes=[1, 1, 1, CR],
                strides=[HN * MG * CR, MG * CR, CR, 1],
            )
        if OFFS[x] != 0:
            for v in range(OFFS[x]):
                air.ChannelGet(
                    "CoutL3",
                    C,
                    indices=[x],
                    offsets=[nb + nxt, x, mr + GM - OFFS[x] + v, 0],
                    sizes=[1, 1, 1, CR],
                    strides=[HN * MG * CR, MG * CR, CR, 1],
                )
    for x in tl.static_range(HN):
        if OFFS[x] != 0 or not LAST:
            air.ChannelPut(
                "BinL2",
                B,
                indices=[x],
                offsets=[nb + nxt, x, kb, 0],
                sizes=[1, 1, ks, BT],
                strides=[HN * KT * BT, KT * BT, BT, 1],
            )
    for i in range(GM):
        for y in tl.static_range(HM):
            air.ChannelPut(
                "AinL2",
                A,
                indices=[y],
                offsets=[mr * HM + i * HM + y, kb, 0],
                sizes=[1, ks, AS],
                strides=[KT * AS, AS, 1],
            )


@triton.jit(do_not_specialize=["ks", "gn", "mr", "nb", "kb"])
def gemm(
    A,
    B,
    C,
    ks,
    gn,
    mr,
    nb,
    kb,
    HN: tl.constexpr,
    HM: tl.constexpr,
    GM: tl.constexpr,
    NCH: tl.constexpr,
    NA: tl.constexpr,
    OFFS: tl.constexpr,
    UOFFS: tl.constexpr,
    NOFF: tl.constexpr,
    CHKS: tl.constexpr,
    KT: tl.constexpr,
    MG: tl.constexpr,
    M2: tl.constexpr,
    N2: tl.constexpr,
    S: tl.constexpr,
):
    """rt_gemm.emit for one chunk of rows (bf16 C); OFFS the columns' offsets, UOFFS
    their distinct values sorted: A [M max / tm][KT][strip], B [N max / (hn tn)][hn][KT]
    [tile] (bfp16 bytes), C [N max / (hn tn)][hn][MG][hm tm tn] (bf16); KT the build's K
    max / 64, MG its M max / (hm tm)."""
    # rt_gemm.build's XRTBackend: no L2 ping-pong (the memtile rings are the design's), the feeds as written
    air.backend(
        omit_pingpong="L2",
        unroll_feed_loops=False,
        merge_contiguous_feeds=False,
        stack_size=2048,
    )
    CT: tl.constexpr = 64 * 112
    BT: tl.constexpr = 112 * 64 * 9 // 8
    AS: tl.constexpr = 64 * 64 * 9 // 8
    CR: tl.constexpr = HM * CT  # a row group's C, elements
    Q: tl.constexpr = CT // (M2 * 2)  # a C half-row run (896)
    air.Channel("Bin", size=[HN, 1], broadcast_shape=[HN, HM])
    air.Channel("Ain", size=[1, HM], broadcast_shape=[HN, HM])
    air.Channel("Cout", size=[HN, HM])
    air.Channel("AinL2", size=[HM])
    air.Channel("BinL2", size=[HN])
    air.Channel("CoutL3", size=[HN])
    for wave in range(1):
        l2a = ()
        for y in tl.static_range(HM):
            for u in tl.static_range(NA):
                l2a = l2a + (
                    air.alloc([AS], tl.int8, memory_space=air.L2, memtile_col=y),
                )
        l2b = ()
        for x in tl.static_range(HN):
            for q in tl.static_range(NCH):
                l2b = l2b + (
                    air.alloc(
                        [CHKS[q], BT], tl.int8, memory_space=air.L2, memtile_col=x
                    ),
                )
        l2c = ()
        for x in tl.static_range(HN):
            l2c = l2c + (
                air.alloc([1, HM, CT], tl.int16, memory_space=air.L2, memtile_col=x),
            )

        # Memtile side. C: the core's tile is [m1][m2][n2 n1 m0 n0]; the memtile writes it as [m2][m1][n2 n1 m0
        # n0] and reads it out row-major.
        for _p in range(gn * GM):
            for x in tl.static_range(HN):
                for y in tl.static_range(HM):
                    air.ChannelGet(
                        "Cout",
                        l2c[x],
                        indices=[x, y],
                        offsets=[0, 0, 0, y * CT],
                        sizes=[2, 1, M2, Q],
                        strides=[Q, HM * CT, 2 * Q, 1],
                    )
            for x in tl.static_range(HN):
                air.ChannelPut(
                    "CoutL3",
                    l2c[x],
                    indices=[x],
                    offsets=[0, 0, 0, 0],
                    sizes=[HM * 64 // 8, 8, N2 * 2, 8],
                    strides=[N2 * 2 * 64, 8, 64, 1],
                )
        # B: per offset (sorted), the columns of that offset load each column group once and send it to every
        # pass of the group; an offset column first part of group 0, the other groups, then the rest of group 0
        for oi in tl.static_range(NOFF):
            if UOFFS[oi] == 0:
                for _g in range(gn):
                    _load(l2b, ks, GM, UOFFS[oi], OFFS, HN, NCH, BT)
            else:
                _load(l2b, ks, GM - UOFFS[oi], UOFFS[oi], OFFS, HN, NCH, BT)
                for _g in range(gn - 1):
                    _load(l2b, ks, GM, UOFFS[oi], OFFS, HN, NCH, BT)
                _load(l2b, ks, UOFFS[oi], UOFFS[oi], OFFS, HN, NCH, BT)
        # A: streamed in K steps through a ring of NA buffers
        for _p in range(gn * GM):
            for _kk in range(ks // 2):
                for u in tl.static_range(NA):
                    for y in tl.static_range(HM):
                        air.ChannelGet(
                            "AinL2",
                            l2a[y * NA + u],
                            indices=[y],
                            offsets=[0],
                            sizes=[AS],
                        )
                        air.ChannelPut(
                            "Ain",
                            l2a[y * NA + u],
                            indices=[0, y],
                            offsets=[0],
                            sizes=[AS],
                        )

        # DDR side: every column's first group, then one trip per window of GM passes
        for x in tl.static_range(HN):
            air.ChannelPut(
                "BinL2",
                B,
                indices=[x],
                offsets=[nb, x, kb, 0],
                sizes=[1, 1, ks, BT],
                strides=[HN * KT * BT, KT * BT, BT, 1],
            )
        for w in range(gn - 1):
            _window(
                A,
                B,
                C,
                ks,
                mr,
                nb,
                kb,
                w,
                w + 1,
                False,
                OFFS,
                HN,
                HM,
                GM,
                KT,
                AS,
                BT,
                CR,
                MG,
            )
        _window(
            A,
            B,
            C,
            ks,
            mr,
            nb,
            kb,
            gn - 1,
            0,
            True,
            OFFS,
            HN,
            HM,
            GM,
            KT,
            AS,
            BT,
            CR,
            MG,
        )

        air.herd(
            core, (ks, gn, GM, CT, BT, AS, M2 * N2 * 128), (HN, HM), S, name="herd"
        )


SCHEDULE = str(Path(__file__).with_name("core.mlir"))


def kernel_args(c, M, N, K):
    """The DDR buffers (torch, for tracing: only their types and sizes matter) and constexprs of `gemm` for
    mlir-air Config `c` of a chunk of M rows, N columns, K max: rt_gemm.tensors' shapes, flat.
    """
    import torch

    gn_max = N // (c.hn * c.tn)
    kt = K // c.tk
    A = torch.empty(M // c.tm * kt * c.a_strip, dtype=torch.int8)
    B = torch.empty(gn_max * c.hn * kt * c.b_tile, dtype=torch.int8)
    C = torch.empty(
        gn_max * c.hn * (M // (c.hm * c.tm)) * c.hm * c.c_tile, dtype=torch.int16
    )
    offs = tuple(c.col_offset(x) for x in range(c.hn))
    kw = dict(
        HN=c.hn,
        HM=c.hm,
        GM=c.gm,
        NCH=c.nch,
        NA=c.na,
        OFFS=offs,
        UOFFS=tuple(sorted(set(offs))),
        NOFF=len(set(offs)),
        CHKS=tuple(c.chks),
        KT=kt,
        MG=M // (c.hm * c.tm),
        M2=c.m2,
        N2=c.n2,
        S=SCHEDULE,
    )
    return (A, B, C), kw


def superkernel(c, M, N, K, proj):
    """The superkernel `gemm` for Config `c` (M rows, N columns, K max) read into a Superkernel in `proj`."""
    from triton.backends.amd_triton_npu.config import config_context
    from triton.backends.amd_triton_npu.driver_scope import driver_scope
    from triton.backends.amd_triton_npu.superkernel_jit import read

    bufs, kw = kernel_args(c, M, N, K)
    with config_context(bf16_emulation=False):
        with driver_scope("npu"), config_context(compile_only=True):
            ck = gemm.warmup(*bufs, 2, 2, 0, 0, 0, grid=(1,), **kw)
        ttir = ck.asm["ttsharedir"]
        ttir = ttir.decode() if isinstance(ttir, bytes) else ttir
        return read(ttir, str(proj), ck.metadata.enable_fp_fusion)[0]


def build(out_dir, M, kinds):
    """mlir-air's rt_gemm build from the Triton superkernel: the GEMMs `kinds` ((kind, K piece, N,
    K) each) for chunks of M rows in one xclbin out_dir / gemm_m<M>.xclbin, each kind's TXN builder
    gemm_m<M>_<kind>.txn.h, and gemm_m<M>.kernels.json mapping each kind to the kernel it runs on (a kind whose
    array configuration is an earlier kind's runs on that kind's kernel; the first is MLIR_AIE).
    """
    import json
    import shutil

    from triton.backends.amd_triton_npu.superkernel_jit import _aircc_options

    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    xclbin = out / f"gemm_m{M}.xclbin"
    prev, pdis, kmap = "", {}, {}
    for kind, KP, N, K in kinds:
        c = Config(M, KP, N)
        assert (c.tm, c.tn, c.tk) == (TM, TN, TK), (c.tm, c.tn, c.tk)
        sk = superkernel(c, M, N, K, out / f"work_{kind}_m{M}")
        kname = f"gemm_{kind}" if prev else "MLIR_AIE"
        opts = _aircc_options(sk.backend)
        naming = [
            "--xclbin-kernel-name",
            kname,
            "--xclbin-instance-name",
            f"gemm_{kind}",
            "--xclbin-kernel-id",
            hex(0x901 + len(pdis)),
        ]
        if prev:
            naming += ["--xclbin-input", prev]
        bin_path, header = sk.compile(
            runtime_loop_tiling_sizes=(),
            extra_args=(*opts["extra_args"], *naming),
            stack_size=opts.get("stack_size", 2048),
            feed_args=opts["feed_args"],
        )
        shutil.copy(header, out / f"gemm_m{M}_{kind}.txn.h")
        pdi = (Path(sk.proj) / "air_project" / "seg.pdi").read_bytes()
        if pdi in pdis:
            kmap[kind] = pdis[pdi]
        else:
            pdis[pdi] = kmap[kind] = kname
            prev = str(bin_path)
    shutil.copy(prev, xclbin)
    xclbin.with_suffix(".kernels.json").write_text(json.dumps(kmap))
    return xclbin
