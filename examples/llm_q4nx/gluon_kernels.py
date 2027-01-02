# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Gluon kernels for the iGPU decode: the multi-row Codec M GEMV on RDNA3's matrix
cores.

A speculative decode verifies a handful of rows at once, and
`gpu_kernels.gemv_rows_q4nx` takes them against a weight's one read; past a few rows its
per-row products stop fitting in registers. Here the rows (up to `ROWS_MAX`) are a
WMMA's 16-row operand instead, so a chunk of weights costs the same whatever the row
count.

The WMMA takes bf16, and a 4-bit code is one with no rounding: `q | 0x4300` is the bf16
`128 + q`. The extra 128 times the activations' group sum is taken back with the min,
whose term multiplies that sum anyway, so the products are the one-row GEMV's -- bf16
activations times exact codes, accumulated in f32.

A weight word holds 8 codes, two columns a byte. Shifting it by 0, 8, 4 and 12 and
masking two nibbles gives four bf16 pairs, one mask apiece, in the column order 0, 4, 2,
6, 1, 5, 3, 7; `_rows_prep_kernel` writes the activations in that order, with their
group sums, once per GEMV.

Gluon is Triton's experimental layout-explicit frontend; `available()` says whether this
Triton has it and the device is an RDNA3 part.
"""

import functools

import torch
import triton
import triton.language as tl

try:
    from triton.experimental import gluon
    from triton.experimental.gluon import language as gl
except ImportError:  # a Triton without Gluon
    gluon = None

#: rows one launch takes: the WMMA's M
ROWS_MAX = 16
#: programs a GEMV aims for before it splits K (the Triton multi-row GEMV's figure)
_SPLIT_CAP = 1024


@functools.lru_cache(maxsize=None)
def available(device):
    """Gluon with the RDNA3 WMMA, on an RDNA3 (gfx11) device."""
    if gluon is None or not hasattr(gl.amd, "rdna3"):
        return False
    arch = getattr(torch.cuda.get_device_properties(device), "gcnArchName", "")
    return arch.startswith("gfx11")


@triton.jit
def _rows_prep_kernel(X, XP, XS, K, C2, KC, GLU_IN: tl.constexpr):
    """A chunk (256 columns) of row `m` as the WMMA GEMV reads it: bf16, each 8 columns
    in the order 0, 4, 2, 6, 1, 5, 3, 7 (the bit reversal of 3 bits), and each 32
    columns' sum of the bf16 values. With `GLU_IN`, the row is gate|up and the
    activation is act(gate) * up, as `gpu_kernels._geglu_kernel` computes it.
    """
    m = tl.program_id(0)
    j = tl.program_id(1)
    p = tl.arange(0, 256)
    col = j * 256 + (p & ~7) + ((p & 1) << 2) + (p & 2) + ((p >> 2) & 1)
    if GLU_IN:
        g = tl.load(X + m * 2 * K + col).to(tl.float32)
        u = tl.load(X + m * 2 * K + K + col).to(tl.float32)
        x = g * tl.sigmoid(C2 * (g + KC * g * g * g)) * u
    else:
        x = tl.load(X + m * K + col).to(tl.float32)
    xb = x.to(tl.bfloat16)
    tl.store(XP + m * K + j * 256 + p, xb)
    xs = tl.sum(tl.reshape(xb.to(tl.float32), (8, 32)), 1)
    tl.store(XS + m * (K // 32) + j * 8 + tl.arange(0, 8), xs)


if gluon is not None:

    @gluon.jit
    def _codes_bf16(w, BL: gl.constexpr):
        """Words [2, N] of N rows' codes -> [16, N] bf16 `128 + q`, K in the prepared
        column order.
        """
        r0 = (w & 0x000F000F) | 0x43004300
        r1 = ((w >> 8) & 0x000F000F) | 0x43004300
        r2 = ((w >> 4) & 0x000F000F) | 0x43004300
        r3 = ((w >> 12) & 0x000F000F) | 0x43004300
        p0 = gl.join(r0.to(gl.int16), (r0 >> 16).to(gl.int16))
        p1 = gl.join(r1.to(gl.int16), (r1 >> 16).to(gl.int16))
        p2 = gl.join(r2.to(gl.int16), (r2 >> 16).to(gl.int16))
        p3 = gl.join(r3.to(gl.int16), (r3 >> 16).to(gl.int16))
        # [word, N, half, shift bit 3, shift bit 2]
        q = gl.join(gl.join(p0, p1), gl.join(p2, p3))
        q = q.permute(0, 4, 3, 2, 1).reshape((16, w.shape[1]))
        return gl.convert_layout(q.to(gl.bfloat16, bitcast=True), BL)

    @gluon.jit
    def _gemv_rows_wmma_kernel(
        XP,
        XS,
        W,
        C,
        M,
        N,
        NBJ,
        J,
        SPLIT: gl.constexpr,
        WL: gl.constexpr,
        LG: gl.constexpr,
        LS: gl.constexpr,
        SH: gl.constexpr,
    ):
        """One 32-row block of `[M, K] @ Codec M [N, K]^T` over `J` chunks, M <= 16.

        A chunk's codes are read coalesced (a row's 128 bytes by 8 lanes), the next
        chunk's while this one is taken, and pass through shared memory to reach the
        WMMA's operand layout (a row's group a lane). Rows past M read row M - 1 and are
        dropped at the store.
        """
        blk = gl.program_id(0)
        j0 = gl.program_id(1) * J
        K = NBJ * 256
        AL: gl.constexpr = gl.DotOperandLayout(0, WL, 16)
        BL: gl.constexpr = gl.DotOperandLayout(1, WL, 16)
        am = gl.minimum(gl.arange(0, 16, layout=gl.SliceLayout(1, AL)), M - 1)
        ak = gl.arange(0, 16, layout=gl.SliceLayout(0, AL))
        a_off = gl.expand_dims(am, 1) * K + gl.expand_dims(ak, 0)
        om = gl.arange(0, 16, layout=gl.SliceLayout(1, WL))
        rr = gl.arange(0, 32, layout=gl.SliceLayout(0, WL))
        xs_off = gl.minimum(om, M - 1) * (K // 32)
        # the codes as int32 words: a chunk is 1152 words, a row's codes 32 of them,
        # from word 128
        gr = gl.arange(0, 32, layout=gl.SliceLayout(1, LG))
        gw = gl.arange(0, 32, layout=gl.SliceLayout(0, LG))
        g_off = gl.expand_dims((blk * NBJ).to(gl.int64) * 1152 + gr * 32 + 128, 1)
        g_off = g_off + gl.expand_dims(gw, 0)
        Wi = W.to(gl.pointer_type(gl.int32))
        smem = gl.allocate_shared_memory(gl.int32, [32, 32], SH)
        tile = gl.load(Wi + j0 * 1152 + g_off)
        total = gl.zeros([16, 32], gl.float32, WL)
        for j in range(j0, j0 + J):
            gl.barrier()
            smem.store(tile)
            tile = gl.load(Wi + gl.minimum(j + 1, j0 + J - 1) * 1152 + g_off)
            gl.barrier()
            base = W + (blk * NBJ + j).to(gl.int64) * 4608
            # the rows' scales, as `gpu_kernels._codec_m_scales` reads them with WORDS
            wp = (base + 128 + rr * 12).to(gl.pointer_type(gl.int32))
            w0 = gl.load(wp)
            w1 = gl.load(wp + 1)
            w2 = gl.load(wp + 2)
            dp = base.to(gl.pointer_type(gl.float16))
            d = gl.load(dp + rr).to(gl.float32)
            dm = gl.load(dp + 32 + rr).to(gl.float32)
            for g in gl.static_range(8):
                codes = smem.slice(g * 4, 4, dim=1).load(LS).permute(1, 0)
                ca, cb = codes.reshape((2, 2, 32)).permute(1, 2, 0).split()
                xa = gl.load(XP + j * 256 + g * 32 + a_off)
                xb = gl.load(XP + j * 256 + g * 32 + 16 + a_off)
                p = gl.zeros([16, 32], gl.float32, WL)
                p = gl.amd.rdna3.wmma(xa, _codes_bf16(ca, BL), p)
                p = gl.amd.rdna3.wmma(xb, _codes_bf16(cb, BL), p)
                sh = 8 * (g % 4)
                if g < 4:
                    sc = (w0 >> sh) & 63
                    mn = (w1 >> sh) & 63
                else:
                    qa = (w1 >> sh) & 0xFF
                    qb = (w2 >> sh) & 0xFF
                    qc = (w0 >> sh) & 0xFF
                    sc = (qb & 15) | ((qc >> 6) << 4)
                    mn = (qb >> 4) | ((qa >> 6) << 4)
                s = d * sc.to(gl.float32)
                mi = -dm * mn.to(gl.float32) - 128.0 * s
                xs = gl.load(XS + xs_off + j * 8 + g)
                # one sum into the accumulator: two (`total += a; total += b`) keep
                # more registers live and cost the kernel occupancy
                mins = gl.expand_dims(xs, 1) * gl.expand_dims(mi, 0)
                total += p * gl.expand_dims(s, 0) + mins
        out = C + gl.expand_dims(om, 1) * N + blk * 32 + gl.expand_dims(rr, 0)
        mask = (gl.expand_dims(om, 1) < M) & (gl.expand_dims(rr, 0) >= 0)
        if SPLIT == 1:
            gl.store(out, total, mask=mask)
        else:
            gl.atomic_add(out, total, mask=mask, sem="relaxed")


@functools.lru_cache(maxsize=None)
def _layouts():
    """The kernel's layouts, for two warps: the WMMA result (a warp per 16 rows of the
    block), the coalesced load of a chunk's codes, a group's words read back a row a
    lane (lanes 16-31 repeating 0-15, as the WMMA's operand does), and the shared tile
    with each row padded by 4 words against bank conflicts.
    """
    wl = gl.amd.AMDWMMALayout(1, False, [[0, 1]])
    lg = gl.BlockedLayout([1, 4], [4, 8], [2, 1], [1, 0])
    ls = gl.DistributedLinearLayout(
        reg_bases=[[0, 1], [0, 2]],
        lane_bases=[[1, 0], [2, 0], [4, 0], [8, 0], [0, 0]],
        warp_bases=[[16, 0]],
        block_bases=[],
        shape=[32, 4],
    )
    sh = gl.PaddedSharedLayout.with_identity_for([[32, 4]], [32, 32], [1, 0])
    return wl, lg, ls, sh


def gemv_rows_wmma(x, w, glu_in=False, act=(1.0, 0.0)):
    """x: [M, K] (or [M, 2K] gate|up with `glu_in`, taken as act(gate) * up) -> [M, N]
    f32 against a Codec M `Q4NXWeight`, M <= ROWS_MAX. `act` is the GLU's (C2, KC), as
    `gpu_kernels._ACT` holds them.
    """
    M = x.shape[0]
    K = w.K
    if M > ROWS_MAX or x.shape[1] != K * (2 if glu_in else 1) or w.codec != "m":
        raise ValueError(f"{tuple(x.shape)} against a {w.codec} weight of K {K}")
    nblk, nbj = w.N // 32, K // 256
    x = x.contiguous()
    xp = torch.empty((M, K), dtype=torch.bfloat16, device=x.device)
    xs = torch.empty((M, K // 32), dtype=torch.float32, device=x.device)
    _rows_prep_kernel[(M, nbj)](x, xp, xs, K, *act, GLU_IN=glu_in)
    split = 1
    if nbj >= 24:
        split = max(
            (d for d in range(1, nbj + 1) if nbj % d == 0 and d * nblk <= _SPLIT_CAP),
            default=1,
        )
    out = (torch.zeros if split > 1 else torch.empty)(
        (M, w.N), dtype=torch.float32, device=x.device
    )
    wl, lg, ls, sh = _layouts()
    _gemv_rows_wmma_kernel[(nblk, split)](
        xp,
        xs,
        w.data,
        out,
        M,
        w.N,
        nbj,
        nbj // split,
        SPLIT=split,
        WL=wl,
        LG=lg,
        LS=ls,
        SH=sh,
        num_warps=2,
    )
    return out
