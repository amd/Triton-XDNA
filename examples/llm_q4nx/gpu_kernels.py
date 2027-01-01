# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""Triton kernels for the iGPU half of a hybrid run.

The GPU counterpart to `kernels.py`. Both exist because torch is this
repository's CPU reference, as `README.md` says, rather than how an example
computes on a device; `examples/gpt2` and `examples/qwen2_5` have had
`*_kernel_gpu` since they grew a GPU path.

The decode kernels take one row of activations, and that shapes them. Every
projection is a GEMV with nothing for `tl.dot` to contract over, and a forward
issues one per projection per layer, so launch count matters more than
arithmetic: `_gemv_kernel` reduces over K by hand, and the elementwise kernels
are written to fuse into as few launches as the forward allows.

The prefill kernels at the bottom take N > 1 and look nothing like them -- a
tiled `tl.dot`, and an attention carrying an online softmax so the score matrix
never exists at once.

Nothing that varies per call is a constexpr. A tile derived from the context
length, in particular, recompiles the kernel as the context grows.
"""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl

import gluon_kernels

#: The GeGLU constants, spelled as `kernels._geglu_kernel` spells them: `C2` is
#: *twice* sqrt(2/pi) because `tanh(z) = 2*sigmoid(2z) - 1` turns
#: gelu_pytorch_tanh into the exact `x * sigmoid(2z)`. Not an approximation, and
#: not a second definition -- mlir-air's decode runs gelu_tanh in its GLU
#: (fused_decode's lut_glu), and all three have to agree about the model.
_GELU_2C = 1.5957691216057308
_GELU_K = 0.044715

#: `(C2, KC)` per GLU activation. The kernels compute `x * sigmoid(C2 * (x +
#: KC * x^3))`: gelu_tanh at the constants above, SiLU at `(1, 0)`.
_ACT = {"gelu_tanh": (_GELU_2C, _GELU_K), "silu": (1.0, 0.0)}


def _pow2(n):
    return 1 << (max(int(n), 1) - 1).bit_length()


# ---------------------------------------------------------------------------
# Projections
# ---------------------------------------------------------------------------
@triton.jit
def _gemv_kernel(
    A,
    B,
    C,
    K,
    N,
    KS,
    stride_bk,
    stride_bn,
    U,
    C2,
    KC,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    A_PARTS: tl.constexpr,
    GLU: tl.constexpr,
):
    """`[1, K] @ [K, N] -> [1, N]`, f32 accumulation.

    A reduction over K rather than `tl.dot`: with one activation row there is
    no M to tile, and a dot would pad M to the hardware's minimum and throw the
    work away.

    Both of B's strides are taken rather than assuming the N axis is packed.
    The LM head is reached as `lm_head.T`, a transposed view whose *K* axis is
    the contiguous one; assuming otherwise reads the wrong elements and still
    produces plausible logits -- the decode ran and emitted fluent nonsense.

    Split-K, for the narrow projections that otherwise run as a handful of
    programs: grid axis 1 takes `KS` of the K range each and stores its
    partial row at `C + s * N`, unreduced. The consumer reduces them as it
    loads: `A_PARTS` rows of `A` are summed on the way in -- and, with `GLU`,
    the sum `a` is replaced by `gelu_tanh(a) * U`. Both are elementwise on the
    activation, so neither adds a serial step to this kernel.
    """
    pid_n = tl.program_id(0)
    s = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    k_end = tl.minimum(K, s * KS + KS)
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k0 in range(s * KS, k_end, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < k_end
        a = tl.zeros((BLOCK_K,), dtype=tl.float32)
        for p in tl.static_range(A_PARTS):
            a += tl.load(A + p * K + offs_k, mask=mask_k, other=0.0).to(tl.float32)
        if GLU:
            u = tl.load(U + offs_k, mask=mask_k, other=0.0).to(tl.float32)
            a = a * tl.sigmoid(C2 * (a + KC * a * a * a)) * u
        # Rounded to bf16 here rather than by the caller: see `gemv`.
        a = a.to(tl.bfloat16).to(tl.float32)
        b = tl.load(
            B + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn,
            mask=mask_k[:, None] & mask_n[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(a[:, None] * b, axis=0)
    tl.store(C + s * N + offs_n, acc, mask=mask_n)


def _gemv_blocks(K, N):
    """Tile for one GEMV. Measured on gfx1151, against torch as the baseline.

    A wide N wants a wide tile so the few programs each carry enough work; a
    deep K wants a deep one so the reduction loop is short. Picked from a sweep
    over (64..512) x (32..256) on the four shapes this model actually issues --
    `qkv`, `gate_up`, `down` and the head -- rather than autotuned, because
    `triton.autotune` runs every candidate on the first call of each shape and
    there are eight of them per token.

    The defaults this replaced (128, 64) were faster than torch on two of the
    four shapes and slower on the others; these beat it on all four.
    """
    return (512 if N >= 16384 else 64), (256 if K >= 8192 else 64)


def gemv(x, w, block_n=None, block_k=None, glu_up=None, split_k=1):
    """x: [1, K] -> [1, N] against w: [K, N]. f32 out, as `_mm` returns.

    `w` may be a transposed view -- the LM head is -- so its strides are read
    rather than assumed, and it is deliberately NOT forced contiguous: that
    would copy a 262144x1536 weight on every token.

    `split_k` > 1 returns `[split_k, N]` partial sums, unreduced; pass them
    straight on as the next GEMV's `x`, which sums the rows as it loads them.
    `glu_up` makes the activation `gelu_tanh(x) * glu_up`, applied after that
    sum -- the GeGLU fused into the consumer rather than the producer, which
    is what lets the producer split its K.
    """
    K, N = w.shape
    if block_n is None or block_k is None:
        bn, bk = _gemv_blocks(K, N)
        block_n = block_n or bn
        block_k = block_k or bk
    # bf16 in, f32 accumulation -- `LlamaPrefill._matmul` rounds the activation
    # before the product and the NPU GEMM does the same, so feeding f32 here
    # would make the GPU decode compute from different inputs than the path it
    # is meant to reproduce, and drift a token at a time. The rounding happens
    # in the kernel's load: a `.to(bfloat16)` here is a launch of its own, and
    # at one per GEMV it was ~250 launches a token.
    parts = x.shape[0] if x.dim() == 2 else 1
    x = x.contiguous()
    if x.numel() != parts * K:
        raise ValueError(f"activation {tuple(x.shape)} does not match K={K}")
    ks = triton.cdiv(triton.cdiv(K, split_k), block_k) * block_k
    out = torch.empty((split_k, N), dtype=torch.float32, device=x.device)
    _gemv_kernel[(triton.cdiv(N, block_n), split_k)](
        x,
        w,
        out,
        K,
        N,
        ks,
        w.stride(0),
        w.stride(1),
        glu_up.reshape(-1).contiguous() if glu_up is not None else out,
        _GELU_2C,
        _GELU_K,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        A_PARTS=parts,
        GLU=glu_up is not None,
    )
    return out


# ---------------------------------------------------------------------------
# Projections, W4A16: Q4NX Codec B read in place
# ---------------------------------------------------------------------------
#: Codec B chunk geometry, as mlir-air's `proj_qmm_pack` defines it. A chunk is
#: 32 output rows by 256 K columns, 5120 bytes: 256 bf16 scales, 256 bf16 mins
#: -- one per (32-column group, row), group-major -- then 4096 bytes of nibbles.
Q4NX_ROWS = 32
Q4NX_COLS = 256
Q4NX_CHUNK_BYTES = 5120

#: Codec K: the same chunk -- same geometry, same 4096 bytes of nibbles, byte
#: for byte -- with the per-(group, row) bf16 scale and min replaced by 6-bit
#: codes, 4608 bytes a chunk: 4.5 bits a weight, as llama.cpp's Q4_K, against
#: Codec B's 5.0. Both codes are LOGARITHMIC over a range stored per row:
#:
#:     scale = 2^(s_lo + k_s * (s_hi - s_lo) / 63)
#:     min   = -scale * 2^(r_lo + k_r * (r_hi - r_lo) / 63)
#:
#: the min as a ratio to its own group's scale. Each endpoint is one byte, a
#: log2 in 1/16-octave steps (scales from 2^-16, ratios from 2^-8), rounded
#: outward so the range brackets the row.
#:
#:     [0, 128)     per row, 4 bytes: s_lo, s_hi, r_lo, r_hi
#:     [128, 384)   low 8 bits of each (group, row)'s 12-bit code k_s | k_r << 6
#:     [384, 512)   high 4 bits of the same, two per byte
#:     [512, 4608)  the Codec B nibbles, unchanged
#:
#: (group, row) is at `v = 32 * group + row`, Codec B's own scale order, so
#: both codecs index the same way. Laid out for the kernel: a thread needs one
#: 32-bit load for its row's endpoints and two byte loads for its code, where
#: a plane per field took eight. Lossy; see `Q4NXWeight.to_codec_k` for how
#: much and why this encoding.
Q4K_CHUNK_BYTES = 4608
#: Codec R: Codec B's chunk -- same 32 x 256 geometry, same 5120 bytes, same
#: chunk order -- laid out by row inside, for the iGPU (`to_codec_r`):
#:
#:     [0, 512)      scales, bf16 [32 rows][8 groups]
#:     [512, 1024)   mins, the same
#:     [1024, 5120)  nibbles, [32 rows][128 bytes]; byte i of a row holds
#:                   columns 2i (low) and 2i + 1 (high)
#:
#: Codec B packs two rows into a byte and 16 rows per column, which is what
#: the NPU's 32-lane MAC wants. On the iGPU it spreads a thread's codes over
#: rows, so the K reduction crosses lanes and every weight is scaled on its
#: own. By row, a thread's codes run along K: a group's 32 products are
#: summed in registers and scaled once, and a GEMM tile decodes without
#: moving codes between lanes. Keeping the chunks, rather than whole rows,
#: keeps each program's reads contiguous: a flat row-major matrix had a
#: program reading 32 rows K/2 bytes apart and ran 25% slower.
Q4NX_R = "r"
#: Codec M: llama.cpp's Q4_K (the blocks a GGUF holds, 144 bytes a row's 256
#: columns) in Codec R's row layout, 4608 bytes for 32 rows by 256 columns:
#:
#:     [0, 64)       d, f16 [32 rows]         a row's scale of scales
#:     [64, 128)     dmin, f16 [32 rows]      a row's scale of mins
#:     [128, 512)    [32 rows][12 bytes]      the 8 groups' 6-bit scales and
#:                                            mins, as llama.cpp packs them
#:     [512, 4608)   nibbles as Codec R's
#:
#: weight = d * sc * q - dmin * m: the same values and bytes as the GGUF's,
#: 4.5 bits a weight. `q4k_to_codec_m` converts the blocks.
Q4KM_CHUNK_BYTES = 4608
#: Where the endpoint bytes' log2 scales start: scales from 2^-16, ratios 2^-8.
_Q4K_S_OFF = 16.0
_Q4K_R_OFF = 8.0


def _chunks_to_r(c):
    """Codec B chunks `[nb, 5120]` uint8 -> the same chunks in Codec R."""
    nb = c.shape[0]
    # scales and mins: [grp][g][r] -> [g][r][grp], i.e. [row][grp]
    sm = c[:, :1024].reshape(nb, 2, 8, 2, 16, 2).permute(0, 1, 3, 4, 2, 5)
    # byte (g, col, k) holds rows 16g + 2k (low) and 16g + 2k + 1 (high)
    b = c[:, 1024:].reshape(nb, 2, 256, 8)
    q = torch.stack([b & 0xF, b >> 4], -1).view(nb, 2, 256, 16)
    q = q.permute(0, 1, 3, 2).reshape(nb, 32, 256)
    nib = q[..., 0::2] | (q[..., 1::2] << 4)
    return torch.cat([sm.reshape(nb, 1024), nib.reshape(nb, 4096)], 1)


class Q4NXWeight:
    """A Codec B projection `[N, K]` (y = W x), kept packed on the device.

    `data` is the bundle's chunks verbatim, as uint8, in the bundle's
    block-major order: chunk `i * (K // 256) + j` covers output rows
    `[32i, 32i + 32)` and K columns `[256j, 256j + 256)`. That order is also
    what makes fusing projections free -- stacking two matrices along N is
    concatenating their chunk arrays, so Q|K|V and gate|up need no repacking.
    """

    def __init__(self, data, N, K, codec="b"):
        if N % Q4NX_ROWS or K % Q4NX_COLS:
            raise ValueError(f"Codec B needs N % 32 == K % 256 == 0, got {N}x{K}")
        chunk = {
            "b": Q4NX_CHUNK_BYTES,
            "k": Q4K_CHUNK_BYTES,
            "r": Q4NX_CHUNK_BYTES,
            "m": Q4KM_CHUNK_BYTES,
        }[codec]
        nb = (N // Q4NX_ROWS) * (K // Q4NX_COLS)
        if data.numel() != nb * chunk or data.dtype != torch.uint8:
            raise ValueError(
                f"{N}x{K} is {nb} chunks = {nb * chunk} bytes of uint8, "
                f"got {data.numel()} of {data.dtype}"
            )
        self.data, self.N, self.K, self.codec = data, N, K, codec
        self.chunk_bytes = chunk

    @property
    def shape(self):
        """`[K, N]`, the orientation `gemv` takes its bf16 weights in."""
        return (self.K, self.N)

    def to(self, device):
        return Q4NXWeight(self.data.to(device), self.N, self.K, self.codec)

    def _scales_mins(self):
        """Per-chunk scale and min as float32 `[nb, 8 groups, 32 rows]`."""
        c = self.data.view(-1, self.chunk_bytes)
        if self.codec == "r":  # [row][grp] in the chunk: back to [grp][row]
            sm = (
                c[:, :1024].contiguous().view(torch.bfloat16).float().view(-1, 2, 32, 8)
            )
            return sm[:, 0].transpose(1, 2), sm[:, 1].transpose(1, 2)
        if self.codec == "b":
            sc = c[:, :512].contiguous().view(torch.bfloat16).float()
            mn = c[:, 512:1024].contiguous().view(torch.bfloat16).float()
            return sc.view(-1, 8, 32), mn.view(-1, 8, 32)
        e = c[:, :128].float().view(-1, 1, 32, 4) / 16  # [nb, 1, row, endpoint]
        s_lo, s_hi = e[..., 0] - _Q4K_S_OFF, e[..., 1] - _Q4K_S_OFF
        r_lo, r_hi = e[..., 2] - _Q4K_R_OFF, e[..., 3] - _Q4K_R_OFF
        hi = c[:, 384:512]
        hi = torch.stack([hi & 0xF, hi >> 4], -1).view(-1, 256)
        code = c[:, 128:384].int() | (hi.int() << 8)
        ks = (code & 63).float().view(-1, 8, 32)
        kr = (code >> 6).float().view(-1, 8, 32)
        sc = torch.exp2(s_lo + ks * ((s_hi - s_lo) / 63))
        return sc, -sc * torch.exp2(r_lo + kr * ((r_hi - r_lo) / 63))

    def to_codec_k(self):
        """This Codec B weight re-encoded as Codec K: 10% fewer bytes, lossy.

        The nibbles are kept byte for byte; only each chunk's scales and mins
        are requantized. Re-picking the 4-bit codes against the requantized
        scales moved <0.1% of them, so the codes stay the bundle's own.

        Why logarithmic, and why the min as a ratio: measured on the real
        bundle, in units of the RMS error Codec B's 4-bit codes already carry,

            Q4_K's rule (6-bit linear against the row max)      0.22
            6-bit linear scale, min as a ratio of its scale     0.13
            this encoding                                        0.08
            8-bit linear (4.625 bits a weight, for reference)    0.055

        Linear codes against the row maximum give a small-scale group a large
        relative error, and a linear min is quantized against the row's
        largest min -- which can exceed a small group's whole step. On the
        decode, the Q4_K rule cost KL 1.4e-2 against Codec B; nearly all of it
        from the projections, not the LM head.

        Codec B's mins are all <= 0 in this model (so the ratio is positive);
        a positive one raises rather than being clipped.
        """
        if self.codec != "b":
            raise ValueError(f"already codec {self.codec!r}")
        sc, mn = self._scales_mins()
        if (mn > 0).any():
            raise ValueError("a positive Codec B min: Codec K stores -min / scale")

        def log_code(x, off):
            lx = torch.log2(x.clamp(min=2.0**-off))
            lo = torch.floor((lx.amin(1, keepdim=True) + off) * 16).clamp(0, 255)
            hi = torch.ceil((lx.amax(1, keepdim=True) + off) * 16).clamp(0, 255)
            step = ((hi - lo) / 16 / 63).clamp(min=1e-9)
            k = torch.round((lx - (lo / 16 - off)) / step).clamp(0, 63)
            return lo.to(torch.uint8), hi.to(torch.uint8), k.to(torch.uint8)

        s_lo, s_hi, ks = log_code(sc, _Q4K_S_OFF)
        r_lo, r_hi, kr = log_code(-mn / sc.clamp(min=2.0**-_Q4K_S_OFF), _Q4K_R_OFF)
        code = ks.view(-1, 256).int() | (kr.view(-1, 256).int() << 6)
        hi = (code >> 8).to(torch.uint8)
        ends = torch.stack([s_lo, s_hi, r_lo, r_hi], -1).view(-1, 128)
        c = self.data.view(-1, Q4NX_CHUNK_BYTES)
        out = torch.cat(
            [
                ends,
                (code & 0xFF).to(torch.uint8),
                hi[:, 0::2] | (hi[:, 1::2] << 4),
                c[:, 1024:],
            ],
            1,
        )
        return Q4NXWeight(out.reshape(-1), self.N, self.K, "k")

    def to_codec_r(self):
        """This Codec B weight as Codec R: the same values, row-major in the chunk.

        Lossless, and the same bytes in the same chunk order; only the inside
        of each chunk moves. See `Q4NX_R` for the layout and why.
        """
        if self.codec != "b":
            raise ValueError(f"Codec R comes from codec 'b', this is {self.codec!r}")
        c = self.data.view(-1, Q4NX_CHUNK_BYTES)
        out = torch.empty_like(c)
        # A slice of chunks at a time: the nibbles widen to a byte each on the
        # way, which for the LM head at once was ~2 GB of temporaries. 16384
        # chunks, 80 MB: past glibc's 32 MB mmap threshold, so the temporaries
        # go back to the OS when freed rather than staying on the heap.
        n = 16384
        for i in range(0, c.shape[0], n):
            out[i : i + n] = _chunks_to_r(c[i : i + n])
        return Q4NXWeight(out.reshape(-1), self.N, self.K, "r")


def q4k_to_codec_m(blocks, N, K):
    """llama.cpp Q4_K blocks of 32 rows (uint8 `[N / 32, K / 256, 4608]`, a
    torch tensor: the 32 rows' 144-byte blocks one after the other -- f16 d
    and dmin, 12 scale bytes, 128 bytes of nibbles holding columns l and
    l + 32 of each 64) as a Codec M `Q4NXWeight`: the same values, the
    nibbles by column pair."""
    nb = blocks.shape[0] * blocks.shape[1]
    b = blocks.reshape(nb, 32, 144)
    out = torch.empty((nb, Q4KM_CHUNK_BYTES), dtype=torch.uint8, device=b.device)
    out[:, :64] = b[..., 0:2].reshape(nb, 64)
    out[:, 64:128] = b[..., 2:4].reshape(nb, 64)
    out[:, 128:512] = b[..., 4:16].reshape(nb, 384)
    n = 8192  # chunks at a time: the nibbles widen to a byte each on the way
    for i in range(0, nb, n):
        qs = b[i : i + n, :, 16:].reshape(-1, 32, 4, 32)
        q = torch.stack([qs & 0xF, qs >> 4], 3).reshape(-1, 32, 256)  # by column
        out[i : i + n, 512:] = (q[..., 0::2] | (q[..., 1::2] << 4)).reshape(-1, 4096)
    return Q4NXWeight(out.reshape(-1), N, K, "m")


@triton.jit
def _q4k_scale_min(S, g):
    """A Q4_K row's 6-bit scale and min of group(s) `g` from its 12 scale
    bytes at `S` (llama.cpp's get_scale_min_k4), int32."""
    lo = g < 4
    qa = tl.load(S + g).to(tl.int32)
    qb = tl.load(S + g + 4).to(tl.int32)
    qc = tl.load(S + tl.where(lo, g, g - 4)).to(tl.int32)
    sc = tl.where(lo, qa & 63, (qb & 15) | ((qc >> 6) << 4))
    mn = tl.where(lo, qb & 63, (qb >> 4) | ((qa >> 6) << 4))
    return sc, mn


@triton.jit
def _codec_m_scales(base, rr, g, WORDS: tl.constexpr = False):
    """Codec M chunk `base`'s rows `rr` x groups `g`: (d * sc, -dmin * m), f32.

    With `WORDS` a row's 12 scale bytes are read as three 32-bit words, a
    load each for every row, and the groups' bytes shifted out of them (as
    llama.cpp's mul_mat_vec_q4_k reads them): in the 4-row GEMV a load per
    group's byte, gathered 12 bytes apart across the rows, was the slower;
    in the one-row GEMV the words were."""
    dp = base.to(tl.pointer_type(tl.float16))
    if WORDS:
        wp = (base + 128 + rr * 12).to(tl.pointer_type(tl.int32))
        w0, w1, w2 = tl.load(wp), tl.load(wp + 1), tl.load(wp + 2)
        lo = g < 4
        sh = 8 * (g % 4)
        qa = (tl.where(lo, w0, w1) >> sh) & 0xFF  # byte g
        qb = (tl.where(lo, w1, w2) >> sh) & 0xFF  # byte g + 4
        qc = (w0 >> sh) & 0xFF  # byte g - 4, for g >= 4
        sc = tl.where(lo, qa & 63, (qb & 15) | ((qc >> 6) << 4))
        mn = tl.where(lo, qb & 63, (qb >> 4) | ((qa >> 6) << 4))
    else:
        sc, mn = _q4k_scale_min(base + 128 + rr * 12, g)
    s = tl.load(dp + rr).to(tl.float32) * sc.to(tl.float32)
    m = -tl.load(dp + 32 + rr).to(tl.float32) * mn.to(tl.float32)
    return s, m


@triton.jit
def _q4nx_rows(
    X, W, blk, NBJ, j0, J, C2, KC, GLU_IN: tl.constexpr, CODEC_K: tl.constexpr
):
    """One 32-row block of `[1, K] @ Codec B [N, K]^T`, over chunks [j0, j0+J).

    Returns the block's partial rows as `[2, 16]` (row `16g + r`).

    The tile is `(g, grp, c, r)`: output row `16g + r`, K column `32grp + c`.
    Two facts about the chunk make that the natural shape:

    * the nibble byte at `(g, col, k)` holds rows `16g + 2k` (low) and
      `16g + 2k + 1` (high), so `join(lo, hi)` along `k` IS the row axis `r`,
      with no shuffle;
    * the scales and mins are `[grp][g][r]`, so they load as a contiguous
      `[2, 8, 1, 16]` and broadcast over `c`.

    Not split per 16-row half `g`, though the chunk would allow it without
    atomics: that doubles the program count and measured 1.16-1.41x faster in
    isolation, and 5% slower in the decode (in-process A/B, 48 tokens each).

    The first version indexed the scales per element instead, which compiled
    to ~65 two-byte gathers per thread per chunk and capped it at 15-32 GB/s;
    this one streams at the device's ~43 GB/s read ceiling on the large shapes.

    Every weight is `scale * q + min`, the codec's definition, accumulated
    elementwise across chunks with one cross-lane reduction at the end. The
    weights are not rounded to bf16 on the way, unlike the host-dequantized
    path -- so the two agree to ~1e-3 relative, not bitwise.

    `GLU_IN` takes `X` as a gate|up row, `[2K]`, and projects
    `gelu_tanh(gate) * up` -- the FFN's GeGLU, computed as each chunk of the
    activation is loaded. Elementwise, so it adds no serial step: fusing
    anything that needs a reduction (the RMSNorm, say) into this kernel's
    prologue or epilogue was measured slower than the launch it saved.
    """
    g = tl.arange(0, 2)[:, None, None, None]
    grp = tl.arange(0, 8)[None, :, None, None]
    c = tl.arange(0, 32)[None, None, :, None]
    k = tl.arange(0, 8)[None, None, None, :]
    r = tl.arange(0, 16)[None, None, None, :]
    boff = g * 2048 + (grp * 32 + c) * 8 + k  # [2, 8, 32, 8] nibble bytes
    soff = grp * 32 + g * 16 + r  # [2, 8, 1, 16] scales / mins
    xoff = grp * 32 + c  # [1, 8, 32, 1] activation
    acc = tl.zeros((2, 8, 32, 16), tl.float32)
    for jj in range(0, J):
        j = j0 + jj
        x = tl.load(X + j * 256 + xoff).to(tl.float32)
        if GLU_IN:
            u = tl.load(X + NBJ * 256 + j * 256 + xoff).to(tl.float32)
            x = x * tl.sigmoid(C2 * (x + KC * x * x * x)) * u
        x = x.to(tl.bfloat16).to(tl.float32)
        if CODEC_K:
            base = W + (blk * NBJ + j).to(tl.int64) * 4608
            ep = base.to(tl.pointer_type(tl.uint32))
            e = tl.load(ep + g * 16 + r)  # [2, 1, 1, 16]: this row's endpoints
            s_lo = (e & 0xFF).to(tl.float32) / 16 - 16.0
            s_st = (((e >> 8) & 0xFF).to(tl.float32) / 16 - 16.0 - s_lo) / 63
            r_lo = ((e >> 16) & 0xFF).to(tl.float32) / 16 - 8.0
            r_st = ((e >> 24).to(tl.float32) / 16 - 8.0 - r_lo) / 63
            hi = (tl.load(base + 384 + soff // 2) >> ((soff % 2) * 4)) & 0xF
            code = tl.load(base + 128 + soff).to(tl.int32) | (hi.to(tl.int32) << 8)
            ks = code & 63
            kr = code >> 6
            s = tl.exp2(s_lo + ks.to(tl.float32) * s_st)
            m = -s * tl.exp2(r_lo + kr.to(tl.float32) * r_st)
            b = tl.load(base + 512 + boff)
        else:
            base = W + (blk * NBJ + j).to(tl.int64) * 5120
            sp = base.to(tl.pointer_type(tl.bfloat16))
            s = tl.load(sp + soff).to(tl.float32)
            m = tl.load(sp + 256 + soff).to(tl.float32)
            b = tl.load(base + 1024 + boff)
        q = tl.reshape(tl.join(b & 0xF, b >> 4), (2, 8, 32, 16)).to(tl.float32)
        acc += x * (q * s + m)
    return tl.sum(tl.sum(acc, axis=2), axis=1)


@triton.jit
def _gemv_q4nx_kernel(
    X,
    W,
    C,
    NBJ,
    J_PER,
    C2,
    KC,
    SPLIT: tl.constexpr,
    GLU_IN: tl.constexpr,
    CODEC_K: tl.constexpr,
):
    """`[1, K] @ Codec B [N, K]^T -> [1, N]`, one program per 32 output rows.

    See `_q4nx_rows` for the tile. `SPLIT` > 1 gives each program `J_PER` of
    the row's `NBJ` chunks and reduces the partial rows with atomics into a
    zeroed `C`.
    """
    i = tl.program_id(0)
    js = tl.program_id(1)
    out = _q4nx_rows(X, W, i, NBJ, js * J_PER, J_PER, C2, KC, GLU_IN, CODEC_K)
    rows = i * 32 + tl.arange(0, 2)[:, None] * 16 + tl.arange(0, 16)[None, :]
    if SPLIT == 1:
        tl.store(C + rows, out)
    else:
        tl.atomic_add(C + rows, out, sem="relaxed")


def _q4nx_split(nbj):
    """Split-K for one GEMV: only on the deep `down` projections.

    Measured on gfx1103 over every shape this model issues. At N=1536 there
    are 48 row programs, too few to keep DRAM busy through a 24- or 48-chunk
    row; splitting it 4 or 8 ways took `down` from 30-37 to 38-39 GB/s. The
    other shapes gained under 0.05 ms or lost, once the zeroing launch the
    atomics need is paid for.

    Always a divisor of `nbj`: each split takes `nbj // split` chunks, so any
    remainder would be chunks no program reads. This model's `down` has 24 or
    48 and keeps its 4 and 8; a K of 6400 (25 chunks) does not split at all.
    """
    if nbj < 24:
        return 1
    split = min(8, nbj // 6)
    while nbj % split:
        split -= 1
    return split


def gemv_q4nx(x, w, glu_in=False, act="gelu_tanh"):
    """x: [1, K] -> [1, N] against a `Q4NXWeight`. f32 out, as `gemv` returns.

    The decode's weight-bound half at 5 bits a weight rather than 16: every
    projection it issues is a GEMV that streams its matrix once, so bytes are
    the cost, and reading the bundle's own encoding cuts them 3.2x.

    `glu_in`: `x` is a gate|up row, `[1, 2K]`, and the product is taken
    against `act(gate) * up` -- the FFN's GLU, fused into the load. `act` is
    a key of `_ACT`.
    """
    # bf16-rounded in the kernel, as `gemv` does, and for the same reasons.
    x = x.reshape(-1).contiguous()
    if x.numel() != w.K * (2 if glu_in else 1):
        raise ValueError(f"activation is {x.numel()} wide, weight K is {w.K}")
    if w.codec in ("r", "m"):
        return _gemv_q4r(x, w, glu_in, act)
    nbj = w.K // Q4NX_COLS
    split = _q4nx_split(nbj)
    alloc = torch.zeros if split > 1 else torch.empty
    out = alloc(w.N, dtype=torch.float32, device=x.device)
    _gemv_q4nx_kernel[(w.N // Q4NX_ROWS, split)](
        x,
        w.data,
        out,
        nbj,
        nbj // split,
        *_ACT[act],
        SPLIT=split,
        GLU_IN=glu_in,
        CODEC_K=w.codec == "k",
        num_warps=8,
    )
    return out.reshape(1, w.N)


@triton.jit
def _q8_groups(x):
    """Quantize each row of `[R, 32]` f32 as llama.cpp's q8_1 does. Returns
    the rounded codes (still f32), `d = max|x| / 127` and `d * sum(codes)`."""
    d = tl.max(tl.abs(x), axis=1) / 127.0
    v = x * tl.where(d > 0, 1.0 / d, 0.0)[:, None]
    q = tl.where(v >= 0, tl.floor(v + 0.5), tl.ceil(v - 0.5))
    return q, d, d * tl.sum(q, axis=1)


@triton.jit
def _quant_q8_kernel(X, XQ, DX, XS, K, stride_xm, BLOCK: tl.constexpr):
    """`BLOCK` columns of one row to int8, plus each 32-group's scale and
    scaled sum. The scaled sum is what a Q4NX min gets multiplied by."""
    m = tl.program_id(0)
    kb = tl.program_id(1)
    NG: tl.constexpr = BLOCK // 32
    offs = kb * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + m * stride_xm + offs).to(tl.float32)
    q, d, xs = _q8_groups(tl.reshape(x, (NG, 32)))
    g = kb * NG + tl.arange(0, NG)
    tl.store(XQ + m * K + tl.reshape(offs, (NG, 32)), q.to(tl.int8))
    tl.store(DX + m * (K // 32) + g, d)
    tl.store(XS + m * (K // 32) + g, xs)


def quant_q8(x):
    """`[M, K]` -> `(xq, dx, xs)`: int8 `[M, K]`, and f32 `[M, K / 32]` with
    each group's scale and its scale times the sum of its codes."""
    M = x.shape[0]
    x = x.reshape(M, -1)
    if x.stride(1) != 1:
        x = x.contiguous()
    K = x.shape[1]
    # One program per 256 columns and no tail masking: Q4NX's K always is a
    # multiple of 256.
    if K % 256:
        raise ValueError(f"quant_q8 needs K % 256 == 0, got K={K}")
    xq = torch.empty((M, K), dtype=torch.int8, device=x.device)
    dx = torch.empty((M, K // 32), dtype=torch.float32, device=x.device)
    xs = torch.empty_like(dx)
    _quant_q8_kernel[(M, K // 256)](x, xq, dx, xs, K, x.stride(0), BLOCK=256)
    return xq, dx, xs


@triton.jit
def _w4a8_group(W, rb0, NBJ, k0, RB: tl.constexpr, CODEC_K: tl.constexpr):
    """Read one 32-wide K group of `RB` 32-row blocks, starting at block `rb0`.

    Returns the 4-bit codes as the int8 `[32, RB * 32]` operand of `tl.dot`,
    and the scale and min of each of the `RB * 32` rows. The nibble bytes are
    loaded column-major as `[32, RB, 2, 8]`, so `join(lo, hi)` reshapes to
    `[32, rows]` without a permute; row `32 rb + 16 g + 2 k + bit` is the
    chunk's own row order.
    """
    BN: tl.constexpr = RB * 32
    CHUNK: tl.constexpr = 4608 if CODEC_K else 5120
    NIB: tl.constexpr = 512 if CODEC_K else 1024
    j = k0 // 256
    c0 = k0 % 256
    c = tl.arange(0, 32)[:, None, None, None]
    rb = tl.arange(0, RB)[None, :, None, None]
    g = tl.arange(0, 2)[None, None, :, None]
    k = tl.arange(0, 8)[None, None, None, :]
    n = tl.arange(0, BN)
    rr = n % 32
    base = W + ((rb0 + rb) * NBJ + j).to(tl.int64) * CHUNK
    b = tl.load(base + NIB + g * 2048 + (c0 + c) * 8 + k)  # [32, RB, 2, 8]
    q = tl.reshape(tl.join(b & 0xF, b >> 4), (32, BN)).to(tl.int8)
    rbase = W + ((rb0 + n // 32) * NBJ + j).to(tl.int64) * CHUNK
    v = (c0 // 32) * 32 + rr
    if CODEC_K:
        e = tl.load((rbase + rr * 4).to(tl.pointer_type(tl.uint32)))
        s_lo = (e & 0xFF).to(tl.float32) / 16 - 16.0
        s_st = (((e >> 8) & 0xFF).to(tl.float32) / 16 - 16.0 - s_lo) / 63
        r_lo = ((e >> 16) & 0xFF).to(tl.float32) / 16 - 8.0
        r_st = ((e >> 24).to(tl.float32) / 16 - 8.0 - r_lo) / 63
        hi = (tl.load(rbase + 384 + v // 2) >> ((v % 2) * 4)) & 0xF
        code = tl.load(rbase + 128 + v).to(tl.int32) | (hi.to(tl.int32) << 8)
        s = tl.exp2(s_lo + (code & 63).to(tl.float32) * s_st)
        mn = -s * tl.exp2(r_lo + (code >> 6).to(tl.float32) * r_st)
    else:
        sp = rbase.to(tl.pointer_type(tl.bfloat16))
        s = tl.load(sp + v).to(tl.float32)
        mn = tl.load(sp + 256 + v).to(tl.float32)
    return q, s, mn


@triton.jit
def _w4a8_step(
    acc, xq, dx, xs, W, rb0, NBJ, k0, RB: tl.constexpr, CODEC_K: tl.constexpr
):
    """`acc += dx * s * (xq @ q) + xs * mn` for one 32-wide K group."""
    q, s, mn = _w4a8_group(W, rb0, NBJ, k0, RB, CODEC_K)
    isum = tl.dot(xq, q).to(tl.float32)
    return acc + isum * dx[:, None] * s[None, :] + xs[:, None] * mn[None, :]


# `M` is the prompt length: it must not specialize.
@triton.jit(do_not_specialize=["M"])
def _gemm_w4a8_kernel(
    XQ,
    DX,
    XS,
    W,
    C,
    M,
    NBJ,
    stride_cm,
    BM: tl.constexpr,
    RB: tl.constexpr,
    CODEC_K: tl.constexpr,
):
    """`q8 [M, K] @ Codec B/K [N, K]^T -> [M, N]` without dequantizing.

    This is how llama.cpp's Vulkan backend multiplies q4_K in a prefill
    (`mul_mmq.comp`). Per 32-wide K group, the 4-bit codes are dotted with the
    int8 activation and the scale and min are applied once:

        out += dx * s * sum(q * xq)  +  (dx * sum(xq)) * mn

    For `w = q * s + mn` this is exact apart from the activation's rounding.
    Q4NX stores one scale and one min per row per 32 columns, so the identity
    applies directly. The int8 `tl.dot` lowers to `v_wmma_i32_16x16x16_iu8`
    on gfx11.

    A program covers `BM` tokens and `RB` 32-row blocks, one K group per step.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    mask_m = offs_m < M
    BN: tl.constexpr = RB * 32
    KT = NBJ * 256
    KG = NBJ * 8
    xk = tl.arange(0, 32)
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(0, KT, 32):
        xq = tl.load(
            XQ + offs_m[:, None] * KT + k0 + xk[None, :], mask=mask_m[:, None], other=0
        )
        dx = tl.load(DX + offs_m * KG + k0 // 32, mask=mask_m, other=0.0)
        xs = tl.load(XS + offs_m * KG + k0 // 32, mask=mask_m, other=0.0)
        acc = _w4a8_step(acc, xq, dx, xs, W, pid_n * RB, NBJ, k0, RB, CODEC_K)
    offs_n = pid_n * BN + tl.arange(0, BN)
    tl.store(
        C + offs_m[:, None] * stride_cm + offs_n[None, :], acc, mask=mask_m[:, None]
    )


# `M` is the prompt length: it must not specialize.
@triton.jit(do_not_specialize=["M"])
def _gemm_w4a8_glu_q8_kernel(
    XQ,
    DX,
    XS,
    W,
    OQ,
    ODX,
    OXS,
    M,
    NBJ,
    UP_RB,
    C2,
    KC,
    BM: tl.constexpr,
    RB: tl.constexpr,
    CODEC_K: tl.constexpr,
):
    """The FFN's gate|up GEMM, its GeGLU, and the q8 input of the down GEMM.

    Without this, gate|up writes `[M, 2 * inter]` f32 and a separate pass
    reads it back for `gelu_tanh(gate) * up` and the quantization. Here each
    program computes the same `RB` row blocks of both halves (gate at block
    `pid_n * RB`, up `UP_RB` blocks further), so it has gate and up for the
    same output columns and writes the int8 result directly. Each 32-row
    block becomes one q8 group of the output.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    mask_m = offs_m < M
    BN: tl.constexpr = RB * 32
    KT = NBJ * 256
    KG = NBJ * 8
    xk = tl.arange(0, 32)
    acc_g = tl.zeros((BM, BN), tl.float32)
    acc_u = tl.zeros((BM, BN), tl.float32)
    for k0 in range(0, KT, 32):
        xq = tl.load(
            XQ + offs_m[:, None] * KT + k0 + xk[None, :], mask=mask_m[:, None], other=0
        )
        dx = tl.load(DX + offs_m * KG + k0 // 32, mask=mask_m, other=0.0)
        xs = tl.load(XS + offs_m * KG + k0 // 32, mask=mask_m, other=0.0)
        acc_g = _w4a8_step(acc_g, xq, dx, xs, W, pid_n * RB, NBJ, k0, RB, CODEC_K)
        acc_u = _w4a8_step(
            acc_u, xq, dx, xs, W, UP_RB + pid_n * RB, NBJ, k0, RB, CODEC_K
        )
    a = acc_g * tl.sigmoid(C2 * (acc_g + KC * acc_g * acc_g * acc_g)) * acc_u
    q, d, xsum = _q8_groups(tl.reshape(a, (BM * RB, 32)))
    inter = UP_RB * 32
    offs_n = pid_n * BN + tl.arange(0, BN)
    tl.store(
        OQ + offs_m[:, None] * inter + offs_n[None, :],
        tl.reshape(q, (BM, BN)).to(tl.int8),
        mask=mask_m[:, None],
    )
    grp = pid_n * RB + tl.arange(0, RB)
    tl.store(
        ODX + offs_m[:, None] * UP_RB + grp[None, :],
        tl.reshape(d, (BM, RB)),
        mask=mask_m[:, None],
    )
    tl.store(
        OXS + offs_m[:, None] * UP_RB + grp[None, :],
        tl.reshape(xsum, (BM, RB)),
        mask=mask_m[:, None],
    )


def gemm_w4a8(x, w):
    """x: [M, K] -> [M, N] f32 against a `Q4NXWeight`. The prefill's GEMM.

    The activation is quantized to int8 per 32 columns (`quant_q8`) before
    the multiply, as llama.cpp does, so the result is not bit-equal to a bf16
    GEMM on the dequantized weights. `x` may also be an already quantized
    `(xq, dx, xs)`, which is what `gemm_w4a8_glu_q8` returns.
    """
    if w.codec in ("r", "m"):
        return _gemm_q4r(x, w)
    xq, dx, xs = x if isinstance(x, tuple) else quant_q8(x)
    if xq.shape[1] != w.K:
        raise ValueError(f"activation is {tuple(xq.shape)}, weight K is {w.K}")
    M = xq.shape[0]
    # Tiles swept on gfx1103 over this model's shapes at M = 512.
    BM = min(64, max(16, _pow2(M)))
    RB = 4 if w.N % 128 == 0 else (2 if w.N % 64 == 0 else 1)
    out = torch.empty((M, w.N), dtype=torch.float32, device=xq.device)
    _gemm_w4a8_kernel[(triton.cdiv(M, BM), w.N // (32 * RB))](
        xq,
        dx,
        xs,
        w.data,
        out,
        M,
        w.K // Q4NX_COLS,
        out.stride(0),
        BM=BM,
        RB=RB,
        CODEC_K=w.codec == "k",
        num_warps=4,
        num_stages=1,
    )
    return out


def gemm_w4a8_glu_q8(x, w, act="gelu_tanh"):
    """`quant_q8(act(gate) * up)` for x: [M, K] against a stacked gate|up
    `Q4NXWeight` `[2 * inter, K]`, as `(xq, dx, xs)` ready for the down GEMM.
    The f32 gate|up is never written to memory. `act` is a key of `_ACT`.

    For Codec R (and M) the result is `act(gate) * up` itself, bf16 `[M,
    inter]`: its GEMM takes bf16, so there is no q8 input to produce."""
    if w.codec in ("r", "m"):
        return _gemm_q4r(x, w, glu=True, act=act)
    xq, dx, xs = quant_q8(x)
    if xq.shape[1] != w.K:
        raise ValueError(f"activation is {tuple(xq.shape)}, weight K is {w.K}")
    M = xq.shape[0]
    inter = w.N // 2
    # Smaller than `gemm_w4a8`'s tile: with two accumulators that one spills.
    # Swept on gfx1103 at M = 512.
    BM = min(32, max(16, _pow2(M)))
    RB = 2 if inter % 64 == 0 else 1
    oq = torch.empty((M, inter), dtype=torch.int8, device=xq.device)
    odx = torch.empty((M, inter // 32), dtype=torch.float32, device=xq.device)
    oxs = torch.empty_like(odx)
    _gemm_w4a8_glu_q8_kernel[(triton.cdiv(M, BM), inter // (32 * RB))](
        xq,
        dx,
        xs,
        w.data,
        oq,
        odx,
        oxs,
        M,
        w.K // Q4NX_COLS,
        inter // 32,
        *_ACT[act],
        BM=BM,
        RB=RB,
        CODEC_K=w.codec == "k",
        num_warps=2,
        num_stages=1,
    )
    return oq, odx, oxs


# ---------------------------------------------------------------------------
# Codec R: the decode's GEMV and the prefill's GEMM
# ---------------------------------------------------------------------------
@triton.jit
def _gemv_q4r_kernel(X, W, C, NBJ, J, SPLIT: tl.constexpr, CODEC_M: tl.constexpr):
    """One 32-row block of `[1, K] @ Codec R [N, K]^T` over `J` of its chunks
    (with `CODEC_M`, Codec M's: the same nibbles, the scales from d and the
    6-bit codes).

    The low and high nibbles are a row's even and odd columns, so the
    activation is loaded as its even and odd halves rather than the codes
    interleaved; each group's 32 products are summed in registers and take
    the scale once, and the min multiplies the group's activation sum.
    `SPLIT` > 1 sums the partial rows into a zeroed `C` with atomics.
    """
    blk = tl.program_id(0)
    j0 = tl.program_id(1) * J
    r = tl.arange(0, 32)[:, None, None]
    grp = tl.arange(0, 8)[None, :, None]
    i = tl.arange(0, 16)[None, None, :]
    so = tl.arange(0, 32)[:, None] * 8 + tl.arange(0, 8)[None, :]  # [row][grp]
    acc = tl.zeros((32, 8), tl.float32)
    for j in range(j0, j0 + J):
        kk = j * 256 + grp * 32 + 2 * i  # [1, 8, 16]
        xe = tl.load(X + kk).to(tl.bfloat16).to(tl.float32)
        xo = tl.load(X + kk + 1).to(tl.bfloat16).to(tl.float32)
        if CODEC_M:
            base = W + (blk * NBJ + j).to(tl.int64) * 4608
            b = tl.load(base + 512 + r * 128 + grp * 16 + i)  # [32, 8, 16]
            s, m = _codec_m_scales(
                base, tl.arange(0, 32)[:, None], tl.arange(0, 8)[None, :]
            )
        else:
            base = W + (blk * NBJ + j).to(tl.int64) * 5120
            b = tl.load(base + 1024 + r * 128 + grp * 16 + i)  # [32, 8, 16]
            sp = base.to(tl.pointer_type(tl.bfloat16))
            s = tl.load(sp + so).to(tl.float32)
            m = tl.load(sp + 256 + so).to(tl.float32)
        dot = tl.sum(xe * (b & 0xF).to(tl.float32) + xo * (b >> 4).to(tl.float32), 2)
        acc += s * dot + m * tl.sum(xe + xo, 2)
    rows = blk * 32 + tl.arange(0, 32)
    if SPLIT == 1:
        tl.store(C + rows, tl.sum(acc, 1))
    else:
        tl.atomic_add(C + rows, tl.sum(acc, 1), sem="relaxed")


@functools.lru_cache(maxsize=None)
def _gemv_q4r_warps(device):
    """Warps a Codec R / M GEMV program takes. Two on gfx1152 (Radeon 860M):
    more programs resident per CU, so more reads in flight, where four left
    the wide GEMVs well short of the DRAM's rate and one did no better. Four
    on gfx1151 (Radeon 8060S), whose larger CU count is kept busy either way
    and reads a little faster with them. Timed in HIP graphs or back to back:
    launched from Python one at a time, the small GEMVs time the launch, not
    the GPU."""
    arch = getattr(torch.cuda.get_device_properties(device), "gcnArchName", "")
    return 4 if arch.startswith("gfx1151") else 2


def _gemv_q4r(x, w, glu_in, act):
    if glu_in:
        # Its own launch, unlike Codec B's: computed in the GEMV's load, every
        # program recomputes the whole activation, and `down` -- the one GEMV
        # that takes it -- ran at 49 GB/s against 75 without.
        x = x.reshape(-1)
        n = x.numel() // 2
        a = torch.empty(n, dtype=torch.float32, device=x.device)
        _geglu_kernel[(triton.cdiv(n, 1024),)](
            x[:n], x[n:], a, n, *_ACT[act], BLOCK=1024
        )
        x = a
    nblk, nbj = w.N // Q4NX_ROWS, w.K // Q4NX_COLS
    # Split K where a deep matrix has few row blocks: `down`'s 80 programs
    # each streaming 40 chunks left DRAM idle between their reads (66 GB/s
    # over a token's 42 distinct layers; 89 at 10 ways). Shallow ones gained
    # nothing. Swept on gfx1152 (Radeon 860M).
    split = 1
    if nbj >= 24:
        split = max(
            (d for d in range(1, nbj + 1) if nbj % d == 0 and d * nblk <= 1024),
            default=1,
        )
    out = (torch.zeros if split > 1 else torch.empty)(
        w.N, dtype=torch.float32, device=x.device
    )
    _gemv_q4r_kernel[(nblk, split)](
        x,
        w.data,
        out,
        nbj,
        nbj // split,
        SPLIT=split,
        CODEC_M=w.codec == "m",
        num_warps=_gemv_q4r_warps(x.device),
    )
    return out.reshape(1, w.N)


@triton.jit
def _gemv_rows_q4r_kernel(
    X, W, C, M, N, NBJ, J, MP: tl.constexpr, SPLIT: tl.constexpr, CODEC_M: tl.constexpr
):
    """One 32-row block of `[M, K] @ Codec R / M [N, K]^T` for a few rows M (at
    most MP), over `J` chunks: the one-row GEMV's chunk -- codes, scales and
    mins -- loaded once and taken by every row, the rows' activations
    broadcast against it as `[MP, 32, 8, 16]` products."""
    blk = tl.program_id(0)
    j0 = tl.program_id(1) * J
    K = NBJ * 256
    r = tl.arange(0, 32)[None, :, None, None]
    grp = tl.arange(0, 8)[None, None, :, None]
    i = tl.arange(0, 16)[None, None, None, :]
    m = tl.arange(0, MP)[:, None, None, None]
    mm = m < M
    rr = tl.arange(0, 32)[None, :, None]
    so = rr * 8 + tl.arange(0, 8)[None, None, :]  # [1, row, grp]
    acc = tl.zeros((MP, 32, 8), tl.float32)
    for j in range(j0, j0 + J):
        kk = j * 256 + grp * 32 + 2 * i  # [1, 1, 8, 16]
        xe = tl.load(X + m * K + kk, mask=mm, other=0.0)
        xo = tl.load(X + m * K + kk + 1, mask=mm, other=0.0)
        xe = xe.to(tl.bfloat16).to(tl.float32)
        xo = xo.to(tl.bfloat16).to(tl.float32)
        if CODEC_M:
            base = W + (blk * NBJ + j).to(tl.int64) * 4608
            b = tl.load(base + 512 + r * 128 + grp * 16 + i)  # [1, 32, 8, 16]
            s, mn = _codec_m_scales(base, rr, tl.arange(0, 8)[None, None, :], True)
        else:
            base = W + (blk * NBJ + j).to(tl.int64) * 5120
            b = tl.load(base + 1024 + r * 128 + grp * 16 + i)
            sp = base.to(tl.pointer_type(tl.bfloat16))
            s = tl.load(sp + so).to(tl.float32)
            mn = tl.load(sp + 256 + so).to(tl.float32)
        dot = tl.sum(xe * (b & 0xF).to(tl.float32) + xo * (b >> 4).to(tl.float32), 3)
        acc += s * dot + mn * tl.sum(xe + xo, 3)  # [MP, 32, 8]
    m2 = tl.arange(0, MP)[:, None]
    out = C + m2 * N + blk * 32 + tl.arange(0, 32)[None, :]
    if SPLIT == 1:
        tl.store(out, tl.sum(acc, 2), mask=m2 < M)
    else:
        tl.atomic_add(out, tl.sum(acc, 2), mask=m2 < M, sem="relaxed")


#: rows a multi-row GEMV launch takes; more spill the accumulator
GEMV_ROWS = 4


def gemv_rows_max(device):
    """Rows past which a caller should take a GEMM over `gemv_rows_q4nx`: the
    matrix-core GEMV's launch where it runs, else two of GEMV_ROWS."""
    if gluon_kernels.available(device):
        return gluon_kernels.ROWS_MAX
    return 2 * GEMV_ROWS


def gemv_rows_q4nx(x, w, glu_in=False, act="gelu_tanh"):
    """x: [M, K] -> [M, N] (f32) against a Codec R or M `Q4NXWeight`, for the
    few rows of a speculative decode's verification: up to GEMV_ROWS rows
    share one read of the weights, as the one-row GEMV reads them; more take
    a launch per GEMV_ROWS. `glu_in` and `act` as `gemv_q4nx` takes them.

    Past GEMV_ROWS rows, a Codec M weight on an RDNA3 device goes to the
    matrix-core GEMV (`gluon_kernels.gemv_rows_wmma`), up to its ROWS_MAX a
    launch."""
    x = x.reshape(x.shape[0], -1).float()
    M = x.shape[0]
    if M > GEMV_ROWS and w.codec == "m" and gluon_kernels.available(x.device):
        step = gluon_kernels.ROWS_MAX
        outs = [
            gluon_kernels.gemv_rows_wmma(x[m0 : m0 + step], w, glu_in, _ACT[act])
            for m0 in range(0, M, step)
        ]
        return outs[0] if len(outs) == 1 else torch.cat(outs)
    if glu_in:
        gate, up = x.view(M, 2, -1).unbind(1)
        f = {
            "silu": torch.nn.functional.silu,
            "gelu_tanh": lambda g: torch.nn.functional.gelu(g, approximate="tanh"),
        }[act]
        x = f(gate) * up
    x = x.contiguous()
    if w.codec not in ("r", "m") or x.shape[1] != w.K:
        raise ValueError(f"{tuple(x.shape)} against a {w.codec} weight of K {w.K}")
    nblk, nbj = w.N // Q4NX_ROWS, w.K // Q4NX_COLS
    split = 1
    if nbj >= 24:
        split = max(
            (d for d in range(1, nbj + 1) if nbj % d == 0 and d * nblk <= 1024),
            default=1,
        )
    out = (torch.zeros if split > 1 else torch.empty)(
        (M, w.N), dtype=torch.float32, device=x.device
    )
    for m0 in range(0, M, GEMV_ROWS):
        _gemv_rows_q4r_kernel[(nblk, split)](
            x[m0:],
            w.data,
            out[m0:],
            min(GEMV_ROWS, M - m0),
            w.N,
            nbj,
            nbj // split,
            MP=GEMV_ROWS,
            SPLIT=split,
            CODEC_M=w.codec == "m",
            num_warps=4,
        )
    return out


@triton.jit
def _q4r_tile(W, n, k0, NBJ, BK: tl.constexpr, CODEC_M: tl.constexpr = False):
    """Rows `n` x columns `[k0, k0 + BK)` of a Codec R (or, with `CODEC_M`,
    Codec M) weight, as bf16.

    Each byte is loaded twice, once per column it holds, and shifted by the
    column's parity: joining the low and high nibbles instead moves codes
    between lanes, and cost a fifth of the GEMM.
    """
    kk = (k0 % 256) + tl.arange(0, BK)[None, :]
    rr = (n % 32)[:, None]
    if CODEC_M:
        base = W + ((n // 32)[:, None] * NBJ + k0 // 256).to(tl.int64) * 4608
        b = tl.load(base + 512 + rr * 128 + kk // 2)
        q = ((b >> ((kk % 2) * 4)) & 0xF).to(tl.float32)
        s, m = _codec_m_scales(base, rr, kk // 32)
        return (q * s + m).to(tl.bfloat16)
    base = W + ((n // 32)[:, None] * NBJ + k0 // 256).to(tl.int64) * 5120
    b = tl.load(base + 1024 + rr * 128 + kk // 2)
    q = ((b >> ((kk % 2) * 4)) & 0xF).to(tl.float32)
    sp = base.to(tl.pointer_type(tl.bfloat16)) + rr * 8 + kk // 32
    s = tl.load(sp).to(tl.float32)
    return (q * s + tl.load(sp + 256).to(tl.float32)).to(tl.bfloat16)


# `M` is the prompt length: it must not specialize.
@triton.jit(do_not_specialize=["M"])
def _gemm_q4r_kernel(
    X,
    W,
    C,
    M,
    N,
    NBJ,
    C2,
    KC,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GLU: tl.constexpr,
    BT: tl.constexpr = 0,
    CODEC_M: tl.constexpr = False,
    GM: tl.constexpr = 8,
):
    """bf16 `X [M, K] @ W^T` with each weight tile decoded to bf16 once per
    `BM + BT` rows and multiplied by bf16 `tl.dot`, f32 accumulation.

    A program takes `BM` rows and, with `BT`, the `BT` rows after them as a
    second, smaller block that reuses the decoded tile: 267 rows as 256 + 16
    rather than 3 x 128 pads 5 rows instead of 117 and decodes each weight
    tile once instead of three times.

    Under `GLU` the weight is a stacked gate|up `[2 * N, K]`: a program takes
    the same `BN` columns of both halves and writes `act(gate) * up`, bf16.
    """
    # Programs take GM row blocks of a column tile before the next column
    # tile: a long prompt's rows go through the cache a chunk at a time, not
    # all of them past every column tile.
    pid = tl.program_id(0)
    n_m = tl.cdiv(M, BM + BT)
    group = GM * (N // BN)
    first = pid // group * GM
    rows = tl.minimum(n_m - first, GM)
    pid_m = first + pid % group % rows
    pid_n = pid % group // rows
    m0 = pid_m * (BM + BT)
    offs_m = m0 + tl.arange(0, BM)
    mask_m = offs_m < M
    n = pid_n * BN + tl.arange(0, BN)
    xk = tl.arange(0, BK)
    K = NBJ * 256
    acc = tl.zeros((BM, BN), tl.float32)
    if GLU:
        acc_u = tl.zeros((BM, BN), tl.float32)
    if BT:
        offs_t = m0 + BM + tl.arange(0, BT)
        mask_t = offs_t < M
        acc_t = tl.zeros((BT, BN), tl.float32)
        if GLU:
            acc_tu = tl.zeros((BT, BN), tl.float32)
    for k0 in range(0, K, BK):
        x = tl.load(
            X + offs_m[:, None] * K + k0 + xk[None, :], mask=mask_m[:, None], other=0.0
        )
        w = tl.trans(_q4r_tile(W, n, k0, NBJ, BK, CODEC_M))
        acc = tl.dot(x, w, acc)
        if GLU:
            up = tl.trans(_q4r_tile(W, N + n, k0, NBJ, BK, CODEC_M))
            acc_u = tl.dot(x, up, acc_u)
        if BT:
            xt = tl.load(
                X + offs_t[:, None] * K + k0 + xk[None, :],
                mask=mask_t[:, None],
                other=0.0,
            )
            acc_t = tl.dot(xt, w, acc_t)
            if GLU:
                acc_tu = tl.dot(xt, up, acc_tu)
    if GLU:
        acc = acc * tl.sigmoid(C2 * (acc + KC * acc * acc * acc)) * acc_u
    tl.store(
        C + offs_m[:, None] * N + n[None, :],
        acc.to(C.dtype.element_ty),
        mask=mask_m[:, None],
    )
    if BT:
        if GLU:
            acc_t = (
                acc_t * tl.sigmoid(C2 * (acc_t + KC * acc_t * acc_t * acc_t)) * acc_tu
            )
        tl.store(
            C + offs_t[:, None] * N + n[None, :],
            acc_t.to(C.dtype.element_ty),
            mask=mask_t[:, None],
        )


def _gemm_q4r_tiles(M, N, K, glu):
    """`(BM, BT, BN, BK, num_warps)` for `_gemm_q4r_kernel`."""
    # A tail block where it means decoding each weight tile fewer times: on
    # gfx1152 a prefill's GEMMs at M = 267 took 385 ms as 3 x 128 rows and
    # 290 as 256 + 16 (256 + 32 for the GLU). Elsewhere the tail cost more
    # than it saved, outside the GLU once a program could not take all M
    # rows. The GLU with a 16-row tail fell off a cliff (50-140 ms against
    # 7), so it only gets 32.
    groups = triton.cdiv(M, 128)
    tails = (
        ((128, 32), (256, 32)) if glu else ((128, 16), (128, 32), (256, 16), (256, 32))
    )
    fits = [
        b
        for b in tails
        if triton.cdiv(M, sum(b)) < groups
        and triton.cdiv(M, sum(b)) * sum(b) <= groups * 128
        and (glu or sum(b) >= M)
    ]
    if fits:
        BM, BT = min(fits, key=lambda b: triton.cdiv(M, sum(b)) * sum(b))
        return BM, BT, 64 if N % 64 == 0 and not glu else 32, 32, 4
    # Swept on gfx1151 at M = 1024 and 2048 (Muse Glimmer's shapes): the GLU
    # as 256 x 32, and a long K with a K step of 64 and 8 warps.
    if M >= 1024 and glu:
        return 256, 0, 32, 64, 8
    if M >= 1024 and K >= 16384 and N % 128 == 0:
        return 128, 0, 128, 64, 8
    # Swept on gfx1152 at M = 276. A wide BM decodes each weight tile for more
    # rows; the GLU's two accumulators want twice the warps.
    BM = min(128, max(16, _pow2(M)))
    BN = 128 if N % 128 == 0 else (64 if N % 64 == 0 else 32)
    return BM, 0, BN, 32, 8 if glu else 4


def _gemm_q4r(x, w, glu=False, act="gelu_tanh", tiles=None):
    # bf16 once here: converting an f32 tile on every K step of every column
    # tile made the GEMM 2-3x slower.
    x = x.reshape(x.shape[0], -1).to(torch.bfloat16).contiguous()
    if x.shape[1] != w.K:
        raise ValueError(f"activation is {tuple(x.shape)}, weight K is {w.K}")
    M = x.shape[0]
    N = w.N // 2 if glu else w.N
    BM, BT, BN, BK, warps = tiles or _gemm_q4r_tiles(M, N, w.K, glu)
    out = torch.empty(
        (M, N), dtype=torch.bfloat16 if glu else torch.float32, device=x.device
    )
    _gemm_q4r_kernel[(triton.cdiv(M, BM + BT) * (N // BN),)](
        x, w.data, out, M, N, w.K // Q4NX_COLS, *_ACT[act],
        BM=BM, BN=BN, BK=BK, GLU=glu, BT=BT, CODEC_M=w.codec == "m",
        GM=max(1, 1024 // (BM + BT)), num_warps=warps, num_stages=1,
    )  # fmt: skip
    return out


def dequant_q4nx(w):
    """A `Q4NXWeight` as float32 `[K, N]`, in torch -- the reference for tests."""
    N, K = w.N, w.K
    nbi, nbj = N // Q4NX_ROWS, K // Q4NX_COLS
    if w.codec == "m":
        c = w.data.view(nbi, nbj, Q4KM_CHUNK_BYTES)
        dd = c[..., :128].contiguous().view(torch.float16).float()
        dd = dd.view(nbi, nbj, 2, 32, 1)  # d, dmin [.., row, 1]
        q12 = c[..., 128:512].reshape(nbi, nbj, 32, 12).int()
        g = torch.arange(8, device=c.device)
        lo = g < 4
        qa, qb = q12[..., g], q12[..., g + 4]
        qc = q12[..., torch.where(lo, g, g - 4)]
        sc = torch.where(lo, qa & 63, (qb & 15) | ((qc >> 6) << 4)).float()
        mn = torch.where(lo, qb & 63, (qb >> 4) | ((qa >> 6) << 4)).float()
        s = (dd[:, :, 0] * sc).repeat_interleave(32, 3)  # [.., row, col]
        m = (dd[:, :, 1] * mn).repeat_interleave(32, 3)
        nib = c[..., 512:].reshape(nbi, nbj, 32, 128)
        q = torch.stack([nib & 0xF, nib >> 4], -1).view(nbi, nbj, 32, 256).float()
        wt = q * s - m
        return wt.permute(0, 2, 1, 3).reshape(N, K).T
    if w.codec == "r":
        c = w.data.view(nbi, nbj, Q4NX_CHUNK_BYTES)
        sm = c[..., :1024].contiguous().view(torch.bfloat16).float()
        sm = sm.view(nbi, nbj, 2, 32, 8).repeat_interleave(32, 4)  # [.., row, col]
        nib = c[..., 1024:].reshape(nbi, nbj, 32, 128)
        q = torch.stack([nib & 0xF, nib >> 4], -1).view(nbi, nbj, 32, 256).float()
        wt = q * sm[:, :, 0] + sm[:, :, 1]
        return wt.permute(0, 2, 1, 3).reshape(N, K).T
    nbi, nbj = N // Q4NX_ROWS, K // Q4NX_COLS
    c = w.data.view(nbi * nbj, w.chunk_bytes)
    sc, mn = w._scales_mins()
    qb = c[:, w.chunk_bytes - 4096 :].view(-1, 2, 256, 8)
    q = torch.stack([qb & 0xF, qb >> 4], -1).float()  # [nb, g, col, k, bit]
    q = q.permute(0, 1, 3, 4, 2).reshape(-1, 32, 256)  # row = 16g + 2k + bit
    s = sc.permute(0, 2, 1).repeat_interleave(32, 2)
    m = mn.permute(0, 2, 1).repeat_interleave(32, 2)
    wt = (s * q + m).view(nbi, nbj, 32, 256).permute(0, 2, 1, 3).reshape(N, K)
    return wt.T


# ---------------------------------------------------------------------------
# RMSNorm
# ---------------------------------------------------------------------------
@triton.jit
def _rmsnorm_kernel(
    X,
    W,
    Y,
    N,
    eps,
    HAS_W: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """RMSNorm over the last axis of `[rows, N]`, one program per row.

    `HAS_W` because Gemma4's value norm is weightless -- the reference applies
    no scale at all there, so a kernel that always multiplied would need a ones
    vector allocated and multiplied by for nothing.
    """
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=0.0).to(tl.float32)
    inv = 1.0 / tl.sqrt(tl.sum(x * x) / N + eps)
    y = x * inv
    if HAS_W:
        y = y * tl.load(W + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(Y + row * N + offs, y, mask=mask)


def rmsnorm(x, weight, eps, out_dtype=torch.float32):
    """x: [rows, N] -> same. `weight=None` is the weightless norm.

    `out_dtype` bf16 is for a norm whose only reader is a bf16 GEMM.
    """
    x = x.contiguous()
    rows, N = x.shape
    out = torch.empty_like(x, dtype=out_dtype)
    _rmsnorm_kernel[(rows,)](
        x,
        weight if weight is not None else x,  # unread when HAS_W is False
        out,
        N,
        eps,
        HAS_W=weight is not None,
        BLOCK_N=_pow2(N),
    )
    return out


@triton.jit
def _rmsnorm_residual_kernel(
    X,
    W,
    R,
    Y,
    W2,
    Y2,
    N,
    eps,
    scale,
    eps2,
    BLOCK_N: tl.constexpr,
    HAS_NEXT: tl.constexpr,
):
    """`(residual + rmsnorm(x) * weight) * scale`, one program per row.

    The Gemma4 block closes each of its three sublayers this way, so fusing it
    turns nine launches per layer into three. `scale` is the per-layer
    `out_scale` on the sublayer that carries one and 1.0 on the others -- a
    scalar the kernel multiplies by anyway, so it costs nothing to always take
    it and saves a separate pass over the row where it is not 1.

    `HAS_NEXT` also stores `rmsnorm(result) * W2` to `Y2`: the pre-norm of the
    sublayer that follows. This program already holds the whole row, so the
    next norm is free here -- and not free anywhere else: fused into the
    projection that consumes it, every program of that GEMV would have to
    reduce the row before its first weight load, which measured slower than
    the launch it saved.
    """
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    row = tl.program_id(0).to(tl.int64) * N
    x = tl.load(X + row + offs, mask=mask, other=0.0).to(tl.float32)
    inv = 1.0 / tl.sqrt(tl.sum(x * x) / N + eps)
    w = tl.load(W + offs, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(R + row + offs, mask=mask, other=0.0).to(tl.float32)
    y = (r + x * inv * w) * scale
    tl.store(Y + row + offs, y, mask=mask)
    if HAS_NEXT:
        inv2 = 1.0 / tl.sqrt(tl.sum(y * y) / N + eps2)
        w2 = tl.load(W2 + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(Y2 + row + offs, y * inv2 * w2, mask=mask)


def rmsnorm_residual(
    x,
    weight,
    eps,
    residual,
    scale=1.0,
    next_norm=None,
    next_dtype=torch.float32,
    next_eps=None,
):
    """`(residual + rmsnorm(x) * weight) * scale` per row of `[rows, N]`, f32.

    With `next_norm`, returns `(result, rmsnorm(result) * next_norm)`, the
    second in `next_dtype`, normed with `next_eps` (default `eps`). One row is
    the decode; the prefill passes the whole prompt.
    """
    N = weight.numel()
    x = x.reshape(-1, N).contiguous()
    rows = x.shape[0]
    out = torch.empty((rows, N), dtype=torch.float32, device=x.device)
    nxt = (
        torch.empty((rows, N), dtype=next_dtype, device=x.device)
        if next_norm is not None
        else out
    )
    _rmsnorm_residual_kernel[(rows,)](
        x,
        weight.contiguous(),
        residual.reshape(rows, N).contiguous(),
        out,
        next_norm.contiguous() if next_norm is not None else out,
        nxt,
        N,
        eps,
        scale,
        eps if next_eps is None else next_eps,
        BLOCK_N=_pow2(N),
        HAS_NEXT=next_norm is not None,
    )
    if next_norm is None:
        return out
    return out, nxt


@triton.jit
def _ple_combine_kernel(P, W, T, Y, eps, s_in, s_out, N: tl.constexpr):
    """`(rmsnorm(p * s_in) * w + t) * s_out` on one layer's row."""
    row = tl.program_id(0)
    offs = tl.arange(0, N)
    p = tl.load(P + row * N + offs) * s_in
    inv = 1.0 / tl.sqrt(tl.sum(p * p) / N + eps)
    w = tl.load(W + offs).to(tl.float32)
    t = tl.load(T + row * N + offs).to(tl.float32)
    tl.store(Y + row * N + offs, (p * inv * w + t) * s_out)


def ple_combine(proj, weight, tbl, s_in, s_out, eps):
    """Gemma4's per-layer inputs for one token, all layers in one launch.

    `proj` is `[1, L * n]`, every layer's `model_proj` output side by side;
    `tbl` is this token's `[L, n]` rows of the per-layer embedding table. Row
    `l` of the result is `(rmsnorm(proj_l * s_in) * weight + tbl_l) * s_out`,
    which was five launches per layer as separate torch and Triton ops.
    """
    L, n = tbl.shape
    out = torch.empty((L, n), dtype=torch.float32, device=proj.device)
    _ple_combine_kernel[(L,)](
        proj.reshape(-1).contiguous(),
        weight.contiguous(),
        tbl.contiguous(),
        out,
        eps,
        float(s_in),
        float(s_out),
        N=n,
    )
    return out


# ---------------------------------------------------------------------------
# RoPE
# ---------------------------------------------------------------------------
@triton.jit
def _rope_kernel(X, ROW, Y, half, BLOCK: tl.constexpr):
    """Half-split rotary on one token's heads, against one table row.

    The pairing is (i, i + dh/2), matching `LlamaPrefill._rope` and the device's
    `rope.cc`; the partial rotary on Gemma4's full-attention layers lives in the
    table, not here.
    """
    h = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < half
    cos = tl.load(ROW + offs, mask=mask, other=0.0).to(tl.float32)
    sin = tl.load(ROW + half + offs, mask=mask, other=0.0).to(tl.float32)
    base = h * 2 * half
    x1 = tl.load(X + base + offs, mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(X + base + half + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(Y + base + offs, x1 * cos - x2 * sin, mask=mask)
    tl.store(Y + base + half + offs, x1 * sin + x2 * cos, mask=mask)


def rope(x, lut_row, n_heads, dh):
    """x: [1, n_heads*dh] -> same, rotated at the position `lut_row` encodes."""
    x = x.reshape(-1).contiguous()
    out = torch.empty_like(x, dtype=torch.float32)
    half = dh // 2
    _rope_kernel[(n_heads,)](x, lut_row.contiguous(), out, half, BLOCK=_pow2(half))
    return out.reshape(1, n_heads * dh)


# `pos` moves every token and `slot` per layer: neither may specialize.
@triton.jit(do_not_specialize=["pos", "slot"])
def _qkv_post_kernel(
    QKV,
    QN,
    KN,
    ROW,
    QOUT,
    SLAB,
    KOUT,
    VOUT,
    slot,
    pos,
    eps,
    layer_stride,
    region_stride,
    stride_qkv,
    stride_row,
    NQ: tl.constexpr,
    HALF: tl.constexpr,
    K_SHIFT: tl.constexpr,
    V_SHIFT: tl.constexpr,
    REGION_W: tl.constexpr,
    HAS_KV: tl.constexpr,
    DENSE_KV: tl.constexpr,
    NKV: tl.constexpr = 1,
    DH_A: tl.constexpr = 0,
):
    """Everything between the QKV projection and attention, per token.

    Program `h < NQ` is query head `h`: RMSNorm with `QN`, then half-split
    RoPE against the position's table row -- the same arithmetic, in the same
    order, as `_rmsnorm_kernel` followed by `_rope_kernel`. Program `NQ + j`
    is KV head `j`: `k` gets the same with `KN`, `v` the weightless norm, and
    both are rounded to bf16 and written to row `pos` of slab `slot`, in head
    `j`'s `DH_A`-wide slot of the row, at each region's padded-head lane map
    in `kv_layout`.

    Grid axis 1 is the token, written to row `pos + t`: one token for a
    decode step, the whole prompt for a prefill. With `DENSE_KV` the roped K
    and normed V are also stored densely as `[tokens, NKV * dh]` in the dtype
    of `KOUT`/`VOUT`; the prefill's attention reads those instead of the slab.
    """
    h = tl.program_id(0)
    t = tl.program_id(1)
    QKV += t * stride_qkv
    QOUT += t * NQ * 2 * HALF
    ROW += t * stride_row
    pos += t
    o = tl.arange(0, HALF)
    cos = tl.load(ROW + o).to(tl.float32)
    sin = tl.load(ROW + HALF + o).to(tl.float32)
    if h < NQ:
        base = h * 2 * HALF
        x1 = tl.load(QKV + base + o).to(tl.float32)
        x2 = tl.load(QKV + base + HALF + o).to(tl.float32)
        inv = 1.0 / tl.sqrt((tl.sum(x1 * x1) + tl.sum(x2 * x2)) / (2 * HALF) + eps)
        y1 = x1 * inv * tl.load(QN + o).to(tl.float32)
        y2 = x2 * inv * tl.load(QN + HALF + o).to(tl.float32)
        tl.store(QOUT + base + o, y1 * cos - y2 * sin)
        tl.store(QOUT + base + HALF + o, y1 * sin + y2 * cos)
    elif HAS_KV:
        j = h - NQ
        kb = (NQ + j) * 2 * HALF
        x1 = tl.load(QKV + kb + o).to(tl.float32)
        x2 = tl.load(QKV + kb + HALF + o).to(tl.float32)
        inv = 1.0 / tl.sqrt((tl.sum(x1 * x1) + tl.sum(x2 * x2)) / (2 * HALF) + eps)
        y1 = x1 * inv * tl.load(KN + o).to(tl.float32)
        y2 = x2 * inv * tl.load(KN + HALF + o).to(tl.float32)
        k1 = y1 * cos - y2 * sin
        k2 = y1 * sin + y2 * cos
        vb = kb + NKV * 2 * HALF
        v1 = tl.load(QKV + vb + o).to(tl.float32)
        v2 = tl.load(QKV + vb + HALF + o).to(tl.float32)
        inv = 1.0 / tl.sqrt((tl.sum(v1 * v1) + tl.sum(v2 * v2)) / (2 * HALF) + eps)
        v1 = v1 * inv
        v2 = v2 * inv
        if DENSE_KV:
            d = (t * NKV + j) * 2 * HALF
            tl.store(KOUT + d + o, k1)
            tl.store(KOUT + d + HALF + o, k2)
            tl.store(VOUT + d + o, v1)
            tl.store(VOUT + d + HALF + o, v2)
        k1 = k1.to(tl.bfloat16)
        k2 = k2.to(tl.bfloat16)
        v1 = v1.to(tl.bfloat16)
        v2 = v2.to(tl.bfloat16)
        lo = SLAB + slot.to(tl.int64) * layer_stride + pos * REGION_W + j * DH_A + o
        tl.store(lo, k1)
        tl.store(lo + HALF + K_SHIFT, k2)
        tl.store(lo + region_stride, v1)
        tl.store(lo + region_stride + HALF + V_SHIFT, v2)


def qkv_post(
    qkv,
    q_norm,
    k_norm,
    lut_rows,
    n_q,
    dh,
    eps,
    kv=None,
    dense_kv=False,
    out_dtype=torch.float32,
    n_kv=1,
):
    """Head norms, RoPE and the KV-cache append, in one launch.

    `qkv` is the projection's `[T, (n_q + 2 * n_kv) * dh]` output, or
    `[T, n_q * dh]` on a KV-shared layer, which has no k or v: one row for a
    decode step, the prompt for a prefill. `lut_rows` is the RoPE table's
    `[T, dh]` rows for those positions (a single `[dh]` row for T = 1).
    Returns the rotated q, `[T, n_q * dh]`; with `dense_kv`, also the roped
    K and normed V as `[T, n_kv * dh]`.

    `kv`, where the layer owns its cache, is `(slab, slot, pos, region_stride)`:
    the `[n_slabs, layer_elems]` bf16 slab, the layer's slab in it
    (`kv_layout.kv_slots`), the first row, and the K-to-V region offset in
    elements. Token `t` lands in row `pos + t`.

    `out_dtype` is the dtype of q and of the dense K/V. The prefill passes
    fp16, which `attn_prefill_fa` takes; the slab is bf16 either way.
    """
    from kv_layout import DH_A, K_REGION, V_REGION, lane_shift

    # A cache row holds every KV head, DH_A apart (`kv_layout.REGION_W`).
    region_w = n_kv * DH_A

    lut_rows = lut_rows.reshape(-1, dh)
    T = lut_rows.shape[0]
    qkv = qkv.reshape(T, -1)
    if qkv.stride(1) != 1 or lut_rows.stride(1) != 1:
        qkv, lut_rows = qkv.contiguous(), lut_rows.contiguous()
    q = torch.empty((T, n_q * dh), dtype=out_dtype, device=qkv.device)
    if dense_kv and kv is None:
        raise ValueError("dense K/V needs a layer that owns its K/V")
    kd = (
        torch.empty((T, n_kv * dh), dtype=out_dtype, device=qkv.device)
        if dense_kv
        else q
    )
    vd = torch.empty_like(kd) if dense_kv else q
    if kv is not None:
        slab, slot, pos, region_stride = kv
        if slab.stride(1) != 1:
            raise ValueError("the KV slab's rows must be contiguous")
        # The kernel writes rows `pos .. pos + T - 1` by raw offset, so a row
        # past the region would land in the V region or the next layer rather
        # than fault.
        attn_maxl = region_stride // region_w
        if not (0 <= pos and pos + T <= attn_maxl):
            raise ValueError(
                f"KV rows {pos}..{pos + T - 1} are outside the slab's {attn_maxl} rows"
            )
        args = (slab, kd, vd, slot, pos, eps, slab.stride(0), region_stride)
    else:
        args = (q, q, q, 0, 0, eps, 0, 0)
    _qkv_post_kernel[(n_q + n_kv * (kv is not None), T)](
        qkv,
        q_norm.contiguous(),
        k_norm.contiguous() if k_norm is not None else q_norm,
        lut_rows,
        q,
        *args,
        qkv.stride(0),
        lut_rows.stride(0),
        NQ=n_q,
        HALF=dh // 2,
        K_SHIFT=lane_shift(dh, K_REGION),
        V_SHIFT=lane_shift(dh, V_REGION),
        REGION_W=region_w,
        HAS_KV=kv is not None,
        DENSE_KV=dense_kv,
        NKV=n_kv,
        DH_A=DH_A,
    )
    return (q, kd, vd) if dense_kv else q


# ---------------------------------------------------------------------------
# GeGLU
# ---------------------------------------------------------------------------
@triton.jit
def _geglu_kernel(G, U, Y, n, C2, KC, BLOCK: tl.constexpr):
    """gelu_tanh(gate) * up, elementwise."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    g = tl.load(G + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(U + offs, mask=mask, other=0.0).to(tl.float32)
    z = C2 * (g + KC * g * g * g)
    tl.store(Y + offs, g * tl.sigmoid(z) * u, mask=mask)


def geglu(gate, up, block=1024):
    """gelu_tanh(gate) * up over matching flat tensors -> f32."""
    gate = gate.reshape(-1).contiguous()
    up = up.reshape(-1).contiguous()
    n = gate.numel()
    out = torch.empty(n, dtype=torch.float32, device=gate.device)
    _geglu_kernel[(triton.cdiv(n, block),)](
        gate, up, out, n, _GELU_2C, _GELU_K, BLOCK=block
    )
    return out.reshape(1, n)


# ---------------------------------------------------------------------------
# Logit softcap
# ---------------------------------------------------------------------------
@triton.jit
def _softcap_kernel(X, Y, n, cap, BLOCK: tl.constexpr):
    """`cap * tanh(x / cap)`, elementwise.

    Spelled through sigmoid for the same reason `_geglu_kernel` is:
    `tanh(z) = 2*sigmoid(2z) - 1` is exact, and `tl.math.tanh` is not available
    in this Triton.
    """
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    z = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32) / cap
    tl.store(Y + offs, cap * (2.0 * tl.sigmoid(2.0 * z) - 1.0), mask=mask)


def logit_softcap(x, cap, block=1024):
    """Gemma's final logit softcap over the vocabulary row."""
    x = x.reshape(-1).contiguous()
    n = x.numel()
    out = torch.empty(n, dtype=torch.float32, device=x.device)
    _softcap_kernel[(triton.cdiv(n, block),)](x, out, n, float(cap), BLOCK=block)
    return out


# ---------------------------------------------------------------------------
# Attention, one query row against a cache
# ---------------------------------------------------------------------------
@triton.jit(do_not_specialize=["S"])
def _attn_decode_kernel(
    Q,
    KC,
    VC,
    OUT,
    S,
    dh,
    scale,
    stride_s,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
    K_SHIFT: tl.constexpr,
    V_SHIFT: tl.constexpr,
    HALF: tl.constexpr,
    GROUP: tl.constexpr = 1 << 30,
    KV_W: tl.constexpr = 0,
    CHUNK=1 << 30,
    P=None,
    ML=None,
    DIRECT: tl.constexpr = True,
):
    """softmax(q . K^T * scale) . V for one token, one program per query head
    and `CHUNK` keys.

    Unless `DIRECT`, a program writes its unnormalized partial to `P` and its
    `(max, sum)` to `ML` for `_attn_decode_reduce_kernel` to combine.

    No causal mask: every cached key is at or before this position by
    construction, and the window is applied by the caller as a lower bound on
    the slice. GQA: query head `h` reads KV head `h // GROUP`, whose lanes
    start `KV_W` apart in a cache row; the default is MQA, every query head
    reading the one KV head.

    `BLOCK_S` is a fixed tile and `S` is a runtime argument, so one compile
    serves every context length. `S` is also exempt from Triton's integer
    specialization, which otherwise compiles a second variant the first time
    `S % 16 == 0` -- a 1.2 s stall at the 16th position of every generation. A tile derived from `S` would instead track
    the position and recompile on nearly every token. mlir-air's llama-1b
    decode makes the same choice: one xclbin with a compile-time attention
    loop serving every L in [1, ATTN_MAXL], rather than a template per
    window.

    The running max and sum are the online-softmax pair, so the scores for the
    whole context never exist at once.

    `stride_s` and the lane maps are what let this read the cache WHERE IT LIES
    rather than a repacked copy. In the shared layout a row is `REGION_W` wide
    and a narrow head is padded within it (see `kv_layout`), so dimension `d`
    of the head is at

        d < HALF ? d : d + SHIFT

    with `K_SHIFT` and `V_SHIFT` from `kv_layout.lane_shift`. A zero shift is
    the identity, so the full-width heads need no second case. The real lanes
    are at most two contiguous runs, so the loads stay coalesced; nothing extra
    is fetched.
    """
    h = tl.program_id(0)
    sp = tl.program_id(1)
    KC += (h // GROUP) * KV_W
    VC += (h // GROUP) * KV_W
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < dh
    k_lane = tl.where(offs_d < HALF, offs_d, offs_d + K_SHIFT)
    v_lane = tl.where(offs_d < HALF, offs_d, offs_d + V_SHIFT)
    q = tl.load(Q + h * dh + offs_d, mask=mask_d, other=0.0).to(tl.float32)

    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    m_i = float("-inf")
    l_i = 0.0

    s1 = tl.minimum(S, sp * CHUNK + CHUNK)
    for j0 in range(sp * CHUNK, s1, BLOCK_S):
        offs_s = j0 + tl.arange(0, BLOCK_S)
        mask_s = offs_s < s1
        k = tl.load(
            KC + offs_s[:, None] * stride_s + k_lane[None, :],
            mask=mask_s[:, None] & mask_d[None, :],
            other=0.0,
        ).to(tl.float32)
        s = tl.sum(q[None, :] * k, axis=1) * scale
        s = tl.where(mask_s, s, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(s, axis=0))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc = acc * alpha

        v = tl.load(
            VC + offs_s[:, None] * stride_s + v_lane[None, :],
            mask=mask_s[:, None] & mask_d[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(p[:, None] * v, axis=0)
        m_i = m_new

    if DIRECT:
        tl.store(OUT + h * dh + offs_d, acc / l_i, mask=mask_d)
    else:
        nsp = tl.num_programs(1)
        tl.store(P + (h * nsp + sp) * BLOCK_D + offs_d, acc)
        tl.store(ML + (h * nsp + sp) * 2, m_i)
        tl.store(ML + (h * nsp + sp) * 2 + 1, l_i)


def attn_decode(
    q, kc, vc, n_heads, dh, scale, block_s=64, k_shift=0, v_shift=0, n_kv=1, kv_w=None
):
    """q: [1, n_heads*dh] against kc/vc: [S, *] -> [1, n_heads*dh].

    `n_kv` KV heads sit `kv_w` lanes apart in a cache row (`dh` where the
    cache is dense, `kv_layout.DH_A` in the shared slab); query head `h` reads
    head `h // (n_heads // n_kv)`.

    `kc`/`vc` are rows of the cache, NOT necessarily `[S, dh]` and NOT required
    to be contiguous: the row stride is read off the tensor, and `k_shift` and
    `v_shift` place the second half of a padded head in each (see
    `_attn_decode_kernel`). A caller holding a dense `[S, dh]` cache leaves
    both at 0.

    The tensors are deliberately NOT forced contiguous. They used to be, which
    was free while every caller held a dense cache and would now silently
    repack the shared cache on every layer of every token -- reintroducing the
    copy this signature exists to avoid.

    `block_s` is fixed, so the only constexprs that vary are `BLOCK_D` and the
    lane maps, and `dh` takes two values on this model -- two compiles per run.
    """
    S = kc.shape[0]
    if kc.stride(0) != vc.stride(0):
        raise ValueError(
            f"K and V rows must be equally spaced, got {kc.stride(0)} and "
            f"{vc.stride(0)}: one stride is passed to the kernel for both"
        )
    q = q.reshape(-1).contiguous()
    out = torch.empty(n_heads * dh, dtype=torch.float32, device=q.device)
    # Split the keys so there are more programs than heads: one per head left
    # most of the iGPU idle (Gemma4-E4B's 8 heads; 3.4 ms a token over 42
    # layers). Splits of at least `block_s` keys, at most 8 of them.
    nsp = max(1, min(8, triton.cdiv(S, block_s)))
    chunk = triton.cdiv(triton.cdiv(S, nsp), block_s) * block_s
    nsp = triton.cdiv(S, chunk)
    bd = _pow2(dh)
    if bd != dh:  # the reduce takes whole power-of-two rows
        nsp, chunk = 1, S
    part = ml = None
    if nsp > 1:
        part = torch.empty(n_heads * nsp * bd, dtype=torch.float32, device=q.device)
        ml = torch.empty(n_heads * nsp * 2, dtype=torch.float32, device=q.device)
    _attn_decode_kernel[(n_heads, nsp)](
        q,
        kc,
        vc,
        out,
        S,
        dh,
        scale,
        kc.stride(0),
        BLOCK_S=block_s,
        BLOCK_D=_pow2(dh),
        K_SHIFT=k_shift,
        V_SHIFT=v_shift,
        HALF=dh // 2,
        GROUP=n_heads // n_kv,
        KV_W=dh if kv_w is None else kv_w,
        CHUNK=chunk,
        P=part,
        ML=ml,
        DIRECT=nsp == 1,
    )
    if nsp > 1:
        _attn_decode_reduce_kernel[(n_heads,)](
            part,
            ml,
            out,
            out,
            0,
            nsp,
            NQ=n_heads,
            DH=dh,
            BSP=_pow2(nsp),
            HAS_GATE=False,
        )
    return out.reshape(1, n_heads * dh)


# ===========================================================================
# Prefill shapes: N rows rather than one
# ===========================================================================
# Everything above assumes a single activation row, which is decode. These are
# the same operators at N > 1, and they are separate kernels rather than the
# same ones with a loop because the shape changes what is worth doing: a GEMV's
# K-reduction becomes a tiled `tl.dot`, and attention stops fitting its scores
# in registers and needs an online softmax.


@triton.jit
def _matmul_kernel(
    A,
    B,
    C,
    M,
    N,
    K,
    stride_am,
    stride_bk,
    stride_bn,
    stride_cm,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """`[M, K] @ [K, N] -> [M, N]`, bf16 in, f32 out.

    f32 out because that is what `LlamaPrefill._matmul` returns and what the
    next operator reads; qwen2_5's `matmul_kernel_gpu` stores bf16 because its
    chain wants bf16 next.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K
        a = tl.load(
            A + offs_m[:, None] * stride_am + offs_k[None, :],
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )
        b = tl.load(
            B + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn,
            mask=mask_k[:, None] & mask_n[None, :],
            other=0.0,
        )
        acc += tl.dot(a, b)
    tl.store(
        C + offs_m[:, None] * stride_cm + offs_n[None, :],
        acc,
        mask=mask_m[:, None] & mask_n[None, :],
    )


def matmul(x, w, block_m=64, block_n=64, block_k=64):
    """x: [M, K] -> [M, N] against w: [K, N]. f32 out.

    Falls through to `gemv` at M == 1: `tl.dot` needs a minimum M on AMD and
    would pad the row out to it.
    """
    if x.shape[0] == 1:
        return gemv(x, w)
    M, K = x.shape
    _, N = w.shape
    x = x.to(torch.bfloat16).contiguous()
    out = torch.empty((M, N), dtype=torch.float32, device=x.device)
    _matmul_kernel[(triton.cdiv(M, block_m), triton.cdiv(N, block_n))](
        x,
        w,
        out,
        M,
        N,
        K,
        x.stride(0),
        w.stride(0),
        w.stride(1),
        out.stride(0),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
    )
    return out


@triton.jit
def _matmul_clip_kernel(
    A,
    B,
    C,
    OLO,
    OHI,
    M,
    N,
    K,
    stride_am,
    stride_bk,
    stride_cm,
    lo,
    hi,
    C2,
    KC,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GLU: tl.constexpr,
):
    """`clamp(clamp(A, lo, hi) @ B, OLO[n], OHI[n])`, bf16 operands.

    With `GLU`, `B` holds gate and up side by side, `N` is the width of one
    half, and a program computes the same columns of both so that it can
    write `gelu_tanh(gate) * up` directly.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    mask_m = offs_m < M
    offs_n = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    if GLU:
        u = tl.zeros((BM, BN), tl.float32)
    # One loop for both halves, so the A tile is loaded and clamped once: a
    # loop per half took 8.3 ms against 6.2 for the vision GLU at 2520
    # patches on gfx1152.
    for k0 in range(0, K, BK):
        k = k0 + tl.arange(0, BK)
        a = tl.load(
            A + offs_m[:, None] * stride_am + k[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        a = tl.minimum(tl.maximum(a.to(tl.float32), lo), hi).to(tl.bfloat16)
        b = B + k[:, None] * stride_bk + offs_n[None, :]
        acc = tl.dot(a, tl.load(b), acc)
        if GLU:
            u = tl.dot(a, tl.load(b + N), u)
    acc = tl.minimum(
        tl.maximum(acc, tl.load(OLO + offs_n)[None, :]), tl.load(OHI + offs_n)[None, :]
    )
    if GLU:
        u = tl.minimum(
            tl.maximum(u, tl.load(OLO + N + offs_n)[None, :]),
            tl.load(OHI + N + offs_n)[None, :],
        )
        acc = acc * tl.sigmoid(C2 * (acc + KC * acc * acc * acc)) * u
    tl.store(
        C + offs_m[:, None] * stride_cm + offs_n[None, :], acc, mask=mask_m[:, None]
    )


def matmul_clip(
    x,
    w,
    in_lo,
    in_hi,
    out_lo,
    out_hi,
    glu=False,
    out_dtype=torch.float32,
    block_m=64,
    block_n=256,
    block_k=64,
    num_warps=8,
    num_stages=1,
):
    """`Gemma4ClippableLinear`: clamp the input, project, clamp the output.

    x: [M, K], w: [K, N] bf16. The input bounds are scalars; `out_lo` and
    `out_hi` are f32 `[N]`, so a projection fused from several (q|k|v) keeps
    each part's own output bounds. With `glu`, `w` is gate|up and the result
    is `gelu_tanh(gate) * up`, `[M, N / 2]`. x should be bf16: an f32 x is
    read at twice the bytes by every column block.
    """
    M, K = x.shape
    N = w.shape[1] // (2 if glu else 1)
    if K % block_k or N % block_n:
        raise ValueError(f"K={K}, N={N} must be multiples of {block_k}, {block_n}")
    x = x.contiguous()
    out = torch.empty((M, N), dtype=out_dtype, device=x.device)
    _matmul_clip_kernel[(triton.cdiv(M, block_m), N // block_n)](
        x,
        w,
        out,
        out_lo,
        out_hi,
        M,
        N,
        K,
        x.stride(0),
        w.stride(0),
        out.stride(0),
        float(in_lo),
        float(in_hi),
        _GELU_2C,
        _GELU_K,
        BM=block_m,
        BN=block_n,
        BK=block_k,
        GLU=glu,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out


@triton.jit
def _vision_qkv_kernel(
    QKV, QN, KN, LX, LY, Q, K, V, eps, NH: tl.constexpr, BH: tl.constexpr
):
    """One patch's q, k and v, every head at once.

    Each head is RMS-normed over its 64 lanes, q and k with their learned
    weights and v with none. q and k then get the 2-D rotary: lanes 0-31 on
    the patch's x coordinate and lanes 32-63 on its y, each half rotating its
    pairs `(i, i + 16)` against a `[cos16, sin16]` table row. A program per
    head left most of each warp idle on 16-lane rows: 1.27 -> 0.43 ms a layer
    at 2520 patches.
    """
    p = tl.program_id(0)
    o = tl.arange(0, 16)[None, :]
    h = tl.arange(0, BH)[:, None]
    hm = h < NH
    cx = tl.load(LX + p * 32 + o)
    sx = tl.load(LX + p * 32 + 16 + o)
    cy = tl.load(LY + p * 32 + o)
    sy = tl.load(LY + p * 32 + 16 + o)
    for part in tl.static_range(3):
        src = QKV + p * (3 * NH * 64) + part * (NH * 64) + h * 64
        x0 = tl.load(src + o, mask=hm, other=0.0).to(tl.float32)
        x1 = tl.load(src + 16 + o, mask=hm, other=0.0).to(tl.float32)
        x2 = tl.load(src + 32 + o, mask=hm, other=0.0).to(tl.float32)
        x3 = tl.load(src + 48 + o, mask=hm, other=0.0).to(tl.float32)
        ss = (
            tl.sum(x0 * x0, 1)
            + tl.sum(x1 * x1, 1)
            + tl.sum(x2 * x2, 1)
            + tl.sum(x3 * x3, 1)
        )
        inv = (1.0 / tl.sqrt(ss / 64 + eps))[:, None]
        x0, x1, x2, x3 = x0 * inv, x1 * inv, x2 * inv, x3 * inv
        if part < 2:
            W = QN if part == 0 else KN
            x0 = x0 * tl.load(W + o)
            x1 = x1 * tl.load(W + 16 + o)
            x2 = x2 * tl.load(W + 32 + o)
            x3 = x3 * tl.load(W + 48 + o)
            x0, x1 = x0 * cx - x1 * sx, x0 * sx + x1 * cx
            x2, x3 = x2 * cy - x3 * sy, x2 * sy + x3 * cy
        dst = (Q if part == 0 else (K if part == 1 else V)) + p * NH * 64 + h * 64
        tl.store(dst + o, x0, mask=hm)
        tl.store(dst + 16 + o, x1, mask=hm)
        tl.store(dst + 32 + o, x2, mask=hm)
        tl.store(dst + 48 + o, x3, mask=hm)


def vision_qkv_post(qkv, q_norm, k_norm, lut_x, lut_y, n_heads, eps):
    """q|k|v `[P, 3 * n_heads * 64]` -> normed and rotated q, k, v, each
    `[P, n_heads * 64]` fp16, as `attn_prefill_fa` takes them. `lut_x` and
    `lut_y` are `gemma4_vision.rope_tables`' `[P, 32]` rows."""
    P = qkv.shape[0]
    q, k, v = (
        torch.empty((P, n_heads * 64), dtype=torch.float16, device=qkv.device)
        for _ in range(3)
    )
    _vision_qkv_kernel[(P,)](
        qkv.contiguous(),
        q_norm,
        k_norm,
        lut_x.contiguous(),
        lut_y.contiguous(),
        q,
        k,
        v,
        eps,
        NH=n_heads,
        BH=_pow2(n_heads),
        num_warps=2,
    )
    return q, k, v


@triton.jit
def _rope_batch_kernel(
    X,
    LUT,
    Y,
    stride_x,
    stride_l,
    DH: tl.constexpr,
    HALF: tl.constexpr,
    BLOCK: tl.constexpr,
    TBLOCK: tl.constexpr,
):
    """Half-split rotary over N rows, one program per (row, head).

    `2*HALF` of each head's `DH` lanes are rotated and the rest copied through.
    Equal when the whole head rotates; Phi-4-mini's partial_rotary_factor=0.75
    leaves a tail. The pairing is (i, i+HALF) *within the rotated slice*, so it
    never reaches across into the tail.
    """
    row = tl.program_id(0)
    h = tl.program_id(1)
    offs = tl.arange(0, BLOCK)
    mask = offs < HALF
    cos = tl.load(LUT + row * stride_l + offs, mask=mask, other=0.0).to(tl.float32)
    sin = tl.load(LUT + row * stride_l + HALF + offs, mask=mask, other=0.0).to(
        tl.float32
    )
    base = row * stride_x + h * DH
    x1 = tl.load(X + base + offs, mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(X + base + HALF + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(Y + base + offs, x1 * cos - x2 * sin, mask=mask)
    tl.store(Y + base + HALF + offs, x1 * sin + x2 * cos, mask=mask)
    if TBLOCK > 0:
        toffs = 2 * HALF + tl.arange(0, TBLOCK)
        tmask = toffs < DH
        tail = tl.load(X + base + toffs, mask=tmask, other=0.0).to(tl.float32)
        tl.store(Y + base + toffs, tail, mask=tmask)


def rope_batch(x, lut, n_heads, dh, rot=None):
    """x: [N, n_heads*dh], lut: [N, rot] -> [N, n_heads*dh], f32.

    `rot` is how many of each head's lanes rotate, defaulting to all of them.
    The LUT's width is what says how wide the rotation is, so it is checked
    against `rot` rather than trusted: a LUT sized for a different rotation
    would reinterpret the head boundary instead of failing.
    """
    rot = dh if rot is None else rot
    if rot % 2 or not 0 < rot <= dh:
        raise ValueError(f"rot must be even and in (0, {dh}], got {rot}")
    if lut.shape[-1] != rot:
        raise ValueError(f"rope lut is {lut.shape[-1]} wide, need {rot} (cos|sin)")
    N = x.shape[0]
    x = x.contiguous()
    lut = lut.contiguous()
    out = torch.empty_like(x, dtype=torch.float32)
    _rope_batch_kernel[(N, n_heads)](
        x,
        lut,
        out,
        x.stride(0),
        lut.stride(0),
        DH=dh,
        HALF=rot // 2,
        BLOCK=_pow2(rot // 2),
        TBLOCK=_pow2(dh - rot) if dh > rot else 0,
    )
    return out


@triton.jit
def _attn_prefill_kernel(
    Q,
    K,
    V,
    OUT,
    N,
    dh,
    scale,
    rep,
    window,
    stride_q,
    stride_k,
    HAS_WINDOW: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Causal GQA with an optional sliding window, flash-style.

    One program per (query head, query block), streaming the key blocks with an
    online softmax so the `[n_q, N, N]` score matrix the torch body materializes
    never exists -- that matrix is where a long prompt spends its prefill.

    The mask is the torch body's, restated per element: `j > i` is the causal
    half, and with a window `i - j >= window` is the other. `j == i` survives
    both, so no row is fully masked.
    """
    h = tl.program_id(0)
    pid_m = tl.program_id(1)
    kvh = h // rep  # GQA: several query heads share one kv head

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    mask_m = offs_m < N
    mask_d = offs_d < dh

    q = tl.load(
        Q + offs_m[:, None] * stride_q + h * dh + offs_d[None, :],
        mask=mask_m[:, None] & mask_d[None, :],
        other=0.0,
    )

    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
    m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)

    # Only the key blocks the mask can let through. Causal puts the last one at
    # this query block's own end; a window puts the first one `window` back
    # from it. Everything outside that span is masked to -inf in full and
    # contributes nothing but its loads -- over a 2040-token prompt with a
    # 512-token window, three key blocks in four.
    #
    # The bounds are deliberately one block loose on each side, so what they
    # skip is only ever a block with no surviving element; the mask inside the
    # loop is unchanged and still decides every element. They also keep each
    # row's own diagonal block, without which a row would come out fully masked
    # and divide by zero -- see the `BLOCK_M <= BLOCK_N` assertion in
    # `attn_prefill`, which is what that rests on.
    lo = 0
    if HAS_WINDOW:
        lo = tl.maximum(0, (pid_m + 1) * BLOCK_M - window - BLOCK_N)
        lo = (lo // BLOCK_N) * BLOCK_N
    hi = tl.minimum(N, (pid_m + 1) * BLOCK_M)

    for j0 in range(lo, hi, BLOCK_N):
        offs_n = j0 + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        k = tl.load(
            K + offs_n[:, None] * stride_k + kvh * dh + offs_d[None, :],
            mask=mask_n[:, None] & mask_d[None, :],
            other=0.0,
        )
        # `tl.dot`, not a broadcast multiply-reduce: the latter materializes a
        # [BLOCK_M, BLOCK_N, BLOCK_D] intermediate, which at Gemma4's 512-wide
        # heads is 72 KB against this part's 64 KB of LDS.
        s = tl.dot(q, tl.trans(k)) * scale

        keep = mask_n[None, :] & (offs_n[None, :] <= offs_m[:, None])
        if HAS_WINDOW:
            keep = keep & (offs_m[:, None] - offs_n[None, :] < window)
        s = tl.where(keep, s, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        # A key block entirely outside the sliding window leaves every score
        # masked, so `m_new` is -inf and `exp(-inf - -inf)` is NaN, which then
        # poisons `l_i` and `acc` for the rest of the row. Substituting any
        # finite value in the *exponent* fixes it without a branch: both
        # `exp(m_i - 0)` and `exp(s - 0)` are then `exp(-inf) = 0`, so the
        # block contributes nothing and the running state is untouched.
        # `m_i` keeps the real -inf, so the first block that does have keys
        # still sets the maximum correctly.
        #
        # Reachable on this model: the sliding layers use a 512-token window,
        # and a prompt past roughly `window + BLOCK_N` NaNs on four layers in
        # five. It was not caught because the tests stopped at N=163.
        m_exp = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp(m_i - m_exp)
        p = tl.exp(s - m_exp[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        v = tl.load(
            V + offs_n[:, None] * stride_k + kvh * dh + offs_d[None, :],
            mask=mask_n[:, None] & mask_d[None, :],
            other=0.0,
        )
        acc += tl.dot(p.to(v.dtype), v)
        m_i = m_new

    out = acc / l_i[:, None]
    tl.store(
        OUT + offs_m[:, None] * stride_q + h * dh + offs_d[None, :],
        out,
        mask=mask_m[:, None] & mask_d[None, :],
    )


#: Launch shape for `_attn_prefill_kernel`, which Triton would otherwise pick
#: for itself and picks badly. The kernel carries the whole running softmax
#: state in registers across a key loop that the mask bounds keep short, so
#: extra pipeline stages buy no overlap and cost occupancy; and a `BLOCK_M` of
#: 16 or 32 is too few rows to spread over four warps, let alone eight. Swept
#: at both of Gemma4's head widths. The result differs from the default only by
#: float reassociation -- nothing here changes what is computed.
ATTN_WARPS, ATTN_STAGES = 2, 1


@triton.jit
def _fa_qk_slice(q_row, K, j, mask_t, mask_j, c0, dc, KS: tl.constexpr, s):
    """`s += q[:, c0:c0+DC] @ k[:, c0:c0+DC]^T`, both slices read from memory.

    `K` points at this head's lanes; `KS` is the K row stride."""
    q = tl.load(q_row + c0 + dc[None, :], mask=mask_t[:, None], other=0.0)
    k = tl.load(K + j[:, None] * KS + c0 + dc[None, :], mask=mask_j[:, None], other=0.0)
    return tl.dot(q, tl.trans(k), acc=s)


# `N` is the prompt length: it must not specialize.
@triton.jit(do_not_specialize=["N", "q0"])
def _attn_prefill_fa_kernel(
    Q,
    K,
    V,
    OUT,
    N,
    q0,
    scale,
    window,
    NQ: tl.constexpr,
    NKV: tl.constexpr,
    DH: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    DC: tl.constexpr,
    CAUSAL: tl.constexpr,
    HAS_WINDOW: tl.constexpr,
):
    """Attention for one head and `BM` query rows: causal (optionally
    windowed) for the text prefill, bidirectional for the vision tower.

    Laid out like llama.cpp's scalar Vulkan flash attention (`flash_attn.comp`):

    * One program per (query block, head). Query heads that share a K/V head
      share it through L2 rather than within a program.
    * The whole head dim in one program, so QK^T is computed once even for
      the 512-wide heads.
    * fp16 operands with f32 accumulation, as llama.cpp uses. bf16 operands
      lose too much on Gemma4's scores, which are large (RMS-normed q and k,
      scale 1).
    * Q is not kept in registers. In WMMA operand layout a whole Q block
      takes 128 (dh 256) or 256 (dh 512) VGPRs and spills; llama.cpp keeps
      it in shared memory instead. Here each `DC`-wide slice is re-read from
      L2 per key block, in a loop that must stay rolled: unrolled, the
      compiler hoists every slice's loads and spills again.

    Q, K and V are fp16; the output is f32 by default. K and V are
    `[N, NKV * DH]`; query head `h` reads KV head `h // (NQ // NKV)`, as
    `flash_attn.comp`'s `gqa_ratio` does.
    """
    pid_m = tl.program_id(0)
    h = tl.program_id(1)
    KS: tl.constexpr = NKV * DH
    kvh = h // (NQ // NKV)
    K += kvh * DH
    V += kvh * DH
    # query rows r are positions q0 + r: the last of the N keys'
    r = pid_m * BM + tl.arange(0, BM)
    mask_t = r < N - q0
    t = q0 + r
    d = tl.arange(0, DH)
    dc = tl.arange(0, DC)
    q_row = Q + r[:, None] * (NQ * DH) + h * DH
    m_i = tl.full((BM,), float("-inf"), tl.float32)
    l_i = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, DH), tl.float32)
    t0 = q0 + pid_m * BM
    hi = N
    if CAUSAL:
        hi = tl.minimum(N, t0 + BM)  # no key past the block's last row
    lo = 0
    if HAS_WINDOW:
        lo = (tl.maximum(0, t0 - window + 1) // BN) * BN
    for j0 in range(lo, hi, BN):
        j = j0 + tl.arange(0, BN)
        mask_j = j < N
        s = tl.zeros((BM, BN), tl.float32)
        for c0 in tl.range(0, DH, DC, loop_unroll_factor=1):
            s = _fa_qk_slice(q_row, K, j, mask_t, mask_j, c0, dc, KS, s)
        # Scores in log2 units, for exp2: 3.75 -> 3.44 ms a vision layer.
        s = s * (scale * 1.4426950408889634)
        keep = mask_j[None, :]
        if CAUSAL:
            keep = keep & (j[None, :] <= t[:, None])
        if HAS_WINDOW:
            keep = keep & (t[:, None] - j[None, :] < window)
        s = tl.where(keep, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        # See `_attn_prefill_kernel`: a fully masked block leaves m_new at
        # -inf, and a finite stand-in keeps exp() from producing NaN.
        m_exp = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_exp)
        p = tl.exp2(s - m_exp[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        v = tl.load(V + j[:, None] * KS + d[None, :], mask=mask_j[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v)
        m_i = m_new
    tl.store(
        OUT + r[:, None] * (NQ * DH) + h * DH + d[None, :],
        acc / l_i[:, None],
        mask=mask_t[:, None],
    )


#: (query rows, head-dim slice, warps) per program, by head width, with
#: 32-key blocks. Tuned on gfx1103; head width 128 on gfx1151.
_FA_TILE = {64: (128, 64, 4), 128: (128, 128, 8), 256: (32, 64, 4), 512: (32, 32, 4)}


def attn_prefill_fa(
    q,
    k,
    v,
    n_q,
    dh,
    window=None,
    scale=None,
    n_kv=1,
    causal=True,
    out_dtype=torch.float32,
):
    """q: [T, n_q*dh], k/v: [N, n_kv*dh] -> [T, n_q*dh], T <= N.

    The queries are the last T of the N positions: T < N continues a prompt
    whose first N - T rows' keys and values are already in k and v (a cache).
    Causal, windowed where `window` is given, unless `causal=False`. Inputs
    should be fp16; others are converted here at the cost of extra launches.
    """
    T, N = q.shape[0], k.shape[0]
    if n_q % n_kv or k.shape[-1] != n_kv * dh:
        raise ValueError(f"k is {tuple(k.shape)} for {n_kv} heads of {dh}")
    if T > N or v.shape[0] != N:
        raise ValueError(f"{T} queries over {N} keys and {v.shape[0]} values")
    scale = dh**-0.5 if scale is None else scale
    q, k, v = (x.to(torch.float16).contiguous() for x in (q, k, v))
    out = torch.empty((T, n_q * dh), dtype=out_dtype, device=q.device)
    BM, DC, warps = _FA_TILE.get(dh, (32, 32, 4))
    _attn_prefill_fa_kernel[(triton.cdiv(T, BM), n_q)](
        q,
        k,
        v,
        out,
        N,
        N - T,
        float(scale),
        window if window is not None else 0,
        NQ=n_q,
        NKV=n_kv,
        DH=dh,
        BM=BM,
        BN=32,
        DC=DC,
        CAUSAL=causal,
        HAS_WINDOW=window is not None,
        num_warps=warps,
        num_stages=1,
    )
    return out


def _attn_blocks(dh):
    """Query/key tiles that fit 64 KB of LDS at this head width.

    The tiles are bounded by `dh`, not chosen for throughput: q, k, v and the
    accumulator are each `tile x dh` f32, so a 512-wide head -- which Gemma4's
    full-attention layers have, four times what a typical flash-attention
    kernel is tuned for -- leaves room for a 16-row tile and no more.
    """
    if dh >= 512:
        return 16, 16
    if dh >= 256:
        return 16, 32
    return 32, 64


def attn_prefill(
    q, k, v, n_q, n_kv, dh, window=None, scale=None, block_m=None, block_n=None
):
    """q: [N, n_q*dh], k/v: [N, n_kv*dh] -> [N, n_q*dh]. Causal, GQA, windowed."""
    N = q.shape[0]
    if block_m is None or block_n is None:
        bm, bn = _attn_blocks(dh)
        block_m = block_m or bm
        block_n = block_n or bn
    scale = dh**-0.5 if scale is None else scale
    # The kernel starts its key loop `window + BLOCK_N` back from the query
    # tile's end, and every row keeping its own diagonal block is what makes
    # that safe at any window. It needs `BLOCK_M <= BLOCK_N`, which
    # `_attn_blocks` gives for free at every head width -- checked rather than
    # relied on, because a wider query tile would not fail, it would drop the
    # earliest rows of each tile and still return finite numbers.
    assert block_m <= block_n, (block_m, block_n)
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    out = torch.empty((N, n_q * dh), dtype=torch.float32, device=q.device)
    _attn_prefill_kernel[(n_q, triton.cdiv(N, block_m))](
        q,
        k,
        v,
        out,
        N,
        dh,
        scale,
        n_q // n_kv,
        window if window is not None else 0,
        q.stride(0),
        k.stride(0),
        HAS_WINDOW=window is not None,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=_pow2(dh),
        num_warps=ATTN_WARPS,
        num_stages=ATTN_STAGES,
    )
    return out


# ===========================================================================
# GQA models (`llama_prefill.LlamaGpuDecode`)
# ===========================================================================
# `qkv_post` and `attn_decode` for models with several KV heads, and the
# pre-norm form of `rmsnorm_residual`. The cache is `dense_kv_layout`'s, read
# and written in place.


@triton.jit
def _add_rmsnorm_kernel(X, Y, W, OUT, H, N, eps, BLOCK_N: tl.constexpr):
    """`out = x + y` and `h = rmsnorm(out) * w`, one program per row."""
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    row = tl.program_id(0).to(tl.int64) * N
    x = tl.load(X + row + offs, mask=mask, other=0.0).to(tl.float32)
    x += tl.load(Y + row + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(OUT + row + offs, x, mask=mask)
    inv = 1.0 / tl.sqrt(tl.sum(x * x) / N + eps)
    w = tl.load(W + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(H + row + offs, x * inv * w, mask=mask)


def add_rmsnorm(x, y, weight, eps):
    """A pre-norm block's sublayer tail: `(x + y, rmsnorm(x + y) * weight)`.

    The residual add and the next sublayer's norm in one launch, per row of
    `[rows, N]`, f32. The pre-norm counterpart of `rmsnorm_residual`.
    """
    N = weight.numel()
    x = x.reshape(-1, N).contiguous()
    rows = x.shape[0]
    out = torch.empty((rows, N), dtype=torch.float32, device=x.device)
    h = torch.empty_like(out)
    _add_rmsnorm_kernel[(rows,)](
        x,
        y.reshape(rows, N).contiguous(),
        weight.contiguous(),
        out,
        h,
        N,
        eps,
        BLOCK_N=_pow2(N),
    )
    return out, h


@triton.jit(do_not_specialize=["pos"])
def _qkv_post_gqa_kernel(
    QKV,
    BIAS,
    QN,
    KN,
    ROW,
    QOUT,
    SLAB,
    KOUT,
    VOUT,
    pos,
    eps,
    region_stride,
    stride_qkv,
    stride_row,
    NQ: tl.constexpr,
    NKV: tl.constexpr,
    DH: tl.constexpr,
    RH: tl.constexpr,
    HPG: tl.constexpr,
    NGRP: tl.constexpr,
    REGION_W: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_QK_NORM: tl.constexpr,
    HAS_KV: tl.constexpr,
    DENSE_KV: tl.constexpr,
):
    """Everything between the QKV projection and attention, for one head of
    one token: bias, per-head RMSNorm, RoPE, and the KV-cache append.

    Program `h < NQ` is query head `h`; program `NQ + j` is KV head `j`, which
    does K and V together. The order is the models': bias on the raw
    projection, then the head norm (Qwen3, Gemma3), then the rotation.

    RoPE is the half-split form over the first `2 * RH` lanes of the head,
    lane `i` paired with `i + RH`; the rest are copied through. `RH = DH / 2`
    rotates the whole head.

    K (roped) and V (raw) are rounded to bf16 into row `pos + t` of
    `dense_kv_layout`'s regions: KV head `j` is in group `j // HPG`, at lane
    `(j % HPG) * DH`. `SLAB` is the layer's base. With `DENSE_KV` they are also
    stored as `[T, NKV * DH]` for the prefill's attention.
    """
    h = tl.program_id(0)
    t = tl.program_id(1)
    QKV += t * stride_qkv
    ROW += t * stride_row
    d = tl.arange(0, DH)
    rot = d < 2 * RH
    lo = d < RH
    i = tl.where(rot, d % RH, 0)
    partner = tl.where(rot, tl.where(lo, d + RH, d - RH), d)
    cos = tl.load(ROW + i, mask=rot, other=1.0).to(tl.float32)
    sin = tl.load(ROW + RH + i, mask=rot, other=0.0).to(tl.float32)
    sin = tl.where(lo, -sin, sin)
    if h < NQ:
        base = h * DH
        nw = QN
    else:
        base = NQ * DH + (h - NQ) * DH
        nw = KN
    x = tl.load(QKV + base + d).to(tl.float32)
    xp = tl.load(QKV + base + partner).to(tl.float32)
    if HAS_BIAS:
        x += tl.load(BIAS + base + d)
        xp += tl.load(BIAS + base + partner)
    if HAS_QK_NORM:
        inv = 1.0 / tl.sqrt(tl.sum(x * x) / DH + eps)
        x = x * inv * tl.load(nw + d).to(tl.float32)
        xp = xp * inv * tl.load(nw + partner).to(tl.float32)
    y = tl.where(rot, x * cos + xp * sin, x)
    if h < NQ:
        tl.store(QOUT + t * (NQ * DH) + base + d, y)
    else:
        j = h - NQ
        vb = (NQ + NKV) * DH + j * DH
        v = tl.load(QKV + vb + d).to(tl.float32)
        if HAS_BIAS:
            v += tl.load(BIAS + vb + d)
        if DENSE_KV:
            tl.store(KOUT + t * (NKV * DH) + j * DH + d, y)
            tl.store(VOUT + t * (NKV * DH) + j * DH + d, v)
        if HAS_KV:
            g = j // HPG
            off = (pos + t).to(tl.int64) * REGION_W + (j % HPG) * DH + d
            tl.store(SLAB + g * region_stride + off, y.to(tl.bfloat16))
            tl.store(SLAB + (NGRP + g) * region_stride + off, v.to(tl.bfloat16))


def qkv_post_gqa(
    qkv,
    lut_rows,
    n_q,
    n_kv,
    dh,
    eps=1e-6,
    q_norm=None,
    k_norm=None,
    bias=None,
    kv=None,
    dense_kv=False,
    out_dtype=torch.float32,
):
    """Bias, head norms, RoPE and the KV-cache append, in one launch.

    `qkv` is the fused projection's `[T, (n_q + 2 n_kv) * dh]`, one row for a
    decode step and the prompt for a prefill; `lut_rows` the RoPE table's
    `[T, 2 * rh]` rows (`[cos | sin]`, `rh = dh / 2` unless the model rotates
    part of the head). `bias` is the `[(n_q + 2 n_kv) * dh]` projection bias,
    and `q_norm`/`k_norm` the per-head norm weights, both where the model has
    them.

    `kv`, to append to the cache, is `(layer_slab, pos, geom)`: one layer's
    row of the `[n_layers, lreg]` slab, the first position, and its
    `DenseKVGeometry`. Returns the rotated q `[T, n_q * dh]`, and with
    `dense_kv` also K and V as `[T, n_kv * dh]`, all in `out_dtype`.
    """
    T = qkv.shape[0] if qkv.dim() == 2 else 1
    qkv = qkv.reshape(T, -1)
    if qkv.shape[1] != (n_q + 2 * n_kv) * dh:
        raise ValueError(f"qkv is {tuple(qkv.shape)} for {n_q}+2x{n_kv} heads of {dh}")
    lut_rows = lut_rows.reshape(T, -1)
    if qkv.stride(1) != 1 or lut_rows.stride(1) != 1:
        qkv, lut_rows = qkv.contiguous(), lut_rows.contiguous()
    rh = lut_rows.shape[1] // 2
    if (q_norm is None) != (k_norm is None):
        raise ValueError("q_norm and k_norm come together")
    dev = qkv.device
    q = torch.empty((T, n_q * dh), dtype=out_dtype, device=dev)
    kd = torch.empty((T, n_kv * dh), dtype=out_dtype, device=dev) if dense_kv else q
    vd = torch.empty_like(kd) if dense_kv else q
    if kv is not None:
        slab, pos, geom = kv
        if geom.kv_width != n_kv * dh or slab.numel() != geom.lreg:
            raise ValueError("the slab's geometry is not this model's")
        if not (0 <= pos and pos + T <= geom.attn_maxl):
            raise ValueError(
                f"KV rows {pos}..{pos + T - 1} are outside the slab's "
                f"{geom.attn_maxl} rows"
            )
        if not slab.is_contiguous():
            raise ValueError("the layer's slab row must be contiguous")
        hpg, ngrp, rw, rs = (
            geom.region_w // dh,
            geom.ngrp,
            geom.region_w,
            geom.region_stride,
        )
    else:
        slab, pos, hpg, ngrp, rw, rs = q, 0, 1, 1, dh, 0
    _qkv_post_gqa_kernel[(n_q + n_kv, T)](
        qkv,
        bias if bias is not None else qkv,
        q_norm if q_norm is not None else qkv,
        k_norm if k_norm is not None else qkv,
        lut_rows,
        q,
        slab,
        kd,
        vd,
        pos,
        eps,
        rs,
        qkv.stride(0),
        lut_rows.stride(0),
        NQ=n_q,
        NKV=n_kv,
        DH=dh,
        RH=rh,
        HPG=hpg,
        NGRP=ngrp,
        REGION_W=rw,
        HAS_BIAS=bias is not None,
        HAS_QK_NORM=q_norm is not None,
        HAS_KV=kv is not None,
        DENSE_KV=dense_kv,
    )
    return (q, kd, vd) if dense_kv else q


@triton.jit(do_not_specialize=["lo", "S", "T", "win", "chunk"])
def _attn_decode_gqa_kernel(
    Q,
    KR,
    VR,
    OUT,
    ML,
    GATE,
    gate_stride,
    lo,
    S,
    T,
    win,
    chunk,
    scale,
    NQ: tl.constexpr,
    NKV: tl.constexpr,
    DH: tl.constexpr,
    GP: tl.constexpr,
    HPG: tl.constexpr,
    REGION_STRIDE_K: tl.constexpr,
    REGION_W: tl.constexpr,
    BS: tl.constexpr,
    DIRECT: tl.constexpr,
    HAS_GATE: tl.constexpr,
):
    """The attention of `T` consecutive tokens (the last T of the S rows) for
    one KV head over one chunk of the context.

    llama.cpp's `flash_attn.comp` at small N: the KV head's `G = NQ / NKV`
    query heads of every token are the rows of one tile, padded to `GP` >= 16
    for the matrix cores, so K and V are read once per KV head rather than
    once per query head and token. Token t sees rows `[lo, S - T + t]`, and
    with a window `win` > 0 only the last `win` of those. The context is split
    across programs (`split_k`), each writing its unnormalized partial and
    `(max, sum)`; `_attn_decode_reduce_kernel` combines them. `DIRECT` is the
    one-split case, which normalizes and stores the output itself. With
    `HAS_GATE` the output is multiplied by sigmoid of `GATE` (token t's row
    `gate_stride` apart), where it is stored.

    K and V are read where `dense_kv_layout` keeps them: `KR`/`VR` are the
    layer's K and V regions, KV head `j` at group `j // HPG`, lane
    `(j % HPG) * DH`, rows `REGION_W` apart. fp16 operands, f32 accumulation.
    """
    j = tl.program_id(0)
    sp = tl.program_id(1)
    G: tl.constexpr = NQ // NKV
    r = tl.arange(0, GP)
    d = tl.arange(0, DH)
    t = r // G
    mask_r = t < T
    h = t * NQ + j * G + r % G  # the row of [T, NQ] heads
    q = tl.load(Q + h[:, None] * DH + d[None, :], mask=mask_r[:, None], other=0.0)
    q = (q.to(tl.float32) * scale).to(tl.float16)
    last = S - T + t  # each token's own row, the last it sees
    first = tl.maximum(lo, tl.where(win > 0, last + 1 - win, lo))
    lane = (j // HPG) * REGION_STRIDE_K + (j % HPG) * DH
    KR += lane
    VR += lane
    m_i = tl.full((GP,), float("-inf"), tl.float32)
    l_i = tl.zeros((GP,), tl.float32)
    acc = tl.zeros((GP, DH), tl.float32)
    s0 = lo + sp * chunk
    s1 = tl.minimum(S, s0 + chunk)
    for j0 in range(s0, s1, BS):
        rows = j0 + tl.arange(0, BS)
        mask_s = rows < s1
        off = rows.to(tl.int64)[:, None] * REGION_W + d[None, :]
        k = tl.load(KR + off, mask=mask_s[:, None], other=0.0).to(tl.float16)
        s = tl.dot(q, tl.trans(k))
        seen = (
            mask_s[None, :]
            & (rows[None, :] <= last[:, None])
            & (rows[None, :] >= first[:, None])
        )
        s = tl.where(seen, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        # a row that has seen no key yet keeps max -inf: exponentiate against 0
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp(m_i - m_safe)
        p = tl.exp(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        v = tl.load(VR + off, mask=mask_s[:, None], other=0.0).to(tl.float16)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v)
        m_i = m_new
    if DIRECT:
        o = acc / l_i[:, None]
        if HAS_GATE:
            g = GATE + t[:, None] * gate_stride + (h % NQ)[:, None] * DH + d[None, :]
            o = o * tl.sigmoid(tl.load(g, mask=mask_r[:, None], other=0.0))
        tl.store(OUT + h[:, None] * DH + d[None, :], o, mask=mask_r[:, None])
    else:
        nsp = tl.num_programs(1)
        tl.store(
            OUT + (h[:, None] * nsp + sp) * DH + d[None, :], acc, mask=mask_r[:, None]
        )
        tl.store(ML + (h * nsp + sp) * 2, m_i, mask=mask_r)
        tl.store(ML + (h * nsp + sp) * 2 + 1, l_i, mask=mask_r)


@triton.jit
def _attn_decode_reduce_kernel(
    P,
    ML,
    OUT,
    GATE,
    gate_stride,
    NSP,
    NQ: tl.constexpr,
    DH: tl.constexpr,
    BSP: tl.constexpr,
    HAS_GATE: tl.constexpr,
):
    """Combine one query head's `NSP` split partials (`flash_attn_split_k_reduce`),
    through the output gate with `HAS_GATE`."""
    h = tl.program_id(0)
    s = tl.arange(0, BSP)
    ms = s < NSP
    m = tl.load(ML + (h * NSP + s) * 2, mask=ms, other=float("-inf"))
    l = tl.load(ML + (h * NSP + s) * 2 + 1, mask=ms, other=0.0)
    mx = tl.max(m, axis=0)
    w = tl.where(ms & (m > float("-inf")), tl.exp(m - mx), 0.0)
    d = tl.arange(0, DH)
    p = tl.load(
        P + (h * NSP + s[:, None]) * DH + d[None, :], mask=ms[:, None], other=0.0
    )
    o = tl.sum(p * w[:, None], axis=0) / tl.sum(l * w, axis=0)
    if HAS_GATE:
        g = GATE + (h // NQ) * gate_stride + (h % NQ) * DH + d
        o = o * tl.sigmoid(tl.load(g))
    tl.store(OUT + h * DH + d, o)


#: Keys per split of the GQA decode attention: one program reads at most this
#: many rows of K and V for one KV head.
DECODE_ATTN_CHUNK = 256


def attn_decode_gqa(
    q, layer_slab, geom, n_q, n_kv, dh, S, scale=None, lo=0, window=None, gate=None
):
    """q: [T, n_q * dh], the last T of the S positions, against the cache rows
    up to each one's own -> [T, n_q * dh]: one token of a decode, or the few a
    speculative decode verifies.

    `layer_slab` is that layer's row of the `dense_kv_layout` slab, read in
    place. Every token sees rows from `lo`; with a sliding `window`, only the
    last `window` up to its own. `gate` ([T, n_q * dh], rows may be strided),
    where the model gates the attention's output: the result is multiplied by
    its sigmoid. f32 out.
    """
    scale = dh**-0.5 if scale is None else scale
    if n_q % n_kv or geom.kv_width != n_kv * dh:
        raise ValueError("the slab's geometry is not this model's")
    T = q.numel() // (n_q * dh)
    q = q.reshape(-1).contiguous()
    if window:
        lo = max(lo, S - T + 1 - window)
    span = S - lo
    nsp = max(1, triton.cdiv(span, DECODE_ATTN_CHUNK))
    chunk = triton.cdiv(span, nsp)
    G = n_q // n_kv
    out = torch.empty(T * n_q * dh, dtype=torch.float32, device=q.device)
    direct = nsp == 1
    part = (
        out
        if direct
        else torch.empty(T * n_q * nsp * dh, dtype=torch.float32, device=q.device)
    )
    ml = (
        out
        if direct
        else torch.empty(T * n_q * nsp * 2, dtype=torch.float32, device=q.device)
    )
    kr = layer_slab[geom.region_offset(0, 0) :]
    vr = layer_slab[geom.region_offset(1, 0) :]
    has_gate = gate is not None
    if has_gate and gate.stride(-1) != 1:
        raise ValueError("the gate's rows must be contiguous")
    g = gate if has_gate else q
    g_stride = gate.stride(0) if has_gate and gate.dim() == 2 else 0
    _attn_decode_gqa_kernel[(n_kv, nsp)](
        q,
        kr,
        vr,
        part,
        ml,
        g,
        g_stride,
        lo,
        S,
        T,
        window or 0,
        chunk,
        float(scale),
        NQ=n_q,
        NKV=n_kv,
        DH=dh,
        GP=max(16, _pow2(T * G)),
        HPG=geom.region_w // dh,
        REGION_STRIDE_K=geom.region_stride,
        REGION_W=geom.region_w,
        BS=32,
        DIRECT=direct,
        HAS_GATE=has_gate,
        num_warps=4,
    )
    if not direct:
        _attn_decode_reduce_kernel[(T * n_q,)](
            part,
            ml,
            out,
            g,
            g_stride,
            nsp,
            NQ=n_q,
            DH=dh,
            BSP=_pow2(nsp),
            HAS_GATE=has_gate,
        )
    return out.reshape(T, n_q * dh)
