# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Shared NPU convolution and pooling.

Per sample, conv(x, W) == W_mat @ columns(x). The columns are built on the
host; the matmul runs on the NPU. Weights come from the reference model
(load_reference).
"""

import itertools
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.backends.amd_triton_npu.config import set_config

sys.path.append(str(Path(__file__).resolve().parent))
from matmul_util import MatmulNPU, _mm, BN, MM_TRANSFORM
from npu_util import (
    block_offsets,
    CachedKernel,
    chunked_apply,
    scratch,
    run_overlapped,
    reserve_slot,
    release_on_error,
    on_slot,
    Batches,
    Fill,
    Repeat,
    BINARY_BF16,
    EW_BLOCK,
    EW_CHUNK,
)

BINARY_F32 = str(Path(__file__).resolve().parent / "solutions" / "_binary_f32.mlir")


# Elementwise kernels. BLOCK_SIZE must be a multiple of the transform's 4096 tile.
@triton.jit
def _dw_mul(X, Y, Z, BLOCK_SIZE: tl.constexpr):
    o = tl.program_id(0) * BLOCK_SIZE + block_offsets(BLOCK_SIZE)
    tl.store(Z + o, tl.load(X + o) * tl.load(Y + o))


@triton.jit
def _dw_max(X, Y, Z, BLOCK_SIZE: tl.constexpr):
    o = tl.program_id(0) * BLOCK_SIZE + block_offsets(BLOCK_SIZE)
    tl.store(Z + o, tl.maximum(tl.load(X + o), tl.load(Y + o)))


@triton.jit
def _dw_add_f32(A, B, Z, BLOCK_SIZE: tl.constexpr):
    # f32 accumulate: f32 vector add is legal on AIE2P, f32 multiply is not.
    o = tl.program_id(0) * BLOCK_SIZE + block_offsets(BLOCK_SIZE)
    tl.store(Z + o, tl.load(A + o) + tl.load(B + o))


class ConvNPU(MatmulNPU):
    """Base for conv and pooling solutions. load_reference() copies the reference conv's weights."""

    def load_reference(self, ref):
        conv_types = (
            nn.Conv1d,
            nn.Conv2d,
            nn.Conv3d,
            nn.ConvTranspose1d,
            nn.ConvTranspose2d,
            nn.ConvTranspose3d,
        )
        for m in ref.modules():
            if isinstance(m, conv_types):
                self.weight = m.weight.detach()
                self.bias = None if m.bias is None else m.bias.detach()
                self.stride = m.stride
                self.padding = m.padding
                self.dilation = m.dilation
                self.groups = m.groups
                self.output_padding = getattr(
                    m, "output_padding", tuple(0 for _ in m.stride)
                )
                return
        raise RuntimeError("no Conv module found in reference")

    # Output rows per M tile in `_matmul_nchw`.
    PM = 128
    # Put several small samples in one launch.
    GROUP = True

    def _matmul_nchw(self, Wm, fill, N, L, unit=1):
        """out[n] = Wm (Cout, K) @ cols[n] (K, L) for each sample, in NCHW order.

        `fill(n, b, l0, l1)` writes columns l0..l1 of sample n into b, a
        (K, l1-l0) bf16 view of the launch operand. K is padded to a multiple
        of 64 (at least 128), Cout to PM, L to BN. A sample too large for one
        launch is cut into bands of whole `unit`s of columns.
        Returns (N, Cout, L), a view of the padded result.
        """
        set_config(transform_tiling_script=MM_TRANSFORM)
        Cout, K = Wm.shape
        PM = self.PM
        Kp = max(128, -(-K // 64) * 64)
        Mp = -(-Cout // PM) * PM
        a = F.pad(Wm, (0, Kp - K, 0, Mp - Cout)).to(torch.bfloat16).contiguous()
        Lp = -(-L // BN) * BN
        cap = min(4096 * BN, (1 << 30) // (2 * Kp) // BN * BN)
        direct = Lp <= cap
        g = (
            min(N, cap // Lp, (1 << 28) // (2 * Kp * Lp))
            if direct and self.GROUP
            else 1
        )
        while g > 1 and N % g:
            g -= 1
        if g > 1:
            return self._matmul_grouped(a, fill, N, L, K, Cout, g)[:, :Cout, :L]
        step = L if direct else cap // unit * unit
        pieces = [
            (n, l0, min(l0 + step, L)) for n in range(N) for l0 in range(0, L, step)
        ]
        out = torch.empty((N, Mp, Lp if direct else L), dtype=torch.float32)

        def width_of(piece):
            return -(-(piece[2] - piece[1]) // BN) * BN

        def module(piece):
            return self._ck.module(
                _mm,
                (Mp // PM, width_of(piece) // BN),
                BLOCK_SIZE_M=PM,
                BLOCK_SIZE_N=BN,
                BLOCK_SIZE_K=Kp,
            )

        def job(piece):
            n, l0, l1 = piece
            cols, width = l1 - l0, width_of(piece)
            # Write the columns straight into a reserved slot's device buffer.
            mod = module(piece)
            slot = reserve_slot(mod)
            with release_on_error(mod, slot):
                if slot is None:
                    b = torch.empty((Kp, width), dtype=torch.bfloat16)
                else:
                    b = torch.frombuffer(
                        mod.slot_buffer(slot, 1, Kp * width * 2), dtype=torch.bfloat16
                    ).view(Kp, width)
                b[K:] = 0
                b[:K, cols:] = 0
                fill(n, b[:K, :cols], l0, l1)
                c = out[n] if direct else torch.empty((Mp, width), dtype=torch.float32)

            def launch():
                self._ck(
                    _mm,
                    (Mp // PM, width // BN),
                    a,
                    b,
                    c,
                    Mp,
                    width,
                    Kp,
                    a.stride(0),
                    a.stride(1),
                    b.stride(0),
                    b.stride(1),
                    c.stride(0),
                    c.stride(1),
                    BLOCK_SIZE_M=PM,
                    BLOCK_SIZE_N=BN,
                    BLOCK_SIZE_K=Kp,
                )
                if not direct:
                    out[n, :, l0:l1] = c[:, :cols]

            return on_slot(mod, slot, launch)

        # Compiling is not thread-safe: the first launch of each width runs here.
        seen, rest = set(), []
        for piece in pieces:
            if width_of(piece) in seen or module(piece) is not None:
                rest.append(piece)
            else:
                seen.add(width_of(piece))
                job(piece)()
        run_overlapped((job(piece) for piece in rest), compiled=True)
        return out[:, :Cout, :L]

    def _matmul_grouped(self, a, fill, N, L, K, Cout, g):
        """`_matmul_nchw` with g whole samples per launch. Returns (N, Mp, Lp)."""
        Mp, Kp = a.shape
        PM = self.PM
        Lp = -(-L // BN) * BN
        width = g * Lp
        grid = (Mp // PM, width // BN)
        kw = dict(BLOCK_SIZE_M=PM, BLOCK_SIZE_N=BN, BLOCK_SIZE_K=Kp)
        out = torch.empty((N, Mp, Lp), dtype=torch.float32)

        def job(n):
            mod = self._ck.module(_mm, grid, **kw)
            slot = reserve_slot(mod)
            with release_on_error(mod, slot):
                if slot is None:
                    b = torch.empty((Kp, width), dtype=torch.bfloat16)
                else:
                    b = torch.frombuffer(
                        mod.slot_buffer(slot, 1, Kp * width * 2), dtype=torch.bfloat16
                    ).view(Kp, width)
                bg = b.view(Kp, g, Lp)
                bg[K:] = 0
                bg[:K, :, L:] = 0
                for j in range(g):
                    fill(n + j, bg[:K, j, :L], 0, L)
                c = torch.empty((Mp, width), dtype=torch.float32)

            def launch():
                self._ck(
                    _mm,
                    grid,
                    a,
                    b,
                    c,
                    Mp,
                    width,
                    Kp,
                    a.stride(0),
                    a.stride(1),
                    b.stride(0),
                    b.stride(1),
                    c.stride(0),
                    c.stride(1),
                    **kw,
                )
                out[n : n + g, :Cout, :L] = c.view(Mp, g, Lp)[:Cout, :, :L].transpose(
                    0, 1
                )

            return on_slot(mod, slot, launch)

        first = 0
        if self._ck.module(_mm, grid, **kw) is None:
            job(0)()
            first = g
        run_overlapped((job(n) for n in range(first, N, g)), compiled=True)
        return out

    def _conv_pointwise(self, x):
        """1x1 conv, stride 1, no padding or bias: the columns are x itself."""
        N, Cin, H, Wd = x.shape
        Cout = self.weight.shape[0]
        assert self.bias is None
        xs = x.reshape(N, Cin, H * Wd)
        y = self._matmul_nchw(
            self.weight.reshape(Cout, Cin),
            lambda n, b, l0, l1: b.copy_(xs[n, :, l0:l1]),
            N,
            H * Wd,
        )
        return y.unflatten(2, (H, Wd))

    def _conv_nd(self, x, spatial, pads=None):
        """im2col conv. x is (N, Cin, *spatial_in); `spatial` is 1, 2 or 3.

        Stride-1 columns are built per kernel tap in bf16; strided convs use
        F.unfold. `pads` overrides the stored padding with a (before, after)
        pair per spatial dim; negative crops.
        """
        W = self.weight  # (Cout, Cin/groups, *ksize)
        if self.groups > 1:
            # A grouped conv as a dense one with a block-diagonal weight.
            g, cpg, opg = self.groups, W.shape[1], W.shape[0] // self.groups
            dense = torch.zeros((W.shape[0], g * cpg, *W.shape[2:]), dtype=W.dtype)
            for i in range(g):
                dense[i * opg : (i + 1) * opg, i * cpg : (i + 1) * cpg] = W[
                    i * opg : (i + 1) * opg
                ]
            W = dense
        Cout, Cin = W.shape[0], W.shape[1]
        ks = tuple(W.shape[2:])
        N = x.shape[0]
        stride, pad, dil = tuple(self.stride), tuple(self.padding), tuple(self.dilation)
        if pads is None:
            pads = [(p, p) for p in pad]
        outs = [
            (x.shape[2 + i] + sum(pads[i]) - dil[i] * (ks[i] - 1) - 1) // stride[i] + 1
            for i in range(spatial)
        ]
        L = math.prod(outs)
        K = Cin * math.prod(ks)
        Wm = W.reshape(Cout, K)
        if self.bias is not None:
            # Bias folded into the matmul: a row of ones and one more weight column.
            Wm = torch.cat([Wm, self.bias.reshape(Cout, 1)], dim=1)

        if all(s == 1 for s in stride):
            unit = L // outs[0]  # bands are whole leading-dim rows
            H0 = x.shape[2]
            inner = [q for p in reversed(pads[1:]) for q in p]
            padded = any(q for p in pads for q in p)

            def fill(n, b, l0, l1):
                r0, rows = l0 // unit, (l1 - l0) // unit
                lo = r0 - pads[0][0]
                hi = lo + rows + dil[0] * (ks[0] - 1)
                xb = x[n, :, max(lo, 0) : min(hi, H0)].to(torch.bfloat16)
                if padded:
                    xb = F.pad(xb, inner + [max(-lo, 0), max(hi - H0, 0)])
                taps = b[:K].view(Cin, *ks, rows, *outs[1:])  # unfold's row order
                for tap in itertools.product(*[range(k) for k in ks]):
                    src = [slice(tap[0] * dil[0], tap[0] * dil[0] + rows)]
                    src += [
                        slice(tap[i] * dil[i], tap[i] * dil[i] + outs[i])
                        for i in range(1, spatial)
                    ]
                    taps[(slice(None), *tap)].copy_(xb[(slice(None), *src)])
                if self.bias is not None:
                    b[K] = 1

        else:
            assert spatial <= 2 and all(a == b for a, b in pads)
            unit = 1
            lift = (lambda t: t + (1,)) if spatial == 1 else (lambda t: t)
            x4 = x.unsqueeze(-1) if spatial == 1 else x
            pad2 = pad + (0,) if spatial == 1 else pad

            def fill(n, b, l0, l1):
                cols = F.unfold(
                    x4[n : n + 1],
                    lift(ks),
                    dilation=lift(dil),
                    padding=pad2,
                    stride=lift(stride),
                )[0]
                b[:K] = cols[:, l0:l1]
                if self.bias is not None:
                    b[K] = 1

        y = self._matmul_nchw(Wm, fill, N, L, unit=unit)
        return y.unflatten(2, outs)

    def _conv2d(self, x):
        return self._conv_nd(x, 2)

    def _conv1d(self, x):
        return self._conv_nd(x, 1)

    def _conv3d(self, x):
        return self._conv_nd(x, 3)

    def _conv(self, x):
        """Auto-detect 1D vs 2D from the weight rank (Cout, Cin, *ksize)."""
        return self._conv_nd(x, self.weight.ndim - 2)

    def _conv_transpose(self, x):
        """Transposed conv as a forward conv on the zero-inserted, padded input with the
        weight flipped and Cin/Cout swapped. Weight is (Cin, Cout/groups, *ksize)."""
        W = self.weight
        spatial = W.ndim - 2
        Cin = W.shape[0]
        ksize = tuple(W.shape[2:])
        g = self.groups
        stride, pad, dil = self.stride, self.padding, self.dilation
        opad = self.output_padding
        # 1. zero-insert the input to dilate it by the stride
        xd = x
        for i in range(spatial):
            s = stride[i]
            if s > 1:
                sz = list(xd.shape)
                sz[2 + i] = (xd.shape[2 + i] - 1) * s + 1
                y = torch.zeros(sz, dtype=xd.dtype)
                idx = [slice(None)] * xd.ndim
                idx[2 + i] = slice(0, None, s)
                y[tuple(idx)] = xd
                xd = y
        # 2. asymmetric pad: dil*(k-1)-pad both sides, +output_padding on the far side
        pads = [
            (
                dil[i] * (ksize[i] - 1) - pad[i],
                dil[i] * (ksize[i] - 1) - pad[i] + opad[i],
            )
            for i in range(spatial)
        ]
        # 3. per group: forward conv with the flipped/transposed weight
        Cing = Cin // g
        fwd = lambda xx: self._conv_nd(xx, spatial, pads)
        saved = (
            self.weight,
            self.stride,
            self.padding,
            self.dilation,
            self.bias,
            self.groups,
        )
        self.stride = (1,) * spatial
        self.padding = (0,) * spatial
        self.dilation = dil
        self.bias = None
        self.groups = 1
        outs = []
        for gi in range(g):
            Wf = W[gi * Cing : (gi + 1) * Cing].transpose(0, 1)  # (Cout/g, Cin/g, *k)
            for i in range(spatial):
                Wf = Wf.flip(2 + i)
            self.weight = Wf.contiguous()
            outs.append(fwd(xd[:, gi * Cing : (gi + 1) * Cing]))
        (
            self.weight,
            self.stride,
            self.padding,
            self.dilation,
            self.bias,
            self.groups,
        ) = saved
        return outs[0] if g == 1 else torch.cat(outs, dim=1)

    def forward(self, x):
        return self._conv(x)

    def _ew(self, ck, kernel, a, b, dtype=torch.bfloat16):
        """Elementwise binary op on 1-D a,b (any length); pad to a chunk multiple."""
        n = a.numel()
        npad = -(-n // EW_CHUNK) * EW_CHUNK
        if npad != n:
            a = F.pad(a, (0, npad - n))
            b = F.pad(b, (0, npad - n))
        out = torch.empty(npad, dtype=dtype)
        chunked_apply(ck, kernel, out, [a, b], EW_BLOCK, EW_CHUNK)
        return out[:n]

    def _depthwise(self, x):
        return self._conv_nd(x, 2)

    def _pool_nd(self, x, ksize, stride, pad, dil, spatial, mode):
        """Windowed pooling over `spatial` dims via shifted window slices.

        avg: f32 sum of the zero-padded window slices, then one 1/K scale
        (count_include_pad=True). max: bf16 max with -inf padding.
        """
        if not hasattr(self, "_ack"):
            self._ack, self._mck = CachedKernel(), CachedKernel()
        N, C = x.shape[0], x.shape[1]
        spatial_in = x.shape[2:]
        outs = [
            (spatial_in[i] + 2 * pad[i] - dil[i] * (ksize[i] - 1) - 1) // stride[i] + 1
            for i in range(spatial)
        ]
        pad_arg = []
        for p in reversed(pad):  # F.pad consumes last dim first
            pad_arg += [p, p]
        padval = float("-inf") if mode == "max" else 0.0
        if (
            mode == "avg"
            and spatial == 1
            and stride[0] == 1
            and spatial_in[0] % 256 == 0
            and (N * C) % 256 == 0
            and 256 * 8 * -(-outs[0] // 2048) * (-(-(255 + ksize[0]) // 64) * 64)
            <= 1 << 25
        ):
            return self._avgpool1d_blocks(x, ksize[0], pad[0], outs[0])
        if all(s == 1 for s in stride):
            return self._pool_windowed(x, ksize, pad_arg, padval, dil, outs, mode)
        if (
            mode == "avg"
            and spatial == 2
            and tuple(stride) == tuple(ksize)
            and not any(pad)
            and outs[0] <= self._POOL_BAND
            and ksize[0] * (-(-outs[1] // BN) * BN) * self._POOL_BAND <= 1 << 25
            and (N * C * spatial_in[0]) % 16384 == 0
            and 16384 * spatial_in[1] <= 1 << 25
        ):
            return self._avgpool2d_blocks(x, ksize, outs)
        if (
            mode == "avg"
            and spatial == 3
            and tuple(ksize) == (3, 3, 3)
            and tuple(stride) == (2, 2, 2)
            and tuple(pad) == (1, 1, 1)
            and not any(d % 2 for d in spatial_in)
            and (N * C * spatial_in[0] * spatial_in[1] // 2)
            % ((1 << 25) // (2 * spatial_in[2]))
            == 0
            and (N * C * math.prod(spatial_in) // 8) % EW_CHUNK == 0
        ):
            return self._avgpool3d_k3s2(x)
        if mode == "max" and min(ksize) >= 2:
            widths = [1 << (o - 1).bit_length() for o in outs]
            lead, inner, ok = N * C * math.prod(spatial_in), 1, True
            for i in reversed(range(spatial)):
                lead //= spatial_in[i]
                inner *= widths[i]
                ok = ok and EW_CHUNK % inner == 0 and (lead * inner) % EW_CHUNK == 0
            if ok:
                return self._maxpool_sep(x, ksize, stride, pad, dil, outs, widths)
        xp = F.pad(x, pad_arg, value=padval).to(torch.bfloat16)
        acc = None
        for tap in itertools.product(*[range(k) for k in ksize]):
            idx = [slice(None), slice(None)]
            for i in range(spatial):
                start = tap[i] * dil[i]
                stop = start + (outs[i] - 1) * stride[i] + 1
                idx.append(slice(start, stop, stride[i]))
            sl = xp[tuple(idx)].contiguous().view(-1)
            if mode == "max":
                if acc is None:
                    acc = sl
                else:
                    set_config(transform_tiling_script=BINARY_BF16)
                    acc = self._ew(self._mck, _dw_max, acc, sl)
            else:
                slf = sl.float()
                if acc is None:
                    acc = slf
                else:
                    set_config(transform_tiling_script=BINARY_F32)
                    acc = self._ew(
                        self._ack, _dw_add_f32, acc, slf, dtype=torch.float32
                    )
        if mode == "avg":
            K = 1
            for k in ksize:
                K *= k
            inv = torch.full((acc.numel(),), 1.0 / K, dtype=torch.bfloat16)
            set_config(transform_tiling_script=BINARY_BF16)
            acc = self._ew(self._mck, _dw_mul, acc.to(torch.bfloat16), inv)
        return acc.float().view(N, C, *outs)

    def _maxpool_sep(self, x, ksize, stride, pad, dil, outs, widths):
        """Strided max pooling one dim at a time, last dim first.

        Output lengths are padded to a power of two (`widths`); pad positions
        are never read as outputs.
        """
        N, C = x.shape[:2]
        set_config(transform_tiling_script=BINARY_BF16)
        cur, lead, inner = x, x[0, 0].numel() * N * C, 1
        for i in reversed(range(len(outs))):
            L, k, st, p, d, out, wp = (
                x.shape[2 + i],
                ksize[i],
                stride[i],
                pad[i],
                dil[i],
                outs[i],
                widths[i],
            )
            lead //= L
            v = cur.reshape(lead, L, inner)
            per = wp * inner

            def tap(j, v=v, per=per):
                lo = max(
                    0, -(-(p - d * j) // st)
                )  # first output this tap is in range for
                hi = min(out - 1, (L - 1 + p - d * j) // st)  # last one
                i0 = st * lo - p + d * j

                def fill(buf, sl):
                    b = buf.view(-1, wp, inner)
                    b[:, :lo] = -float("inf")
                    b[:, hi + 1 : out] = -float("inf")
                    b[:, lo : hi + 1] = v[
                        sl.start // per : sl.stop // per,
                        i0 : i0 + st * (hi - lo) + 1 : st,
                    ]

                return Fill(fill)

            acc = scratch(self, ("maxpool", i), lead * per, torch.bfloat16)
            for j in range(1, k):
                chunked_apply(
                    self._mck,
                    _dw_max,
                    acc,
                    [tap(0) if j == 1 else acc, tap(j)],
                    EW_BLOCK,
                    EW_CHUNK,
                    in_dtype=torch.bfloat16,
                )
            cur, inner = acc, per
        y = cur.view(N, C, *widths)[
            (slice(None), slice(None)) + tuple(slice(o) for o in outs)
        ]
        return y.float()

    def _avgpool1d_blocks(self, x, k, p, lo):
        """Stride-1 1D average pooling as one matmul pass.

        The output is cut into blocks of 256; each block is a row of its
        256 + k - 1 inputs times a band matrix of 1/k.
        """
        N, C, L = x.shape
        span = 256 + k - 1
        K = -(-span // 64) * 64
        # Block rows per (sample, channel), rounded up to a multiple of 8.
        nb = -(-lo // 2048) * 8
        c = torch.arange(K)[:, None]
        o = torch.arange(256)[None, :]
        B = ((c >= o) & (c < o + k)).float() / k
        xs = x.view(N * C, L)

        def fill(a, j):
            a = a.view(256, nb, K)
            a[:, :, span:] = 0
            xp = F.pad(xs[j * 256 : (j + 1) * 256], (p, (nb - 1) * 256 + span - p - L))
            a[:, :, :span] = xp.unfold(1, span, 256)

        y = self._matmul_rows(fill, N * C // 256, 256 * nb, K, B)
        return y.view(N, C, nb * 256)[:, :, :lo]

    def _avgpool3d_k3s2(self, x):
        """3D average pooling with kernel 3, stride 2, padding 1 on even dims.

        One matmul pools along W and most of H; f32 adds finish H and D, and
        one bf16 multiply scales.
        """
        N, C, D, H, W = x.shape
        do, ho, wo = D // 2, H // 2, W // 2
        w = torch.arange(W)[:, None]
        o = torch.arange(wo)[None, :]
        win = ((w >= 2 * o - 1) & (w <= 2 * o + 1)).float()
        P = torch.zeros(2 * W, -(-2 * wo // BN) * BN)
        P[:W, :wo] = win  # even row -> pair sum
        P[W:, :wo] = win  # odd row  -> pair sum
        P[W:, wo : 2 * wo] = win  # odd row  -> odd row alone
        rows = x.view(-1, 2 * W)
        band = (1 << 25) // (2 * W)
        Y = self._matmul_rows(
            lambda a, j: a.copy_(rows[j * band : (j + 1) * band]),
            rows.shape[0] // band,
            band,
            2 * W,
            P,
        ).view(N * C * D, ho, -1)

        f32 = dict(in_dtype=torch.float32)

        def shifted(src, shape):
            """src delayed by one along dim 1, zero first; flat, in `shape` rows."""
            per = shape[0] * shape[1]

            def fill(buf, sl):
                b = buf.view(-1, *shape)
                b[:, 0] = 0
                b[:, 1:] = src[sl.start // per : sl.stop // per]

            return Fill(fill)

        set_config(transform_tiling_script=BINARY_F32)
        r = torch.empty(N * C * D * ho * wo, dtype=torch.float32)
        chunked_apply(
            self._ack,
            _dw_add_f32,
            r,
            [Batches(Y[:, :, :wo], wo), shifted(Y[:, :-1, wo : 2 * wo], (ho, wo))],
            EW_BLOCK,
            EW_CHUNK,
            **f32,
        )
        del Y
        r = r.view(N * C, D, ho * wo)
        acc = torch.empty(N * C * do * ho * wo, dtype=torch.float32)
        chunked_apply(
            self._ack,
            _dw_add_f32,
            acc,
            [Batches(r[:, 0::2], ho * wo), Batches(r[:, 1::2], ho * wo)],
            EW_BLOCK,
            EW_CHUNK,
            **f32,
        )
        out = torch.empty_like(acc)
        chunked_apply(
            self._ack,
            _dw_add_f32,
            out,
            [acc, shifted(r[:, 1:-1:2], (do, ho * wo))],
            EW_BLOCK,
            EW_CHUNK,
            **f32,
        )

        set_config(transform_tiling_script=BINARY_BF16)
        acc = torch.empty(out.numel(), dtype=torch.bfloat16)
        inv = torch.full((EW_CHUNK,), 1.0 / 27, dtype=torch.bfloat16)
        chunked_apply(
            self._mck,
            _dw_mul,
            acc,
            [out, Repeat(inv)],
            EW_BLOCK,
            EW_CHUNK,
            in_dtype=torch.bfloat16,
        )
        return acc.float().view(N, C, do, ho, wo)

    _POOL_BAND = 6144  # rows per launch in the second stage of _avgpool2d_blocks

    def _avgpool2d_blocks(self, x, ksize, outs):
        """2D average pooling with stride == kernel and no padding, as two matmuls:
        one sums windows along the width, one sums groups of kh rows and scales."""
        N, C, H, W = x.shape
        kh, kw = ksize
        ho, wo = outs
        wp = -(-wo // BN) * BN
        P = torch.zeros(W, wp)
        for o in range(wo):
            P[o * kw : (o + 1) * kw, o] = 1
        band = 16384
        rows = x.view(-1, W)
        o1 = self._matmul_rows(
            lambda a, j: a.copy_(rows[j * band : (j + 1) * band]),
            rows.shape[0] // band,
            band,
            W,
            P,
        ).view(N * C, H, wp)

        Q = torch.zeros(kh * wp, wp)
        for t in range(kh):
            Q[t * wp : (t + 1) * wp].fill_diagonal_(1.0 / (kh * kw))
        M = self._POOL_BAND
        per = M // ho  # images per launch
        nb = -(-(N * C) // per)

        def fill(a, j):
            src = o1[j * per : (j + 1) * per, : ho * kh]
            n = src.shape[0]
            a[: n * ho].view(n, ho, kh, wp).copy_(src.view(n, ho, kh, wp))
            a[n * ho :] = 0

        o2 = self._matmul_rows(fill, nb, M, kh * wp, Q)
        y = o2[:, : per * ho].reshape(-1, ho, wp)[: N * C, :, :wo]
        return y.reshape(N, C, ho, wo)

    def _pool_windowed(self, x, ksize, pad_arg, padval, dil, outs, mode):
        """Stride-1 pooling as running windows over the flat padded input.

        A window of 2w is two windows of w, one shifted by w, so a kernel of k
        takes about log2(k) elementwise passes per dim.
        """
        N, C = x.shape[0], x.shape[1]
        if mode == "max":
            kernel, ck, dtype = _dw_max, self._mck, torch.bfloat16
            set_config(transform_tiling_script=BINARY_BF16)
        else:
            kernel, ck, dtype = _dw_add_f32, self._ack, torch.float32
            set_config(transform_tiling_script=BINARY_F32)
        pads = pad_arg[::-2]  # per spatial dim, first to last
        dims = [x.shape[2 + i] + 2 * p for i, p in enumerate(pads)]
        n = N * C * math.prod(dims)
        npad = -(-n // EW_CHUNK) * EW_CHUNK
        units = [math.prod(dims[i + 1 :]) for i in range(len(dims))]
        reach = sum((k - 1) * d * u for k, d, u in zip(ksize, dil, units))
        cur = torch.full((npad + reach,), padval, dtype=dtype)
        inner = [slice(p, p + x.shape[2 + i]) for i, p in enumerate(pads)]
        cur[:n].view(N, C, *dims)[(slice(None), slice(None), *inner)].copy_(x)

        def combine(a, b, shift):
            """a[j] (op) b[j + shift]"""
            out = torch.empty(npad + reach, dtype=dtype)
            chunked_apply(
                ck,
                kernel,
                out[:npad],
                [a[:npad], b[shift : shift + npad]],
                EW_BLOCK,
                EW_CHUNK,
            )
            return out

        for k, d, u in zip(ksize, dil, units):
            if mode == "max":
                # max is idempotent, so windows may overlap
                w = 1
                while w < k:
                    step = min(w, k - w)
                    cur = combine(cur, cur, step * d * u)
                    w += step
            else:
                # sums must not overlap: compose k from its binary expansion
                powers, w = {1: cur}, 1
                while 2 * w <= k:
                    powers[2 * w] = combine(powers[w], powers[w], w * d * u)
                    w *= 2
                cur, off = powers[w], w
                while off < k:
                    w = 1 << ((k - off).bit_length() - 1)
                    cur = combine(cur, powers[w], off * d * u)
                    off += w
                del powers
        res = cur[:n].view(N, C, *dims)[
            (slice(None), slice(None), *[slice(0, o) for o in outs])
        ]
        if mode == "avg":
            inv = torch.full((1,), 1.0 / math.prod(ksize), dtype=torch.bfloat16).expand(
                npad
            )
            set_config(transform_tiling_script=BINARY_BF16)
            flat = F.pad(
                res.reshape(-1).to(torch.bfloat16), (0, -res.numel() % EW_CHUNK)
            )
            out = torch.empty_like(flat)
            chunked_apply(
                self._mck, _dw_mul, out, [flat, inv.contiguous()], EW_BLOCK, EW_CHUNK
            )
            return out[: res.numel()].float().view(res.shape)
        return res

    def _avgpool_nd(self, x, ksize, stride, pad, spatial):
        dil = tuple(1 for _ in range(spatial))
        return self._pool_nd(x, ksize, stride, pad, dil, spatial, "avg")

    def _maxpool_nd(self, x, ksize, stride, pad, dil, spatial):
        return self._pool_nd(x, ksize, stride, pad, dil, spatial, "max")
