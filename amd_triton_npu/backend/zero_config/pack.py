# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""Host packing of dense bf16 operands into the GEMM template's layouts
(tl.extra.air.bfp16's "air_tiles" and "air_b_packets"), with a byte-exact
bfp16 encoder (host_bfp.bfp_rows), and the decodes back for checking.

air_tiles: tiles of 32 rows by 128 columns, 4608 bytes, row-major over
[rows/32][cols/128]; in a tile, blocks [2][16][2] (row block pair, column
block, the pair's two); a block is 8 rows of (exponent byte, 8 mantissas).
air_b_packets: tiles of 64 rows by 128 columns; a tile is two 5120-byte
packets, one per half of its columns, each blocks [4][8][2] (row block pair,
column block, the pair's two) and then padding."""

import numpy as np
import torch
from .host_bfp import bfp_rows


def _enc(blocks):
    """bf16 tensor [..., 8 rows, 8 cols] -> uint8 [..., 8, 9]."""
    return bfp_rows(blocks.contiguous().view(torch.int16).numpy().view(np.uint16))


def a_tiles(a):
    """a bf16 [R, K] (R % 32 == 0, K % 128 == 0) -> bytes [R/32][K/128][4608]."""
    R, K = a.shape
    x = a.reshape(R // 32, 2, 2, 8, K // 128, 16, 8)  # [rt][pair][mem][r][kt][cb][c]
    x = x.permute(0, 4, 1, 5, 2, 3, 6)  # [rt][kt][pair][cb][mem][r][c]
    return _enc(x).reshape(R // 32, K // 128, 4608)


def b_packets(bt):
    """bt bf16 [N, K] (B^T; N % 64 == 0, K % 128 == 0) -> bytes
    [N/64][K/128][2][5120]."""
    N, K = bt.shape
    x = bt.reshape(
        N // 64, 4, 2, 8, K // 128, 2, 8, 8
    )  # [nt][pair][mem][r][kt][half][cb][c]
    x = x.permute(0, 4, 5, 1, 6, 2, 3, 7)  # [nt][kt][half][pair][cb][mem][r][c]
    enc = _enc(x).reshape(N // 64, K // 128, 2, 4608)
    out = np.zeros((N // 64, K // 128, 2, 5120), np.uint8)
    out[..., :4608] = enc
    return out


def _dec(rec):
    """uint8 [..., 8, 9] -> f64 [..., 8, 8]."""
    e = rec[..., 0].astype(np.int64)
    m = rec[..., 1:].view(np.int8).astype(np.float64)
    v = m * np.exp2(e[..., None] - 133.0)
    v[e == 0] = 0.0
    return v


def a_tiles_decode(t):
    rt, kt = t.shape[:2]
    v = _dec(t.reshape(rt, kt, 2, 16, 2, 8, 9))  # [rt][kt][pair][cb][mem][r][c]
    return torch.from_numpy(v.transpose(0, 2, 4, 5, 1, 3, 6).reshape(rt * 32, kt * 128))


def b_packets_decode(p):
    nt, kt = p.shape[:2]
    v = _dec(
        p[..., :4608].reshape(nt, kt, 2, 4, 8, 2, 8, 9)
    )  # [nt][kt][half][pair][cb][mem][r][c]
    return torch.from_numpy(
        v.transpose(0, 3, 5, 6, 1, 2, 4, 7).reshape(nt * 64, kt * 128)
    )


if __name__ == "__main__":
    g = torch.Generator().manual_seed(0)
    a = torch.randn(64, 256, generator=g).to(torch.bfloat16)
    bt = torch.randn(128, 256, generator=g).to(torch.bfloat16)
    da, db = a_tiles_decode(a_tiles(a)), b_packets_decode(b_packets(bt))
    # bfp16 keeps 8 bits of the block's largest exponent: compare relative to the block max
    ra = (
        (da - a.double()).abs()
        / a.double()
        .abs()
        .reshape(8, 8, 32, 8)
        .amax((1, 3), keepdim=True)
        .expand(8, 8, 32, 8)
        .reshape(64, 256)
    ).max()
    print("A roundtrip: max |err| / block max =", float(ra))
    rb = (
        (db - bt.double()).abs()
        / bt.double()
        .abs()
        .reshape(16, 8, 32, 8)
        .amax((1, 3), keepdim=True)
        .expand(16, 8, 32, 8)
        .reshape(128, 256)
    ).max()
    print("B roundtrip: max |err| / block max =", float(rb))
