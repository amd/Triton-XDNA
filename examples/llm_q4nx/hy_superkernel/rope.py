# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The RoPE core's kernel, as mlir-air's Hy-Memory decode has it (air-FLM's
rope.cc, through fused_decode_gdn): each q and k head RMS-normed in place
(qk_norm: x w times 1 / rms, rounded once) and rotated, v as it is."""

import triton
import triton.language as tl

from fd_superkernel.kernels import rotate
from gemma4_superkernel.kernels import copy_n


@triton.jit
def head_norm(x, w, sq, D: tl.constexpr, EPS: tl.constexpr):
    """x = x w / sqrt(mean(x^2) + EPS) in place, D bf16 (rope.cc's
    qk_norm): x w times the scale in f32, rounded once; sq 64 f32."""
    k = tl.arange(0, 32)
    tl.store(sq + k, tl.zeros([32], tl.float32))
    for c in range(D // 32):
        v = tl.load(x + c * 32 + k).to(tl.float32)
        tl.store(sq + k, tl.load(sq + k) + v * v)
    # the upper 16 lanes folded onto the lower with a 32-lane add (an f32
    # sum of a vector is a 16-lane op), then lanes 0 .. 15 summed
    h = tl.arange(0, 16)
    tl.store(sq + 32 + h, tl.load(sq + 16 + h))
    tl.store(sq + 48 + h, tl.zeros([16], tl.float32))
    tl.store(sq + k, tl.load(sq + k) + tl.load(sq + 32 + k))
    ms = tl.sum(tl.load(sq + h)) * (1.0 / D) + EPS
    # 1 / sqrt(ms): the bit-level first guess (not >> 1: mlir-aie makes a
    # scalar shift a rounding SRS), then two Newton steps
    i = 0x5F3759DF - ms.to(tl.int32, bitcast=True) // 2
    r = i.to(tl.float32, bitcast=True)
    r = r * (1.5 - 0.5 * ms * r * r)
    r = r * (1.5 - 0.5 * ms * r * r)
    rv = tl.full([32], r, tl.float32)
    for c in range(D // 32):
        o = c * 32 + k
        xw = tl.load(x + o).to(tl.float32) * tl.load(w + o).to(tl.float32)
        tl.store(x + o, (xw * rv).to(tl.bfloat16))


@triton.jit
def hy_rope(
    q,
    kk,
    v,
    qkv,
    w,
    sq,
    NQ: tl.constexpr,
    NKV: tl.constexpr,
    DH: tl.constexpr,
    EPS: tl.constexpr,
):
    """q, k, v from the QKV projection's [q | k | v] at qkv: each q head
    q-normed and rotated, each k head k-normed and rotated, v as it is. w:
    [cos DH / 2 | sin DH / 2 | q_norm DH | k_norm DH]."""
    for h in range(NQ):
        head_norm(qkv + h * DH, w + DH, sq, DH, EPS)
        rotate(q + h * DH, qkv + h * DH, w, DH, DH)
    for h in range(NKV):
        o = (NQ + h) * DH
        head_norm(qkv + o, w + 2 * DH, sq, DH, EPS)
        rotate(kk + h * DH, qkv + o, w, DH, DH)
    copy_n(v, qkv + (NQ + NKV) * DH, NKV * DH)
