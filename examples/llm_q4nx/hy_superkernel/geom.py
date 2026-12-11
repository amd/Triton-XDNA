# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Hy-Memory-30B-A3B's decode shapes and tile map, taken from mlir-air's
example (its weights reader and MoE block), so that the two decodes cannot
drift apart."""

import os
import sys

import triton.language as tl

import airsrc

airsrc.register_air_examples()
_HY = os.path.join(str(airsrc.air_llms_root()), "hy_memory_30b_a3b_q4nx")
if _HY not in sys.path:
    sys.path.insert(0, _HY)

import hy_memory_30b_a3b_q4nx_weights as W  # noqa: E402
import moe_block as MB  # noqa: E402

D, DH, NQ, NKV = W.D, W.DH, W.NQ, W.NKV
DQ, DK = NQ * DH, NKV * DH
QKV = DQ + 2 * DK
EPS = W.EPS
R, RB, CB = MB.R, MB.RB, MB.CB  # array rows, row block, column block
BB = MB.BB  # a Q4_K block's bytes
BW = BB // 2  # ... as int16 words
NCOL = MB.NCOL  # array columns
COLUMNS = MB.COLUMNS  # their physical columns
ASM = MB.ASM  # the assemble memtile's column
NCB_X = MB.NCB_X  # column blocks of x
HDR = 2  # a packet header's bf16 slots in front of a round
ROUND = NCOL * R * RB  # rows of a round
# rounds of the projections: k and v, q
RG_KV, RG_Q = 2 * DK // ROUND, DQ // ROUND
# consumers of the array's rounds, the egress's broadcast index
ROPE, RMS, GLU = range(3)
RMS_AT, ROPE_AT = (2, 2), (2, 3)
ROPE_W = 3 * DH  # [cos | sin | q_norm | k_norm]

# as constexprs, for the jitted code
D_ = tl.constexpr(D)
DH_ = tl.constexpr(DH)
NQ_ = tl.constexpr(NQ)
NKV_ = tl.constexpr(NKV)
DQ_ = tl.constexpr(DQ)
DK_ = tl.constexpr(DK)
QKV_ = tl.constexpr(QKV)
EPS_ = tl.constexpr(EPS)
BW_ = tl.constexpr(BW)
NCB_X_ = tl.constexpr(NCB_X)
ROUND_ = tl.constexpr(ROUND)
RG_KV_ = tl.constexpr(RG_KV)
RG_Q_ = tl.constexpr(RG_Q)
ROPE_W_ = tl.constexpr(ROPE_W)
HDR_ = tl.constexpr(HDR)
ROPE_ = tl.constexpr(ROPE)
RMS_ = tl.constexpr(RMS)
GLU_ = tl.constexpr(GLU)

# attention: 4 units, one KV head and its 8 q heads each; units 2c, 2c + 1 on
# column CU_COLS[c], fed by that column's memtile; each unit's qk core, its kv
# core one row up
NCU, QH = NKV, NQ // NKV
CU_COLS = [3, 4]
CU_LOC = [(col, row) for col in CU_COLS for row in (2, 4)]
HPM = 2 * DH  # a memtile's KV heads' width
BLK = 16 * DH  # a unit's K or V block
# the qk core's scores to the kv core (p of 8 heads, then each group's c at
# 128 + 32 G), a power of two: copied whole, one access a block
S_BLK = 256
O_COL = 3  # the memtile that gathers the units' outputs
# the scores' scale, as the bf16 the kernels multiply by
SCALE = float(
    __import__("numpy").float32(DH**-0.5).astype(__import__("ml_dtypes").bfloat16)
)
SCALE_ = tl.constexpr(SCALE)
RG_O = D // ROUND  # o's rounds
NCB_O = DQ // CB  # o's column blocks
QH_ = tl.constexpr(QH)
HPM_ = tl.constexpr(HPM)
BLK_ = tl.constexpr(BLK)
S_BLK_ = tl.constexpr(S_BLK)
RG_O_ = tl.constexpr(RG_O)
NCB_O_ = tl.constexpr(NCB_O)

# the MoE block (mlir-air's moe_block.py): shared expert's rounds, experts'
I = MB.I  # an expert's intermediate width
TURNS = MB.TURNS
NCB_H = MB.NCB_H  # column blocks of a GLU output
RG_SGU, RG_SDN = MB.RG_SGU, MB.RG_SDN
RG_GU, RG_DN = MB.RG_GU, MB.RG_DN
SLICES = MB.SLICES
NRB_R = MB.NRB_R  # the router's row blocks
N_LG = MB.N_LG  # the router core's logits: logits | bias | flag
BLOCK = MB.BLOCK  # a router weight block, bf16
I_ = tl.constexpr(I)
NCB_H_ = tl.constexpr(NCB_H)
RG_SGU_ = tl.constexpr(RG_SGU)
RG_SDN_ = tl.constexpr(RG_SDN)
RG_GU_ = tl.constexpr(RG_GU)
RG_DN_ = tl.constexpr(RG_DN)
SLICES_ = tl.constexpr(SLICES)
NRB_R_ = tl.constexpr(NRB_R)
N_LG_ = tl.constexpr(N_LG)
BLOCK_ = tl.constexpr(BLOCK)

# the decode's layers: an expert's blocks (gate/up, then down) in WE; a
# layer's row of M, [x | w1 | w2 | bias block | router blocks] (x a slot
# only the host's x of a wave's first layer fills, as mlir-air's decode)
G_EXP = RG_GU * NCB_X + RG_DN * NCB_H
MLEN = BLOCK * (1 + NRB_R * NCB_X)
MROW = 3 * D + MLEN
G_EXP_ = tl.constexpr(G_EXP)
MLEN_ = tl.constexpr(MLEN)
MROW_ = tl.constexpr(MROW)
E_N = MB.E  # experts a layer
TURNS_ = tl.constexpr(TURNS)
