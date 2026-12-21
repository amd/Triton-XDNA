# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The Qwen4 decode's weights as its superkernel's cores read them: mlir-air's
layouts (qwen4_35b_a3b_q4nx_decode.py dense_units, expert_units, misc_row,
hc_records, from mlir-air's sources through `airsrc`), each unit repacked in
place for a Triton core (size and order unchanged, so the transfers are
mlir-air's): Q8 pairs (q8h.pack_pair), the router's units (bf16q.pack_rt),
an attention layer's indexer units (bf16q.pack_quad), the experts' Q4_K
blocks (hy_superkernel.q4k.pack_block)."""

import sys

import numpy as np

import airsrc
from hy_superkernel import q4k

from . import bf16q, q8h

R, E, G_DENSE, G_EXP = 4, 256, 704, 96
U_RT = 640  # the router's 16 units' first in a layer's dense units
U_PAD0, U_IDX1, U_PAD1 = (
    224,
    288,
    320,
)  # an attention layer's indexer units; the q k v units it skips


def decode_modules():
    """(mlir-air's qwen4 decode module, its weights module)."""
    sys.path.insert(0, str(airsrc.air_llms_root() / "qwen4_35b_a3b_q4nx"))
    import qwen4_35b_a3b_q4nx_decode as Q
    import qwen4_35b_a3b_q4nx_weights as W

    return Q, W


def pack_dense(wd, attention=False):
    """A layer's dense units [..., G_DENSE][4 cores][UNIT] (decode.dense_units)
    as the cores read them; `attention`: an attention layer's (its indexer's
    bf16 units in the q k v rounds it skips; the units past them, which it
    does not read, moved to the end)."""
    lead = wd.shape[:-3]
    u = wd.reshape(*lead, G_DENSE // 2, 2, R, q8h.UNIT).swapaxes(
        -3, -2
    )  # [pair][core][2][UNIT]
    out = q8h.pack_pair(u)
    rt = slice(U_RT // 2, (U_RT + 16) // 2)
    out[..., rt, :, :, :] = bf16q.pack_rt(u[..., rt, :, :, :])
    out = np.ascontiguousarray(out.swapaxes(-3, -2)).reshape(wd.shape)
    if attention:
        q = (
            wd[..., U_PAD0:U_IDX1, :, :]
            .reshape(*lead, (U_IDX1 - U_PAD0) // 4, 4, R, q8h.UNIT)
            .swapaxes(-3, -2)
        )
        q = np.ascontiguousarray(bf16q.pack_quad(q).swapaxes(-3, -2))
        out[..., U_PAD0:U_IDX1, :, :] = q.reshape(*lead, U_IDX1 - U_PAD0, R, q8h.UNIT)
        # the units it skips moved last: its units one run [0, G_DENSE - 32),
        # a GDN layer's that run and [G_DENSE - 32, G_DENSE) (two transfers a
        # channel, not mlir-air's three: the router core's code is short of
        # program memory)
        out = np.concatenate(
            [
                out[..., :U_IDX1, :, :],
                out[..., U_PAD1:, :, :],
                out[..., U_IDX1:U_PAD1, :, :],
            ],
            -3,
        )
    return out


def experts(w, Q, layers):
    """The layers' routed experts' units, [len(layers) E][G_EXP][4][UNIT]
    (decode.expert_units), as the cores read them."""
    out = np.empty((len(layers) * E, G_EXP, R, q8h.UNIT), np.uint8)
    for i, l in enumerate(layers):
        we = Q.expert_units(w, l)
        for e0 in range(0, E, 16):
            out[i * E + e0 : i * E + e0 + 16] = q4k.pack_block(we[e0 : e0 + 16])
    return out
