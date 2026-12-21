# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A batched sequence of row-split GEMM jobs (mlir-air shared/fused_prefill
txn_batch.build) with its per-job assembly (hostops.c txn_jobs) as a Triton
CPU kernel: job i's tasks (BD set i % 2) with its byte offsets added to the
64-bit arg_plus words of its patches, after the tasks of job i > 0 the waits
for job i - 1's C, the last job's waits at the end."""

import numpy as np
import torch
import triton
import triton.language as tl


@triton.jit
def _txn_jobs(
    dst,
    tasks,
    waits,
    plus,
    parg,
    off,
    L,
    Lw,
    NP,
    BL: tl.constexpr,
    BW: tl.constexpr,
    BP: tl.constexpr,
):
    i = tl.program_id(0)
    base = i * (L + Lw) - tl.where(i > 0, Lw, 0)
    for c0 in range(0, L, BL):
        c = c0 + tl.arange(0, BL)
        tl.store(
            dst + base + c, tl.load(tasks + (i % 2) * L + c, mask=c < L), mask=c < L
        )
    w = tl.arange(0, BW)
    if i > 0:
        tl.store(dst + base + L + w, tl.load(waits + w, mask=w < Lw), mask=w < Lw)
    k = tl.arange(0, BP)
    km = k < NP
    pk = tl.load(plus + k, mask=km, other=0)
    lo = tl.load(dst + base + pk, mask=km, other=0).to(tl.int64) & 0xFFFFFFFF
    hi = tl.load(dst + base + pk + 1, mask=km, other=0).to(tl.int64) & 0xFFFFFFFF
    v = ((hi << 32) | lo) + tl.load(
        off + i * 3 + tl.load(parg + k, mask=km, other=0), mask=km, other=0
    )
    tl.store(dst + base + pk, (v & 0xFFFFFFFF).to(tl.int32), mask=km)
    tl.store(dst + base + pk + 1, ((v >> 32) & 0xFFFFFFFF).to(tl.int32), mask=km)


def txn_jobs(dst, tasks, waits, plus, parg, off):
    """hostops.txn_jobs: dst uint32 [jobs (L + Lw)] (numpy, written in place)."""
    nj, L, Lw = len(off), tasks.shape[1], len(waits)
    d = torch.from_numpy(dst.view(np.int32))
    _txn_jobs[(nj,)](d, torch.from_numpy(np.ascontiguousarray(tasks).view(np.int32)),
                     torch.from_numpy(np.ascontiguousarray(waits).view(np.int32)), torch.from_numpy(plus),
                     torch.from_numpy(parg), torch.from_numpy(np.ascontiguousarray(off, np.int64)), L, Lw, len(plus),
                     256, triton.next_power_of_2(max(Lw, 1)), triton.next_power_of_2(max(len(plus), 1)))  # fmt: skip
    # the last job's waits
    dst[nj * (L + Lw) - Lw :] = waits


def build(groups, out=None):
    """txn_batch.build with txn_jobs here."""
    from air_examples.llms.shared.fused_prefill import txn_batch as TB

    groups = [(b, off) for b, off in groups if len(off)]
    n = TB.size(groups)
    words = np.empty(n, np.uint32) if out is None else out[:n]
    words[:4] = groups[0][0].header
    pos, n_ops = 4, 0
    for b, off in groups:
        j = len(off)
        r = len(b.rtp)
        words[pos : pos + r] = b.rtp
        words[pos + b.nrs] = j * b.rounds
        pos += r
        m = j * (b.tasks.shape[1] + len(b.waits))
        txn_jobs(words[pos : pos + m], b.tasks, b.waits, b.pos, b.parg, off)
        pos += m
        n_ops += b.n_rtp + j * (b.n_tasks + b.n_waits)
    words[2], words[3] = n_ops, 4 * n
    return words
