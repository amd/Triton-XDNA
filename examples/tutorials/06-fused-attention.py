# Copyright (c) 2020-2026 the Triton authors. MIT licensed.
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""
Fused Attention
===============
Triton's tutorial 06 (python/tutorials/06-fused-attention.py) on the NPU,
forward. The kernels, `_attn_fwd` and `_attn_fwd_inner`, and what they use
are the tutorial's, unmodified (reformatted by black) at triton commit
c8e7cc932320. The launch is the tutorial's forward without its CUDA parts:
the descriptors are the tensors themselves (the kernel makes its own), their
scratch is on the host, and one of the tutorial's configs is launched rather
than autotuned. The unit test runs full and causal attention through the
normal compiler path, with no transform script, and checks the output
against a model of the NPU's arithmetic (`attention_reference`) within a
bound for it. The backward and the tutorial's benchmark are left out.
"""

import os
import sys

import torch

import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor  # noqa: F401

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import benchmark  # noqa: E402

# Before DEVICE is read from the active driver.
benchmark.select_npu_backend()

DEVICE = triton.runtime.driver.active.get_active_torch_device()


def is_hip():
    return triton.runtime.driver.active.get_current_target().backend == "hip"


def is_cuda():
    return triton.runtime.driver.active.get_current_target().backend == "cuda"


def supports_host_descriptor():
    return is_cuda() and torch.cuda.get_device_capability()[0] >= 9


def is_blackwell():
    return is_cuda() and torch.cuda.get_device_capability()[0] == 10


def is_hopper():
    return is_cuda() and torch.cuda.get_device_capability()[0] == 9


@triton.jit
def _attn_fwd_inner(
    acc,
    l_i,
    m_i,
    q,  #
    desc_k,
    desc_v,  #
    offset_y,
    dtype: tl.constexpr,
    start_m,
    qk_scale,  #
    BLOCK_M: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,  #
    STAGE: tl.constexpr,
    offs_m: tl.constexpr,
    offs_n: tl.constexpr,  #
    N_CTX: tl.constexpr,
    warp_specialize: tl.constexpr,
    IS_HOPPER: tl.constexpr,
):
    # range of values handled by this stage
    if STAGE == 1:
        lo, hi = 0, start_m * BLOCK_M
    elif STAGE == 2:
        lo, hi = start_m * BLOCK_M, (start_m + 1) * BLOCK_M
        lo = tl.multiple_of(lo, BLOCK_M)
    # causal = False
    else:
        lo, hi = 0, N_CTX
    offsetk_y = offset_y + lo
    if dtype == tl.float8e5:
        offsetv_y = offset_y * HEAD_DIM + lo
    else:
        offsetv_y = offset_y + lo
    # loop over k, v and update accumulator
    for start_n in tl.range(lo, hi, BLOCK_N, warp_specialize=warp_specialize):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        # -- compute qk ----
        k = desc_k.load([offsetk_y, 0]).T
        qk = tl.dot(q, k)
        if STAGE == 2:
            mask = offs_m[:, None] >= (start_n + offs_n[None, :])
            qk = qk * qk_scale + tl.where(mask, 0, -1.0e6)
            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            qk -= m_ij[:, None]
        else:
            m_ij = tl.maximum(m_i, tl.max(qk, 1) * qk_scale)
            qk = qk * qk_scale - m_ij[:, None]
        p = tl.math.exp2(qk)
        # -- compute correction factor
        alpha = tl.math.exp2(m_i - m_ij)
        l_ij = tl.sum(p, 1)
        # -- update output accumulator --
        if not IS_HOPPER and warp_specialize and BLOCK_M == 128 and HEAD_DIM == 128:
            BM: tl.constexpr = acc.shape[0]
            BN: tl.constexpr = acc.shape[1]
            acc0, acc1 = acc.reshape([BM, 2, BN // 2]).permute(0, 2, 1).split()
            acc0 = acc0 * alpha[:, None]
            acc1 = acc1 * alpha[:, None]
            acc = tl.join(acc0, acc1).permute(0, 2, 1).reshape([BM, BN])
        else:
            acc = acc * alpha[:, None]
        # prepare p and v for the dot
        if dtype == tl.float8e5:
            v = desc_v.load([0, offsetv_y]).T
        else:
            v = desc_v.load([offsetv_y, 0])
        p = p.to(dtype)
        # note that this non transposed v for FP8 is only supported on Blackwell
        acc = tl.dot(p, v, acc)
        # update m_i and l_i
        # place this at the end of the loop to reduce register pressure
        l_i = l_i * alpha + l_ij
        m_i = m_ij
        offsetk_y += BLOCK_N
        offsetv_y += BLOCK_N
    return acc, l_i, m_i


def _host_descriptor_pre_hook(nargs):
    BLOCK_M = nargs["BLOCK_M"]
    BLOCK_N = nargs["BLOCK_N"]
    HEAD_DIM = nargs["HEAD_DIM"]
    if not isinstance(nargs["desc_q"], TensorDescriptor):
        return
    nargs["desc_q"].block_shape = [BLOCK_M, HEAD_DIM]
    if nargs["FP8_OUTPUT"]:
        nargs["desc_v"].block_shape = [HEAD_DIM, BLOCK_N]
    else:
        nargs["desc_v"].block_shape = [BLOCK_N, HEAD_DIM]
    nargs["desc_k"].block_shape = [BLOCK_N, HEAD_DIM]
    nargs["desc_o"].block_shape = [BLOCK_M, HEAD_DIM]


if is_hip():
    NUM_STAGES_OPTIONS = [1]
elif supports_host_descriptor():
    NUM_STAGES_OPTIONS = [2, 3, 4]
else:
    NUM_STAGES_OPTIONS = [2, 3, 4]

configs = [
    triton.Config(
        {"BLOCK_M": BM, "BLOCK_N": BN},
        num_stages=s,
        num_warps=w,
        pre_hook=_host_descriptor_pre_hook,
    )
    for BM in [64, 128]
    for BN in [32, 64, 128]
    for s in NUM_STAGES_OPTIONS
    for w in [4, 8]
]
if "PYTEST_VERSION" in os.environ:
    # Use a single config in testing for reproducibility
    configs = [
        triton.Config(
            dict(BLOCK_M=128, BLOCK_N=64),
            num_stages=2,
            num_warps=4,
            pre_hook=_host_descriptor_pre_hook,
        ),
    ]


def keep(conf):
    BLOCK_M = conf.kwargs["BLOCK_M"]
    BLOCK_N = conf.kwargs["BLOCK_N"]
    return not (
        is_cuda()
        and torch.cuda.get_device_capability()[0] == 9
        and BLOCK_M * BLOCK_N < 128 * 128
        and conf.num_warps == 8
    )


def prune_invalid_configs(configs, named_args, **kwargs):
    N_CTX = kwargs["N_CTX"]
    STAGE = kwargs["STAGE"]

    # Filter out configs where BLOCK_M > N_CTX
    # Filter out configs where BLOCK_M < BLOCK_N when causal is True
    return [
        conf
        for conf in configs
        if conf.kwargs.get("BLOCK_M", 0) <= N_CTX
        and (
            conf.kwargs.get("BLOCK_M", 0) >= conf.kwargs.get("BLOCK_N", 0) or STAGE == 1
        )
    ]


@triton.jit
def _maybe_make_tensor_desc(desc_or_ptr, shape, strides, block_shape):
    if isinstance(desc_or_ptr, tl.tensor_descriptor):
        return desc_or_ptr
    else:
        return tl.make_tensor_descriptor(desc_or_ptr, shape, strides, block_shape)


@triton.autotune(
    configs=list(filter(keep, configs)),
    key=["N_CTX", "HEAD_DIM", "FP8_OUTPUT", "warp_specialize"],
    prune_configs_by={"early_config_prune": prune_invalid_configs},
)
@triton.jit
def _attn_fwd(
    sm_scale,
    M,  #
    Z,
    H,
    desc_q,
    desc_k,
    desc_v,
    desc_o,
    N_CTX,  #
    HEAD_DIM: tl.constexpr,  #
    BLOCK_M: tl.constexpr,  #
    BLOCK_N: tl.constexpr,  #
    FP8_OUTPUT: tl.constexpr,  #
    STAGE: tl.constexpr,  #
    warp_specialize: tl.constexpr,  #
    IS_HOPPER: tl.constexpr,  #
):
    dtype = tl.float8e5 if FP8_OUTPUT else tl.float16
    tl.static_assert(BLOCK_N <= HEAD_DIM)
    start_m = tl.program_id(0)
    off_hz = tl.program_id(1)
    off_z = off_hz // H
    off_h = off_hz % H

    y_dim = Z * H * N_CTX
    desc_q = _maybe_make_tensor_desc(
        desc_q,
        shape=[y_dim, HEAD_DIM],
        strides=[HEAD_DIM, 1],
        block_shape=[BLOCK_M, HEAD_DIM],
    )
    if FP8_OUTPUT:
        desc_v = _maybe_make_tensor_desc(
            desc_v,
            shape=[HEAD_DIM, y_dim],
            strides=[N_CTX, 1],
            block_shape=[HEAD_DIM, BLOCK_N],
        )
    else:
        desc_v = _maybe_make_tensor_desc(
            desc_v,
            shape=[y_dim, HEAD_DIM],
            strides=[HEAD_DIM, 1],
            block_shape=[BLOCK_N, HEAD_DIM],
        )
    desc_k = _maybe_make_tensor_desc(
        desc_k,
        shape=[y_dim, HEAD_DIM],
        strides=[HEAD_DIM, 1],
        block_shape=[BLOCK_N, HEAD_DIM],
    )
    desc_o = _maybe_make_tensor_desc(
        desc_o,
        shape=[y_dim, HEAD_DIM],
        strides=[HEAD_DIM, 1],
        block_shape=[BLOCK_M, HEAD_DIM],
    )

    offset_y = off_z * (N_CTX * H) + off_h * N_CTX
    qo_offset_y = offset_y + start_m * BLOCK_M
    # initialize offsets
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    # initialize pointer to m and l
    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32) + 1.0
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    # load scales
    qk_scale = sm_scale
    qk_scale *= 1.44269504  # 1/log(2)
    # load q: it will stay in SRAM throughout
    q = desc_q.load([qo_offset_y, 0])
    # stage 1: off-band
    # For causal = True, STAGE = 3 and _attn_fwd_inner gets 1 as its STAGE
    # For causal = False, STAGE = 1, and _attn_fwd_inner gets 3 as its STAGE
    if STAGE & 1:
        acc, l_i, m_i = _attn_fwd_inner(
            acc,
            l_i,
            m_i,
            q,  #
            desc_k,
            desc_v,  #
            offset_y,
            dtype,
            start_m,
            qk_scale,  #
            BLOCK_M,
            HEAD_DIM,
            BLOCK_N,  #
            4 - STAGE,
            offs_m,
            offs_n,
            N_CTX,  #
            warp_specialize,
            IS_HOPPER,
        )
    # stage 2: on-band
    if STAGE & 2:
        acc, l_i, m_i = _attn_fwd_inner(
            acc,
            l_i,
            m_i,
            q,  #
            desc_k,
            desc_v,  #
            offset_y,
            dtype,
            start_m,
            qk_scale,  #
            BLOCK_M,
            HEAD_DIM,
            BLOCK_N,  #
            2,
            offs_m,
            offs_n,
            N_CTX,  #
            warp_specialize,
            IS_HOPPER,
        )
    # epilogue
    m_i += tl.math.log2(l_i)
    acc = acc / l_i[:, None]
    m_ptrs = M + off_hz * N_CTX + offs_m
    tl.store(m_ptrs, m_i)
    desc_o.store([qo_offset_y, 0], acc.to(dtype))


def attention(q, k, v, causal, sm_scale, BLOCK_M, BLOCK_N):
    """The tutorial's forward, launching `_attn_fwd` with one config (as its
    HIP configs: num_stages 1, num_warps 4). Returns o and M."""
    o = torch.empty_like(q)
    M = torch.empty(q.shape[:3], dtype=torch.float32)
    triton.set_allocator(lambda size, align, _: torch.empty(size, dtype=torch.int8))
    grid = (triton.cdiv(q.shape[2], BLOCK_M), q.shape[0] * q.shape[1], 1)
    _attn_fwd.fn[grid](
        sm_scale,
        M,
        q.shape[0],
        q.shape[1],
        q,
        k,
        v,
        o,
        N_CTX=q.shape[2],
        HEAD_DIM=q.shape[-1],
        FP8_OUTPUT=False,
        STAGE=3 if causal else 1,
        warp_specialize=False,
        IS_HOPPER=False,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        num_stages=1,
        num_warps=4,
    )
    return o, M


def bfp16(x, dim):
    """x as the cores read it: bfp16, groups of 8 along `dim` sharing the
    exponent of their largest bf16 value, int8 mantissas."""
    xb = x.to(torch.bfloat16).movedim(dim, -1)
    g = xb.reshape(*xb.shape[:-1], -1, 8)
    bits = g.view(torch.int16).to(torch.int32) & 0xFFFF
    emax = ((bits >> 7) & 0xFF).amax(-1, keepdim=True)
    sc = torch.exp2((133 - emax).double())
    m = torch.round(g.double() * sc)
    up = m.abs().amax(-1, keepdim=True) > 127
    m = torch.where(up, torch.round(g.double() * sc * 0.5), m)
    v = m * torch.exp2((emax + up.to(torch.int32) - 133).double())
    v = torch.where(emax >= 8, v, torch.zeros_like(v))
    return v.reshape(xb.shape).movedim(-1, dim).float()


def attention_reference(q, k, v, sm_scale, causal):
    """One head's forward in the NPU's arithmetic: q scaled by sm_scale
    log2(e), q, k and v^T read as bfp16; per block of 32 keys the scores
    accumulated in f32 then bf16, the running max in bf16, p = 2^(s - m) in
    bf16, the row sums in f32, o in bf16; o times 1/l. Returns o and its
    error scale: sum p |v| (ln2 2^-8 sum |q||k| + 2^-8) / l, the effect of a
    score off by 2^-8 of its terms (the cores' order of accumulation) and of
    p off by a bf16 step, and a floor of 2^-10 of the largest |v|."""
    bf = lambda x: x.to(torch.bfloat16).float()  # noqa: E731
    lowest = -3.3895313892515355e38
    N = q.shape[0]
    qs = bfp16(q.float() * (sm_scale * 1.4426950408889634), 1)
    kq = bfp16(k.float(), 1)
    vq = bfp16(v.float().t().contiguous(), 1).t()
    o = torch.zeros(q.shape)
    e = torch.zeros(q.shape)
    m = torch.full((N,), lowest).to(torch.bfloat16).float()
    l = torch.zeros(N)
    rows = torch.arange(N)
    for kb in range(0, N, 32):
        s = bf(qs @ kq[kb : kb + 32].t())
        keys = torch.arange(kb, kb + 32)
        keep = keys[None, :] <= rows[:, None] if causal else torch.ones_like(s).bool()
        s = torch.where(keep, s, torch.full_like(s, lowest))
        m_new = bf(torch.maximum(m, s.max(1).values))
        c = bf(torch.exp2(bf(m - m_new)))
        p = torch.where(keep, bf(torch.exp2(bf(s - m_new[:, None]))), 0.0)
        l = l * c + p.sum(1)
        o = bf(o * c[:, None] + p @ vq[kb : kb + 32])
        sa = qs.abs() @ kq[kb : kb + 32].abs().t()
        w = p * (0.6931471805599453 * 2.0**-8 * sa + 2.0**-8)
        e = e * c[:, None] + w @ vq[kb : kb + 32].abs()
        m = m_new
    return bf(o * bf(1.0 / l)[:, None]), e / l[:, None] + 2.0**-10 * vq.abs().max()


def run(H, N_CTX, HEAD_DIM, BLOCK_M, BLOCK_N, causal):
    """How many elements of the NPU's o fall outside the bound: 4 bf16 steps
    of |o| (its own roundings) and twice the model's error scale (the exp2
    polynomial, and roundings that fall the other way in the cores' order)."""
    torch.manual_seed(0)
    sm_scale = 0.5
    q, k, v = [
        (torch.randn(1, H, N_CTX, HEAD_DIM) * 0.5).half().to(DEVICE) for _ in range(3)
    ]
    o, _ = attention(q, k, v, causal, sm_scale, BLOCK_M, BLOCK_N)
    bad = 0
    for h in range(H):
        om, e = attention_reference(q[0, h], k[0, h], v[0, h], sm_scale, causal)
        # (a NaN or inf is outside any bound: written as "not within")
        within = (o[0, h].float() - om).abs() <= 4 * 2.0**-8 * om.abs() + 2 * e
        bad += int((~within).sum())
    return bad


# (heads, N_CTX, HEAD_DIM, BLOCK_M, BLOCK_N): several programs a head, and
# one program a head whose BLOCK_N splits its keys
CASES = [(2, 128, 64, 64, 32), (1, 64, 64, 64, 16)]

if __name__ == "__main__":
    failed = 0
    for case in CASES:
        for causal in (False, True):
            bad = run(*case, causal)
            name = "x".join(map(str, case)) + (" causal" if causal else " full")
            print(f"{'✅' if bad == 0 else '❌'} {name}: {bad} outside the bound")
            failed += bad != 0
    sys.exit(1 if failed else 0)
