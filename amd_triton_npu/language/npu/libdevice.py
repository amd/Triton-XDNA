# Copyright (c) 2020-2026 the Triton authors. MIT licensed.
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""``tl.extra.libdevice`` on the NPU.

The functions of Triton's CUDA libdevice (third_party/nvidia/language/cuda/
libdevice.py, whose signatures these are) that triton-shared lowers to the
math dialect: it maps their ``__nv_*`` symbols to math ops
(TritonArithToLinalg's ExternElementwise patterns), which the NPU's compiler
path then lowers like any other math op. Only the element types it maps are
offered; any other one is an error at the call.
"""

from triton.language import core


@core.extern
def abs(arg0, _semantic=None):
    return core.extern_elementwise(
        "",
        "",
        [arg0],
        {
            (core.dtype("fp32"),): ("__nv_fabsf", core.dtype("fp32")),
            (core.dtype("fp64"),): ("__nv_fabs", core.dtype("fp64")),
        },
        is_pure=True,
        _semantic=_semantic,
    )


@core.extern
def floor(arg0, _semantic=None):
    return core.extern_elementwise(
        "",
        "",
        [arg0],
        {
            (core.dtype("fp32"),): ("__nv_floorf", core.dtype("fp32")),
            (core.dtype("fp64"),): ("__nv_floor", core.dtype("fp64")),
        },
        is_pure=True,
        _semantic=_semantic,
    )


@core.extern
def rsqrt(arg0, _semantic=None):
    return core.extern_elementwise(
        "",
        "",
        [arg0],
        {
            (core.dtype("fp32"),): ("__nv_rsqrtf", core.dtype("fp32")),
            (core.dtype("fp64"),): ("__nv_rsqrt", core.dtype("fp64")),
        },
        is_pure=True,
        _semantic=_semantic,
    )


@core.extern
def ceil(arg0, _semantic=None):
    return core.extern_elementwise(
        "",
        "",
        [arg0],
        {
            (core.dtype("fp64"),): ("__nv_ceil", core.dtype("fp64")),
            (core.dtype("fp32"),): ("__nv_ceilf", core.dtype("fp32")),
        },
        is_pure=True,
        _semantic=_semantic,
    )


@core.extern
def trunc(arg0, _semantic=None):
    return core.extern_elementwise(
        "",
        "",
        [arg0],
        {
            (core.dtype("fp64"),): ("__nv_trunc", core.dtype("fp64")),
            (core.dtype("fp32"),): ("__nv_truncf", core.dtype("fp32")),
        },
        is_pure=True,
        _semantic=_semantic,
    )


@core.extern
def exp2(arg0, _semantic=None):
    return core.extern_elementwise(
        "",
        "",
        [arg0],
        {
            (core.dtype("fp32"),): ("__nv_exp2f", core.dtype("fp32")),
            (core.dtype("fp64"),): ("__nv_exp2", core.dtype("fp64")),
        },
        is_pure=True,
        _semantic=_semantic,
    )


@core.extern
def sqrt(arg0, _semantic=None):
    return core.extern_elementwise(
        "",
        "",
        [arg0],
        {
            (core.dtype("fp32"),): ("__nv_sqrtf", core.dtype("fp32")),
            (core.dtype("fp64"),): ("__nv_sqrt", core.dtype("fp64")),
        },
        is_pure=True,
        _semantic=_semantic,
    )


@core.extern
def sin(arg0, _semantic=None):
    return core.extern_elementwise(
        "",
        "",
        [arg0],
        {
            (core.dtype("fp32"),): ("__nv_sinf", core.dtype("fp32")),
            (core.dtype("fp64"),): ("__nv_sin", core.dtype("fp64")),
        },
        is_pure=True,
        _semantic=_semantic,
    )


@core.extern
def cos(arg0, _semantic=None):
    return core.extern_elementwise(
        "",
        "",
        [arg0],
        {
            (core.dtype("fp32"),): ("__nv_cosf", core.dtype("fp32")),
            (core.dtype("fp64"),): ("__nv_cos", core.dtype("fp64")),
        },
        is_pure=True,
        _semantic=_semantic,
    )


@core.extern
def tan(arg0, _semantic=None):
    return core.extern_elementwise(
        "",
        "",
        [arg0],
        {
            (core.dtype("fp32"),): ("__nv_tanf", core.dtype("fp32")),
            (core.dtype("fp64"),): ("__nv_tan", core.dtype("fp64")),
        },
        is_pure=True,
        _semantic=_semantic,
    )


@core.extern
def exp(arg0, _semantic=None):
    return core.extern_elementwise(
        "",
        "",
        [arg0],
        {
            (core.dtype("fp32"),): ("__nv_expf", core.dtype("fp32")),
            (core.dtype("fp64"),): ("__nv_exp", core.dtype("fp64")),
        },
        is_pure=True,
        _semantic=_semantic,
    )


@core.extern
def cosh(arg0, _semantic=None):
    return core.extern_elementwise(
        "",
        "",
        [arg0],
        {
            (core.dtype("fp32"),): ("__nv_coshf", core.dtype("fp32")),
            (core.dtype("fp64"),): ("__nv_cosh", core.dtype("fp64")),
        },
        is_pure=True,
        _semantic=_semantic,
    )


@core.extern
def sinh(arg0, _semantic=None):
    return core.extern_elementwise(
        "",
        "",
        [arg0],
        {
            (core.dtype("fp32"),): ("__nv_sinhf", core.dtype("fp32")),
            (core.dtype("fp64"),): ("__nv_sinh", core.dtype("fp64")),
        },
        is_pure=True,
        _semantic=_semantic,
    )


@core.extern
def tanh(arg0, _semantic=None):
    return core.extern_elementwise(
        "",
        "",
        [arg0],
        {
            (core.dtype("fp32"),): ("__nv_tanhf", core.dtype("fp32")),
        },
        is_pure=True,
        _semantic=_semantic,
    )


@core.extern
def atan2(arg0, arg1, _semantic=None):
    return core.extern_elementwise(
        "",
        "",
        [arg0, arg1],
        {
            (core.dtype("fp32"), core.dtype("fp32")): (
                "__nv_atan2f",
                core.dtype("fp32"),
            ),
            (core.dtype("fp64"), core.dtype("fp64")): (
                "__nv_atan2",
                core.dtype("fp64"),
            ),
        },
        is_pure=True,
        _semantic=_semantic,
    )


@core.extern
def atan(arg0, _semantic=None):
    return core.extern_elementwise(
        "",
        "",
        [arg0],
        {
            (core.dtype("fp32"),): ("__nv_atanf", core.dtype("fp32")),
            (core.dtype("fp64"),): ("__nv_atan", core.dtype("fp64")),
        },
        is_pure=True,
        _semantic=_semantic,
    )


@core.extern
def asin(arg0, _semantic=None):
    return core.extern_elementwise(
        "",
        "",
        [arg0],
        {
            (core.dtype("fp32"),): ("__nv_asinf", core.dtype("fp32")),
            (core.dtype("fp64"),): ("__nv_asin", core.dtype("fp64")),
        },
        is_pure=True,
        _semantic=_semantic,
    )


@core.extern
def acos(arg0, _semantic=None):
    return core.extern_elementwise(
        "",
        "",
        [arg0],
        {
            (core.dtype("fp32"),): ("__nv_acosf", core.dtype("fp32")),
            (core.dtype("fp64"),): ("__nv_acos", core.dtype("fp64")),
        },
        is_pure=True,
        _semantic=_semantic,
    )


@core.extern
def log(arg0, _semantic=None):
    return core.extern_elementwise(
        "",
        "",
        [arg0],
        {
            (core.dtype("fp32"),): ("__nv_logf", core.dtype("fp32")),
            (core.dtype("fp64"),): ("__nv_log", core.dtype("fp64")),
        },
        is_pure=True,
        _semantic=_semantic,
    )


@core.extern
def log10(arg0, _semantic=None):
    return core.extern_elementwise(
        "",
        "",
        [arg0],
        {
            (core.dtype("fp32"),): ("__nv_log10f", core.dtype("fp32")),
            (core.dtype("fp64"),): ("__nv_log10", core.dtype("fp64")),
        },
        is_pure=True,
        _semantic=_semantic,
    )


@core.extern
def log1p(arg0, _semantic=None):
    return core.extern_elementwise(
        "",
        "",
        [arg0],
        {
            (core.dtype("fp32"),): ("__nv_log1pf", core.dtype("fp32")),
            (core.dtype("fp64"),): ("__nv_log1p", core.dtype("fp64")),
        },
        is_pure=True,
        _semantic=_semantic,
    )


@core.extern
def acosh(arg0, _semantic=None):
    return core.extern_elementwise(
        "",
        "",
        [arg0],
        {
            (core.dtype("fp32"),): ("__nv_acoshf", core.dtype("fp32")),
            (core.dtype("fp64"),): ("__nv_acosh", core.dtype("fp64")),
        },
        is_pure=True,
        _semantic=_semantic,
    )


@core.extern
def asinh(arg0, _semantic=None):
    return core.extern_elementwise(
        "",
        "",
        [arg0],
        {
            (core.dtype("fp32"),): ("__nv_asinhf", core.dtype("fp32")),
            (core.dtype("fp64"),): ("__nv_asinh", core.dtype("fp64")),
        },
        is_pure=True,
        _semantic=_semantic,
    )


@core.extern
def atanh(arg0, _semantic=None):
    return core.extern_elementwise(
        "",
        "",
        [arg0],
        {
            (core.dtype("fp32"),): ("__nv_atanhf", core.dtype("fp32")),
        },
        is_pure=True,
        _semantic=_semantic,
    )


@core.extern
def erf(arg0, _semantic=None):
    return core.extern_elementwise(
        "",
        "",
        [arg0],
        {
            (core.dtype("fp32"),): ("__nv_erff", core.dtype("fp32")),
            (core.dtype("fp64"),): ("__nv_erf", core.dtype("fp64")),
        },
        is_pure=True,
        _semantic=_semantic,
    )


@core.extern
def pow(arg0, arg1, _semantic=None):
    return core.extern_elementwise(
        "",
        "",
        [arg0, arg1],
        {
            (core.dtype("fp32"), core.dtype("fp32")): ("__nv_powf", core.dtype("fp32")),
            (core.dtype("fp64"), core.dtype("fp64")): ("__nv_pow", core.dtype("fp64")),
        },
        is_pure=True,
        _semantic=_semantic,
    )
