# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""Comparing a kernel's outputs with a reference."""

import torch

from .case import Tol

# Sentinels the harness writes into outputs before a launch. An element still
# holding one afterwards was never written.
_INT_SENTINEL = -0x5A5A5A5A


def sentinel_fill(t):
    if t.dtype.is_floating_point:
        t.fill_(float("nan"))
    elif t.dtype == torch.bool:
        t.fill_(True)
    else:
        info = torch.iinfo(t.dtype)
        t.fill_(max(info.min, min(info.max, _INT_SENTINEL)))


# Errors at this level are what bf16 arithmetic or approximate transcendentals
# produce; past it the output is wrong in a way no precision policy explains.
# Only used to tell "precision" from "garbage" when a case fails its own
# tolerance -- it never turns a failure into a pass.
LOOSE = Tol(5e-2, 5e-2)


def compare(out, ref, tol):
    """Compare one output tensor with its reference.

    Returns a dict with ``ok`` plus the numbers triage needs: the largest
    absolute and relative error, how many elements are out of tolerance, and
    how many are NaN where the reference is not, or not NaN where it is (the
    first unwritten, if the output was sentinel-filled).
    """
    if out.shape != ref.shape:
        return {"ok": False, "why": f"shape {tuple(out.shape)} != {tuple(ref.shape)}"}
    o = out.detach().to(torch.float64)
    r = ref.detach().to(torch.float64)
    ref_nan = torch.isnan(r)
    out_nan = torch.isnan(o)
    nan_differs = out_nan ^ ref_nan
    nan_mismatch = int(nan_differs.sum())
    both = ~(ref_nan | out_nan)
    diff = (o - r).abs()
    diff = torch.where(both, diff, torch.zeros_like(diff))
    # Inf matches only an Inf of the same sign. Count mismatches here, then
    # drop non-finite differences (inf - inf is NaN) from the numeric checks.
    inf_mismatch = int(((torch.isinf(o) | torch.isinf(r)) & both & (o != r)).sum())
    diff = torch.where(torch.isfinite(diff), diff, torch.zeros_like(diff))
    bound = tol.atol + tol.rtol * r.abs()
    bad = (diff > torch.where(both, bound, torch.full_like(bound, float("inf")))).sum()
    n_bad = int(bad) + nan_mismatch + inf_mismatch
    denom = r.abs().clamp_min(1e-12)
    rel = torch.where(both, diff / denom, torch.zeros_like(diff))
    res = {
        "ok": n_bad == 0,
        "n": out.numel(),
        "n_bad": n_bad,
        "n_nan_differs": nan_mismatch,
        "max_abs": float(diff.max()) if diff.numel() else 0.0,
        "max_rel": float(rel.max()) if rel.numel() else 0.0,
    }
    if not res["ok"]:
        loose_bound = LOOSE.atol + LOOSE.rtol * r.abs()
        loose_bad = int((diff > loose_bound).sum()) + nan_mismatch + inf_mismatch
        res["severity"] = "precision" if loose_bad == 0 else "garbage"
        if n_bad:
            idx = int(torch.argmax(torch.where(both, diff, torch.zeros_like(diff))))
            if nan_mismatch and not int(bad):
                idx = int(torch.nonzero(nan_differs.flatten())[0])
            res["first_bad"] = {
                "flat_index": idx,
                "got": float(o.flatten()[idx]),
                "want": float(r.flatten()[idx]),
            }
    return res


def compare_bound(out, ref, bound):
    """|out - ref| <= bound elementwise; NaN only where ref is NaN."""
    o, r, b = out.detach().double(), ref.detach().double(), bound.detach().double()
    if o.shape != r.shape:
        return {"ok": False, "why": f"shape {tuple(o.shape)} != {tuple(r.shape)}"}
    nan_bad = torch.isnan(o) != torch.isnan(r)
    d = (o - r).abs()
    bad = (d > b) & ~torch.isnan(r)
    bad = bad | nan_bad
    res = {
        "ok": not bool(bad.any()),
        "n": o.numel(),
        "n_bad": int(bad.sum()),
        "max_abs": float(d.nan_to_num(0).max()) if d.numel() else 0.0,
        "max_err_over_tol": (
            float((d / b.clamp_min(1e-300)).nan_to_num(0).max()) if d.numel() else 0.0
        ),
        "exact": int((d == 0).sum()),
    }
    if bad.any():
        idx = int(torch.nonzero(bad.flatten())[0])
        res["first_bad"] = {
            "flat_index": idx,
            "got": float(o.flatten()[idx]),
            "want": float(r.flatten()[idx]),
            "tol": float(b.flatten()[idx]),
        }
    return res


def compare_npu(outs, case, t):
    """Per output, against the case's NPU-precision reference."""
    per = {}
    for name, (ref, bound) in case.npu_reference(t).items():
        per[name] = compare_bound(outs[name], ref, bound)
    return all(v["ok"] for v in per.values()), per


# Elementwise and reduction kernels on the NPU are judged
# at bf16 precision -- a few bf16 roundings (2^-8 relative each) of the f32
# result, relative to the element and, for elements near 0, to the output's
# largest magnitude
BF16_ULPS = 4


def compare_bf16(outs, refs, case):
    per = {}
    for name in case.outputs:
        o, r = outs[name], refs[name]
        if not r.dtype.is_floating_point:
            per[name] = compare(o, r, case.tol_for(name, o.dtype))
            continue
        rd = r.detach().double()
        scale = rd[torch.isfinite(rd)].abs().max() if rd.numel() else torch.tensor(0.0)
        bound = BF16_ULPS * 2.0**-8 * (rd.abs() + 2.0**-8 * scale)
        # the output's own rounding on top: half an ulp of its dtype
        half_ulp = {torch.float16: 2.0**-11, torch.bfloat16: 2.0**-9}.get(o.dtype, 0.0)
        bound = bound + half_ulp * rd.abs()
        per[name] = compare_bound(o, r, bound.nan_to_num(0.0))
    return all(v["ok"] for v in per.values()), per


def compare_all(outs, refs, case):
    per = {}
    for name in case.outputs:
        per[name] = compare(
            outs[name], refs[name], case.tol_for(name, outs[name].dtype)
        )
    return all(v["ok"] for v in per.values()), per


def bit_equal(a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    # View as raw bits so NaN == NaN.
    if a.dtype.is_floating_point:
        bits = {2: torch.int16, 4: torch.int32, 8: torch.int64}[a.element_size()]
        return torch.equal(a.contiguous().view(bits), b.contiguous().view(bits))
    return torch.equal(a, b)
