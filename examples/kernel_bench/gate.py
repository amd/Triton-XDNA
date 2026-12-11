# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Correctness gate for the KernelBench NPU harness.

1. Per-problem tolerance derived from the reference's own f32-vs-bf16 gap.
2. Several seeded input draws against one ``ModelNew``.
3. At least one NPU dispatch must have occurred.
4. An all-zeros output must fail, and enough elements must be constrained.
"""

import copy
import math

import torch

# Input draws replayed per problem.
SEEDS = (0, 1, 2)

# Multiplier on the measured host bf16-vs-f32 gap.
HEADROOM = 8.0

# Floors for operators whose bf16 gap is zero. The atol floor is relative to
# the output scale.
ATOL_FLOOR_REL = 1e-6
ATOL_FLOOR_ABS = 1e-12
RTOL_FLOOR = 2e-3

# Derived rtol is clamped here and the clamp is reported.
RTOL_CAP = 0.5

# Used when the bf16 twin run cannot be made.
FLAT_ATOL = 2e-2
FLAT_RTOL = 2e-2


# NPU dispatch counting

# Incremented once per NPU kernel launch.
_COUNT = [0]
_INSTALLED = [False]
# True inside CachedKernel.__call__, so its inner launch is not counted twice.
_IN_CACHED = [False]


def dispatches():
    return _COUNT[0]


def reset_dispatches():
    _COUNT[0] = 0


def install_dispatch_counter():
    """Count NPU launches: ``NPULauncher.__call__`` and ``CachedKernel.__call__``."""
    if _INSTALLED[0]:
        return
    import npu_util
    from triton.backends.amd_triton_npu.driver import NPULauncher

    _orig_launcher_call = NPULauncher.__call__
    _orig_cached_call = npu_util.CachedKernel.__call__

    def _counting_launcher_call(self, *a, **k):
        if not _IN_CACHED[0]:
            _COUNT[0] += 1
        return _orig_launcher_call(self, *a, **k)

    def _counting_cached_call(self, kernel, grid, *args, **ckw):
        _COUNT[0] += 1
        _IN_CACHED[0] = True
        try:
            return _orig_cached_call(self, kernel, grid, *args, **ckw)
        finally:
            _IN_CACHED[0] = False

    NPULauncher.__call__ = _counting_launcher_call
    npu_util.CachedKernel.__call__ = _counting_cached_call
    _INSTALLED[0] = True


# Derived tolerance

# Elements per slice; reductions over outputs stream to bound memory.
_SLICE = 1 << 24


def _slices(n):
    for i in range(0, n, _SLICE):
        yield slice(i, min(i + _SLICE, n))


def _to_bf16(obj):
    if torch.is_tensor(obj):
        return obj.to(torch.bfloat16) if obj.is_floating_point() else obj
    return obj


def _max_abs(t):
    n = t.numel()
    f = t.reshape(-1)
    return max((float(f[s].abs().max()) for s in _slices(n)), default=0.0)


def bf16_twin(ref_model, inputs):
    """The reference Model run in bf16 on bf16 inputs. Raises when an op has
    no CPU bf16 kernel."""
    bf_model = copy.deepcopy(ref_model).to(torch.bfloat16)
    bf_inputs = [_to_bf16(x) for x in inputs]
    with torch.no_grad():
        return bf_model(*bf_inputs)


def derive_tolerance(ref_model, inputs, ref_out):
    """Return ``(atol, rtol, note)`` from the operator's bf16 noise floor on the host."""
    # Integer outputs (indices) must match exactly.
    if not ref_out.is_floating_point():
        return 0.0, 0.0, "exact (integer output)"

    try:
        bf_out = bf16_twin(ref_model, inputs)
    except Exception as e:  # no CPU bf16 kernel for this op
        return FLAT_ATOL, FLAT_RTOL, f"flat (bf16 twin failed: {type(e).__name__})"

    ref32 = ref_out.float()
    if bf_out.shape != ref32.shape:
        return FLAT_ATOL, FLAT_RTOL, "flat (bf16 twin shape mismatch)"

    n = ref32.numel()
    rf, bfl = ref32.reshape(-1), bf_out.reshape(-1)
    scale = _max_abs(ref32)

    # Fit two error envelopes, flat (atol only) and proportional (atol from the
    # near-zero elements plus rtol), and keep the tighter one at the mean magnitude.
    cut = 1e-3 * scale
    err_max = 0.0
    near0 = 0.0
    mag_sum = 0.0
    for s in _slices(n):
        r = rf[s].abs()
        e = (bfl[s].float() - rf[s]).abs()
        err_max = max(err_max, float(e.max()))
        mag_sum += float(r.sum())
        m = r <= cut
        if m.any():
            near0 = max(near0, float(e[m].max()))
    mag_mean = mag_sum / n if n else 0.0

    slope = 0.0
    for s in _slices(n):
        r = rf[s].abs()
        e = (bfl[s].float() - rf[s]).abs()
        m = r > 0
        if m.any():
            slope = max(slope, float(((e[m] - near0) / r[m]).clamp_min(0).max()))

    flat_at_mean = err_max
    prop_at_mean = near0 + slope * mag_mean
    if flat_at_mean <= prop_at_mean:
        abs_gap, rel_gap, model = err_max, 0.0, "flat"
    else:
        abs_gap, rel_gap, model = near0, slope, "prop"

    atol = max(ATOL_FLOOR_ABS, ATOL_FLOOR_REL * scale, HEADROOM * abs_gap)
    rtol = max(RTOL_FLOOR, HEADROOM * rel_gap)
    note = f"derived/{model} (bf16 abs={abs_gap:.3e} rel={rel_gap:.3e})"
    if rtol > RTOL_CAP:
        rtol = RTOL_CAP
        note += f" [rtol capped at {RTOL_CAP}]"
    return atol, rtol, note


# KernelBench's own check in bf16 (src/kernelbench/eval.py at 423217d9): the
# reference Model and the candidate both run on the inputs cast to bf16, then
# allclose at this atol and rtol. Reported beside the gate above, which grades
# against the f32 reference on the f32 inputs.
KB_BF16_TOL = 1e-2


def bf16_rounded(inputs):
    """The inputs rounded to bf16, kept in their own dtype: the values
    KernelBench's bf16 mode passes, in the dtype the solutions take."""
    return [
        (
            x.to(torch.bfloat16).to(x.dtype)
            if torch.is_tensor(x) and x.is_floating_point()
            else x
        )
        for x in inputs
    ]


def kernelbench_bf16(ref_model, inputs, new_model):
    """KernelBench's bf16 verdict on `new_model`: True, False, or None when the
    reference has no CPU bf16 kernel."""
    try:
        bf_out = bf16_twin(ref_model, inputs)
    except Exception:
        return None
    with torch.no_grad():
        out = new_model(*bf16_rounded(inputs))
    ok, _ = compare(out, bf_out, KB_BF16_TOL, KB_BF16_TOL)
    return ok


# Degenerate baselines

# Below this fraction of constrained elements a pass is reported as weak-gate.
MIN_CONSTRAINED = 0.05


def constrained_fraction(ref_out, atol, rtol):
    """Fraction of output elements with ``|ref| > atol + rtol * |ref|``."""
    f = ref_out.float().reshape(-1)
    n = f.numel()
    hits = 0
    for s in _slices(n):
        r = f[s].abs()
        hits += int((r > atol + rtol * r).sum())
    return hits / n if n else 0.0


def _f64_budget_ok(inputs, n_out, copies):
    """Whether `copies` f64 output-sized tensors plus f64 inputs fit in memory."""
    try:
        with open("/proc/meminfo") as fh:
            avail = (
                next(int(l.split()[1]) for l in fh if l.startswith("MemAvailable"))
                * 1024
            )
    except Exception:
        return False
    need = sum(t.numel() for t in inputs if torch.is_tensor(t)) * 8 + n_out * 8 * copies
    return need < avail * 0.5


def _frobenius_f64(inputs):
    """x / ||x||_F with the norm summed in f64, a slice at a time: the output of
    37_FrobeniusNorm_ without an f64 copy of its 1.9e9-element input."""
    (x,) = inputs
    f = x.reshape(-1)
    ss = sum(float(f[s].double().square().sum()) for s in _slices(f.numel()))
    norm = math.sqrt(ss)
    out = torch.empty_like(x)
    o = out.reshape(-1)
    for s in _slices(f.numel()):
        o[s] = (f[s].double() / norm).float()
    return out


#: f64 references computed a slice at a time, for problems whose f64 copy of
#: the model and inputs does not fit on every machine CI runs on. Used on every
#: machine, so the grade does not depend on its memory.
STREAMED_F64 = {"37_FrobeniusNorm_": _frobenius_f64}


def f64_reference(ref_model, inputs, n_out, stem=None):
    """Recompute the reference in f64, or None if it will not fit in memory."""
    if stem in STREAMED_F64:
        with torch.no_grad():
            return STREAMED_F64[stem](inputs)
    if not _f64_budget_ok(inputs, n_out, copies=1):
        return None
    try:
        m = copy.deepcopy(ref_model).double()
        xs = [
            t.double() if torch.is_tensor(t) and t.is_floating_point() else t
            for t in inputs
        ]
        with torch.no_grad():
            out = m(*xs)
        del m, xs
        return out
    except Exception:
        return None


# bf16 unit roundoff.
BF16_EPS = 2.0**-8


def derive_tolerance_f64(ref64):
    """Tolerance for grading against an f64 reference: bf16 roundoff times headroom."""
    scale = _max_abs(ref64)
    atol = max(ATOL_FLOOR_ABS, ATOL_FLOOR_REL * scale)
    rtol = max(RTOL_FLOOR, HEADROOM * BF16_EPS)
    return atol, rtol, f"dtype/f64 (bf16 roundoff x{HEADROOM:g})"


# Smallest normal f32. bf16 shares the f32 exponent range, so this is also the
# smallest normal bf16: below it a kernel may flush to zero.
F32_TINY = torch.finfo(torch.float32).tiny


def mostly_underflow(ref64):
    """True if all but MIN_CONSTRAINED of the f64 reference is below F32_TINY.

    Such an output is mostly zero in any f32 or bf16 computation (a cumprod of
    [0, 1) draws), so an atol scaled to the output's maximum constrains almost
    nothing.
    """
    f = ref64.reshape(-1)
    n = f.numel()
    small = sum(int((f[s].abs() < F32_TINY).sum()) for s in _slices(n))
    return n > 0 and small >= (1.0 - MIN_CONSTRAINED) * n


def derive_tolerance_underflow(rtol):
    """Tolerance for a mostly-underflowed output graded against f64.

    The atol is the format's resolution: a value below F32_TINY may flush to
    zero. The rtol is the one derived from the bf16 twin.
    """
    return (
        F32_TINY,
        rtol,
        f"underflow/f64 (atol = f32 min normal, rtol {rtol:.3e} derived)",
    )


def constrained_fraction_underflow(ref64, atol, rtol):
    """``constrained_fraction`` at an atol of F32_TINY.

    An element whose f64 value is below atol is constrained too: the output
    there must be within ``atol + rtol * |ref| < 2 * F32_TINY`` of it, so any
    value above twice the smallest normal fails.
    """
    f = ref64.float().reshape(-1)
    n = f.numel()
    hits = 0
    for s in _slices(n):
        r = f[s].abs()
        hits += int(((r > atol + rtol * r) | (r < atol)).sum())
    return hits / n if n else 0.0


def reference_soundness(ref_model, inputs, ref_out, atol, rtol, stem=None):
    """Check the f32 reference against an f64 recomputation. Returns ``(ok, detail)``.

    Skipped, and reported as unchecked in the detail, when the f64 recomputation
    does not fit in memory or fails.
    """
    ref64 = f64_reference(ref_model, inputs, ref_out.numel(), stem)
    if ref64 is None:
        return True, "f32 reference unchecked against f64 (does not fit or fails)"
    ok, why = compare(ref_out, ref64.float(), atol, rtol)
    if ok:
        return True, ""
    return False, f"f32 reference disagrees with f64: {why}"


def compare(out, ref_out, atol, rtol):
    """Chunked ``assert_close``: ``|out - ref| <= atol + rtol * |ref|``. Returns ``(ok, detail)``."""
    o, r = out.float().reshape(-1), ref_out.float().reshape(-1)
    if o.shape != r.shape:
        return False, f"shape mismatch: {tuple(out.shape)} vs {tuple(ref_out.shape)}"
    n = r.numel()
    bad = 0
    worst = 0.0
    worst_at = -1
    for s in _slices(n):
        rr = r[s]
        e = (o[s] - rr).abs()
        allow = atol + rtol * rr.abs()
        m = ~(e <= allow)  # ~<= also catches NaN
        c = int(m.sum())
        if c:
            bad += c
            ex = float((e[m] - allow[m]).max())
            if ex > worst:
                worst = ex
                worst_at = s.start + int((e - allow).argmax())
    if not bad:
        return True, ""
    pct = 100.0 * bad / n
    return False, (
        f"{bad}/{n} ({pct:.2f}%) elements outside atol={atol:.3e} "
        f"rtol={rtol:.3e}; worst exceeds by {worst:.3e} at flat index {worst_at}"
    )


def degenerate_passes(ref_out, atol, rtol):
    """True if an all-zeros answer clears the tolerance."""
    f = ref_out.float().reshape(-1)
    for s in _slices(f.numel()):
        r = f[s].abs()
        if bool((r > atol + rtol * r).any()):
            return False
    return True
