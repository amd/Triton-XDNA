# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""The zero-config route's choice of template for a launch: the kernel is
sliced into load / compute / store (`slicer`); its compute runs on an NPU
template, a program an `air.launch` iteration, and its loads and stores on
triton-cpu:

  launch     elementwise and row-wise compute, a program split over a herd
  wide       rows wider than a core holds, read from L2 a block at a time
  gemm       a tl.dot accumulation chain: the GEMM superkernel (`gemm`)
  attention  flash attention's forward (`attention`)
  host       what no template takes (not sliceable, the tensors overlap, or
             the template fails to build): the whole kernel on triton-cpu,
             with the reason recorded

A lock-protected accumulation (`lockacc`) runs its contributions on one of
these and sums them on the host. `launch` returns the route each kernel run
took; with ``RECORD`` set they are also kept in ``ROUTES``.
"""

import threading
import traceback

from .toolchain import schedule

#: cores in a launch iteration's herd
NC = 8
#: a tile of more elements than this takes the wide route (a core holds a block)
WIDE = 2048

#: keep every launch's routes in ``ROUTES`` (for diagnostics; off, nothing
#: is kept between launches)
RECORD = False
ROUTES = []
#: the routes of the launch in progress
_records = None
_lock = threading.RLock()
_sliced = {}


def _slicer():
    from . import slicer

    return slicer, None


def _sliced_for(fn):
    # (sliced again when a callee or a global the kernel reads changed: the
    # slices are generated with their values)
    slicer, _ = _slicer()
    key = (fn, slicer.kernel_deps(fn))
    if key not in _sliced:
        for k in [k for k in _sliced if k[0] is fn]:
            del _sliced[k]
        try:
            _sliced[key] = slicer.Sliced(fn)
        except slicer.NotSliceable as e:
            _sliced[key] = e
    return _sliced[key]


_lockaccs = {}


def _lockacc_for(fn):
    if fn not in _lockaccs:
        from . import lockacc

        try:
            _lockaccs[fn] = lockacc.LockAcc(fn)
        except (lockacc.NotLockAcc, SyntaxError) as e:
            _lockaccs[fn] = e
    return _lockaccs[fn]


def _host(fn, grid, args, kwargs, why, fp_fusion=True):
    from triton.backends.amd_triton_npu.driver_scope import driver_scope

    _records.append({"kernel": fn.fn.__name__, "route": "host", "why": why[:500]})
    with driver_scope("cpu"):
        return fn.run(
            *args, grid=grid, warmup=False, enable_fp_fusion=fp_fusion, **kwargs
        )


def _gemm_prog():
    from . import gemm

    return gemm


def _attn_route():
    from . import attention

    return attention


def _overlap(args, kwargs):
    """Two tensor arguments sharing memory, as names (or None): the route
    compiles the kernel's pointers as not aliasing one another."""
    spans = []
    for name, v in list(enumerate(args)) + list(kwargs.items()):
        if hasattr(v, "data_ptr") and hasattr(v, "untyped_storage") and v.numel():
            lo = v.data_ptr()
            hi = lo + (
                v.untyped_storage().nbytes() - v.storage_offset() * v.element_size()
            )
            spans.append((lo, hi, name))
    spans.sort(key=lambda s: s[:2])
    for (lo1, hi1, n1), (lo2, hi2, n2) in zip(spans, spans[1:]):
        if lo2 < hi1:
            return n1, n2
    return None


def _launch(fn, grid, args, kwargs, fp_fusion=True):
    from triton.backends.amd_triton_npu.driver_scope import driver_scope

    if not fp_fusion:
        # the templates accumulate in the NPU's multiply-accumulate units
        return _host(
            fn,
            grid,
            args,
            kwargs,
            "enable_fp_fusion=False (the NPU templates fuse multiplies and adds)",
            fp_fusion=False,
        )
    both = _overlap(args, kwargs)
    if both is not None:
        return _host(
            fn,
            grid,
            args,
            kwargs,
            f"arguments {both[0]} and {both[1]} share memory "
            "(the NPU route takes the kernel's pointers as not aliasing)",
        )

    slicer, templates = _slicer()
    s = _sliced_for(fn)
    if isinstance(s, Exception) and "atomic" in str(s):
        # a lock-protected accumulation: its contributions on the NPU, their
        # sum on the host
        la = _lockacc_for(fn)
        if not isinstance(la, Exception):
            n0 = len(_records)
            try:
                la.run(
                    grid,
                    args,
                    kwargs,
                    launch_device=_launch,
                    cpu_scope=lambda: driver_scope("cpu"),
                )
            except (
                Exception
            ) as e:  # noqa: BLE001 -- the host runs the kernel as written
                del _records[n0:]
                tb = traceback.format_exc()
                return _host(
                    fn,
                    grid,
                    args,
                    kwargs,
                    f"lockacc failed: {type(e).__name__}: {str(e)[:300]} | {tb[-600:]}",
                )
            _records.append(
                {
                    "kernel": fn.fn.__name__,
                    "route": "note",
                    "why": "locked accumulation: contributions on the device kernel's route, summed on the host",
                }
            )
            return
        s = Exception(f"{s}; not a locked accumulation: {la}")
    if isinstance(s, Exception):
        return _host(fn, grid, args, kwargs, f"not sliceable: {s}")
    bound, _ = s.bind(args, dict(kwargs))
    for name, why in s.loads_after_stores.items():
        if hasattr(bound.get(name), "data_ptr"):
            return _host(fn, grid, args, kwargs, f"not sliceable: {why}")
    route = "gemm" if s.chains else "stream"
    from . import fixups

    try:
        with driver_scope("cpu"), fixups.scope():
            # flash attention: the attention template, a program a launch
            # iteration
            if _attn_route().likely(s) and _attn_route().run(s, grid, args, kwargs):
                route = "attention"
            elif route == "gemm":
                # a program a launch iteration
                s.run_templates(
                    grid, args, kwargs, gemm_programs=_gemm_prog().gemm_programs
                )
            elif s.binary_elementwise():
                # a program a launch iteration, split over a herd
                #
                route = "launch"
                s.run_launch_dev(
                    grid, args, kwargs, NC=NC, S=schedule("elementwise_f32.mlir")
                )
            else:
                # a program a launch iteration, its row loop dealt over a
                # herd (whole on one core without one); tiles as streams,
                # or, rows wider than a core's L1 holds, read from L2 a block
                # at a time
                route = "launch"
                wide = None
                if s.widest(grid, args, kwargs) > WIDE:
                    try:
                        s.run_wide_dev(
                            grid, args, kwargs, NC=NC, S=schedule("rowwise.mlir")
                        )
                        route = "wide"
                    except slicer.NotSliceable as e:
                        wide = str(e)
                if route != "wide":
                    try:
                        s.run_rstream_dev(
                            grid, args, kwargs, NC=NC, S=schedule("vector_sk.mlir")
                        )
                    except slicer.NotSliceable as e:
                        raise slicer.NotSliceable(
                            f"{e}" + (f" (wide route: {wide})" if wide else "")
                        )
    except slicer.NotSliceable as e:
        return _host(fn, grid, args, kwargs, f"{route}: {e}")
    except Exception as e:  # noqa: BLE001 -- a template that fails to build
        # The gather may have run, the stores have not: the host run is clean.
        tb = traceback.format_exc()
        return _host(
            fn,
            grid,
            args,
            kwargs,
            f"{route} failed: {type(e).__name__}: {str(e)[:300]} | {tb[-600:]}",
        )
    last = getattr(s, "last", {})
    _records.append(
        {
            "kernel": fn.fn.__name__,
            "route": route,
            "grid": list(last.get("grid", ())),
            "gemm_shapes": last.get("gemm_shapes"),
            "causal": last.get("causal"),
            "herd": last.get("herd"),
            "split": last.get("split"),
            "timing_s": {k: v for k, v in last.items() if k.endswith("_s")},
        }
    )


def launch(fn, grid, args, kwargs, fp_fusion=True):
    """The route's entry: launch JITFunction `fn` on `grid` with `args`,
    `kwargs`, contracting multiplies and adds only if `fp_fusion`. Returns
    the routes its kernel runs took."""
    # (one launch at a time: the bookkeeping and the cached devices' buffers
    # are shared)
    with _lock:
        return _launch_locked(fn, grid, args, kwargs, fp_fusion)


def _launch_locked(fn, grid, args, kwargs, fp_fusion):
    global _records
    outer, _records = _records, []
    try:
        _launch(fn, grid, args, kwargs, fp_fusion)
        return _records
    finally:
        records, _records = _records, outer
        if outer is not None:  # a launch inside another's
            outer.extend(records)
        elif RECORD:
            ROUTES.extend(records)
