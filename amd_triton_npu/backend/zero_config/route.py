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
these and sums them on the host. Each launch's route goes to ``ROUTES``.
"""

import traceback

from .toolchain import schedule

#: cores in a launch iteration's herd
NC = 8
#: a tile of more elements than this takes the wide route (a core holds a block)
WIDE = 2048

ROUTES = []
_sliced = {}


def _slicer():
    from . import slicer

    return slicer, None


def _sliced_for(fn):
    slicer, _ = _slicer()
    if fn not in _sliced:
        try:
            _sliced[fn] = slicer.Sliced(fn)
        except slicer.NotSliceable as e:
            _sliced[fn] = e
    return _sliced[fn]


_lockaccs = {}


def _lockacc_for(fn):
    if fn not in _lockaccs:
        from . import lockacc

        try:
            _lockaccs[fn] = lockacc.LockAcc(fn)
        except (lockacc.NotLockAcc, SyntaxError) as e:
            _lockaccs[fn] = e
    return _lockaccs[fn]


def _host(fn, grid, args, kwargs, why):
    from triton.backends.amd_triton_npu.driver_scope import driver_scope

    ROUTES.append({"kernel": fn.fn.__name__, "route": "host", "why": why[:500]})
    with driver_scope("cpu"):
        return fn.run(*args, grid=grid, warmup=False, **kwargs)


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


def _launch(fn, grid, args, kwargs):
    from triton.backends.amd_triton_npu.driver_scope import driver_scope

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
            n0 = len(ROUTES)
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
                del ROUTES[n0:]
                tb = traceback.format_exc()
                return _host(
                    fn,
                    grid,
                    args,
                    kwargs,
                    f"lockacc failed: {type(e).__name__}: {str(e)[:300]} | {tb[-600:]}",
                )
            ROUTES.append(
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
                    grid, *args, gemm_programs=_gemm_prog().gemm_programs, **kwargs
                )
            elif s.binary_elementwise():
                # a program a launch iteration, split over a herd
                #
                route = "launch"
                s.run_launch_dev(
                    grid, *args, NC=NC, S=schedule("elementwise_f32.mlir"), **kwargs
                )
            else:
                # a program a launch iteration, its row loop dealt over a
                # herd (whole on one core without one); tiles as streams,
                # or, rows wider than a core's L1 holds, read from L2 a block
                # at a time
                route = "launch"
                wide = None
                if s.widest(grid, *args, **kwargs) > WIDE:
                    try:
                        s.run_wide_dev(
                            grid, *args, NC=NC, S=schedule("rowwise.mlir"), **kwargs
                        )
                        route = "wide"
                    except slicer.NotSliceable as e:
                        wide = str(e)
                if route != "wide":
                    try:
                        s.run_rstream_dev(
                            grid, *args, NC=NC, S=schedule("vector_sk.mlir"), **kwargs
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
    ROUTES.append(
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


#: the route's entry: launch JITFunction `fn` on `grid` with `args`, `kwargs`
launch = _launch
