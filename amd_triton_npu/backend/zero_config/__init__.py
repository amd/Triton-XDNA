# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""The zero-config route: a Triton kernel launched on the NPU with no
schedule of its own (no transform script, no `tl.extra.air`, not a matmul the
driver derives a schedule for) is sliced into its loads, its compute and its
stores. The compute runs on an NPU template -- a program a launch iteration,
split over a herd of cores -- and the loads and stores on triton-cpu. A kernel
no template takes runs on triton-cpu as a whole, with a one-time warning that
says why.
"""

import time
import warnings

_warned = set()


class Launcher:
    """Launches the kernel of `src` (an `ASTSource`) through the route, as the
    NPU launcher would launch it compiled."""

    def __init__(self, src):
        self.fn = src.fn

    def __call__(self, gridX, gridY, gridZ, args):
        from . import route

        # the launch's arguments are all the kernel's, constexprs included, in
        # its order
        kwargs = dict(zip(self.fn.arg_names, args))
        n0 = len(route.ROUTES)
        t0 = time.perf_counter()
        route.launch(self.fn, (gridX, gridY, gridZ), (), kwargs)
        # (the autotuner times a launch, as a compiled launcher reports its
        # own: the whole launch, gathers and scatters included)
        from .. import driver

        if driver.autotune_time:
            with open("data.txt", "w") as f:
                f.write(f"{(time.perf_counter() - t0) * 1e6}\n")
        for r in route.ROUTES[n0:]:
            if r.get("route") == "host" and r["kernel"] not in _warned:
                _warned.add(r["kernel"])
                warnings.warn(
                    f"{r['kernel']}: runs on the CPU (triton-cpu), not the NPU: "
                    f"{r.get('why', '').splitlines()[0][:300]}",
                    stacklevel=2,
                )
