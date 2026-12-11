# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""`OpTimer`, the prefills' per-op wall-clock timer (`--profile`)."""

import time
from collections import defaultdict
from contextlib import contextmanager


class OpTimer:
    """Per-op wall-clock timer. Zero overhead when disabled.

    Same shape as examples/gpt2's, without its CUDA synchronise: there is no
    iGPU path here, so the wall time around a call already bounds the work.
    """

    def __init__(self, enabled=False):
        self.enabled = enabled
        self.records = []  # (op_name, duration_ms)

    def reset(self):
        self.records.clear()

    @contextmanager
    def track(self, op_name):
        if not self.enabled:
            yield
            return
        t0 = time.perf_counter()
        yield
        self.records.append((op_name, (time.perf_counter() - t0) * 1000))

    def summary(self):
        """Aggregate by op name, total time descending."""
        agg = defaultdict(float)
        for op, ms in self.records:
            agg[op] += ms
        return sorted(agg.items(), key=lambda kv: -kv[1])

    def report(self, total_s):
        total_ms = total_s * 1000
        for op, ms in self.summary():
            print(f"[profile] {op:10s} {ms:8.1f} ms  {100 * ms / total_ms:5.1f}%")
        print(f"[profile] {'TOTAL':10s} {total_ms:8.1f} ms")
