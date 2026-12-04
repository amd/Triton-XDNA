#!/usr/bin/env python3
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The TTIR loop-invariant code motion moves nothing out of a loop that may
run no iteration, and otherwise hoists as triton-licm does: in a loop whose
trip count is a run-time value the loop-invariant math and load stay in the
loop; in one of a constant trip count of at least one they move in front of
it, unless the loop asks for no LICM or, for a load, writes memory; out of
an inner loop of constant trips they move into the outer loop, not past it.
Checked on the ttir of small kernels.

Needs no NPU.

    python3 scripts/test_npu_licm.py
"""

import os
import re
import sys

try:
    import torch
    import triton
    import triton.language as tl
except ImportError as e:
    print(f"SKIP: {e}")
    sys.exit(77)

D = 64
failures = 0


def check(ok, what):
    global failures
    print(("PASS" if ok else "FAIL") + ": " + what)
    failures += not ok


@triton.jit(do_not_specialize=["n"])
def run_time_trips(X, Y, n, D: tl.constexpr):
    r = tl.arange(0, D)
    x = tl.load(X + r)
    for _ in range(n):
        tl.store(Y + r, tl.exp(x) * 2.0)


@triton.jit
def constant_trips(X, Y, D: tl.constexpr):
    r = tl.arange(0, D)
    x = tl.load(X + r)
    for i in range(4):
        tl.store(Y + i * D + r, tl.exp(x) * 2.0)


@triton.jit(do_not_specialize=["n"])
def run_time_trips_load(X, Y, n, D: tl.constexpr):
    r = tl.arange(0, D)
    acc = tl.zeros((D,), tl.float32)
    for _ in range(n):
        acc += tl.load(X + r)
    tl.store(Y + r, acc)


@triton.jit
def constant_trips_load(X, Y, D: tl.constexpr):
    r = tl.arange(0, D)
    acc = tl.zeros((D,), tl.float32)
    for _ in range(4):
        acc += tl.load(X + r)
    tl.store(Y + r, acc)


@triton.jit
def licm_disabled(X, Y, D: tl.constexpr):
    r = tl.arange(0, D)
    x = tl.load(X + r)
    for i in tl.range(0, 4, disable_licm=True):
        tl.store(Y + i * D + r, tl.exp(x) * 2.0)


@triton.jit
def constant_trips_load_store(X, Y, D: tl.constexpr):
    r = tl.arange(0, D)
    for i in range(4):
        tl.store(Y + i * D + r, tl.load(X + r))


@triton.jit(do_not_specialize=["n"])
def nested(X, Y, n, D: tl.constexpr):
    r = tl.arange(0, D)
    for j in range(n):
        x = tl.load(X + j * D + r)
        for i in range(4):
            tl.store(Y + i * D + r, tl.exp(x) * 2.0)


def loop_body(text):
    """The text of the first scf.for's region."""
    lines = text.splitlines()
    start = next(i for i, l in enumerate(lines) if re.search(r"\bscf\.for\b", l))
    depth, body = 0, []
    for line in lines[start:]:
        depth += line.count("{") - line.count("}")
        body.append(line)
        if depth <= 0 and len(body) > 1:
            break
    return "\n".join(body[1:])


def ttir(kernel, *args, **kw):
    from triton.backends.amd_triton_npu.config import config_context
    from triton.backends.amd_triton_npu.driver_scope import driver_scope

    with driver_scope("npu"), config_context(compile_only=True):
        c = kernel.warmup(*args, grid=(1,), **kw)
    text = c.asm["ttir"]
    return text.decode() if isinstance(text, bytes) else text


def main():
    os.environ.setdefault("AMD_TRITON_NPU_TARGET", "npu2")
    x, y = torch.zeros(D), torch.zeros(4 * D)
    body = loop_body(ttir(run_time_trips, x, y, 1, D=D))
    check(
        "math.exp" in body and "arith.mulf" in body,
        "a loop of run-time trips keeps its invariant math",
    )
    body = loop_body(ttir(constant_trips, x, y, D=D))
    check(
        "math.exp" not in body and "arith.mulf" not in body,
        "a loop of constant trips >= 1 has its invariant math hoisted",
    )
    body = loop_body(ttir(run_time_trips_load, x, y, 1, D=D))
    check("tt.load" in body, "a loop of run-time trips keeps its invariant load")
    body = loop_body(ttir(constant_trips_load, x, y, D=D))
    check(
        "tt.load" not in body,
        "a loop of constant trips >= 1 has its invariant load hoisted",
    )
    body = loop_body(ttir(licm_disabled, x, y, D=D))
    check("math.exp" in body, "a loop with LICM disabled keeps its invariant math")
    body = loop_body(ttir(constant_trips_load_store, x, y, D=D))
    check("tt.load" in body, "a loop that stores keeps its invariant load")
    outer = loop_body(ttir(nested, torch.zeros(4 * D), y, 1, D=D))
    inner = loop_body(outer)
    check(
        "math.exp" in outer and "math.exp" not in inner,
        "an inner loop's invariant math moves into the outer loop only",
    )
    if failures:
        print(f"{failures} check(s) failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
