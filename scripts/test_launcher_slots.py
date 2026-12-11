# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""The ELF launcher's buffer slots are given back on every path.

A launcher module has four slots. `reserve()` takes one, `slot_buffer()`
exposes its device buffers, `use_slot()` hands it to the next launch from the
calling thread, and `release_slot()` gives back one that no launch has taken.
A slot that is never given back makes the fifth `reserve()` wait for good, so
every check here reserves more slots than there are and fails on a wait.

Needs an NPU (aie2p).
"""

import sys
import threading
from pathlib import Path

import torch
import triton
import triton.language as tl

import triton.backends.amd_triton_npu.driver as drv
from triton.backends.amd_triton_npu.config import set_config
from triton.backends.amd_triton_npu.driver import NPUDriver

# The vec-add example's schedule fits this kernel.
TRANSFORM = (
    Path(__file__).resolve().parent.parent / "examples/vec-add/transform_aie2p.mlir"
)

SLOTS = 4
N, B = 4096, 1024

failures = []


def check(ok, what):
    print(f"  {'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        failures.append(what)


@triton.jit
def add(X, Y, Z, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    tl.store(Z + i, tl.load(X + i) + tl.load(Y + i))


def returns(fn, timeout=20.0):
    """Whether `fn()` returns within `timeout` s; a wait for a slot does not."""
    done = threading.Event()

    def run():
        fn()
        done.set()

    threading.Thread(target=run, daemon=True).start()
    return done.wait(timeout)


def launch(mod, x, y, z, grid=N // B):
    mod.launch(grid, 1, 1, None, None, None, None, x, y, z, B)


def main():
    triton.runtime.driver.set_active(NPUDriver())
    set_config(transform_tiling_script=str(TRANSFORM))
    # Small integers, so that bf16 sums are exact.
    x = (torch.arange(N) % 64).to(torch.bfloat16)
    y = torch.ones(N, dtype=torch.bfloat16)
    z = torch.empty_like(x)
    add[(N // B,)](x, y, z, B=B)
    mod = drv._last_dispatched_module
    check(torch.equal(z, x + y), "first launch")

    def reserved_never_used():
        for _ in range(2 * SLOTS):
            mod.release_slot(mod.reserve())

    check(returns(reserved_never_used), "a reserved slot is given back")

    def handed_not_taken():
        for _ in range(2 * SLOTS):
            s = mod.reserve()
            mod.use_slot(s)
            mod.release_slot(s)

    check(returns(handed_not_taken), "a slot handed to no launch is given back")

    def empty_grid():
        for _ in range(2 * SLOTS):
            mod.use_slot(mod.reserve())
            launch(mod, x, y, z, grid=0)

    check(returns(empty_grid), "a launch with nothing to run gives its slot back")

    def staged_in_place():
        for _ in range(2 * SLOTS):
            z.zero_()
            s = mod.reserve()
            buf = torch.frombuffer(mod.slot_buffer(s, 0, N * 2), dtype=torch.bfloat16)
            buf.copy_(x)
            mod.use_slot(s)
            launch(mod, buf, y, z)
            # Taken by the launch, which gave it back: this does nothing.
            mod.release_slot(s)
            if not torch.equal(z, x + y):
                raise AssertionError("wrong result from a slot staged in place")

    check(returns(staged_in_place), "a launch on a staged slot gives it back")

    def misuse():
        s = mod.reserve()
        ok = mod.release_session() is False  # busy: kept, and no wait
        mod.use_slot(s)
        try:
            mod.slot_buffer(s, 0, N * 2)  # handed to a launch already
            ok = False
        except ValueError:
            pass
        mod.release_slot(s)
        try:
            mod.use_slot(s)  # no longer reserved
            ok = False
        except ValueError:
            pass
        if not ok:
            raise AssertionError("a busy session was released, or a misuse accepted")

    check(
        returns(misuse),
        "release_session keeps a busy session without waiting; "
        "use_slot and slot_buffer refuse slots not reserved",
    )

    # Another thread's slot: release_slot from here must leave it busy.
    held = []
    returns(lambda: held.append(mod.reserve()))
    mine = [mod.reserve() for _ in range(SLOTS - 1)]
    mod.release_slot(held[0])
    check(
        not returns(lambda: mine.append(mod.reserve()), timeout=2.0),
        "release_slot leaves another thread's slot alone",
    )
    # Clean up: the waiting reserve() above takes the slot given back here.
    for s in mine[: SLOTS - 1]:
        mod.release_slot(s)

    if failures:
        print(f"FAIL: {len(failures)} check(s)")
        return 1
    print("PASS: launcher slots")
    return 0


if __name__ == "__main__":
    sys.exit(main())
