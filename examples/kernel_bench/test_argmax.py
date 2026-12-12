# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""argmax_util against torch on the values random inputs never produce.

The KernelBench gate (51, 52) draws from randn at one shape, so it never sees
ties at the extreme, signed zeros, infinities, subnormals or NaN, nor other
shapes. This places each of those values in its own lane, runs a few other
shapes, and compares every lane with torch, for argmax and argmin.
Needs an NPU (aie2p).
"""

import sys
from pathlib import Path

import torch

sys.path.append(str(Path(__file__).resolve().parent))
from argmax_util import ArgReduceNPU

nan, inf = float("nan"), float("inf")


def inputs():
    torch.manual_seed(1)
    x = torch.randn(8, 4096, 4095)
    b = x[0]
    lanes = iter(range(4095))

    def lane(fill=None, **at):
        n = next(lanes)
        if fill is not None:
            b[:, n] = fill
        for row, v in at.items():
            b[int(row[1:]), n] = v

    lane(r100=10.0, r3000=10.0)  # a tie in two blocks
    lane(r5=10.0, r10=10.0)  # a tie in one block
    lane(-1.0, r7=-0.0, r9=0.0)  # -0.0 and +0.0 as the max
    lane(1.0, r11=0.0, r12=-0.0)  # +0.0 and -0.0 as the min
    lane(0.5)  # all equal
    lane(r4095=10.0, r0=-10.0)  # the last and the first row
    lane(-inf, r999=-inf)  # all -inf
    lane(inf, r17=-inf)  # all +inf but one
    lane(-3.0e38, r4000=1e-45)  # a subnormal max
    lane(3.0e38, r33=-1e-45)  # a negative subnormal min
    lane(1.0, r50=nan, r40=-nan, r3000=inf)  # the first NaN, of either sign
    lane(-inf, r4000=nan)  # a NaN after -inf
    lane(r2047=-nan)  # one negative NaN
    return x


# Shapes away from KernelBench's (128, 4096, 4095): a reduction of a single
# block of rows, and batches whose lanes fill no whole grid block of the
# final index kernel (1 to 3 of them, none at all).
SHAPES = [(64, 16, 4095), (5, 4096, 4095), (3, 16, 4095)]


def main():
    m = ArgReduceNPU()
    failed = 0
    torch.manual_seed(2)
    cases = [("edge values", inputs())]
    cases += [(str(s), torch.randn(*s)) for s in SHAPES]
    for what, x in cases:
        for largest in (True, False):
            ref = x.argmax(1) if largest else x.argmin(1)
            got = m.forward_arg(x, 1, largest)
            bad = (got != ref).nonzero().tolist()
            name = "argmax" if largest else "argmin"
            print(
                f"  {'ok  ' if not bad else 'FAIL'} {name} {what}: "
                f"{len(bad)} lanes differ {bad[:5]}"
            )
            failed += bool(bad)
    if failed:
        print("FAIL: argmax_util")
        return 1
    print("PASS: argmax_util")
    return 0


if __name__ == "__main__":
    sys.exit(main())
