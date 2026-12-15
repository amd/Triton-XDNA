# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""The Case description shared by every corpus, and the case registry."""

from dataclasses import dataclass, field
from typing import Callable, Dict, Optional, Tuple

import torch


@dataclass(frozen=True)
class Tol:
    atol: float
    rtol: float


# Defaults when a case gives none. The tutorials state their own tolerances,
# and those take precedence; these only cover cases that do not.
DEFAULT_TOL = {
    torch.float32: Tol(1e-5, 1e-5),
    torch.float16: Tol(1e-2, 1e-2),
    torch.bfloat16: Tol(2e-2, 2e-2),
}


@dataclass
class Case:
    """One kernel launch (or a short launch sequence) with fixed arguments.

    make_inputs(gen) returns a dict of CPU tensors (inputs and preallocated
    outputs). launch(t) runs the kernel(s) on whatever Triton backend is
    active, reading and writing the tensors in t. reference(t) returns the
    expected value of every name in ``outputs``, computed with torch from the
    inputs alone.

    ``prefill`` names the outputs the kernel fully overwrites; the harness
    fills them with a sentinel before launching, so an element the kernel
    never writes shows up instead of passing because empty() happened to
    hold the right value. Outputs that are read-modify-write (accumulators,
    locks) must be left out of it.
    """

    id: str
    make_inputs: Callable[[torch.Generator], Dict[str, torch.Tensor]]
    launch: Callable[[Dict[str, torch.Tensor]], None]
    reference: Callable[[Dict[str, torch.Tensor]], Dict[str, torch.Tensor]]
    outputs: Tuple[str, ...]
    prefill: Tuple[str, ...] = None
    tol: Dict[str, Tol] = field(default_factory=dict)
    # What the NPU's own precision makes of the outputs: npu_reference(t) gives, per output, (reference, elementwise
    # tolerance), and decides PASS; `reference` with `tol` (the kernel's own
    # check, e.g. the tutorial's) is still compared and recorded.
    npu_reference: Optional[
        Callable[
            [Dict[str, torch.Tensor]], Dict[str, Tuple[torch.Tensor, torch.Tensor]]
        ]
    ] = None
    expect: str = "pass"  # "pass" | "reject"
    cpu_oracle: bool = True
    # False when the kernel's result legitimately depends on scheduling (e.g.
    # floating-point accumulation under a lock), so a rerun need not be
    # bit-identical.
    deterministic: bool = True
    timeout_s: int = 900
    tags: Tuple[str, ...] = ()

    def __post_init__(self):
        if self.prefill is None:
            self.prefill = self.outputs
        assert self.expect in ("pass", "reject"), self.expect

    def tol_for(self, name, dtype):
        if name in self.tol:
            return self.tol[name]
        return DEFAULT_TOL.get(dtype, Tol(0, 0))


_REGISTRY: Dict[str, Case] = {}


def register(cases):
    for c in cases:
        assert c.id not in _REGISTRY, f"duplicate case id {c.id}"
        _REGISTRY[c.id] = c
    return cases


def all_cases():
    # Importing the corpus packages registers their cases.
    from . import probe  # noqa: F401
    from .corpus import tutorials  # noqa: F401

    return dict(_REGISTRY)
