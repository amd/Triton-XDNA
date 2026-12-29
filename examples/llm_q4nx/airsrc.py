# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Locating mlir-air's LLM sources, and choosing who dispatches the decode.

Model-agnostic: every example under `examples/*_q4nx/` needs to reach mlir-air's
`programming_examples/` (the wheel ships no `programming_examples`) and needs
mlir-air's decoder kept off its own dispatch path. Neither depends on which
model is being run, so both live here rather than in each model's config.
"""

import os
import sys
import types
from pathlib import Path

#: Where mlir-air's sources may be, in priority order. The first is a
#: developer's own working clone; the second is the sparse checkout
#: `utils/fetch_mlir_air_src.py` makes at the pinned commit. Checking the
#: working clone first means someone editing mlir-air sees their edits.
_AIR_CHECKOUTS = ("mlir-air-local", "third_party/mlir-air-src")


def air_llms_root():
    """The mlir-air programming_examples/llms directory.

    AIR_LLMS_ROOT overrides everything. Otherwise walk up looking for either
    checkout; if neither exists, say how to get one rather than failing later
    on an import of `fused_decode`.
    """
    env = os.environ.get("AIR_LLMS_ROOT")
    if env:
        return Path(env)
    here = Path(__file__).resolve()
    for parent in here.parents:
        for rel in _AIR_CHECKOUTS:
            cand = parent / rel / "programming_examples" / "llms"
            if cand.is_dir():
                return cand
    raise RuntimeError(
        "cannot find mlir-air's sources (programming_examples/llms).\n"
        "  Fetch them at the pinned commit:\n"
        "      python3 utils/fetch_mlir_air_src.py\n"
        "  or point AIR_LLMS_ROOT at your own checkout."
    )


def fused_decode_dir(engine="fused_decode"):
    """Where the decode's builder, kernels and built artifacts live.

    `engine` is a key of `tl.extra.npu.ENGINES` -- there are two builders, the
    shared one and the per-layer-embedding fork, and they are separate
    directories under `programming_examples`. Resolved through that table
    rather than by name here so the directory and the module that has to be in
    it cannot drift apart.

    The kernel *sources* stay in the shared engine's directory either way: the
    fork has no kernel of its own (its PLE cores are air.api programs), and
    which kernels it takes from its parent's `kernels/` is `decode_kernels`'
    business, not this one's.
    """
    from triton.language.extra.npu import ENGINES

    if engine not in ENGINES:
        raise RuntimeError(
            f"unknown decode engine {engine!r}; known: {sorted(ENGINES)}"
        )
    return str(air_llms_root().parent / ENGINES[engine].directory)


def flash_attention_dir():
    """mlir-air's flash attention builder and microkernel."""
    return str(air_llms_root().parent / "flash_attention" / "kernel_fusion_based")


def fused_prefill_dir(model_dir="gemma4_e2b_q4nx"):
    """mlir-air's fused prefill builder for a model, beside its driver."""
    return str(air_llms_root() / model_dir / "fused_prefill")


def register_air_examples():
    """Publish mlir-air's `programming_examples/` as the `air_examples` package.

    mlir-air `2b09ca0a` stopped putting `programming_examples/` and `llms/` on
    `sys.path` and reaches across directories as `air_examples.*` instead:
    both are directories of short generic names, so on `sys.path` they make
    `shared`, `verify`, `bottleneck` and friends top-level module names for the
    whole interpreter -- `bottleneck` being one pandas probes for as an optional
    dependency and then chokes on.

    Its modules register the package themselves, from their own location, so
    this is not needed for them to import. It is here so that we do not put
    those two directories back on `sys.path` to make them importable, which
    would re-create exactly what upstream removed.
    """
    mod = sys.modules.setdefault("air_examples", types.ModuleType("air_examples"))
    mod.__path__ = [str(air_llms_root().parent)]
    return mod


def add_air_paths(*packages):
    """Put mlir-air's llms packages on sys.path.

    `packages` are subdirectories of `llms/` this model needs -- its own q4nx
    package and whatever base package it borrows its config and RoPE table
    from. Only those: a model's own directory on `sys.path` is what running any
    script there would do, and it publishes only that model's file names.
    Anything reaching across directories goes through `air_examples`.
    """
    register_air_examples()
    llms = air_llms_root()
    for p in (str(llms / pkg) for pkg in packages):
        if p not in sys.path:
            sys.path.insert(0, p)


def prefer_air_paths(*packages):
    """Move these llms packages to the front of sys.path, in this order.

    For a driver that puts its own directory first when imported: mlir-air's
    Gemma4-E4B wrappers do, and that directory holds same-named wrapper scripts
    for the E2B modules the driver imports later.
    """
    llms = air_llms_root()
    for pkg in reversed(packages):
        want = (llms / pkg).resolve()
        sys.path[:] = [p for p in sys.path if not p or Path(p).resolve() != want]
        sys.path.insert(0, str(llms / pkg))


def decode_attn_maxl(engine="fused_decode", want=None, artifact_dir=None):
    """The calibrated ATTN_MAXL a decode of reach `want` will resolve to.

    For a prefill that wants to write mlir-air's device KV layout directly: the
    slab's geometry is a function of ATTN_MAXL, so it has to be known before
    the prefill runs -- but the decoder that fixes it is built afterwards, and
    upstream picks the *smallest* window covering `P + n_tokens`, which the
    prefill cannot know. A mismatch would not raise; it would place every row
    at the wrong offset and decode to fluent nonsense.

    So the two sides agree on a number that does not depend on the generation
    length: `want` is the session's declared context bound (`--max-seq`), and
    the decoder is then pinned to the window this returns rather than to the
    one it would have chosen. A window LARGER than the prompt needs is always
    correct -- a template built at ATTN_MAXL serves every L in [1, ATTN_MAXL] --
    so the only cost of overshooting is speed, which is why `want` is honoured
    rather than always taking the largest.

    Falls back to the largest calibrated window when `want` exceeds every one
    of them: that build simply cannot serve a context that long, and saying so
    belongs at the prompt that asks for it, not here.

    Resolved through mlir-air's own `DecodeInstsGen` rather than by globbing
    for `decode_L*.xclbin`, so "calibrated" means what it means there (a pair
    of same-ATTN_MAXL builds whose instruction streams differ by a constant
    slope), not what a filename suggests.

    Returns None when no calibrated template exists -- an ordinary state, not
    an error: `--decode gpu` and `--prefill-only` never build one.
    """
    import sys as _sys

    d = artifact_dir or fused_decode_dir(engine)
    try:
        if d not in _sys.path:
            _sys.path.insert(0, str(air_llms_root().parent / "fused_decode"))
        from decode_insts_gen import DecodeInstsGen

        gen = DecodeInstsGen(str(d), None)
        if want is not None:
            try:
                return int(gen.select(int(want)))
            except KeyError:
                pass  # nothing covers `want`; the largest is the best on offer
        return int(gen.attn_maxl)
    except Exception:  # noqa: BLE001 -- see the docstring
        return None


class DecodeArtifactError(RuntimeError):
    """Raised when the decode shape asked for is not one this example drives."""


def select_decode_artifact(env=None):
    """Which decode artifact mlir-air's decoder loads, through ``DECODE_ELF``.

    mlir-air reads ``DECODE_ELF`` at import and defaults it to ``1``, its
    full-ELF decode. These examples default it to ``0``, the xclbin templates
    ``decode_build.py`` builds; on XRT that is the faster of the two.

    ``DECODE_ELF=1`` selects mlir-air's full ELF on XRT (build it with
    ``make compile-decode DECODE_ELF=1``; ``xrt_elf.install`` makes it
    importable next to Triton). Under HSA it is refused: there the HSA decoder
    dispatches its own scratchpad ELF.

    Returns the value written, so a caller (and a test) can check it.
    """
    env = os.environ if env is None else env
    asked = env.get("DECODE_ELF", "0")
    if asked not in ("0", "1"):
        raise DecodeArtifactError(f"DECODE_ELF={asked!r}; expected 0 or 1")
    if asked == "1" and env.get("AMD_TRITON_NPU_RUNTIME", "xrt") == "hsa":
        raise DecodeArtifactError(
            "DECODE_ELF=1 selects mlir-air's XRT full-ELF decode, but the "
            "runtime is HSA, whose decoder always runs its own scratchpad ELF. "
            "Unset DECODE_ELF."
        )
    env["DECODE_ELF"] = asked
    return asked
