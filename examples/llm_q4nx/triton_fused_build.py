# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""What every one-device prefill built from Triton (`--prefill-engine
triton-fused`) needs around its build: the toolchain aircc compiles with, a
digest of what the build is made from, and a cache directory per digest that
one process fills at a time."""

import contextlib
import fcntl
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

#: Backend modules that run a build but take no part in making it.
_RUNTIME_ONLY = ("fused_program.py", "npu_runner.py")


def toolchain():
    """Peano and mlir-aie, as the NPU backend resolves them."""
    from triton.backends.amd_triton_npu.driver import find_peano_root
    from triton.language.extra.npu.fused_prefill import _mlir_aie_root

    peano = find_peano_root()
    if not peano:
        raise RuntimeError("no Peano (llvm-aie) install found for the AIE kernels")
    return str(peano), _mlir_aie_root()


@contextlib.contextmanager
def toolchain_env():
    """aircc reads the toolchain from the environment and leaves the working
    directory where it compiled."""
    peano, aie = toolchain()
    saved = {
        k: os.environ.get(k) for k in ("PEANO_INSTALL_DIR", "MLIR_AIE_INSTALL_DIR")
    }
    cwd = os.getcwd()
    os.environ.update(PEANO_INSTALL_DIR=peano, MLIR_AIE_INSTALL_DIR=aie)
    try:
        yield
    finally:
        os.chdir(cwd)
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def fingerprint(params, sources, trees=()):
    """Digest of what a build is made from: `params` (JSON: the model's
    dimensions, the compiler flags), the files `sources` and the directories
    `trees`, the NPU backend, `tl.extra.air` and Triton that compile them,
    and the compiler stack (its versions and where it is installed)."""
    import triton
    import triton.backends.amd_triton_npu as backend
    import triton.language.extra.air as air_lang
    from triton.language.extra.npu.fused_prefill import _hash_tree, _toolchain_versions

    h = hashlib.sha256()
    h.update(json.dumps(params).encode())
    h.update(
        json.dumps(
            [triton.__version__, _toolchain_versions(), *toolchain()], sort_keys=True
        ).encode()
    )
    backend_dir = Path(backend.__file__).parent
    backend_sources = sorted(
        p
        for p in backend_dir.rglob("*")
        if p.suffix in (".py", ".mlir") and p.name not in _RUNTIME_ONLY
    )
    for p in [*map(Path, sources), *backend_sources]:
        h.update(p.read_bytes())
    for d in (*trees, Path(air_lang.__file__).parent):
        _hash_tree(h, d, d)
    return h.hexdigest()[:16]


def cached_build(name, build, complete, cache_root=None):
    """`build(dir)` into `cache_root/name`, unless a complete build (by
    `complete(dir)`) is there already; built in a scratch directory and moved
    into place. Returns ``build_dir`` and ``cached``."""
    from triton.language.extra.npu.fused_prefill import default_cache_root

    root = Path(cache_root or default_cache_root())
    root.mkdir(parents=True, exist_ok=True)
    current = root / name
    with open(root / f".{name}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if current.is_dir() and complete(current):
            return dict(build_dir=str(current), cached=True)
        tmp = Path(tempfile.mkdtemp(prefix=f"{name}.", dir=root))
        try:
            build(tmp)
            if not complete(tmp):
                raise RuntimeError(f"Triton fused prefill build incomplete: {tmp}")
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        if current.exists():
            shutil.rmtree(current)
        os.replace(tmp, current)
    return dict(build_dir=str(current), cached=False)
