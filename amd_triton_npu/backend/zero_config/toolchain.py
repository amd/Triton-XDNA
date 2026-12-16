# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""Where the zero-config route keeps what it builds, and the toolchain its
devices are compiled with."""

import contextlib
import functools
import hashlib
import os

#: the route's schedules
SCHEDULES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "schedules")

#: aircc arguments of the route's devices
AIRCC_ARGS = (
    "--unroll-feed-loops",
    "--merge-contiguous-feeds",
    "-Xopt=--passes=function(separate-const-offset-from-gep),default<O1>",
    "-Xopt=--passes-ep-optimizer-last=function(separate-const-offset-from-gep,"
    "early-cse)",
    "-Xllc=--aie-global-ptr-mod-opt=false",
)


def schedule(name):
    """The path of the route's schedule `name`."""
    return os.path.join(SCHEDULES, name)


def cache_dir(*parts):
    """A directory under Triton's cache for the route: generated kernel
    sources ("gen") and built devices ("dev")."""
    from triton import knobs

    d = os.path.join(knobs.cache.dir, "zero_config", *parts)
    os.makedirs(d, exist_ok=True)
    return d


class _Session:
    """A route device as the driver's pool of hw_contexts sees it: launched
    through the pool, which closes the context of the device used least
    recently when too many are open; the device opens it again at its next
    launch."""

    def __init__(self, dev):
        self.dev = dev

    def launch(self, run):
        opened(self.dev)
        run.start()
        run.wait()

    def release_session(self):
        self.dev.close()


#: a core's stack: what the route builds with, and the most it raises it to
#: when aircc measures that a core needs more
STACK, STACK_MAX = 4096, 16384


def compile_device(name, sk, proj, extra_args):
    """The FusedDevice of superkernel `sk` (sequence `name`) in `proj`, built
    with a core stack of STACK bytes, or with what aircc measures its cores
    need, up to STACK_MAX."""
    import re
    import subprocess

    from ..fused_device import FusedDevice

    stack = STACK
    while True:
        dev = FusedDevice("dev", proj)
        dev.add_air(name, sk.module_text(stack))
        try:
            with toolchain_env():
                dev.compile(
                    runtime_loop_tiling_sizes=(),
                    stack_size=stack,
                    extra_args=extra_args,
                )
            return dev
        except subprocess.CalledProcessError as e:
            m = re.search(rb"increase stack_size to (\d+)", e.output or b"")
            need = int(m.group(1)) if m else 0
            if not stack < need <= STACK_MAX:
                raise
            stack = need


def opened(dev):
    """`dev`, its hw_context open again if the pool closed it."""
    if dev.ctx is None:
        dev.open()
    return dev


def dispatch(dev, run):
    """Start `run`, a launch of route device `dev`, and wait for it, holding
    `dev`'s hw_context in the driver's pool."""
    from .. import driver

    session = dev.__dict__.setdefault("_session", _Session(dev))
    driver._launch_with_session(("zero_config", id(dev)), session, run)


@functools.lru_cache(maxsize=None)
def build_key():
    """A string that changes whenever a built device could: the versions and
    locations of the compiler stack, and the route's own code and schedules.
    It is part of the key of every device the route caches."""
    from importlib import metadata

    def version(*names):
        for n in names:
            try:
                return metadata.version(n)
            except metadata.PackageNotFoundError:
                pass
        return None

    h = hashlib.sha256()
    for item in (
        version("triton-xdna", "triton"),
        version("mlir_air", "mlir-air"),
        version("mlir_aie_no_rtti", "mlir_aie", "mlir-aie"),
        version("llvm-aie", "llvm_aie"),
        os.environ.get("MLIR_AIR_INSTALL_DIR"),
        os.environ.get("MLIR_AIE_INSTALL_DIR"),
        os.environ.get("PEANO_INSTALL_DIR"),
    ):
        h.update(repr(item).encode())
    # A toolchain rebuilt in place keeps its version and location.
    for var, tools in (
        ("MLIR_AIR_INSTALL_DIR", ("air-opt", "aircc")),
        ("MLIR_AIE_INSTALL_DIR", ("aie-opt", "aiecc")),
    ):
        for t in tools:
            path = os.path.join(os.environ.get(var, ""), "bin", t)
            if os.path.exists(path):
                st = os.stat(path)
                h.update(repr((t, st.st_size, st.st_mtime_ns)).encode())
    here = os.path.dirname(os.path.abspath(__file__))
    for root, _, files in sorted(os.walk(here)):
        for f in sorted(files):
            if f.endswith((".py", ".mlir", ".txt")):
                with open(os.path.join(root, f), "rb") as fh:
                    h.update(fh.read())
    return h.hexdigest()[:16]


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


def air_text(kernel, args, kw, proj):
    """`kernel`'s superkernel at these arguments, as AIR text."""
    from triton.backends.amd_triton_npu.config import config_context
    from triton.backends.amd_triton_npu.driver_scope import driver_scope
    from triton.backends.amd_triton_npu.superkernel_jit import read

    with driver_scope("npu"), config_context(compile_only=True):
        c = kernel.warmup(*args, grid=(1,), **kw)
    ttir = c.asm["ttsharedir"]
    ttir = ttir.decode() if isinstance(ttir, bytes) else ttir
    sk = read(ttir, proj, c.metadata.enable_fp_fusion)[0]
    return sk.module_text(int(sk.backend["stack_size"]))
