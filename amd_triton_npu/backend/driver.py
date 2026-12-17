# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

import collections
import functools
import hashlib
import json
import logging
import re
import tempfile
import threading
import sys
import functools

import os, subprocess, platform
import importlib.util
import importlib.metadata
import shutil

from pathlib import Path
from typing import NamedTuple, Optional

from triton.runtime.cache import get_cache_manager
from triton.backends.driver import DriverBase
from triton.backends.compiler import GPUTarget

import aie
import air.compiler.aircc.main as aircc
from air.compiler.util import run_transform
from air.ir import *
import air.passmanager

from . import boundary, f16, specialize

from .config import npu_config, _VALID_RUNTIMES
from .codegen import (
    written_pointer_args,
    extract_actual_sizes,
    extract_signature_and_constants,
    extracted_type,
    format_of,
    ty_to_cpp,
)
from .transform_inject import _inject_transform_library

IS_WINDOWS = sys.platform == "win32"


def _make_active_driver_per_thread():
    """Keep Triton's active driver per thread instead of per process.

    Triton holds one active driver for the whole process, and a hetero model
    switches it per scope: the NPU driver around NPU launches and NPUChain
    warmups, the AMD one around iGPU work. With those in two threads, a switch
    in one thread changes the backend the other compiles and launches for.

    Triton's ``DriverConfig`` keeps the choice in ``_active``. Its one instance
    gets a subclass that keeps the choice in a ContextVar instead. A thread
    that has not chosen a driver since then sees the one that was active
    process-wide when this ran.

    Called from ``NPUDriver.__init__``, which every switch to the NPU goes
    through, rather than at import: this module is imported while Triton is
    still discovering backends, before ``triton.runtime.driver`` can load.
    """
    import contextvars

    from triton.runtime.driver import driver as config

    if getattr(type(config), "per_thread", False):
        return
    unset = object()
    active = contextvars.ContextVar("triton_active_driver", default=unset)
    shared = config.__dict__.pop("_active", None)

    class PerThreadDriverConfig(type(config)):
        per_thread = True

        @property
        def _active(self):
            driver = active.get()
            return shared if driver is unset else driver

        @_active.setter
        def _active(self, driver):
            active.set(driver)

    config.__class__ = PerThreadDriverConfig


logger = logging.getLogger(__name__)
logger.setLevel(logging.CRITICAL)
if npu_config.debug:
    logger.setLevel(logging.DEBUG)
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(_handler)
logger.propagate = False


def _lift_tensor_numel_limit():
    """Raise Triton's max-tensor-numel guard for the AIR-tiled NPU backend.

    Triton caps a block tensor at 2**20 elements because on a GPU a block
    becomes a register tile. On this backend a whole-tile load + tl.dot lowers
    to a single linalg.matmul that the transform script tiles across L3/L2/L1
    on-device, so the cap doesn't apply -- it only forced the NPU matmul wrapper
    to chunk K and reduce partials on the host. validate_block_shape reads this
    value from the _utils module global at call time, so bumping it here covers
    every call site (including core.py's imported binding).
    """
    import triton._utils as _tu

    # Matches maxTensorNumElements in third_party/triton.patch.
    cap = 1 << 26
    cur = getattr(_tu, "TRITON_MAX_TENSOR_NUMEL", None)
    if cur is not None and cur < cap:
        _tu.TRITON_MAX_TENSOR_NUMEL = cap


_lift_tensor_numel_limit()

autotune_time = False


# -------------------- Launcher ----------------------------


def find_peano_root():
    """The llvm-aie install root, or "" if none is usable.

    Peano is the only LLVM here with an AIE backend, so anything that shells to
    clang++/opt/llc for the device needs this. aircc takes it as --peano;
    without one, aiecc falls back to whatever opt/llc is on PATH -- typically
    /usr/bin -- and fails with "unrecognized architecture 'aie2p'".
    """
    # 1) LLVM_BINARY_DIR points at bin/, peano wants the parent. Only trust it
    #    if that parent is an AIE-capable LLVM: compiler.py uses the same
    #    variable for Triton's own LLVM, which is not.
    peano_dir = os.environ.get("LLVM_BINARY_DIR", "")
    if peano_dir:
        candidate = Path(peano_dir).parent
        if _is_peano_root(str(candidate)):
            return str(candidate)
    # 2) The pip-installed llvm-aie package, which is what the pin resolves to.
    try:
        dist = importlib.metadata.distribution("llvm-aie")
        candidate = Path(dist.locate_file("")) / "llvm-aie"
        if _is_peano_root(str(candidate)):
            return str(candidate)
    except Exception:
        pass
    # 3) An explicit override.
    peano_env = os.environ.get("PEANO_INSTALL_DIR", "")
    if _is_peano_root(peano_env):
        return peano_env
    return ""


@functools.lru_cache(maxsize=8)
def _is_peano_root(root: str) -> bool:
    """True only for an LLVM install that can actually target AIE.

    Checking for ``bin/opt`` is not enough: *every* LLVM install has one, so
    an ``LLVM_BINARY_DIR`` pointing at Triton's own LLVM (which is what
    ``compiler.py`` uses it for) passed the old check and got handed to aiecc
    as ``--peano``. That LLVM has no AIE backend, so it fails partway through
    the pipeline on Peano IR it cannot parse, e.g.

        error: floating point constant invalid for type
          %2 = call <16 x bfloat> @llvm.aie2p.v16accfloat.to.v16bf16(...)

    Ask llc which targets it registers instead; only Peano lists aie2.
    """
    if not root:
        return False
    root_path = Path(root)
    opt_name = "opt.exe" if IS_WINDOWS else "opt"
    llc_name = "llc.exe" if IS_WINDOWS else "llc"
    if not (root_path / "bin" / opt_name).exists():
        return False
    llc = root_path / "bin" / llc_name
    if not llc.exists():
        return False
    try:
        result = subprocess.run(
            [str(llc), "--version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=60,
        )
    except Exception as e:
        logger.debug("Could not query %s for its targets: %s", llc, e)
        return False
    return "aie2" in result.stdout


def _find_mlir_air_binary(binary_name: str) -> str:
    """Locate a binary inside the mlir-air install prefix.

    Search order:
    1. MLIR_AIR_INSTALL_DIR environment variable
    2. mlir-air .pth file (when built from source on Windows)
    3. pip-wheel layout: navigate up from aircc module location
    4. shutil.which() (PATH lookup)

    Returns:
        str: Absolute path to the binary

    Raises:
        RuntimeError: If not found
    """
    candidates = []

    # 1. Explicit env var
    mlir_air_env = os.environ.get("MLIR_AIR_INSTALL_DIR")
    if mlir_air_env:
        candidates.append(Path(mlir_air_env) / "bin" / binary_name)

    # 2. .pth file: points to <install>/python, so <install>/bin has binaries
    import site

    for sp in site.getsitepackages():
        pth = os.path.join(sp, "mlir-air.pth")
        if os.path.exists(pth):
            with open(pth) as f:
                pth_dir = f.read().strip()
            if pth_dir:
                candidates.append(Path(pth_dir).resolve().parent / "bin" / binary_name)

    # 3. pip-wheel layout: aircc.__file__ -> .../mlir_air/python/air/compiler/aircc/main.py
    aircc_path = Path(aircc.__file__).resolve()
    candidates.append(
        aircc_path.parent.parent.parent.parent.parent / "bin" / binary_name
    )
    # Also try 3 levels up (namespace package: air/compiler/aircc/main.py -> site-packages)
    candidates.append(aircc_path.parent.parent.parent / "bin" / binary_name)

    for c in candidates:
        if c.exists():
            return str(c)

    # 4. Fall back to PATH
    found = shutil.which(binary_name)
    if found:
        return found

    tried = "\n  ".join(str(c) for c in candidates)
    raise RuntimeError(
        f"Could not find {binary_name}. Searched:\n  {tried}\n"
        f"Set MLIR_AIR_INSTALL_DIR to the mlir-air install prefix."
    )


def _get_air_opt_path() -> str:
    """Get the path to the air-opt binary."""
    binary_name = "air-opt.exe" if IS_WINDOWS else "air-opt"
    return _find_mlir_air_binary(binary_name)


# Set by _neutralize_hostile_xilinx_xrt() when it removes XILINX_XRT from the
# environment: the value is still a perfectly good source of *development*
# files, it just cannot be left visible to XRT's runtime loader.
_stashed_xilinx_xrt = None
_xrt_env_checked = False


def _neutralize_hostile_xilinx_xrt() -> None:
    """Remove XILINX_XRT from the environment when it would break XRT itself.

    XILINX_XRT is overloaded. Triton-XDNA reads it to find development files
    (headers + import lib), but on Windows ``xrt_coreutil.dll`` also reads it
    and then treats the directory as a complete XRT installation, requiring
    ``xrt_core.dll``. The Windows NPU driver stack ships only
    ``xrt_coreutil.dll``, so pointing XILINX_XRT at an SDK extracted from
    xrt_windows_sdk.zip makes both pyxrt device detection and kernel dispatch
    die with::

        RuntimeError: XRT runtime error: No such library '...\\xrt_core.dll'

    When the directory has no xrt_core.dll, nothing can consume it as a runtime
    anyway, so we take it out of the environment and remember it for
    _get_xrt_path(). The user still gets their headers; XRT's loader falls back
    to its own (working) default search.

    Windows-only: on Linux XILINX_XRT is the standard way to select an XRT
    installation and removing it would break the runtime rather than fix it.
    Idempotent, and safe to call from several entry points.
    """
    global _stashed_xilinx_xrt, _xrt_env_checked
    if _xrt_env_checked:
        return
    _xrt_env_checked = True

    if not IS_WINDOWS:
        return

    env_path = os.environ.get("XILINX_XRT", "")
    if not env_path:
        return
    if os.path.isfile(os.path.join(env_path, "xrt_core.dll")):
        # A full XRT installation - leave it alone.
        return

    _stashed_xilinx_xrt = env_path
    os.environ.pop("XILINX_XRT", None)
    # warnings.warn, not logger.warning: this module's logger sits at CRITICAL
    # unless AMD_TRITON_NPU_DEBUG=1, and quietly rewriting someone's
    # environment deserves to be visible by default.
    import warnings

    warnings.warn(
        f"XILINX_XRT={env_path} contains no xrt_core.dll. XRT's runtime "
        "loader would fail on it ('No such library ...xrt_core.dll'), "
        "breaking both device detection and kernel dispatch, so it has been "
        "unset for this process. It is still used to locate XRT development "
        "files. Set XRT_DEV_DIR (or npu_config.xrt_dir) instead to silence "
        "this.",
        RuntimeWarning,
        stacklevel=2,
    )
    logger.debug("Neutralized XILINX_XRT=%s (no xrt_core.dll)", env_path)


def _get_xrt_path() -> str:
    """Get the path to the XRT development directory (headers + import lib).

    Search order:
    1. ``npu_config.xrt_dir`` / ``AMD_TRITON_NPU_XRT_DIR``
    2. ``XRT_DEV_DIR`` environment variable
    3. ``XILINX_XRT`` environment variable
    4. (Windows) C:\\Program Files\\AMD\\xrt  (recommended install location)
    5. (Linux) /opt/xilinx/xrt

    Prefer XRT_DEV_DIR over XILINX_XRT on Windows -- see
    :func:`_neutralize_hostile_xilinx_xrt` for why the latter is hazardous.

    The returned directory must contain the SDK components (include/xrt headers
    and lib/) needed for JIT compilation.  A runtime-only installation (e.g.
    DLLs from the NPU driver) is not sufficient.

    On Windows, download xrt_windows_sdk.zip from the Xilinx/XRT releases page
    and extract the xrt/ directory to C:\\Program Files\\AMD\\xrt.
    """
    _neutralize_hostile_xilinx_xrt()

    def _validate_xrt_sdk(path: str, source: str) -> str:
        """Ensure *path* contains the SDK components needed for compilation."""
        has_headers = os.path.isdir(os.path.join(path, "include", "xrt"))
        has_lib = os.path.isdir(os.path.join(path, "lib"))
        if has_headers and has_lib:
            return path
        if os.path.isdir(path):
            # Directory exists but is missing SDK pieces – give a targeted hint.
            missing = []
            if not has_headers:
                missing.append("include/xrt (headers)")
            if not has_lib:
                missing.append("lib (import libraries)")
            raise RuntimeError(
                f"XRT directory found via {source} at {path}, but it appears to "
                f"be a runtime-only installation — missing: {', '.join(missing)}. "
                "Download xrt_windows_sdk.zip from https://github.com/Xilinx/XRT/releases "
                "and extract the full xrt/ directory (with include/ and lib/) to that location."
            )
        return ""  # path doesn't exist at all

    if IS_WINDOWS:
        program_files = os.environ.get("PROGRAMFILES", "C:\\Program Files")
        default_path = os.path.join(program_files, "AMD", "xrt")
        default_desc = "default location (%PROGRAMFILES%\\AMD\\xrt)"
    else:
        default_path = "/opt/xilinx/xrt"
        default_desc = "default location (/opt/xilinx/xrt)"

    # (path, human-readable source) in priority order. _stashed_xilinx_xrt
    # stands in for XILINX_XRT when it had to be removed from the environment.
    candidates = [
        (npu_config.xrt_dir, "npu_config.xrt_dir / AMD_TRITON_NPU_XRT_DIR"),
        (os.getenv("XRT_DEV_DIR", ""), "XRT_DEV_DIR environment variable"),
        (
            _stashed_xilinx_xrt or os.getenv("XILINX_XRT", ""),
            "XILINX_XRT environment variable",
        ),
        (default_path, default_desc),
    ]

    tried = []
    for path, source in candidates:
        if not path:
            continue
        tried.append(f"  - {source}: {path}")
        result = _validate_xrt_sdk(path, source)
        if result:
            return result

    tried_text = "\n".join(tried) if tried else "  (no candidate locations)"
    raise RuntimeError(
        "XRT development files not found. Download xrt_windows_sdk.zip from "
        "https://github.com/Xilinx/XRT/releases and extract the inner xrt/ "
        "directory (the one containing include/ and lib/) to "
        "C:\\Program Files\\AMD\\xrt, or point XRT_DEV_DIR at it.\n"
        "Locations tried:\n" + tried_text + "\n"
        "Prefer XRT_DEV_DIR over XILINX_XRT on Windows: XILINX_XRT is also "
        "read by xrt_coreutil.dll, which then requires an xrt_core.dll that "
        "the NPU driver does not ship."
    )


# Headers the shared HSA runtime (HsaRuntime.cpp) includes, relative to a ROCm
# prefix. hsa_ext_amd_aie.h carries the AIE dispatch extension and is absent
# from stock ROCm releases, so requiring it here turns "your ROCm has no AIE
# support" into an error at discovery rather than a header-not-found deep in
# the compile.
_ROCR_HEADERS = ("hsa/hsa.h", "hsa/hsa_ext_amd.h", "hsa/hsa_ext_amd_aie.h")

# Library directories to probe under a ROCm prefix, in order. lib64 and the
# Debian/Ubuntu multiarch directory matter for system prefixes such as /usr.
_ROCR_LIB_DIRS = ("lib", "lib64", os.path.join("lib", "x86_64-linux-gnu"))

# Library file names, in preference order. The unversioned name is a symlink
# from the development package and is what ``-lhsa-runtime64`` needs; ROCm
# wheels built by TheRock ship no symlinks, so only the SONAME exists there and
# we link it by absolute path instead.
_ROCR_LIB_NAMES = ("libhsa-runtime64.so", "libhsa-runtime64.so.1")

# Python packages that may contain a pip-installed ROCm (TheRock). The core
# runtime package is the one carrying libhsa-runtime64; ``rocm_sdk`` is asked
# for the platform-specific name first, since it varies by target.
_PIP_ROCM_PACKAGE = "_rocm_sdk_core"


class _RocrInstall(NamedTuple):
    """A validated ROCm/ROCR installation usable for AIE dispatch."""

    prefix: str  # install root, for diagnostics
    include_dir: str  # contains hsa/hsa.h
    lib_dir: str  # contains the library, for -L and -rpath
    lib_path: str  # the library file itself
    source: str  # how we found it, for error messages


def _pip_rocm_prefix() -> str:
    """Root of a pip-installed ROCm (TheRock), or ``""`` if there is none.

    Resolves the package directory from its import spec rather than shelling
    out to the ``rocm-sdk`` CLI: ``rocm-sdk path --root`` reports the
    multi-gigabyte devel tree, not the runtime package that actually holds
    libhsa-runtime64.
    """
    names = []
    try:
        import rocm_sdk

        # The core package name is platform-specific and the accessor for it is
        # not a stable public API, so try the known spellings and fall through
        # to the default name if none of them are present.
        for attr in (
            "determine_platform_package_name",
            "_determine_platform_package_name",
            "platform_package_name",
        ):
            fn = getattr(rocm_sdk, attr, None)
            if callable(fn):
                try:
                    name = fn()
                except Exception:
                    continue
                if name:
                    names.append(name)
                    break
    except ImportError:
        pass
    names.append(_PIP_ROCM_PACKAGE)

    for name in names:
        try:
            spec = importlib.util.find_spec(name)
        except (ImportError, ValueError):
            continue
        if spec is None:
            continue
        # A namespace package has no origin; use its search path instead.
        origin = spec.origin
        if origin and origin != "namespace":
            return os.path.dirname(origin)
        for location in spec.submodule_search_locations or ():
            return location
    return ""


def _probe_rocr(prefix: str, source: str) -> tuple[Optional[_RocrInstall], str]:
    """Check whether ``prefix`` is a ROCm install we can build against.

    Returns ``(install, "")`` on success, or ``(None, reason)`` explaining what
    disqualified it (an empty reason means the prefix simply does not exist, so
    it is not worth reporting).
    """
    if not prefix or not os.path.isdir(prefix):
        return None, ""

    include_dir = os.path.join(prefix, "include")
    missing = [
        h for h in _ROCR_HEADERS if not os.path.isfile(os.path.join(include_dir, h))
    ]

    lib_path = ""
    for rel in _ROCR_LIB_DIRS:
        lib_dir = os.path.join(prefix, rel)
        for name in _ROCR_LIB_NAMES:
            candidate = os.path.join(lib_dir, name)
            if os.path.isfile(candidate):
                lib_path = candidate
                break
        if lib_path:
            break

    if missing or not lib_path:
        reasons = []
        if missing:
            reasons.append(
                "missing header(s) " + ", ".join("include/" + m for m in missing)
            )
        if not lib_path:
            reasons.append(
                f"no {_ROCR_LIB_NAMES[0]} under " + ", ".join(_ROCR_LIB_DIRS)
            )
        return None, f"{prefix} (via {source}): " + "; ".join(reasons)

    return (
        _RocrInstall(
            prefix=prefix,
            include_dir=include_dir,
            lib_dir=os.path.dirname(lib_path),
            lib_path=lib_path,
            source=source,
        ),
        "",
    )


@functools.lru_cache(maxsize=1)
def _get_rocr_install() -> _RocrInstall:
    """Locate a ROCm/ROCR install providing the AIE-capable HSA runtime.

    Search order:

    1. ``AMD_NPU_ROCR_PATH``
    2. ``ROCM_PATH``
    3. a pip-installed ROCm (TheRock), see :func:`_pip_rocm_prefix`
    4. the system location ``/opt/rocm``

    Every candidate must supply the headers HsaRuntime.cpp includes -- notably
    ``hsa/hsa_ext_amd_aie.h`` -- and libhsa-runtime64. Candidates that fail are
    collected and reported together, so a prefix that was set explicitly but is
    unusable says *why* instead of being silently skipped.
    """
    candidates = [
        ("AMD_NPU_ROCR_PATH", os.getenv("AMD_NPU_ROCR_PATH", "")),
        ("ROCM_PATH", os.getenv("ROCM_PATH", "")),
        ("pip-installed ROCm", _pip_rocm_prefix()),
        ("default location", "/opt/rocm"),
    ]

    rejected = []
    for source, prefix in candidates:
        install, reason = _probe_rocr(prefix, source)
        if install is not None:
            return install
        if reason:
            rejected.append(reason)

    detail = ""
    if rejected:
        detail = "\nRejected candidates:\n" + "\n".join("  - " + r for r in rejected)
    raise RuntimeError(
        "No ROCR install with AIE support found. The HSA launch runtime "
        "(AMD_TRITON_NPU_RUNTIME=hsa) needs a ROCm prefix providing "
        + ", ".join("include/" + h for h in _ROCR_HEADERS)
        + " and lib/libhsa-runtime64.so. Stock ROCm releases do not ship "
        "hsa/hsa_ext_amd_aie.h; install the pinned one with 'pip install -r "
        "utils/rocm-requirements.txt' (or the triton-xdna[hsa] extra, with "
        "--extra-index-url https://nightly.repo.amd.com/rocm/whl-next/), or "
        "point AMD_NPU_ROCR_PATH at the install prefix of one you built "
        "yourself." + detail
    )


def _mapped_rocr_paths() -> "set[str]":
    """Every ``libhsa-runtime64`` currently mapped into this process.

    Read from ``/proc/self/maps`` rather than asked of the dynamic linker,
    which has no portable way to enumerate what is loaded. Returns an empty set
    where that file does not exist; the HSA path is Linux-only, so a missing
    ``/proc`` means there is nothing to check.
    """
    paths = set()
    try:
        with open("/proc/self/maps") as f:
            for line in f:
                # A loaded process has thousands of mappings and a handful of
                # candidates, so reject on the raw line before splitting it.
                if "libhsa-runtime64" not in line:
                    continue
                # "address perms offset dev inode  /path/to/lib.so"
                fields = line.split(maxsplit=5)
                if len(fields) < 6:
                    continue  # an anonymous mapping has no path
                path = fields[5].strip()
                if path.startswith("/"):
                    paths.add(os.path.realpath(path))
    except OSError:
        return set()
    return paths


def _check_rocr_binding(rocr: _RocrInstall) -> None:
    """Fail if some *other* ROCR has claimed the SONAME we need.

    See README, "Sharing a process with PyTorch", for why this happens; the
    error below carries the fix. Checked here rather than left to fail on its
    own because the failure is not catchable: the mismatch surfaces inside
    ``hsa_init`` as a fatal log from ROCR's profiler layer, which aborts the
    process. So this must run *before* the first call into the runtime library
    -- loading it is harmless, calling into it is not.
    """
    mapped = _mapped_rocr_paths()
    ours = os.path.realpath(rocr.lib_path)
    if not mapped or ours in mapped:
        return
    raise RuntimeError(
        "another ROCR is already loaded in this process:\n  "
        + "\n  ".join(sorted(mapped))
        + f"\nThe NPU's HSA runtime was built against {ours} and will bind to "
        "the loaded one instead, which aborts if it does not support the AIE "
        "agent. A ROCm build of PyTorch bundles its own copy and loads it at "
        "import, so this is what you get by importing torch first.\n"
        f"Preload the right one to settle it before anything else does:\n"
        f"  LD_PRELOAD={rocr.lib_path} python ..."
    )


def _run_compile(cmd, env=None):
    """Run a compiler/build subprocess, echoing its output to stderr on failure.

    Honors ``npu_config.debug`` (streams output live). On a non-zero exit,
    writes the captured combined stdout/stderr to our stderr and raises
    ``subprocess.CalledProcessError``. Shared by the aircc, launcher, and
    HSA-runtime-lib builds.
    """
    if npu_config.debug:
        subprocess.check_call(cmd, env=env)
        return
    result = subprocess.run(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env
    )
    if result.returncode != 0:
        if result.stdout:
            stderr_buf = getattr(sys.stderr, "buffer", None)
            if stderr_buf is not None:
                stderr_buf.write(result.stdout)
            else:
                sys.stderr.write(result.stdout.decode("utf-8", errors="replace"))
        raise subprocess.CalledProcessError(
            result.returncode, cmd, output=result.stdout
        )


_npu_wait = None
_npu_wait_lock = threading.Lock()


def npu_wait_module():
    """The ``npu_wait`` extension, built once and cached; None where unusable.

    Its ``wait(run)`` is ``pyxrt.run.wait2`` with the GIL released, so other
    Python threads, such as one driving the iGPU, keep running while the NPU
    executes. See ``include/NpuWait/NpuWait.cpp`` for how it reaches the
    ``xrt::run`` and when pyxrt declines to hand it over. Linux only: the
    Windows pyxrt is built by MSVC, whose ABI id the helper does not form.
    """
    global _npu_wait
    # Locked so that a thread arriving mid-build waits for the result rather
    # than reading an unfinished one: the build releases the GIL.
    with _npu_wait_lock:
        if _npu_wait is None:
            module = False
            if not IS_WINDOWS:
                try:
                    module = _build_npu_wait()
                except Exception as e:  # noqa: BLE001 -- fall back to pyxrt's wait
                    logger.warning(
                        "npu_wait unavailable, NPU waits hold the GIL: %s", e
                    )
            _npu_wait = module
    return _npu_wait or None


def _build_npu_wait():
    import sysconfig
    import importlib.machinery

    include_dir = os.path.join(Path(__file__).resolve().parent, "include")
    src_path = os.path.join(include_dir, "NpuWait", "NpuWait.cpp")
    xrt_dir = _get_xrt_path()
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    gxx = subprocess.run(
        ["g++", "-dumpfullversion"], capture_output=True, text=True, check=True
    ).stdout.strip()
    with open(src_path, "rb") as f:
        key_src = f.read() + f"_xrt_{xrt_dir}_{suffix}_gxx_{gxx}_npuwait".encode()
    cache = get_cache_manager(hashlib.md5(key_src).hexdigest())
    name = "npu_wait" + suffix
    path = cache.get_file(name)
    if path is None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = os.path.join(tmpdir, name)
            _run_compile(
                [
                    "g++",
                    "-std=c++17",
                    "-shared",
                    "-fPIC",
                    "-O2",
                    src_path,
                    f"-I{sysconfig.get_paths()['include']}",
                    f"-I{os.path.join(xrt_dir, 'include')}",
                    f"-L{os.path.join(xrt_dir, 'lib')}",
                    f"-Wl,-rpath,{os.path.join(xrt_dir, 'lib')}",
                    "-lxrt_coreutil",
                    "-o",
                    out_path,
                ]
            )
            with open(out_path, "rb") as f:
                path = cache.put(f.read(), name, binary=True)
    loader = importlib.machinery.ExtensionFileLoader("npu_wait", path)
    spec = importlib.util.spec_from_file_location("npu_wait", path, loader=loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    # pybind11 before 3.0 names g++'s ABI version in the spelling, and pyxrt
    # may come from another g++ release than this one. pybind11 3.0 counts
    # every 1xxx version as one ABI, so pyxrt's own spelling is offered too.
    for abi in pyxrt_abi_ids():
        if re.fullmatch(r"_gcc_libstdcpp_cxxabi1\d{3}", abi):
            mod.add_abi_id(abi)
    return mod


def pyxrt_abi_ids():
    """The platform ABI ids pyxrt's pybind11 was built for, from its internals key."""
    import pyxrt

    with open(pyxrt.__file__, "rb") as f:
        found = re.findall(rb"__pybind11_internals_v\d+(_\w+?)__", f.read())
    # From pybind11 3.0 the key puts an underscore before an id that does not
    # start with one ("system_..."); before it the id itself starts with one.
    ids = {k.decode() for k in found}
    return sorted(i[1:] if i.startswith("_system") else i for i in ids)


def _build_hsa_runtime_lib(include_dir: str, rocr: _RocrInstall) -> str:
    """Build (once, cached) the shared HSA runtime library; return its directory.

    Compiles ``include/HsaRuntime/HsaRuntime.cpp`` into ``libtriton_npu_hsa.so``
    linked against ROCR. The build is cached (keyed by source + ROCR path), so it
    happens only once per toolchain. Every generated HSA launcher links this one
    ``.so``; because the dynamic linker loads a shared dependency once per
    process, the ``HsaRuntime`` singleton inside it is process-global (one queue),
    which is what lets multiple kernel signatures run on an AIE agent limited to
    ``QUEUES_MAX == 1``.

    Built at runtime (not as a wheel/install-time artifact) on purpose: ROCR is
    resolved from the environment (see ``_get_rocr_install``), and the wheel may
    be built on a host without ROCR. Do not move this into setup.py/CMake without
    solving ROCR-less builds.

    Returns the directory containing the ``.so`` (for the launcher's -L / -rpath).

    Checks which ROCR this process will actually bind before handing the
    library out. Here rather than at the point of use because *every* route to
    the HSA runtime passes through this function -- the driver's own agent
    query, the shared-buffer module, and the generated launcher, which links
    the result -- and because by the point of use it is too late: the mismatch
    aborts inside ``hsa_init`` rather than raising. Cheap enough to repeat: it
    reads one procfs file, and the answer can change as libraries load.
    """
    _check_rocr_binding(rocr)
    lib_name = "libtriton_npu_hsa.so"
    src_path = os.path.join(include_dir, "HsaRuntime", "HsaRuntime.cpp")
    with open(src_path, "rb") as f:
        src_bytes = f.read()
    key_src = src_bytes + f"_rocr_{rocr.lib_path}_hsartlib".encode()
    key = hashlib.md5(key_src).hexdigest()
    cache = get_cache_manager(key)
    lib_path = cache.get_file(lib_name)
    if lib_path is not None:
        return os.path.dirname(lib_path)

    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = os.path.join(tmpdir, lib_name)
        cmd = [
            "g++",
            "-std=c++23",
            "-shared",
            "-fPIC",
            "-O2",
            "-pthread",
            src_path,
            f"-I{include_dir}",
            f"-I{rocr.include_dir}",
            f"-L{rocr.lib_dir}",
            f"-Wl,-rpath,{rocr.lib_dir}",
            # DT_RPATH, not DT_RUNPATH. The two differ in exactly the way that
            # matters here: LD_LIBRARY_PATH overrides RUNPATH but not RPATH.
            # A machine with ROCm installed has /opt/rocm/lib on
            # LD_LIBRARY_PATH, so with the linker's modern default this library
            # binds to the SYSTEM libhsa-runtime64 rather than the AIE-capable
            # one it was compiled against -- and a ROCR too old for AIE reports
            # the agent as "aie2" on a Strix and then fails
            # hsa_amd_vmem_map with HSA_STATUS_ERROR_INVALID_AGENT.
            #
            # _check_rocr_binding cannot catch that: it looks for a ROCR
            # already mapped, and here the wrong one is loaded later, by this
            # library's own dlopen.
            "-Wl,--disable-new-dtags",
            # Link the resolved file rather than -lhsa-runtime64: a ROCm wheel
            # ships only libhsa-runtime64.so.1, and without the unversioned
            # symlink the linker's -l lookup fails.
            (
                "-lhsa-runtime64"
                if os.path.basename(rocr.lib_path) == _ROCR_LIB_NAMES[0]
                else rocr.lib_path
            ),
            "-o",
            out_path,
        ]
        _run_compile(cmd)
        with open(out_path, "rb") as f:
            lib_path = cache.put(f.read(), lib_name, binary=True)
    return os.path.dirname(lib_path)


def _find_msvc_cl() -> str:
    """Locate cl.exe for JIT compilation on Windows.

    Search order:
    1. cl.exe already on PATH (e.g. running from a VS Developer Command Prompt)
    2. vswhere.exe to discover Visual Studio installations, then use the
       latest MSVC toolset's Hostx64/x64/cl.exe

    Returns the absolute path to cl.exe.
    Raises Exception with setup instructions if MSVC cannot be found.
    """
    # 1. Already on PATH?
    cl_on_path = shutil.which("cl.exe") or shutil.which("cl")
    if cl_on_path:
        return cl_on_path

    # 2. Discover via vswhere
    program_files_x86 = os.environ.get("ProgramFiles(x86)", "C:\\Program Files (x86)")
    vswhere = os.path.join(
        program_files_x86,
        "Microsoft Visual Studio",
        "Installer",
        "vswhere.exe",
    )
    if os.path.isfile(vswhere):
        try:
            vs_path = (
                subprocess.check_output(
                    [
                        vswhere,
                        "-latest",
                        "-products",
                        "*",
                        "-requires",
                        "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                        "-property",
                        "installationPath",
                    ],
                    text=True,
                    stderr=subprocess.DEVNULL,
                )
                .strip()
                .splitlines()[0]
            )
        except (subprocess.CalledProcessError, IndexError):
            vs_path = ""

        if vs_path:
            # Find the latest MSVC toolset version
            msvc_root = os.path.join(vs_path, "VC", "Tools", "MSVC")
            if os.path.isdir(msvc_root):
                versions = sorted(os.listdir(msvc_root), reverse=True)
                for ver in versions:
                    candidate = os.path.join(
                        msvc_root, ver, "bin", "Hostx64", "x64", "cl.exe"
                    )
                    if os.path.isfile(candidate):
                        return candidate

    raise RuntimeError(
        "MSVC compiler (cl.exe) not found. Triton-XDNA needs MSVC for JIT "
        "compilation of NPU dispatch code on Windows.\n"
        "Options:\n"
        "  1. Run from a 'x64 Native Tools Command Prompt for VS 2022'\n"
        "  2. Install Visual Studio 2022 with the 'Desktop development with C++' workload\n"
        "     (https://visualstudio.microsoft.com/)\n"
        "  3. Install the Build Tools for Visual Studio 2022\n"
        "     (https://visualstudio.microsoft.com/visual-cpp-build-tools/)"
    )


def _get_msvc_env(cl_path: str) -> dict:
    """Build the environment variables needed for cl.exe to find headers and libs.

    If INCLUDE and LIB are already set (e.g. from vcvars), returns the current
    environment unchanged.  Otherwise, derives them from the cl.exe location
    and the Windows SDK.
    """
    env = os.environ.copy()

    # If INCLUDE is already set, assume the environment is already configured
    if env.get("INCLUDE"):
        return env

    # Prefer the environment vcvars64.bat itself produces: it is authoritative,
    # tracks new Visual Studio and Windows SDK layouts for free, and brings
    # along tools (rc.exe, mt.exe) that the manual derivation below omits. Fall
    # back to that derivation when Visual Studio cannot be located this way --
    # it is the path that has always been used here and still works.
    try:
        from .msvc import vcvars_env

        vc_env = vcvars_env()
    except Exception:
        vc_env = None
    if vc_env:
        env.update(vc_env)
        return env

    # Derive MSVC paths from cl.exe location:
    #   .../VC/Tools/MSVC/<ver>/bin/Hostx64/x64/cl.exe
    cl_dir = os.path.dirname(cl_path)  # .../bin/Hostx64/x64
    msvc_ver_dir = os.path.normpath(
        os.path.join(cl_dir, "..", "..", "..")
    )  # .../VC/Tools/MSVC/<ver>

    msvc_include = os.path.join(msvc_ver_dir, "include")
    msvc_lib = os.path.join(msvc_ver_dir, "lib", "x64")

    if not os.path.isdir(msvc_include):
        raise RuntimeError(
            f"Found cl.exe at {cl_path} but could not locate MSVC include "
            f"directory at {msvc_include}. Run from a VS Developer Command Prompt "
            "or ensure INCLUDE/LIB environment variables are set."
        )

    # Find Windows SDK
    sdk_root = os.environ.get(
        "WindowsSdkDir",
        os.path.join(
            os.environ.get("ProgramFiles(x86)", "C:\\Program Files (x86)"),
            "Windows Kits",
            "10",
        ),
    )
    sdk_version = os.environ.get("WindowsSDKVersion", "").rstrip("\\")
    if not sdk_version:
        # Auto-detect latest SDK version
        sdk_inc_root = os.path.join(sdk_root, "Include")
        if os.path.isdir(sdk_inc_root):
            versions = sorted(
                [d for d in os.listdir(sdk_inc_root) if d.startswith("10.")],
                reverse=True,
            )
            sdk_version = versions[0] if versions else ""

    include_paths = [msvc_include]
    lib_paths = [msvc_lib]

    if sdk_version:
        sdk_inc = os.path.join(sdk_root, "Include", sdk_version)
        sdk_lib = os.path.join(sdk_root, "Lib", sdk_version)
        for subdir in ["ucrt", "shared", "um"]:
            p = os.path.join(sdk_inc, subdir)
            if os.path.isdir(p):
                include_paths.append(p)
        for subdir in ["ucrt", "um"]:
            p = os.path.join(sdk_lib, subdir, "x64")
            if os.path.isdir(p):
                lib_paths.append(p)

    env["INCLUDE"] = ";".join(include_paths)
    env["LIB"] = ";".join(lib_paths)
    env["PATH"] = os.path.dirname(cl_path) + ";" + env.get("PATH", "")
    return env


def _get_aie_test_utils_path() -> str:
    custom = os.getenv("AIE_TEST_UTILS_DIR")
    if custom:
        return custom
    # aie.__file__ is <mlir_aie>/python/aie/__init__.py; three parents up is
    # the mlir_aie install root that contains runtime_lib/.
    path = (
        Path(aie.__file__).parent.parent.parent / "runtime_lib" / "x86_64" / "test_lib"
    )
    return path


def _dump_ir_if_needed(files):
    """
    Dump intermediate IR files to the air_project directory.

    Files are always dumped to the air_project path (controlled by
    ``npu_config.air_project_path`` or defaulting to ./air_project/).
    """
    air_proj_path = npu_config.air_project_path
    os.makedirs(air_proj_path, exist_ok=True)
    for f in files:
        shutil.copy(f, os.path.join(air_proj_path, os.path.basename(f)))


@functools.lru_cache(maxsize=1)
def get_npu_device_info():
    # Cached: physical NPU devices do not change within a process, and this
    # is called on the per-dispatch hot path (via detect_npu_version). Without
    # caching, each kernel launch would spawn an `xrt-smi examine` subprocess.
    try:
        import re

        result = subprocess.run(
            ["xrt-smi", "examine"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            text=True,
        )
        # Parse whatever was printed regardless of the exit status, and include
        # stderr: xrt-smi can list the device and still exit non-zero (e.g. a
        # driver/userspace version mismatch, or an unrelated sub-report that
        # failed). mlir-aie's iron_setup and lit helpers likewise ignore the
        # return code when no specific device was demanded.
        output = result.stdout + "\n" + result.stderr
        if result.returncode != 0:
            logger.debug(
                "xrt-smi examine exited %d: %s", result.returncode, result.stderr
            )

        # Match either one or two pipes with optional whitespace around them
        device_pattern = re.compile(
            r"\[(?P<bdf>[0-9a-fA-F:.]+)\]\s*\|{1,2}\s*(?P<name>.+?)\s*\|"
        )

        matches = device_pattern.findall(output)

        devices = []
        for bdf, name in matches:
            devices.append({"bdf": bdf, "name": name.strip()})

        if not devices:
            # The `Device(s) Present` table is a presentation layer: its shape
            # changes between XRT releases. Fall back to scanning the whole
            # output for a known model name, as mlir-air's XRTBackend does.
            for keywords in NPU_MODELS.values():
                for kw in keywords:
                    if kw.lower() in output.lower():
                        devices.append({"bdf": "unknown", "name": kw})
                        return devices

        return devices

    except Exception as e:
        logger.exception("Unexpected error during NPU device detection")
        return []


# Device name mappings aligned with mlir-aie (lit_config_helpers.py, iron_setup.py)
NPU_MODELS = {
    "npu1": ["npu1", "Phoenix"],
    "npu2": ["npu4", "Strix", "npu5", "Strix Halo", "npu6", "Krackan"],
}

# Device names reported by the HSA AIE agent (HSA_AGENT_INFO_NAME), which names
# the AIE generation directly rather than the marketing name xrt-smi prints.
NPU_AGENT_NAMES = {"aie2": "npu1", "aie2p": "npu2"}


# amdxdna allows one open of an NPU device node per process; a second open in
# the same process fails with EBUSY. XRT shares one open across the process,
# but ROCR opens the node for its AIE agent on the first GPU call and keeps it,
# after which XRT cannot open the NPU. NPUDriver("xrt") opens the device up
# front and holds it, so creating the driver before any GPU use avoids this.
_xrt_device_hold = None
_xrt_device_hold_lock = threading.Lock()


def _hold_xrt_device() -> None:
    """Open XRT device 0 and keep it open for the life of the process.

    Best effort: if this fails, the first real open reports the error.
    """
    global _xrt_device_hold
    if not sys.platform.startswith("linux"):
        return
    with _xrt_device_hold_lock:
        if _xrt_device_hold is not None:
            return
        try:
            import pyxrt

            _xrt_device_hold = pyxrt.device(0)
        except Exception as e:
            logger.debug("could not open the NPU for XRT up front: %s", e)


def _release_xrt_device_hold() -> None:
    """Drop the hold so ROCR can open the node for HSA.

    XRT closes the node only when nothing else in the process uses the device;
    live XRT sessions and buffers keep it open.
    """
    global _xrt_device_hold
    with _xrt_device_hold_lock:
        _xrt_device_hold = None


def _npu_busy_hint(error: BaseException) -> str:
    """Explain an EBUSY from opening the NPU, or return "" for any other error.

    Only when this process already has an NPU node open; names ROCR as the
    holder if it is loaded.
    """
    text = str(error)
    if "err=-16" not in text and "resource busy" not in text.lower():
        return ""
    nodes = set()
    try:
        fds = os.listdir("/proc/self/fd")
    except OSError:
        return ""
    for fd in fds:
        try:
            path = os.readlink(f"/proc/self/fd/{fd}")
        except OSError:  # closed since the listing
            continue
        if path.startswith("/dev/accel/"):
            nodes.add(path)
    nodes = sorted(nodes)
    if not nodes:
        return ""
    try:
        with open("/proc/self/maps") as f:
            rocr = next(
                (line.split()[-1] for line in f if "libhsa-runtime64" in line), None
            )
    except OSError:
        rocr = None
    holder = (
        f"the ROCm runtime ({rocr}), which opens it for its AIE agent the "
        "first time the GPU is used (torch.cuda.is_available(), a GPU tensor, "
        "hipInit)"
        if rocr
        else "a library other than XRT"
    )
    return (
        f"{', '.join(nodes)} is already open in this process, by {holder}. "
        "The amdxdna driver allows one open per process, so XRT cannot open "
        "the NPU here. Create the NPU driver before the first GPU call "
        "(NPUDriver() then holds the device for XRT), or dispatch through "
        'ROCm with NPUDriver("hsa").'
    )


def _explain_npu_busy(error: BaseException) -> BaseException:
    """``error`` with _npu_busy_hint() appended, or ``error`` itself if none."""
    hint = _npu_busy_hint(error)
    if not hint:
        return error
    try:
        return type(error)(f"{error}\n{hint}")
    except Exception:
        return RuntimeError(f"{error}\n{hint}")


@functools.lru_cache(maxsize=1)
def _pyxrt_device_name() -> str:
    """Return the device name XRT reports for device 0.

    This asks the XRT API directly instead of scraping ``xrt-smi examine``
    text, which is what mlir-aie's runtime does (``XRTHostRuntime`` reads
    ``pyxrt.xrt_info_device.name`` and only shells out to xrt-smi as debug
    output when opening the device fails). The CLI table is a human-facing
    presentation layer: its columns change between XRT releases, and it can
    come up empty on a host whose sysfs entries it cannot render even though
    the device node itself opens fine.
    """
    # Must run before the first pyxrt call: a hostile XILINX_XRT makes
    # pyxrt.device(0) fail outright. NPULauncher reaches device detection
    # before it ever reaches _get_xrt_path, so this cannot be left to the
    # latter.
    _neutralize_hostile_xilinx_xrt()

    import pyxrt

    device = pyxrt.device(0)
    name = device.get_info(pyxrt.xrt_info_device.name)
    # Release the device before returning: this query runs during launcher
    # construction, and holding an open handle would contend with the actual
    # kernel dispatch that follows.
    del device
    return name


def _detect_npu_version_pyxrt() -> str:
    """Identify the NPU generation from the name XRT reports for device 0."""
    name = _pyxrt_device_name()
    for version, keywords in NPU_MODELS.items():
        if any(kw.lower() in name.lower() for kw in keywords):
            return version
    raise UnsupportedNPUDeviceError(
        f"XRT reports device name {name!r}, which this backend does not "
        f"recognize (known: {dict(NPU_MODELS)}). Refusing to guess the NPU "
        "generation: compiling for the wrong one wedges the device until the "
        "driver timeout fires. Set AMD_TRITON_NPU_TARGET (or "
        "npu_config.target) to 'npu1'/'npu2' to override, or add the name to "
        "NPU_MODELS if it is supported."
    )


@functools.lru_cache(maxsize=1)
def load_hsa_runtime():
    """The shared HSA runtime library, built if needed and checked before use.

    Every caller goes through here -- the driver, and the shared-buffer module
    in ``shared.py`` -- so the process keeps a single ``hsa_init`` and a single
    HsaRuntime singleton, which the AIE agent requires (``QUEUES_MAX == 1``).
    The generated launchers link the very same ``.so``, so they join it too.
    """
    import ctypes

    include_dir = os.path.join(Path(__file__).resolve().parent, "include")
    lib_dir = _build_hsa_runtime_lib(include_dir, _get_rocr_install())
    return ctypes.CDLL(os.path.join(lib_dir, "libtriton_npu_hsa.so"))


@functools.lru_cache(maxsize=1)
def _hsa_agent_name() -> str:
    """Device name reported by the HSA AIE agent, e.g. ``"aie2p"``.

    Calls ``triton_npu_hsa_agent_name`` in the shared runtime library, rather
    than dlopen-ing ROCR separately from Python -- see ``load_hsa_runtime``.
    """
    import ctypes

    lib = load_hsa_runtime()

    fn = lib.triton_npu_hsa_agent_name
    fn.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t]
    fn.restype = ctypes.c_int

    buf = ctypes.create_string_buffer(64)
    err = ctypes.create_string_buffer(512)
    if fn(buf, len(buf), err, len(err)) != 0:
        raise RuntimeError(err.value.decode("utf-8", errors="replace"))
    return buf.value.decode("utf-8", errors="replace")


class UnsupportedNPUDeviceError(RuntimeError):
    """The AIE agent named a device generation this backend does not know.

    Kept distinct from the errors raised when the agent cannot be *queried*
    (no ROCR, no agent, runtime library unbuildable). A failed query says
    nothing about the hardware, so falling back to xrt-smi is reasonable; an
    answer we do not recognize is a definite negative, and continuing would
    mean compiling for a guessed generation.
    """


def _detect_npu_version_hsa() -> str:
    """Identify the NPU generation from the HSA AIE agent."""
    name = _hsa_agent_name().strip().lower()
    version = NPU_AGENT_NAMES.get(name)
    if version is None:
        raise UnsupportedNPUDeviceError(
            f"The HSA AIE agent reports device name {name!r}, which this "
            f"backend does not recognize (known: {sorted(NPU_AGENT_NAMES)}). "
            "Refusing to guess the NPU generation: compiling for the wrong one "
            "wedges the device until the driver timeout fires. Set "
            "AMD_TRITON_NPU_TARGET (or npu_config.target) to 'npu1'/'npu2' to "
            "override, or add the name to NPU_AGENT_NAMES if it is supported."
        )
    return version


def detect_npu_version(runtime=None):
    """Map known device names to internal NPU version strings.

    If ``npu_config.target`` is set (programmatically or via the
    ``AMD_TRITON_NPU_TARGET`` env var), use that value directly
    (must be 'npu1' or 'npu2'). This enables cross-compilation
    without local NPU hardware.

    ``runtime`` is the caller's launch runtime ("xrt" or "hsa"), defaulting to
    ``npu_config.runtime``. Under HSA the generation is read from the AIE agent
    first, so an HSA-only host does not need XRT installed merely to identify
    the device. If that *query* fails the search continues with xrt-smi, but an
    agent that answers with an unrecognized device name raises
    ``UnsupportedNPUDeviceError`` immediately rather than letting a second
    source supply a generation for hardware we do not know.
    """
    target = npu_config.target
    if target is not None:
        if target not in NPU_MODELS:
            raise RuntimeError(
                f"Invalid target='{target}' from npu_config.target "
                f"(or AMD_TRITON_NPU_TARGET). "
                f"Supported values: {list(NPU_MODELS.keys())}"
            )
        return target

    if runtime is None:
        runtime = npu_config.runtime
    hsa_error = None
    if runtime == "hsa":
        try:
            return _detect_npu_version_hsa()
        except UnsupportedNPUDeviceError:
            # The agent answered and we did not recognize it. Propagate rather
            # than consulting xrt-smi: a second opinion here would only produce
            # a generation for hardware this backend has never been validated
            # against, which is exactly the guess we are refusing to make.
            raise
        except Exception as e:
            # The agent could not be queried at all (no ROCR, no AIE agent, the
            # runtime library would not build). That says nothing about the
            # hardware, so let xrt-smi try.
            hsa_error = e
            logger.debug("HSA device detection failed, trying xrt-smi: %s", e)

    # Ask XRT for the device name before falling back to parsing xrt-smi's
    # table. Same rule as the HSA path above: a device that answers with a
    # name we do not recognize propagates immediately, while a failure to
    # query at all (no pyxrt on the path, device busy) says nothing about the
    # hardware and lets the next source try.
    pyxrt_error = None
    try:
        return _detect_npu_version_pyxrt()
    except UnsupportedNPUDeviceError:
        raise
    except Exception as e:
        pyxrt_error = e
        logger.debug("pyxrt device detection failed, trying xrt-smi: %s", e)

    devices = get_npu_device_info()
    for device in devices:
        name = device["name"]
        for version, keywords in NPU_MODELS.items():
            if any(kw.lower() in name.lower() for kw in keywords):
                return version
    if not devices:
        msg = "No NPU devices found. Ensure XRT is installed and xrt-smi is available."
        if pyxrt_error is not None:
            msg += f" Querying the XRT device directly also failed: {pyxrt_error}"
        if hsa_error is not None:
            msg += f" Detection via the HSA AIE agent also failed: {hsa_error}"
        raise RuntimeError(msg)
    device_names = [d["name"] for d in devices]
    raise RuntimeError(
        f"Unsupported NPU device(s): {device_names}. "
        f"Supported models: {dict(NPU_MODELS)}"
    )


def _get_output_format(runtime=None):
    """Determine the output format for the NPU backend.

    ``runtime`` is the caller's launch runtime ("xrt" or "hsa"); it defaults to
    ``npu_config.runtime`` for callers (e.g. multilaunch) that don't thread a
    driver-bound runtime through. Passing it explicitly is the single source of
    truth for the launcher path, so the format never disagrees with the runtime.

    Checks ``npu_config.output_format`` first (which itself falls back to
    the ``AMD_TRITON_NPU_OUTPUT_FORMAT`` env var).
    If not set, defaults to "elf" on npu2 and "xclbin" on npu1.
    ELF format is only supported on npu2 (AIE2P) devices.

    Under the HSA runtime, "pdi" is rejected: a raw ``aie.pdi`` has no
    ``AIE_PARTITION`` section, so the hsaco packer (which needs the PDI's
    partition/column-count metadata, not just its bytes) has nothing to read
    it from. Unlike XRT, which can dispatch a raw PDI + insts.bin directly,
    HSA always packs through ``aie.compiler.hsaco.pack``, which only
    understands the xclbin and full-ELF shapes.
    """
    if runtime is None:
        runtime = npu_config.runtime
    npu_version = detect_npu_version(runtime)
    configured_format = npu_config.output_format
    if configured_format is not None:
        if configured_format == "elf" and npu_version == "npu1":
            raise RuntimeError(
                "ELF output format is not supported on npu1 (AIE2) devices. "
                "Unset or change AMD_TRITON_NPU_OUTPUT_FORMAT, or set "
                "npu_config.output_format to 'xclbin', 'pdi', or None."
            )
        if configured_format == "pdi" and runtime == "hsa":
            raise RuntimeError(
                "output_format='pdi' is not supported under the HSA runtime: "
                "a raw PDI carries no partition/column-count metadata, which "
                "the hsaco packer needs. Unset AMD_TRITON_NPU_OUTPUT_FORMAT "
                "(or npu_config.output_format) to auto-detect xclbin/elf, or "
                "set it to one of those explicitly."
            )
        return configured_format
    # Auto-detect: ELF for npu2, xclbin for npu1.
    return "elf" if npu_version == "npu2" else "xclbin"


def _extract_elf_kernel_name(config_json_path):
    """Extract the ELF kernel name from full_elf_config.json.

    The kernel name for XRT is "{kernel_name}:{instance_id}".
    Looks for the "main" kernel entry (the runtime dispatch kernel)
    and uses its first instance ID.
    """
    with open(config_json_path) as f:
        config = json.load(f)
    for kernel in config["xrt-kernels"]:
        if kernel["name"] == "main" and kernel.get("instance"):
            instance_id = kernel["instance"][0]["id"]
            return f"main:{instance_id}"
    # Fallback: use the last kernel entry (which is typically "main")
    last_kernel = config["xrt-kernels"][-1]
    instance_id = last_kernel["instance"][0]["id"]
    return f"{last_kernel['name']}:{instance_id}"


_FOLD_ADD_SCRIPT = """
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    transform.include @fold_add_into_matmul_init failures(propagate) (%arg1)
      : (!transform.any_op) -> ()
    transform.yield
  }
}
"""


#: the K of the MAC (pack size) on AIE2 and AIE2P alike; a K tail's tiles are
#: zero-padded to a multiple of it
_PACK_K = 8


@functools.lru_cache(maxsize=64)
def _fold_accumulator_adds(asm_src_text):
    """`asm_src_text` with each contraction's accumulator add folded into its
    `outs`, as the generated schedule's first phase does.

    Returned unchanged when there is no generic to fold, or when the fold
    does not apply; detection then declines the module as before. Cached,
    because detection runs on every launch.
    """
    if "linalg.generic" not in asm_src_text or "linalg.matmul" not in asm_src_text:
        return asm_src_text
    try:
        context = air.ir.Context()
        module = Module.parse(asm_src_text, context=context)
        script = Module.parse(
            _inject_transform_library(_FOLD_ADD_SCRIPT), context=context
        )
        run_transform(script, module)
    except Exception:
        return asm_src_text
    return str(module)


def _detect_matmul(asm_src_text, k_tail=None):
    """Detect a single plain matmul in the TritonShared IR.

    Returns a dict {m, k, n, in_elem, out_elem, k_loop, epilogue} when the
    module contains exactly one ``linalg.matmul`` and, besides ``fill``, only
    elementwise generics: its epilogue (a scale, an activation, a cast), which
    the generated schedule runs on the epilogue herd. Returns None otherwise,
    in which case the caller keeps the built-in default tiling.

    With ``k_tail``, ``boundary.normalize`` has peeled the K loop's last step
    off into a second contraction, whose K is ``k_tail`` padded to a multiple
    of the pack size. The schedule maps it like the loop's contraction.

    A ``tt.dot`` carrying a live accumulator, as in a K loop, lowers to a
    contraction plus a ``linalg.generic`` add. Detection looks at the module
    with that add folded into the contraction, which is what the generated
    schedule does first, so only other fused epilogues are declined.
    """
    import re

    asm_src_text = _fold_accumulator_adds(asm_src_text)

    # Apart from matmul and fill, only elementwise generics on the result: the
    # epilogue. A generic that reads a tensor loaded from memory (a bias, a
    # residual) is not one the schedule maps.
    linalg_ops = set(re.findall(r"linalg\.(\w+)", asm_src_text))
    extra = linalg_ops - {"matmul", "fill"}
    if not extra.issubset({"generic", "yield"}):
        return None
    epilogue = "generic" in extra
    if epilogue:
        iterators = re.findall(r"iterator_types\s*=\s*\[([^\]]*)\]", asm_src_text)
        if not iterators or any("reduction" in it for it in iterators):
            return None
        loaded = set(re.findall(r"(%[\w]+) = bufferization\.to_tensor", asm_src_text))
        loaded |= set(re.findall(r"(%[\w]+): tensor<", asm_src_text))
        inputs = re.findall(
            r"linalg\.generic\b.*?\bins\(([^:)]*):", asm_src_text, flags=re.DOTALL
        )
        for ins in inputs:
            if any(v.split("#")[0] in loaded for v in re.findall(r"%[\w#]+", ins)):
                return None

    matmuls = re.findall(
        r"linalg\.matmul\b.*?"
        r"ins\([^:]*:\s*tensor<(\d+)x(\d+)x(\w+)>,\s*tensor<(\d+)x(\d+)x(\w+)>\)\s*"
        r"outs\([^:]*:\s*tensor<(\d+)x(\d+)x(\w+)>\)",
        asm_src_text,
        flags=re.DOTALL,
    )
    if len(matmuls) != (2 if k_tail else 1):
        return None
    if k_tail:
        # The tail has the loop's M, N and types; its K is k_tail padded to
        # the pack size.
        k_padded = -(-k_tail // _PACK_K) * _PACK_K
        tail, loop_mm = matmuls[1], matmuls[0]
        same = (0, 2, 4, 5, 6, 7, 8)  # m, in_elem, n, in_elem2, m2, n2, out_elem
        if any(tail[i] != loop_mm[i] for i in same) or {
            int(tail[1]),
            int(tail[3]),
        } != {k_padded}:
            return None

    m, k, in_elem, k2, n, in_elem2, m2, n2, out_elem = matmuls[0]
    m, k, n, k2, m2, n2 = int(m), int(k), int(n), int(k2), int(m2), int(n2)
    # Defensive shape consistency: A[MxK] * B[KxN] = C[MxN].
    if k != k2 or m != m2 or n != n2 or in_elem != in_elem2:
        return None
    # A kernel K loop carries the accumulator tensor through an scf.for; the
    # shapes above are then one K step.
    k_loop = bool(re.search(r"scf\.for\b[^\n]*iter_args\([^\n]*tensor<", asm_src_text))
    # A K tail implies a K loop, even when a loop of one step has been folded
    # away.
    k_loop = k_loop or bool(k_tail)
    return {
        "m": m,
        "k": k,
        "n": n,
        "in_elem": in_elem,
        "out_elem": out_elem,
        "k_loop": k_loop,
        "epilogue": epilogue,
        "k_tail": k_tail,
    }


def _matmul_transform_params(info, npu_version):
    """Derive generate_matmul_transform kwargs from a detected matmul.

    Returns a kwargs dict (l1_m, l1_n, l2_k, l1_k, pack_sizes, accum_type,
    contract_input_type, bf16_emulation, k_loop, epilogue, k_tail) or None if
    the shape/dtype cannot be mapped to a valid schedule.
    """
    if info is None:
        return None

    # dtype -> accumulator / contract-input / bf16-emulation rules.
    in_elem, out_elem = info["in_elem"], info["out_elem"]
    if in_elem == "f32":
        accum_type, contract_input_type, bf16_emulation = "f32", "bf16", True
    elif in_elem in ("bf16", "f16"):
        # f16 operands reach the contraction as f16 and are converted to bf16
        # there (f16.emulate_f16).
        accum_type, contract_input_type, bf16_emulation = "f32", None, False
    elif in_elem == "i8":
        # No contract-input cast: the AIEVec lowering recovers signedness from
        # the arith.extsi it peels off the operands, so casting to i16 first
        # only obscures it.
        accum_type, contract_input_type, bf16_emulation = "i32", None, False
    else:
        return None

    # Pack sizes are the hardware MAC shape, so they depend on the element type
    # as well as the target; herd caps depend only on the array. Note
    # pack_sizes is ordered (M, N, K) while a MAC shape is written (M, K, N) --
    # the two coincide only when the shape is cubic, which is why npu2 does not
    # need to distinguish them.
    if npu_version == "npu2":
        # AIE2P has an 8x8x8 MAC for both bf16 and i8.
        pack_m, pack_n, pack_k = 8, 8, _PACK_K
        cap_m, cap_n = 4, 4
    else:  # npu1 (Phoenix / AIE2, 4x2 array)
        # IsValidAIE2MatMulShapeAndType lists exactly one shape per input type
        # on AIE2: bf16 is 4x8 x 8x4 -> 4x4, i8 is 4x8 x 8x8 -> 4x8.
        pack_m, pack_k = 4, _PACK_K
        pack_n = 8 if in_elem == "i8" else 4
        cap_m, cap_n = 4, 2

    m, k, n = info["m"], info["k"], info["n"]
    # Pack requires exact divisibility of each dim by its pack size.
    if m % pack_m or n % pack_n or k % pack_k:
        return None

    def _largest_divisor_leq(x, cap):
        for d in range(min(x, cap), 0, -1):
            if x % d == 0:
                return d
        return 1

    # Distribute the packed M/N outer dims across the core array (herd).
    herd_m = _largest_divisor_leq(m // pack_m, cap_m)
    herd_n = _largest_divisor_leq(n // pack_n, cap_n)
    l1_m = m // herd_m
    l1_n = n // herd_n

    # L2 K tile: largest multiple of pack_k dividing K, capped at 2*pack_k.
    # A small K tile keeps L2 buffering conservative; larger tiles were
    # observed to miscompute padded boundary tiles under the
    # air-split-launch-for-padding path.
    l2k_cap = 2 * pack_k
    l2_k = pack_k
    for v in range(min(k, l2k_cap) - (min(k, l2k_cap) % pack_k), 0, -pack_k):
        if k % v == 0:
            l2_k = v
            break

    # In a kernel K loop each step is one L2 tile, and the tile above is the
    # per-core one inside it.
    l1_k = None
    if info.get("k_loop", False):
        l1_k, l2_k = l2_k, k
    # With a K tail each core step is one K block, so the tail's last, padded
    # block has the L1 shape of a loop step and can share its channel.
    if info.get("k_tail"):
        l1_k = pack_k

    return {
        "l1_m": l1_m,
        "l1_n": l1_n,
        "l2_k": l2_k,
        "l1_k": l1_k,
        "pack_sizes": (pack_m, pack_n, pack_k),
        "accum_type": accum_type,
        "contract_input_type": contract_input_type,
        "bf16_emulation": bf16_emulation,
        "k_loop": info.get("k_loop", False),
        "epilogue": info.get("epilogue", False),
        "k_tail": info.get("k_tail"),
    }


def _get_transform_ir_string(matmul_info=None):
    """
    Get the transform IR string for tiling operations.

    Priority: (1) a user-supplied script via
    ``npu_config.transform_tiling_script`` / ``AIR_TRANSFORM_TILING_SCRIPT``;
    (2) an auto-generated matmul schedule when ``matmul_info`` (kwargs for
    ``generate_matmul_transform``) is provided; (3) the built-in default
    tiling IR string.

    If the script uses `transform.include`, the shared transform library
    (transform_library.mlir) is automatically injected.

    Returns:
        str: The transform IR string to use for tiling
    """
    custom_script_path = npu_config.transform_tiling_script

    if custom_script_path:
        if not os.path.isfile(custom_script_path):
            raise FileNotFoundError(
                f"transform_tiling_script / AIR_TRANSFORM_TILING_SCRIPT is set to "
                f"'{custom_script_path}' but the file was not found "
                f"(cwd: {os.getcwd()}). Use an absolute path or run from the "
                f"directory containing the script."
            )
        with open(custom_script_path, "r") as f:
            logger.debug("Using custom tiling script from: %s", custom_script_path)
            user_script = f.read()
        return _inject_transform_library(user_script)

    # Auto-generated matmul schedule (parameters derived from the IR).
    if matmul_info is not None:
        from .matmul_transform import generate_matmul_transform

        logger.debug("Auto-generating matmul transform with params: %s", matmul_info)
        # The generated schedule opens with a transform.include, so it needs
        # the same library inlining a user script gets. Without it the parse
        # fails on an unresolved symbol.
        script = _inject_transform_library(generate_matmul_transform(**matmul_info))
        try:
            air_proj_path = npu_config.air_project_path
            os.makedirs(air_proj_path, exist_ok=True)
            with open(os.path.join(air_proj_path, "auto_transform.mlir"), "w") as f:
                f.write(script)
        except OSError:
            pass
        return script

    # Default hardcoded transform IR string
    matmul_tiling_size_l1_m = 32
    matmul_tiling_size_l1_n = 32
    matmul_tiling_size_l1_k = 32
    elemwise_tiling_size_l1_m = 32
    elemwise_tiling_size_l1_n = 32

    return f"""
        module attributes {{transform.with_named_sequence}} {{
          transform.named_sequence @__transform_main(%arg1: !transform.any_op {{transform.readonly}}) {{
                %mul = transform.structured.match ops{{["linalg.mul"]}} in %arg1  : (!transform.any_op) -> !transform.any_op
                %mul_1, %loop = transform.air.linalg_tile %mul [{elemwise_tiling_size_l1_m}, {elemwise_tiling_size_l1_n}]
                transform.air.linalg_promote %mul_1 <{{"operands_to_promote"=[2], "memory_space"="L1"}}> : (!transform.any_op) -> !transform.any_op
                transform.air.linalg_promote %mul_1 <{{"operands_to_promote"=[0,1], "memory_space"="L1"}}> : (!transform.any_op) -> !transform.any_op

                %add = transform.structured.match ops{{["linalg.add"]}} in %arg1  : (!transform.any_op) -> !transform.any_op
                %add_1, %add_loop = transform.air.linalg_tile %add [{elemwise_tiling_size_l1_m}, {elemwise_tiling_size_l1_n}]
                transform.air.linalg_promote %add_1 <{{"operands_to_promote"=[2], "memory_space"="L1"}}> : (!transform.any_op) -> !transform.any_op
                transform.air.linalg_promote %add_1 <{{"operands_to_promote"=[0,1], "memory_space"="L1"}}> : (!transform.any_op) -> !transform.any_op

                %matmul = transform.structured.match ops{{["linalg.matmul"]}} in %arg1  : (!transform.any_op) -> !transform.any_op
                %fill = transform.structured.match ops{{["linalg.fill"]}} in %arg1  : (!transform.any_op) -> !transform.any_op
                %matmul_1, %matmul_loop = transform.air.linalg_tile %matmul [{matmul_tiling_size_l1_m}, {matmul_tiling_size_l1_n}]
                %fill_1 = transform.air.fuse_into_containing_op %fill into %matmul_loop : (!transform.any_op, !transform.any_op) -> !transform.any_op
                transform.air.linalg_promote %fill_1 <{{"operands_to_promote"=[1], "memory_space"="L1"}}> : (!transform.any_op) -> !transform.any_op
                transform.air.linalg_promote %matmul_1 <{{"operands_to_promote"=[2], "memory_space"="L1"}}> : (!transform.any_op) -> !transform.any_op
                %matmul_2, %reduction_loop = transform.air.linalg_tile %matmul_1 [0, 0, {matmul_tiling_size_l1_k}]
                transform.air.linalg_promote %matmul_2 <{{"operands_to_promote"=[0,1], "memory_space"="L1"}}> : (!transform.any_op) -> !transform.any_op
            transform.yield
          }}
        }}
        """


#: specialized module text by (module text, specialized values, grid)
_specialized_cache = {}
#: boundary.normalize's result by (specialized module text, grid)
_boundary_cache = {}


def _ttshared_to_air(
    mod, gridX, gridY, gridZ, actual_sizes=None, matmul_info=None, tile_sizes=None
):
    # Get Triton-Shared-MLIR as string
    with tempfile.TemporaryDirectory() as tmpdir:
        dst_path = os.path.join(tmpdir, "airinput.mlir")
        air_opt_path = _get_air_opt_path()
        # MLIR-AIR compilation step 1: mapping grid to air.launch
        pipeline = (
            "builtin.module("
            + ",".join(
                [
                    "air-resolve-tensor-opoperand-conflicts",
                    "air-override-memref-memory-space{scope=func memory-space=1}",
                ]
            )
            + ")"
        )
        air_context = air.ir.Context()
        air_module = Module.parse(mod, context=air_context)
        pm = air.passmanager.PassManager.parse(pipeline, context=air_context)
        pm.run(air_module.operation)
        # MLIR-AIR compilation step 2: tiling the launch body
        transform_ir_string = _get_transform_ir_string(matmul_info=matmul_info)
        transform_ir = Module.parse(transform_ir_string, context=air_context)
        run_transform(transform_ir, air_module)
        # MLIR-AIR compilation step 3: converting to AIR
        wrap_params = f"loop-bounds={gridX},{gridY},{gridZ}"
        if actual_sizes:
            wrap_params += f" actual-sizes={actual_sizes}"
        if tile_sizes:
            wrap_params += f" tile-sizes={tile_sizes}"
        pipeline = (
            "builtin.module("
            + ",".join(
                [
                    f"air-wrap-func-with-parallel{{{wrap_params}}}",
                    "air-par-to-launch{depth=0 has-air-segment=true}",
                    "canonicalize",
                    "cse",
                    "air-copy-to-dma",
                ]
            )
            + ")"
        )
        pm = air.passmanager.PassManager.parse(pipeline, context=air_context)
        pm.run(air_module.operation)
        # The cores have no f16 arithmetic: f16 conversions become integer
        # operations.
        with air_context, Location.unknown():
            f16.emulate_f16(air_module)
        with open(dst_path, "w") as f:
            f.write(str(air_module))
        _dump_ir_if_needed([dst_path])
        return air_module


def _generate_launcher(constants, signature, kernel_name):
    arg_decls = ", ".join(f"{ty_to_cpp(ty)} arg{i}" for i, ty in signature.items())
    args_format = "".join([format_of(extracted_type(ty)) for ty in signature.values()])
    format = "iiiOOOO" + args_format
    args_list = (
        ", " + ", ".join(f"&_arg{i}" for i, ty in signature.items())
        if len(signature) > 0
        else ""
    )

    kernel_arg_decls = ", ".join(
        ty_to_cpp(ty) if ty[0] != "*" else f"int64_t, void*"
        for i, ty in signature.items()
        if ty != "constexpr"
    )
    kernel_arg_decls += ", " if kernel_arg_decls else ""

    kernel_parameters = ", ".join(
        f"static_cast<{ty_to_cpp(ty)}>(arg{i})" if ty[0] != "*" else f"0, &ptr_arg{i}"
        for i, ty in signature.items()
        if ty != "constexpr"
    )
    kernel_parameters += ", " if kernel_parameters else ""

    global autotune_time

    return f"""
#include <assert.h>
#include <fstream>
#include <iostream>
#include <stdbool.h>
#include <Python.h>
#include "ExecutionEngine/CRunnerUtils.h"
#include "ExecutionEngine/CRunnerUtils.cpp"

#include <chrono>
#include <cstdlib>
#include <ctime>
#include <sstream>
#include <string>

#include "xrt/xrt_bo.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_kernel.h"

static char aie_path[1024] = {{0}};
static char insts_path[1024] = {{0}};

static PyObject* py_set_paths(PyObject* self, PyObject* args) {{
    const char* aie;
    const char* insts;

    if (!PyArg_ParseTuple(args, "ss", &aie, &insts)) {{
        return NULL;
    }}

    strncpy(aie_path, aie, sizeof(aie_path) - 1);
    strncpy(insts_path, insts, sizeof(insts_path) - 1);
    aie_path[sizeof(aie_path) - 1] = '\\0';
    insts_path[sizeof(insts_path) - 1] = '\\0';

    Py_RETURN_NONE;
}}

// Call to XRT goes here:
static void _launch(std::string &err, int gridX, int gridY, int gridZ, {', '.join(f"long size{i}" for i, ty in signature.items() if i not in constants and ty[0]=="*")}, {arg_decls}) {{
  if (gridX*gridY*gridZ > 0) {{
    try {{

    // PDI artifacts target an alternative (non-XRT) runtime and cannot be
    // loaded through the XRT xclbin API below. Fail early with a clear
    // message pointing the user to their target runtime.
    {{
        std::string _aie_path(aie_path);
        if (_aie_path.size() >= 4 &&
            _aie_path.compare(_aie_path.size() - 4, 4, ".pdi") == 0)
            throw std::runtime_error(
                std::string("PDI artifact '") + aie_path +
                "' targets an alternative (non-XRT) runtime and cannot be "
                "launched via XRT. Pass the .pdi and its .insts.bin sidecar to "
                "your target runtime directly.");
    }}

    // Load instruction binary (inlined, replaces test_utils dependency)
    std::vector<uint32_t> instr_v;
    {{
        std::ifstream instr_file(insts_path, std::ios::binary);
        if (!instr_file.is_open())
            throw std::runtime_error(std::string("Failed to open instr file: ") + insts_path);
        instr_file.seekg(0, std::ios::end);
        std::streamsize fsize = instr_file.tellg();
        instr_file.seekg(0, std::ios::beg);
        if (fsize % 4 != 0)
            throw std::runtime_error("Instruction file size is not a multiple of 4 bytes");
        instr_v.resize(fsize / 4);
        if (!instr_file.read(reinterpret_cast<char*>(instr_v.data()), fsize))
            throw std::runtime_error("Failed to read instruction file");
    }}

    int verbosity = {1 if npu_config.debug else 0};
    if (verbosity >= 1)
        std::cout << "Sequence instr count: " << instr_v.size() << std::endl;

    // Start the XRT test code
    // Get a device handle
    unsigned int device_index = 0;
    auto device = xrt::device(device_index);

    // Load the xclbin
    if (verbosity >= 1)
        std::cout << "Loading xclbin." << std::endl;
    auto xclbin = xrt::xclbin(std::string(aie_path));

    if (verbosity >= 1)
        std::cout << "Kernel opcode: " << "MLIR_AIE" << std::endl;
    std::string Node = "MLIR_AIE";

    // Get the kernel from the xclbin
    auto xkernels = xclbin.get_kernels();
    auto xkernel = *std::find_if(xkernels.begin(), xkernels.end(),
                                    [Node, verbosity](xrt::xclbin::kernel &k) {{
                                    auto name = k.get_name();
                                    if (verbosity >= 1) std::cout << "Name: " << name << std::endl;
                                    return name.rfind(Node, 0) == 0;
                                    }});
    auto kernelName = xkernel.get_name();

    if (verbosity >= 1)
        std::cout << "Registering xclbin." << std::endl;

    device.register_xclbin(xclbin);

    // get a hardware context
    if (verbosity >= 1)
        std::cout << "Getting hardware context." << std::endl;
    xrt::hw_context context(device, xclbin.get_uuid());

    // get a kernel handle
    if (verbosity >= 1)
        std::cout << "Getting handle to kernel:" << kernelName << std::endl;
    auto kernel = xrt::kernel(context, kernelName);

    // get instruction sequence
    auto bo_instr = xrt::bo(device, instr_v.size() * sizeof(int),
                            XCL_BO_FLAGS_CACHEABLE, kernel.group_id(1));

    {' '.join(f'auto bo_{i} = xrt::bo(device, size{i}, XRT_BO_FLAGS_HOST_ONLY, kernel.group_id({i+3}));' for i, ty in signature.items() if i not in constants and ty[0] == "*")}

    if (verbosity >= 1)
        std::cout << "Writing data into buffer objects." << std::endl;
    {' '.join(f'void *buf{i} = bo_{i}.map<void *>(); memcpy(buf{i}, arg{i}, size{i});' for i, ty in signature.items() if i not in constants and ty[0] == "*")}

    void *bufInstr = bo_instr.map<void *>();
    memcpy(bufInstr, instr_v.data(), instr_v.size() * sizeof(int));

    bo_instr.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    {' '.join(f'bo_{i}.sync(XCL_BO_SYNC_BO_TO_DEVICE);' for i, ty in signature.items() if i not in constants and ty[0] == "*")}

    if (verbosity >= 1)
        std::cout << "Running Kernel." << std::endl;
    unsigned int opcode = 3;
    {'auto start = std::chrono::high_resolution_clock::now();' if autotune_time else ''}
    auto run = kernel(opcode, bo_instr, instr_v.size(), {','.join(f'bo_{i}' for i, ty in signature.items() if i not in constants and ty[0] == "*")});
    // Throws unless the command reaches ERT_CMD_STATE_COMPLETED; an aborted run
    // must not fall through to the readback below and return zeros as a result.
    run.wait2();
    {'auto stop = std::chrono::high_resolution_clock::now(); float npu_time = std::chrono::duration_cast<std::chrono::microseconds>(stop - start).count();' if autotune_time else ''}

    {'std::ofstream file("data.txt"); file << npu_time << std::endl; file.close();' if autotune_time else ''}

    if (verbosity >= 1)
        std::cout << "Copying results." << std::endl;
    // TODO: Assuming the last tensor is the only output tensor.
    bo_{next((i for i, ty in reversed(signature.items()) if i not in constants and ty[0] == "*"), None)}.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    memcpy(arg{next((i for i, ty in reversed(signature.items()) if i not in constants and ty[0] == "*"), None)}, buf{next((i for i, ty in reversed(signature.items()) if i not in constants and ty[0] == "*"), None)}, size{next((i for i, ty in reversed(signature.items()) if i not in constants and ty[0] == "*"), None)});

    if (verbosity >= 1)
        std::cout << "Launch finished." << std::endl;

    }} catch (const std::exception& e) {{
        err = std::string("XRT runtime error: ") + e.what();
    }}
  }}
}}

#include "npu_dispatch_common.h"

static PyObject* launch(PyObject* self, PyObject* args) {{
  int gridX, gridY, gridZ;
  PyObject *launch_enter_hook = NULL;
  PyObject *launch_exit_hook = NULL;
  PyObject *kernel_metadata = NULL;
  PyObject *launch_metadata = NULL;
  {' '.join([f"{extracted_type(ty)} _arg{i}; " for i, ty in signature.items()])}
  if(!PyArg_ParseTuple(args, \"{format}\", &gridX, &gridY, &gridZ,
                                           &kernel_metadata, &launch_metadata,
                                           &launch_enter_hook, &launch_exit_hook {args_list})) {{
    return NULL;
  }}

  // extract launch metadata
  if (launch_enter_hook != Py_None){{
    PyObject* args = Py_BuildValue("(O)", launch_metadata);
    PyObject* ret = PyObject_CallObject(launch_enter_hook, args);
    Py_DECREF(args);
    if (!ret)
      return NULL;
  }}

  // raise exception asap
  {"; ".join([f"DevicePtrInfo ptr_info{i} = getPointer(_arg{i}, {i}); if (!ptr_info{i}.valid) return NULL;" if ty[0] == "*" else "" for i, ty in signature.items()])};
  {"; ".join([f"long nelem{i} = getNumElements(_arg{i}); long ebytes{i} = getElementSizeInBytes(_arg{i}); if (nelem{i} == -1 || ebytes{i} == -1) return NULL; long tensor_volume{i} = nelem{i} * ebytes{i};" if ty[0] == "*" else "" for i, ty in signature.items()])};
  // The device work runs without the GIL, as a GPU wait does, so other
  // Python threads keep running while the NPU executes.
  std::string launch_err;
  Py_BEGIN_ALLOW_THREADS
  _launch(launch_err, gridX, gridY, gridZ, {', '.join(f"tensor_volume{i}" for i, ty in signature.items() if i not in constants and ty[0]=="*")}, {', '.join(f"ptr_info{i}.dev_ptr" if ty[0]=="*" else f"_arg{i}"for i, ty in signature.items())});
  Py_END_ALLOW_THREADS
  if (!launch_err.empty()) {{
    PyErr_SetString(PyExc_RuntimeError, launch_err.c_str());
    return NULL;
  }}

  if (PyErr_Occurred()) {{
    return NULL;
  }}
  if(launch_exit_hook != Py_None){{
    PyObject* args = Py_BuildValue("(O)", launch_metadata);
    PyObject* ret = PyObject_CallObject(launch_exit_hook, args);
    Py_DECREF(args);
    if (!ret)
      return NULL;
  }}

  // return None
  Py_INCREF(Py_None);
  return Py_None;
}}

static PyMethodDef ModuleMethods[] = {{
  {{"launch", launch, METH_VARARGS, "Entry point for all kernels with this signature"}},
  {{"set_paths", py_set_paths, METH_VARARGS, "Set paths to aie.bin and insts.bin"}},
  {{NULL, NULL, 0, NULL}} // sentinel
}};

static struct PyModuleDef ModuleDef = {{
  PyModuleDef_HEAD_INIT,
  \"__npu_dispatch\",
  NULL, //documentation
  -1, //size
  ModuleMethods
}};

PyMODINIT_FUNC PyInit___npu_dispatch(void) {{
  PyObject *m = PyModule_Create(&ModuleDef);
  if(m == NULL) {{
    return NULL;
  }}
  PyModule_AddFunctions(m, ModuleMethods);
  return m;
}}
"""


def _common_header_hash():
    """Hash of the header every generated launcher includes, for the cache key."""
    path = Path(__file__).resolve().parent / "include" / "npu_dispatch_common.h"
    try:
        return hashlib.md5(path.read_bytes()).hexdigest()
    except OSError:
        return "missing"


def _generate_elf_launcher(constants, signature, kernel_name, write_only=()):
    """Generate C++ launcher code using XRT ELF APIs (for NPU2/AIE2P only).

    ``write_only`` are positional indices of pointer arguments that are not
    staged host-to-device (``npu_config.skip_write_only_upload``).
    """
    arg_decls = ", ".join(f"{ty_to_cpp(ty)} arg{i}" for i, ty in signature.items())
    args_format = "".join([format_of(extracted_type(ty)) for ty in signature.values()])
    format = "iiiOOOO" + args_format
    args_list = (
        ", " + ", ".join(f"&_arg{i}" for i, ty in signature.items())
        if len(signature) > 0
        else ""
    )

    global autotune_time

    # Collect pointer (tensor) args excluding constants
    ptr_args = [
        (i, ty) for i, ty in signature.items() if i not in constants and ty[0] == "*"
    ]
    last_ptr_idx = next(
        (
            i
            for i, ty in reversed(signature.items())
            if i not in constants and ty[0] == "*"
        ),
        None,
    )

    # Build set_arg lines for kernel invocation
    set_arg_lines = "\n    ".join(
        f"run.set_arg({idx}, b.bo_{i});" for idx, (i, ty) in enumerate(ptr_args)
    )

    return f"""
#include <assert.h>
#include <fstream>
#include <iostream>
#include <stdbool.h>
#include <Python.h>
#include "ExecutionEngine/CRunnerUtils.h"
#include "ExecutionEngine/CRunnerUtils.cpp"

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <condition_variable>
#include <ctime>
#include <mutex>
#include <stdexcept>
#include <string>

#include "npu_dispatch_common.h"

#include "xrt/xrt_bo.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_kernel.h"
#include <xrt/experimental/xrt_elf.h>
#include <xrt/experimental/xrt_ext.h>

static char elf_path[1024] = {{0}};
static char elf_kernel_name[256] = {{0}};

// This module's XRT session, held across launches. A hw_context is the
// expensive part to build (~35 ms) and also a rationed one: the driver caps
// how many can exist at once -- 32 on a Strix, fewer where the device is
// shared -- and exceeding it fails the next CREATE_HWCTX with EINVAL, in
// whichever process asks last. Since every kernel signature is its own
// module with its own copy of this, nothing here can see how many are
// already alive. So the ownership is inverted: the module builds a session
// when it needs one and releases it when asked, and driver.py, which is the
// only place that can see all the modules, decides who holds one.
//
// One object rather than separate statics, because the member order is the
// teardown order: members are destroyed in reverse of declaration, giving
// buffers, kernel, context, ELF, device. XRT faults if a handle outlives what
// it was built from, and separate statics would not guarantee that -- a
// function-local static device would be constructed last and so destroyed
// first, before the context that depends on it.
//
// The ELF is held for the same reason. A hw_context does keep the ELF alive
// on its own (hw_context_impl stores a copy in its m_elf_map, and xrt::elf is
// a shared_ptr-backed handle), so this is about destruction order, not
// lifetime.
//
// Buffers come in slots so that the staging of one launch can overlap the
// device run of another. Slots are allocated lazily.
struct Slot {{
    {' '.join(f'xrt::bo bo_{i}; long cap{i} = -1;' for i, ty in ptr_args)}
    bool busy = false;
    // Handed to a launch by use_slot(); owner is the thread that may give it back.
    bool handed = false;
    std::thread::id owner;
}};

static constexpr int kSlots = 4;

struct Session {{
    xrt::device device;
    xrt::elf elf;
    xrt::hw_context context;
    xrt::kernel kernel;
    Slot slots[kSlots];
    bool ready = false;
}};

// Built on first use, not at load time: importing a module is not a reason to
// touch the device.
static Session& session() {{
    static Session s;
    return s;
}}

// Launches run without the GIL, so two threads can reach the same session.
// Guards building the session and handing out slots.
static std::mutex& session_mutex() {{
    static std::mutex m;
    return m;
}}

// Signalled when a slot is returned.
static std::condition_variable& slot_cv() {{
    static std::condition_variable cv;
    return cv;
}}

// One run on the device at a time, held through the output sync.
static std::mutex& run_mutex() {{
    static std::mutex m;
    return m;
}}

static bool any_slot_busy(Session& s) {{
    for (auto& c : s.slots) if (c.busy) return true;
    return false;
}}

// reserve() takes a slot, slot_buffer() exposes one of its device buffers,
// and use_slot() hands the slot to the next launch from the calling thread.
// A launch skips the copy for an argument that already points at its slot.
static int& pending_slot() {{
    static thread_local int slot = -1;
    return slot;
}}

// Under session_mutex: the calling thread hands `slot` to its next launch.
static void hand_over_slot(int slot) {{
    Slot& b = session().slots[slot];
    b.handed = true;
    b.owner = std::this_thread::get_id();
}}

static PyObject* py_reserve(PyObject* self, PyObject* args) {{
    Session& s = session();
    int idx = -1;
    Py_BEGIN_ALLOW_THREADS
    {{
        std::unique_lock<std::mutex> lock(session_mutex());
        if (s.ready) {{
            slot_cv().wait(lock, [&] {{
                for (auto& c : s.slots) if (!c.busy) return true;
                return false;
            }});
            for (int i = 0; i < kSlots; i++)
                if (!s.slots[i].busy) {{ idx = i; break; }}
            s.slots[idx].busy = true;
            s.slots[idx].handed = false;
            s.slots[idx].owner = std::this_thread::get_id();
        }}
    }}
    Py_END_ALLOW_THREADS
    if (idx < 0) {{
        PyErr_SetString(PyExc_RuntimeError, "reserve: the session has not launched yet");
        return NULL;
    }}
    return PyLong_FromLong(idx);
}}

// The buffer is valid until a larger request for the same argument regrows it.
static PyObject* py_slot_buffer(PyObject* self, PyObject* args) {{
    int slot, pos;
    long nbytes;
    if (!PyArg_ParseTuple(args, "iil", &slot, &pos, &nbytes)) return NULL;
    if (slot < 0 || slot >= kSlots) {{
        PyErr_SetString(PyExc_ValueError, "slot_buffer: no such slot");
        return NULL;
    }}
    Session& s = session();
    std::lock_guard<std::mutex> lock(session_mutex());
    Slot& b = s.slots[slot];
    // Only a reserved slot not yet handed to a launch: regrowing a buffer a
    // launch is using would free it under that launch.
    if (!b.busy || b.handed) {{
        PyErr_SetString(PyExc_ValueError, "slot_buffer: the slot is not reserved, or is handed to a launch");
        return NULL;
    }}
    try {{
        switch (pos) {{
        {' '.join(f'case {n}: if (b.cap{i} < nbytes) {{{{ b.bo_{i} = xrt::ext::bo{{s.device, (size_t)nbytes}}; b.cap{i} = nbytes; }}}} return PyMemoryView_FromMemory((char*)b.bo_{i}.map<void *>(), nbytes, PyBUF_WRITE);' for n, (i, ty) in enumerate(ptr_args))}
        }}
    }} catch (const std::exception& e) {{
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return NULL;
    }}
    PyErr_SetString(PyExc_ValueError, "slot_buffer: no such pointer argument");
    return NULL;
}}

static PyObject* py_use_slot(PyObject* self, PyObject* args) {{
    int slot;
    if (!PyArg_ParseTuple(args, "i", &slot)) return NULL;
    if (slot < 0 || slot >= kSlots) {{
        PyErr_SetString(PyExc_ValueError, "use_slot: no such slot");
        return NULL;
    }}
    {{
        std::lock_guard<std::mutex> lock(session_mutex());
        Slot& b = session().slots[slot];
        // Two launches on one slot would share its buffers.
        if (!b.busy || b.handed) {{
            PyErr_SetString(PyExc_ValueError, "use_slot: the slot is not reserved, or is already handed to a launch");
            return NULL;
        }}
        hand_over_slot(slot);
    }}
    pending_slot() = slot;
    Py_RETURN_NONE;
}}

// Give back a slot this thread reserved, or handed to a launch that has not
// taken it. A slot a launch has taken is returned by that launch; then, and
// for a slot another thread now holds, this does nothing.
static PyObject* py_release_slot(PyObject* self, PyObject* args) {{
    int slot;
    if (!PyArg_ParseTuple(args, "i", &slot)) return NULL;
    if (slot < 0 || slot >= kSlots) Py_RETURN_NONE;
    bool freed = false;
    {{
        std::lock_guard<std::mutex> lock(session_mutex());
        Slot& b = session().slots[slot];
        bool untaken = !b.handed || pending_slot() == slot;
        if (b.busy && b.owner == std::this_thread::get_id() && untaken) {{
            if (pending_slot() == slot) pending_slot() = -1;
            b.busy = false;
            b.handed = false;
            freed = true;
        }}
    }}
    if (freed) slot_cv().notify_all();
    Py_RETURN_NONE;
}}

// Give the session back. The device is kept: opening it costs ~11 ms and it is
// not rationed, so there is nothing to gain by releasing it. Everything built
// from it goes, innermost first, and the next launch rebuilds what it needs.
//
// Returns False, releasing nothing, while a slot is busy: reserved for a
// launch or in one. Waiting instead could never end when the slot's holder is
// the calling thread, or a thread that needs the GIL this call holds.
static PyObject* py_release_session(PyObject* self, PyObject* args) {{
    Session& s = session();
    std::unique_lock<std::mutex> lock(session_mutex());
    if (any_slot_busy(s)) Py_RETURN_FALSE;
    for (auto& b : s.slots) {{
        {' '.join(f'b.bo_{i} = xrt::bo(); b.cap{i} = -1;' for i, ty in ptr_args)}
    }}
    s.kernel = xrt::kernel();
    s.context = xrt::hw_context();
    s.elf = xrt::elf();
    s.ready = false;
    Py_RETURN_TRUE;
}}

static PyObject* py_set_paths(PyObject* self, PyObject* args) {{
    const char* elf;
    const char* kname;

    if (!PyArg_ParseTuple(args, "ss", &elf, &kname)) {{
        return NULL;
    }}

    std::lock_guard<std::mutex> lock(session_mutex());
    strncpy(elf_path, elf, sizeof(elf_path) - 1);
    elf_path[sizeof(elf_path) - 1] = '\\0';
    strncpy(elf_kernel_name, kname, sizeof(elf_kernel_name) - 1);
    elf_kernel_name[sizeof(elf_kernel_name) - 1] = '\\0';

    Py_RETURN_NONE;
}}

// ELF-based XRT launch:
static void _launch(std::string &err, int gridX, int gridY, int gridZ, {', '.join(f"long size{i}" for i, ty in ptr_args)}, {arg_decls}) {{
  Session& s = session();
  // Returns the slot on every way out, including a throw.
  struct SlotReturn {{
      Slot* slot = nullptr;
      ~SlotReturn() {{
          if (!slot) return;
          {{
              std::lock_guard<std::mutex> lock(session_mutex());
              slot->busy = false;
              slot->handed = false;
          }}
          slot_cv().notify_all();
      }}
  }} held;
  // Take the slot this thread handed over first, so that a launch that fails
  // before reaching the device, or has nothing to run, still gives it back.
  if (pending_slot() >= 0) {{
      held.slot = &s.slots[pending_slot()];
      pending_slot() = -1;
  }}
  if (gridX*gridY*gridZ > 0) {{
    try {{

    int verbosity = {1 if npu_config.debug else 0};
    std::unique_lock<std::mutex> lock(session_mutex());

    // Build the session if this module does not currently hold one. What each
    // step costs, measured on Strix: device 11 ms, ELF 0.1 ms, hw_context
    // 35 ms, kernel 0.04 ms, a 4 MB buffer 1 ms. None of it depends on the
    // arguments, so none of it belongs in a dispatch.
    if (!s.ready) {{
        if (!s.device) {{
            unsigned int device_index = 0;
            if (verbosity >= 1)
                std::cout << "Opening device " << device_index << "..." << std::endl;
            s.device = xrt::device(device_index);
        }}

        if (verbosity >= 1)
            std::cout << "Loading ELF: " << elf_path << std::endl;
        s.elf = xrt::elf{{elf_path}};

        if (verbosity >= 1)
            std::cout << "Creating hw_context..." << std::endl;
        s.context = xrt::hw_context(s.device, s.elf);

        // Kernel name from ELF config (e.g., "main:vecadd")
        std::string kernelName = elf_kernel_name;
        if (verbosity >= 1)
            std::cout << "Kernel name: " << kernelName << std::endl;
        s.kernel = xrt::ext::kernel(s.context, kernelName);
        s.ready = true;
    }}

    // Without a handed-over slot, wait for a free one.
    if (!held.slot) {{
        slot_cv().wait(lock, [&] {{
            for (auto& c : s.slots) if (!c.busy) return true;
            return false;
        }});
        for (auto& c : s.slots) if (!c.busy) {{ held.slot = &c; break; }}
    }}
    Slot& b = *held.slot;
    b.busy = true;

    // Grow-only buffers. Equal sizes are the expected case; a larger request
    // reallocates rather than silently overflowing -- except for an argument
    // staged in the buffer itself (slot_buffer), whose data regrowing would free.
    {' '.join(f'if (b.cap{i} < size{i}) {{{{ if (b.cap{i} >= 0 && (const void*)arg{i} == b.bo_{i}.map<void *>()) throw std::runtime_error("argument {i} was staged in a slot buffer smaller than it"); b.bo_{i} = xrt::ext::bo{{s.device, (size_t)size{i}}}; b.cap{i} = size{i}; }}}}' for i, ty in ptr_args)}
    lock.unlock();

    if (verbosity >= 1)
        std::cout << "Writing data into buffer objects." << std::endl;
    {' '.join(f'void *buf{i} = b.bo_{i}.map<void *>();' + ('' if i in write_only else f' if (buf{i} != arg{i}) tritonNpuStagingCopy(buf{i}, arg{i}, size{i});') for i, ty in ptr_args)}

    {' '.join(f'b.bo_{i}.sync(XCL_BO_SYNC_BO_TO_DEVICE);' for i, ty in ptr_args if i not in write_only)}
    std::unique_lock<std::mutex> run_lock(run_mutex());

    if (verbosity >= 1)
        std::cout << "Running Kernel." << std::endl;
    {'auto start = std::chrono::high_resolution_clock::now();' if autotune_time else ''}
    auto run = xrt::run(s.kernel);
    {set_arg_lines}
    run.start();
    run.wait2();
    {'auto stop = std::chrono::high_resolution_clock::now(); float npu_time = std::chrono::duration_cast<std::chrono::microseconds>(stop - start).count();' if autotune_time else ''}

    {'std::ofstream file("data.txt"); file << npu_time << std::endl; file.close();' if autotune_time else ''}

    if (verbosity >= 1)
        std::cout << "Copying results." << std::endl;
    // TODO: Assuming the last tensor is the only output tensor.
    b.bo_{last_ptr_idx}.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    run_lock.unlock();
    if (buf{last_ptr_idx} != arg{last_ptr_idx}) tritonNpuStagingCopy(arg{last_ptr_idx}, buf{last_ptr_idx}, size{last_ptr_idx});

    if (verbosity >= 1)
        std::cout << "Launch finished." << std::endl;

    }} catch (const std::exception& e) {{
        err = std::string("XRT runtime error: ") + e.what();
    }}
  }}
}}

#include "npu_dispatch_common.h"

static PyObject* launch(PyObject* self, PyObject* args) {{
  int gridX, gridY, gridZ;
  PyObject *launch_enter_hook = NULL;
  PyObject *launch_exit_hook = NULL;
  PyObject *kernel_metadata = NULL;
  PyObject *launch_metadata = NULL;
  {' '.join([f"{extracted_type(ty)} _arg{i}; " for i, ty in signature.items()])}
  if(!PyArg_ParseTuple(args, \"{format}\", &gridX, &gridY, &gridZ,
                                           &kernel_metadata, &launch_metadata,
                                           &launch_enter_hook, &launch_exit_hook {args_list})) {{
    return NULL;
  }}

  // extract launch metadata
  if (launch_enter_hook != Py_None){{
    PyObject* args = Py_BuildValue("(O)", launch_metadata);
    PyObject* ret = PyObject_CallObject(launch_enter_hook, args);
    Py_DECREF(args);
    if (!ret)
      return NULL;
  }}

  // raise exception asap
  {"; ".join([f"DevicePtrInfo ptr_info{i} = getPointer(_arg{i}, {i}); if (!ptr_info{i}.valid) return NULL;" if ty[0] == "*" else "" for i, ty in signature.items()])};
  {"; ".join([f"long nelem{i} = getNumElements(_arg{i}); long ebytes{i} = getElementSizeInBytes(_arg{i}); if (nelem{i} == -1 || ebytes{i} == -1) return NULL; long tensor_volume{i} = nelem{i} * ebytes{i};" if ty[0] == "*" else "" for i, ty in signature.items()])};
  // The device work runs without the GIL, as a GPU wait does, so other
  // Python threads keep running while the NPU executes.
  std::string launch_err;
  Py_BEGIN_ALLOW_THREADS
  _launch(launch_err, gridX, gridY, gridZ, {', '.join(f"tensor_volume{i}" for i, ty in signature.items() if i not in constants and ty[0]=="*")}, {', '.join(f"ptr_info{i}.dev_ptr" if ty[0]=="*" else f"_arg{i}"for i, ty in signature.items())});
  Py_END_ALLOW_THREADS
  if (!launch_err.empty()) {{
    PyErr_SetString(PyExc_RuntimeError, launch_err.c_str());
    return NULL;
  }}

  if (PyErr_Occurred()) {{
    return NULL;
  }}
  if(launch_exit_hook != Py_None){{
    PyObject* args = Py_BuildValue("(O)", launch_metadata);
    PyObject* ret = PyObject_CallObject(launch_exit_hook, args);
    Py_DECREF(args);
    if (!ret)
      return NULL;
  }}

  // return None
  Py_INCREF(Py_None);
  return Py_None;
}}

static PyMethodDef ModuleMethods[] = {{
  {{"launch", launch, METH_VARARGS, "Entry point for all kernels with this signature"}},
  {{"set_paths", py_set_paths, METH_VARARGS, "Set path to ELF binary and kernel name"}},
  {{"release_session", py_release_session, METH_NOARGS, "Release this module's hw_context, kernel and buffers; False, releasing nothing, while a slot is busy"}},
  {{"reserve", py_reserve, METH_NOARGS, "Reserve a buffer slot for a later launch; returns its index"}},
  {{"slot_buffer", py_slot_buffer, METH_VARARGS, "(slot, pointer argument position, nbytes) -> writable view of that slot's device buffer"}},
  {{"use_slot", py_use_slot, METH_VARARGS, "Give a reserved slot to the next launch from this thread"}},
  {{"release_slot", py_release_slot, METH_VARARGS, "Give back a reserved slot that no launch has taken"}},
  {{NULL, NULL, 0, NULL}} // sentinel
}};

static struct PyModuleDef ModuleDef = {{
  PyModuleDef_HEAD_INIT,
  \"__npu_dispatch\",
  NULL, //documentation
  -1, //size
  ModuleMethods
}};

PyMODINIT_FUNC PyInit___npu_dispatch(void) {{
  PyObject *m = PyModule_Create(&ModuleDef);
  if(m == NULL) {{
    return NULL;
  }}
  PyModule_AddFunctions(m, ModuleMethods);
  return m;
}}
"""


def _aircc_compile(
    air_mlir_path,
    output_format,
    npu_version,
    air_proj_path,
    bf16_emulation=None,
    stack_size=2048,
    extra_args=None,
    runtime_loop_tiling_sizes=(4, 4),
):
    """Run aircc on an AIR-dialect MLIR file to produce an NPU binary.

    Resolves the aircc binary + peano flag, builds the command for the requested
    ``output_format`` ("elf", "xclbin", or "pdi"), runs it, and returns the
    produced artifact paths. For "elf" also extracts the dispatch kernel name
    from ``full_elf_config.json``.

    Args:
        air_mlir_path: path to the AIR-dialect .mlir to compile.
        output_format: "elf", "xclbin", or "pdi".
        npu_version: target device string ("npu1"/"npu2") for ``--device``.
        air_proj_path: directory aircc writes artifacts into.
        stack_size: AIE core stack size in bytes.
        extra_args: further aircc flags, appended verbatim.
        runtime_loop_tiling_sizes: shim-DMA BD tiling factors. Defaults to
            (4, 4) for the compiler path; pass () to leave aircc's own default
            in place, which is what an externally-authored module wants.

    Returns:
        elf:           {"elf_path": str, "elf_kernel_name": str}
        xclbin / pdi:  {"bin_path": str, "insts_path": str}

    Raises:
        subprocess.CalledProcessError: if aircc exits non-zero.
    """
    if bf16_emulation is None:
        bf16_emulation = npu_config.bf16_emulation
    aircc_binary_name = "aircc.exe" if IS_WINDOWS else "aircc"
    aircc_bin = _find_mlir_air_binary(aircc_binary_name)

    # Resolve the peano (llvm-aie) install root and pass it explicitly to
    # aircc. Without --peano, aiecc falls back to whichever opt/llc is on PATH
    # (e.g. a system /usr/bin/opt) which lacks the aie2p/aie2 target and fails
    # with "unrecognized architecture 'aie2p'".
    peano_root = find_peano_root()
    peano_flag = f"--peano={peano_root}" if peano_root else "--peano="

    # On Windows, add mlir_aie/bin to PATH so aircc can find aiecc.exe
    if IS_WINDOWS:
        # Ensure aiecc is findable
        try:
            import mlir_aie

            mlir_aie_bin = str(Path(mlir_aie.__path__[0]) / "bin")
        except ImportError:
            mlir_aie_bin = str(
                Path(aircc.__file__).resolve().parent.parent.parent / "mlir_aie" / "bin"
            )

        if os.path.isdir(mlir_aie_bin) and mlir_aie_bin not in os.environ.get(
            "PATH", ""
        ):
            os.environ["PATH"] = mlir_aie_bin + os.pathsep + os.environ.get("PATH", "")

        # Same idea for the XRT SDK: aiecc shells out to aiebu-asm (and
        # xclbinutil on the xclbin path) by bare name, and those ship in the
        # XRT Windows SDK rather than with mlir-aie, so without help the ELF
        # build dies with
        #     aiecc: ShellCommand: tool 'aiebu-asm' not found in search paths
        # We already know where the SDK is, so putting it on PATH here is
        # strictly better than asking every user to do it by hand. Failure to
        # locate an SDK is not fatal here -- aircc may not need it, and the
        # launcher reports a far clearer error if it does.
        try:
            xrt_dir = _get_xrt_path()
        except RuntimeError:
            xrt_dir = None
        if xrt_dir:
            # xclbinutil.exe / aiebu-asm.exe sit at the SDK root; keep bin/ too
            # for layouts that use it.
            for tool_dir in (xrt_dir, os.path.join(xrt_dir, "bin")):
                if os.path.isdir(tool_dir) and tool_dir not in os.environ.get(
                    "PATH", ""
                ):
                    os.environ["PATH"] = (
                        tool_dir + os.pathsep + os.environ.get("PATH", "")
                    )

    if output_format == "elf":
        elf_path = os.path.join(air_proj_path, "aie.elf")
        aircc_cmd = [
            aircc_bin,
            "--device",
            npu_version,
            "--no-xchesscc",
            "--no-xbridge",
            "--output-format",
            "elf",
            "--elf-name",
            elf_path,
            peano_flag,
            air_mlir_path,
        ]
    elif output_format == "pdi":
        # PDI output for alternative (non-XRT) runtimes: aircc emits a raw
        # aie.pdi (CDO->PDI via bootgen) plus the insts.bin sidecar. Uses
        # --pdi-name instead of -o. Requires mlir-air PR #1729.
        pdi_path = os.path.join(air_proj_path, "aie.pdi")
        insts_path = os.path.join(air_proj_path, "insts.bin")
        aircc_cmd = [
            aircc_bin,
            "--device",
            npu_version,
            "--no-xchesscc",
            "--no-xbridge",
            "--output-format",
            "pdi",
            "-i",
            insts_path,
            "--pdi-name",
            pdi_path,
            peano_flag,
            air_mlir_path,
        ]
    else:
        xclbin_path = os.path.join(air_proj_path, "aie.xclbin")
        insts_path = os.path.join(air_proj_path, "insts.bin")
        aircc_cmd = [
            aircc_bin,
            "--device",
            npu_version,
            "--no-xchesscc",
            "--no-xbridge",
            "--output-format",
            "xclbin",
            "-i",
            insts_path,
            "-o",
            xclbin_path,
            peano_flag,
            air_mlir_path,
        ]
    # Enable bf16 emulation: hardware truncates f32 -> bf16 before
    # multiply, with f32 accumulation.
    if bf16_emulation:
        aircc_cmd.insert(-1, "--bf16-emulation")
    # Explicitly set runtime loop tiling sizes to [4,4] (aircc
    # default changed from [4,4] to [] in mlir-air #1470). This restores the
    # behaviour the compiler path's kernels were tuned against; a module
    # authored elsewhere was tuned against aircc's *current* default, so it
    # passes an empty tuple to leave the flag off. See the note on
    # FusedDecodeOp.runtime_loop_tiling_sizes.
    for size in runtime_loop_tiling_sizes or ():
        aircc_cmd.insert(-1, f"--air-runtime-loop-tiling-sizes={size}")
    # Increase core stack size to accommodate deeper call chains in
    # register-intensive kernels. Externally-authored AIR modules may need
    # more than the compiler path's default (the fused decode wants 10240).
    aircc_cmd.insert(-1, "--stack-size")
    aircc_cmd.insert(-1, str(stack_size))
    # Options an externally-built module requires that the compiler path never
    # emits -- e.g. --use-lock-race-condition-fix-v2, without which the fused
    # decode's shared-L2 fan-in deadlocks on a counting lock.
    for arg in extra_args or ():
        aircc_cmd.insert(-1, arg)
    _run_compile(aircc_cmd)

    if output_format == "elf":
        # Extract kernel name from ELF config.json. aircc writes
        # full_elf_config.json into its hardcoded default working dir
        # (<cwd>/air_project), NOT necessarily air_proj_path -- so check
        # air_proj_path first, then fall back to the cwd default.
        config_json_path = os.path.join(air_proj_path, "full_elf_config.json")
        if not os.path.isfile(config_json_path):
            fallback = os.path.join("air_project", "full_elf_config.json")
            if os.path.isfile(fallback):
                config_json_path = fallback
        elf_kernel_name = _extract_elf_kernel_name(config_json_path)
        return {"elf_path": elf_path, "elf_kernel_name": elf_kernel_name}
    bin_path = pdi_path if output_format == "pdi" else xclbin_path
    return {"bin_path": bin_path, "insts_path": insts_path}


# Global cache: maps input hash -> (loaded .pyd module, launch function)
# Persists across all NPULauncher instances for the process lifetime.
# Bypasses the expensive MLIR pipeline on repeated dispatches of the same kernel.
_global_module_cache = {}

# Launcher modules by .so path. Every launcher is a single-phase extension
# module named __npu_dispatch, and two kernels can share one cached .so (the
# same kernel defined in two files). Importing a single-phase extension a second
# time re-initializes the module CPython has under that name -- the launcher
# loaded last, which then dispatches this .so's kernel: a wrong kernel, or a
# "function takes exactly N arguments" error. So each .so is imported once.
_loaded_launchers = {}


def _load_launcher(name, path):
    """The launcher module in ``path``, imported on first use only."""
    key = os.path.realpath(path)
    mod = _loaded_launchers.get(key)
    if mod is None:
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None:
            raise RuntimeError(f"Cannot find {name} module in {path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _loaded_launchers[key] = mod
    return mod


# Last dispatched module — set after each dispatch so callers can capture it
# for direct fast-path calls (bypassing Triton JIT entirely).
_last_dispatched_module = None

# Modules currently holding an XRT session, least recently used first.
#
# The ELF launcher keeps its hw_context across launches because building one
# costs ~35 ms. They are rationed, though -- 32 at once on a Strix, fewer when
# the device is shared -- and each module is a separate .so that cannot see the
# others, so the bookkeeping has to live here, the one place that sees them
# all. A kernel swept over many shapes is many modules: examples/matmul_i8_*
# alone builds 18 in one process, and matmul_bf16_* builds 27.
_live_sessions = collections.OrderedDict()

# How many may hold one at once. Well under any device's limit, and above the
# working set of a model that cycles through a handful of kernels per layer,
# which is the case the session exists for.
_MAX_LIVE_SESSIONS = int(os.environ.get("AMD_TRITON_NPU_XRT_MAX_SESSIONS", "8"))


def _note_session(key, mod):
    """Record that ``mod`` is about to hold a session, evicting if needed.

    Called before every launch, so the order tracks actual use rather than
    creation order. Several keys can share one module (see _load_launcher), and
    so one session: the module is listed once, under the key it was last
    launched by, or it would count twice against the cap and evicting one key
    would release the session the other is using.
    """
    if not hasattr(mod, "release_session"):
        return  # xclbin and HSA launchers hold no session
    _live_sessions.pop(key, None)
    for alias in [k for k, m in _live_sessions.items() if m is mod]:
        del _live_sessions[alias]
    # Oldest first. A session with a busy slot is not given back (its
    # release_session returns False) and stays, so the count can stay over the
    # cap until those launches finish.
    for old in list(_live_sessions):
        if len(_live_sessions) < _MAX_LIVE_SESSIONS:
            break
        if _live_sessions[old].release_session() is not False:
            del _live_sessions[old]
    _live_sessions[key] = mod


def _release_all_sessions(keep=None):
    """Hand every session back, optionally sparing one.

    The fallback for a device with less room than ``_MAX_LIVE_SESSIONS``
    assumes -- contexts held by other processes count against the same limit,
    so no cap chosen here can be right everywhere.
    """
    for key, mod in list(_live_sessions.items()):
        if key == keep:
            continue
        # A session with a busy slot stays (see _note_session).
        if mod.release_session() is not False:
            del _live_sessions[key]


#: Callables that release hardware contexts held outside this backend by an
#: owner that reopens them on its next use, such as mlir-air's fused prefill
#: between prompts. Each returns whether it released any. Tried when the device
#: refuses a context to a launch or an ``NPUChain``.
context_releasers = []


def release_external_contexts():
    """Run every ``context_releasers`` entry. True if any released a context."""
    return any([release() for release in context_releasers])


# What the driver reports when no hw_context is available. Matched on text
# because XRT raises a plain std::runtime_error here, with no error code to
# test; a miss only costs the retry, since the exception is re-raised either
# way.
_NO_HWCTX = "CREATE_HWCTX"


def _launch_with_session(key, mod, *launch_args):
    """Launch ``mod``, keeping the number of live XRT sessions bounded."""
    try:
        return _launch_bounded(key, mod, *launch_args)
    except RuntimeError as e:
        explained = _explain_npu_busy(e)
        if explained is e:
            raise
        raise explained from e


def _launch_bounded(key, mod, *launch_args):
    _note_session(key, mod)
    try:
        return mod.launch(*launch_args)
    except RuntimeError as e:
        if _NO_HWCTX not in str(e) or not hasattr(mod, "release_session"):
            raise
        # The device had less room than _MAX_LIVE_SESSIONS assumed -- most
        # likely because something else on the machine holds contexts too.
        # Give back everything this process is sitting on and try once more;
        # if it still fails, the device is genuinely full and the caller
        # should hear about it.
        logger.debug("no hw_context available; releasing %d", len(_live_sessions))
        release_external_contexts()
        _release_all_sessions(keep=key)
        mod.release_session()
        return mod.launch(*launch_args)


def _get_cached_aircc_artifacts(cache, output_format):
    """Return cached aircc artifacts (elf/xclbin/pdi) or None if the set is incomplete.

    Keys mirror ``_put_aircc_artifacts``:
        elf:           {"elf_path", "elf_kernel_name_path"}
        xclbin / pdi:  {"bin_path", "insts_path"}
    """
    if output_format == "elf":
        elf_path = cache.get_file("aie.elf")
        kname_path = cache.get_file("elf_kernel_name.txt")
        if elf_path is None or kname_path is None:
            return None
        return {"elf_path": elf_path, "elf_kernel_name_path": kname_path}
    bin_name = "aie.pdi" if output_format == "pdi" else "aie.xclbin"
    bin_path = cache.get_file(bin_name)
    insts_path = cache.get_file("insts.bin")
    if bin_path is None or insts_path is None:
        return None
    return {"bin_path": bin_path, "insts_path": insts_path}


def _put_aircc_artifacts(cache, artifacts, output_format):
    """Persist aircc artifacts; return cached paths in the same shape as the getter.

    ``artifacts`` is the dict returned by ``_aircc_compile``.
    """
    if output_format == "elf":
        with open(artifacts["elf_path"], "rb") as f:
            elf_path = cache.put(f.read(), "aie.elf", binary=True)
        kname_path = cache.put(
            artifacts["elf_kernel_name"].encode(), "elf_kernel_name.txt"
        )
        return {"elf_path": elf_path, "elf_kernel_name_path": kname_path}
    bin_name = "aie.pdi" if output_format == "pdi" else "aie.xclbin"
    with open(artifacts["bin_path"], "rb") as f:
        bin_path = cache.put(f.read(), bin_name, binary=True)
    with open(artifacts["insts_path"], "rb") as f:
        insts_path = cache.put(f.read(), "insts.bin")
    return {"bin_path": bin_path, "insts_path": insts_path}


# Inverse of NPU_AGENT_NAMES (driver.py's existing {"aie2": "npu1", "aie2p":
# "npu2"} map): the hsaco section an npu_version packs into.
_NPU_VERSION_TO_ARCH = {v: k for k, v in NPU_AGENT_NAMES.items()}


def _pack_hsaco(output_format, artifacts, arch, kernel_name):
    """Pack aircc's artifacts (see ``_aircc_compile``) into hsaco bytes.

    ``kernel_name`` is the string the packed kernel is looked up by at
    dispatch time: the instance-qualified "<kernel>:<instance>" form
    ``_extract_elf_kernel_name`` already produces for a full ELF (the exact
    string XRT's own ELF launcher already looks its kernel up by), or the
    plain Triton kernel name for PDI+insts -- packing and the later
    ``hsa_executable_get_symbol_by_name`` only have to agree with each
    other, not with any real ELF symbol.

    Returns:
        bytes: the packed hsaco.

    Raises:
        subprocess.CalledProcessError: if the packer rejects the artifacts
            (e.g. ``kernel_name`` is not a kernel of the full ELF), or cannot
            find xclbinutil/llvm-objcopy; its report is echoed to stderr.
    """
    with tempfile.TemporaryDirectory() as scratch:
        path = os.path.join(scratch, "kernel.hsaco")
        if output_format == "elf":
            kernel = [
                "--kernel-elf",
                artifacts["elf_path"],
                "--kernel-elf-name",
                kernel_name,
            ]
        else:
            kernel = [
                "--kernel-name",
                kernel_name,
                "--kernel-xclbin",
                artifacts["bin_path"],
                "--kernel-insts",
                artifacts["insts_path"],
            ]
        # A subprocess, like aircc: the packer imports mlir-aie's MLIR bindings
        # to find llvm-objcopy, and this process already holds mlir-air's LLVM.
        # Two in one process abort on a command-line option registered twice.
        _run_compile(
            [sys.executable, "-m", "aie.compiler.hsaco.pack", "--hsaco", path]
            + ["--arch", arch, *kernel]
        )
        return Path(path).read_bytes()


def _hsaco_kernel_name(output_format, elf_kernel_name, pdi_kernel_name):
    """The name ``_pack_hsaco`` looks the kernel up by: the full ELF's own
    instance-qualified name for ``output_format == "elf"``, or the caller's own
    (arbitrary) kernel name for a PDI + instruction sequence -- packing and the
    later ``hsa_executable_get_symbol_by_name`` only have to agree with each
    other.
    """
    return elf_kernel_name if output_format == "elf" else pdi_kernel_name


def _cached_hsaco(cache, output_format, elf_kernel_name, pdi_kernel_name):
    """The cached hsaco's ``(path, kernel_name)``, or ``None`` if it is missing.

    Callers that already resolved the format-specific aircc artifacts
    (xclbin/insts or elf/elf_kernel_name) from the cache ask this before
    deciding to rebuild. ``None`` means those format-specific artifacts are
    cached but the hsaco itself is not (e.g. a cache dir from before this
    hsaco path existed), so the caller should treat that as a cache miss for
    the hsaco alone, not for the format-specific artifacts it already has.
    """
    hsaco_path = cache.get_file("kernel.hsaco")
    if hsaco_path is None:
        return None
    return hsaco_path, _hsaco_kernel_name(
        output_format, elf_kernel_name, pdi_kernel_name
    )


def _pack_and_cache_hsaco(
    cache, output_format, artifacts, npu_version, elf_kernel_name, pdi_kernel_name
):
    """Pack aircc's artifacts into an hsaco, cache it, and return ``(hsaco_path,
    hsaco_kernel_name)``. ``elf_kernel_name``/``pdi_kernel_name`` are as for
    ``_hsaco_kernel_name``.
    """
    arch = _NPU_VERSION_TO_ARCH[npu_version]
    hsaco_kernel_name = _hsaco_kernel_name(
        output_format, elf_kernel_name, pdi_kernel_name
    )
    hsaco_bytes = _pack_hsaco(output_format, artifacts, arch, hsaco_kernel_name)
    hsaco_path = cache.put(hsaco_bytes, "kernel.hsaco", binary=True)
    return hsaco_path, hsaco_kernel_name


def compile_module(
    launcher_src,
    kernel_placeholder_name,
    output_format="xclbin",
    actual_sizes=None,
    on_cache_resolved=None,
    link_profile="xrt",
    signature=None,
):
    """Lower a kernel and JIT-compile its host launcher shared object.

    ``link_profile`` selects the runtime the generated launcher links against:

    * ``"xrt"``  -- XRT (xclbin/ELF); links xrt_coreutil + uuid.
    * ``"hsa"``  -- HSA AIE dispatch via ROCR; links libhsa-runtime64.
    """
    if link_profile not in ("xrt", "hsa"):
        raise ValueError(f"link_profile must be 'xrt' or 'hsa'; got {link_profile!r}")
    if IS_WINDOWS and link_profile == "hsa":
        # Assert this up front, before resolving the ROCR SDK below, so the
        # user gets this clear message instead of a "ROCR not found" error.
        raise RuntimeError(
            "HSA (AMD_TRITON_NPU_RUNTIME=hsa) with AIE is only supported on Linux."
        )
    py_version = sys.version_info
    if platform.system() == "Windows":
        py_include_dir = os.path.join(sys.base_prefix, "include")
        py_lib_dir = os.path.join(sys.base_prefix, "libs")
        py_lib = "{name}{major}{minor}.lib".format(
            name="python", major=py_version.major, minor=py_version.minor
        )
    else:
        py_include_dir = os.path.join(
            sys.base_prefix,
            "include",
            f"python{sys.version_info.major}.{sys.version_info.minor}",
        )
        py_lib_dir = os.path.join(sys.base_prefix, "lib")
        py_lib = "{name}{major}.{minor}".format(
            name="python", major=py_version.major, minor=py_version.minor
        )
    npu_backend_path = Path(__file__).resolve().parent
    include_dir = os.path.join(npu_backend_path, "include")
    # Runtime-specific SDK locations. Only resolve the one we actually link
    # against so an XRT-only or ROCR-only host still works.
    xrt_dir = _get_xrt_path() if link_profile == "xrt" else None
    # HSA launchers link the shared runtime library (built once against ROCR),
    # not ROCR directly, so all signatures share one process-global HsaRuntime.
    hsa_rt_dir = (
        _build_hsa_runtime_lib(include_dir, _get_rocr_install())
        if link_profile == "hsa"
        else None
    )
    aie_test_utils_dir = _get_aie_test_utils_path()

    def launch(
        gridX,
        gridY,
        gridZ,
        stream,
        cu_function,
        kernel_metadata,
        launch_metadata,
        launch_enter_hook,
        launch_exit_hook,
        *args,
    ):
        global _global_module_cache, _last_dispatched_module
        asm_src = cu_function
        kernel_name = kernel_metadata[6]  # see pack_metadata in compiler.py

        # Integer arguments that set host-memory offsets, sizes, strides or
        # loop bounds are compiled in as constants, so that the AIE's
        # transfers, runtime sequence and loops are static. The kernel
        # function's parameters are the signature's non-constexpr arguments,
        # in order.
        launch_sizes = actual_sizes
        launch_tiles = None
        k_tail = None
        specialized = {}
        static, computed = specialize.kernel_static_params(asm_src)
        if signature is not None:
            params = [i for i, ty in signature.items() if ty != "constexpr"]
            for k in static:
                arg = args[params[k]] if k < len(params) else None
                if type(arg) is int:
                    specialized[k] = arg
        if specialized or computed:
            grid = (gridX, gridY, gridZ)
            spec_key = (asm_src, tuple(sorted(specialized.items())), grid)
            if spec_key not in _specialized_cache:
                spec = specialize.specialize(asm_src, specialized, grid)
                specialize.check_word_rows(spec)
                _specialized_cache[spec_key] = spec
            asm_src = _specialized_cache[spec_key]
            # Boundary tiles (a shape that is not a multiple of the block) go
            # to the padding path. The grid may become the grid of tile
            # coordinates.
            if launch_sizes is None:
                bkey = (asm_src, grid)
                if bkey not in _boundary_cache:
                    _boundary_cache[bkey] = boundary.normalize(
                        asm_src, grid, pack_k=_PACK_K
                    )
                if _boundary_cache[bkey] is not None:
                    asm_src, (gridX, gridY, gridZ), sizes, tiles, k_tail = (
                        _boundary_cache[bkey]
                    )
                    if sizes is not None:
                        launch_sizes = ",".join(str(x) for x in sizes + [1])
                        launch_tiles = ",".join(str(x) for x in tiles)

        # Auto-generate a matmul tiling schedule when the IR is a plain matmul
        # and no user script is supplied. f32 matmul additionally turns on
        # bf16 emulation (no native f32 MAC on AIE). The emulation decision is
        # keyed off the detected input dtype, not off whether a schedule could
        # be derived, so an f32 matmul still enables it even when derivation
        # fails and we fall back to the default tiling.
        user_script = npu_config.transform_tiling_script
        matmul_params = None
        matmul_dtype = None
        if not user_script:
            _mm_info = _detect_matmul(
                asm_src.decode("utf-8", errors="ignore"), k_tail=k_tail
            )
            if _mm_info is not None:
                matmul_dtype = _mm_info["in_elem"]
            matmul_params = _matmul_transform_params(_mm_info, detect_npu_version())
        effective_bf16 = npu_config.bf16_emulation or matmul_dtype == "f32"

        # Fast path: check if we've already loaded the .pyd for this kernel.
        # The tiling script path is part of the key so the same kernel compiled
        # with different schedules (or scriptless vs a user script) does not
        # collide on the in-process module cache. So is the launcher: two
        # kernels can share a name and their IR yet differ in signature or
        # constexpr parameters, and a launcher built for one then fails on the
        # other ("function takes exactly N arguments"). And so is the stack
        # size, which changes the ELF but not the IR. And so are the matrix's
        # actual sizes and the tile sizes: shapes that differ only in their
        # boundary tiles normalize to the same IR and grid.
        input_key = hashlib.md5(
            asm_src + f"_{gridX}_{gridY}_{gridZ}_{kernel_name}"
            f"_{autotune_time}_{output_format}_{link_profile}"
            f"_{effective_bf16}_{user_script or ''}"
            f"_{hashlib.md5(launcher_src.encode()).hexdigest()}"
            f"_{npu_config.core_stack_size}"
            f"_{launch_sizes}_{launch_tiles}".encode()
        ).hexdigest()

        if input_key in _global_module_cache:
            mod = _global_module_cache[input_key]
            _last_dispatched_module = mod
            return _launch_with_session(
                input_key,
                mod,
                gridX,
                gridY,
                gridZ,
                kernel_metadata,
                launch_metadata,
                launch_enter_hook,
                launch_exit_hook,
                *args,
            )

        src = launcher_src.replace(kernel_placeholder_name, kernel_name)

        air_proj_path = npu_config.air_project_path
        os.makedirs(air_proj_path, exist_ok=True)
        Path(os.path.join(air_proj_path, "asm_src.mlir")).write_bytes(asm_src)
        air_output = _ttshared_to_air(
            asm_src,
            gridX,
            gridY,
            gridZ,
            actual_sizes=launch_sizes,
            tile_sizes=launch_tiles,
            matmul_info=matmul_params,
        )
        with open(Path(os.path.join(air_proj_path, "asm_air_output.mlir")), "w") as f:
            f.write(str(air_output))

        npu_version = detect_npu_version(link_profile)
        key_data = (
            str(air_output)
            # This cache holds the compiled launcher, and the AIR IR above does
            # not determine it: the launcher is generated from the kernel's
            # signature and constants, and a constexpr that folds to a value an
            # existing one already had lowers to byte-identical IR while
            # changing the launcher's arity. Without this the stale .so is
            # reused and called with the wrong number of arguments -- surfacing
            # as "function takes exactly N arguments (N+1 given)" from a module
            # the caller never built, only for those with a warm cache, so it
            # reproduces on upgrade and never in CI.
            + f"_launcher_{hashlib.md5(launcher_src.encode()).hexdigest()}"
            # The included header is part of the cache key.
            + f"_common_{_common_header_hash()}"
            + f"_timing_{autotune_time}"
            + f"_format_{output_format}"
            + f"_link_{link_profile}"
            + f"_npu_{npu_version}"
            + f"_bf16emu_{effective_bf16}"
            # Passed to aircc after the IR above is fixed, so it does not show
            # in the IR: without it a changed stack size reuses the old ELF.
            + f"_stack_{npu_config.core_stack_size}"
            # Which build of the shared HSA runtime this launcher links. That
            # directory is content-addressed, so naming it here rebuilds the
            # launcher whenever the runtime changes -- and a launcher must not
            # outlive the build it was linked against: its rpath would load a
            # second copy of the library beside the one everything else uses,
            # and the "process-global" HsaRuntime singleton would be two
            # runtimes that share neither queue nor shared regions.
            + f"_hsart_{hsa_rt_dir or ''}"
        )
        key = hashlib.md5(key_data.encode("utf-8")).hexdigest()

        cache = get_cache_manager(key)
        if on_cache_resolved is not None:
            on_cache_resolved(cache.cache_dir)
        name = "__npu_dispatch"
        filename = f"{name}.pyd" if IS_WINDOWS else f"{name}.so"
        cache_path = cache.get_file(filename)
        cached_artifacts = _get_cached_aircc_artifacts(cache, output_format)
        if cached_artifacts is None:
            # A compiled __npu_dispatch.so with no aircc artifacts behind it is
            # unusable: cache_elf_path/cache_bin_path (and, under HSA,
            # cache_hsaco_path/hsaco_kernel_name) are only set inside the
            # `cached_artifacts is not None` block below, so leaving cache_path
            # as a cache hit here would reach the final dispatch with those
            # names never assigned -- an UnboundLocalError instead of a clean
            # rebuild. Treat a partially-evicted cache dir as a full miss.
            cache_path = None
        if cached_artifacts is not None:
            if output_format == "elf":
                cache_elf_path = cached_artifacts["elf_path"]
                cache_elf_kernel_path = cached_artifacts["elf_kernel_name_path"]
            else:
                cache_bin_path = cached_artifacts["bin_path"]
                cache_insts_path = cached_artifacts["insts_path"]
            if link_profile == "hsa":
                elf_kernel_name = None
                if output_format == "elf":
                    with open(cache_elf_kernel_path) as f:
                        elf_kernel_name = f.read().strip()
                cached_hsaco = _cached_hsaco(
                    cache, output_format, elf_kernel_name, kernel_name
                )
                if cached_hsaco is None:
                    # Force a real rebuild: cache_path gates that branch below,
                    # not cached_artifacts, so both have to be cleared or a
                    # cache dir with a compiled .so but no kernel.hsaco (e.g.
                    # left over from before this hsaco path existed) would
                    # still take the cache-hit branch and reach the final
                    # dispatch with no cache_hsaco_path/hsaco_kernel_name set.
                    cached_artifacts = None
                    cache_path = None
                else:
                    cache_hsaco_path, hsaco_kernel_name = cached_hsaco

        if cache_path is None:
            with tempfile.TemporaryDirectory() as tmpdir:
                launcher_src_path = os.path.join(tmpdir, "main.cxx")
                if IS_WINDOWS:
                    so_path = os.path.join(tmpdir, "xrt_dispatch.pyd")
                else:
                    so_path = os.path.join(tmpdir, "xrt_dispatch.exe")
                Path(launcher_src_path).write_text(src)
                # Compile the launcher shared library.
                if IS_WINDOWS:
                    cl_path = _find_msvc_cl()
                    msvc_env = _get_msvc_env(cl_path)
                    compile_flags = [
                        cl_path,
                        "/std:c++latest",
                        "/MD",
                        "/Zc:__cplusplus",
                        "/EHsc",
                        "/LD",
                        f"/Fe:{so_path}",
                        launcher_src_path,
                        f"/I{py_include_dir}",
                        f"/I{include_dir}",
                        f"/I{os.path.join(xrt_dir, 'include')}",
                        f"/link",
                        f"/LIBPATH:{py_lib_dir}",
                        f"/LIBPATH:{os.path.join(xrt_dir, 'lib')}",
                        f"{py_lib}",
                        "xrt_coreutil.lib",
                    ]
                    if output_format != "elf":
                        # xclbin mode previously needed test_utils for loading
                        # instruction binary, but that has been inlined.
                        pass
                else:
                    msvc_env = None
                    compile_flags = [
                        "g++",
                        "-std=c++23",
                        launcher_src_path,
                        f"-I{py_include_dir}",
                        f"-I{include_dir}",
                        f"-L{py_lib_dir}",
                        "-shared",
                        f"-l{py_lib}",
                        "-fPIC",
                        "-Wall",
                        # tritonNpuStagingCopy spawns threads for the host<->BO
                        # copies.
                        "-pthread",
                    ]
                    if link_profile == "hsa":
                        # Link the shared HSA runtime (libtriton_npu_hsa.so),
                        # which in turn links libhsa-runtime64. The launcher needs
                        # no ROCR headers -- only the C ABI in include/HsaRuntime
                        # (covered by -I{include_dir} above). rpath keeps both
                        # .so's loadable without LD_LIBRARY_PATH.
                        compile_flags += [
                            f"-L{hsa_rt_dir}",
                            f"-Wl,-rpath,{hsa_rt_dir}",
                            "-ltriton_npu_hsa",
                            "-lstdc++",
                        ]
                    else:
                        compile_flags += [
                            f"-I{os.path.join(xrt_dir, 'include')}",
                            f"-L{os.path.join(xrt_dir, 'lib')}",
                            "-luuid",
                            "-lxrt_coreutil",
                            "-lrt",
                            "-lstdc++",
                        ]
                    if output_format != "elf":
                        # xclbin mode previously needed test_utils for loading
                        # instruction binary, but that has been inlined.
                        pass
                    compile_flags += ["-o", so_path]
                _run_compile(compile_flags, env=msvc_env)

                ###### Compile to binary (ELF or xclbin + insts)
                air_mlir_path = os.path.join(air_proj_path, "asm_air_output.mlir")
                artifacts = _aircc_compile(
                    air_mlir_path,
                    output_format,
                    npu_version,
                    air_proj_path,
                    bf16_emulation=effective_bf16,
                    stack_size=npu_config.core_stack_size,
                    # A peeled K tail's transfers share the loop's channels
                    # and buffers, after the loop's.
                    extra_args=["--fuse-sequential-loops"] if k_tail else None,
                )

                # Cache format-specific artifacts first, then the .so last.
                # This avoids partial cache entries if aircc or kernel name
                # extraction fails -- the .so is the gate for cache hits.
                cached_artifacts = _put_aircc_artifacts(cache, artifacts, output_format)
                if output_format == "elf":
                    cache_elf_path = cached_artifacts["elf_path"]
                    cache_elf_kernel_path = cached_artifacts["elf_kernel_name_path"]
                else:
                    cache_bin_path = cached_artifacts["bin_path"]
                    cache_insts_path = cached_artifacts["insts_path"]
                if link_profile == "hsa":
                    cache_hsaco_path, hsaco_kernel_name = _pack_and_cache_hsaco(
                        cache,
                        output_format,
                        artifacts,
                        npu_version,
                        artifacts.get("elf_kernel_name"),
                        kernel_name,
                    )
                with open(so_path, "rb") as f:
                    cache_path = cache.put(f.read(), filename, binary=True)

                # Check for compile-only mode
                if npu_config.compile_only:
                    logger.debug("Compile-only mode: binaries cached at %s", cache_path)
                    if output_format == "elf":
                        logger.debug("  elf: %s", cache_elf_path)
                    else:
                        logger.debug("  %s: %s", output_format, cache_bin_path)
                        logger.debug("  insts: %s", cache_insts_path)
                    return None
        else:
            logger.debug(
                "got cache path: %s compilation is therefore skipped "
                "(delete cache path to force recompile).",
                cache_path,
            )

            # Check for compile-only mode (cache hit)
            if npu_config.compile_only:
                logger.debug(
                    "Compile-only mode (cache hit): binaries at %s", cache_path
                )
                if output_format == "elf":
                    logger.debug("  elf: %s", cache_elf_path)
                else:
                    logger.debug("  %s: %s", output_format, cache_bin_path)
                    logger.debug("  insts: %s", cache_insts_path)
                return None

        # Load and launch the compiled kernel.
        mod = _load_launcher(name, cache_path)
        if link_profile == "hsa":
            hsaco_path_str = cache_hsaco_path
            if IS_WINDOWS and hsaco_path_str.startswith("\\\\?\\"):
                hsaco_path_str = hsaco_path_str[4:]
            mod.set_paths(hsaco_path_str, hsaco_kernel_name)
        elif output_format == "elf":
            # Read the cached kernel name
            with open(cache_elf_kernel_path) as f:
                elf_kernel_name = f.read().strip()
            # Strip Windows extended-length path prefix (\\?\) which
            # confuses XRT's internal path parsing (stoul error).
            elf_path_str = cache_elf_path
            if IS_WINDOWS and elf_path_str.startswith("\\\\?\\"):
                elf_path_str = elf_path_str[4:]
            mod.set_paths(elf_path_str, elf_kernel_name)
        else:
            bin_path_str = cache_bin_path
            insts_path_str = cache_insts_path
            if IS_WINDOWS:
                if bin_path_str.startswith("\\\\?\\"):
                    bin_path_str = bin_path_str[4:]
                if insts_path_str.startswith("\\\\?\\"):
                    insts_path_str = insts_path_str[4:]
            mod.set_paths(bin_path_str, insts_path_str)

        # Cache the loaded module for fast subsequent dispatches
        _global_module_cache[input_key] = mod
        _last_dispatched_module = mod

        return _launch_with_session(
            input_key,
            mod,
            gridX,
            gridY,
            gridZ,
            kernel_metadata,
            launch_metadata,
            launch_enter_hook,
            launch_exit_hook,
            *args,
        )

    return launch


def _write_only_args(src, metadata):
    """Positional indices of the pointer arguments the kernel writes and never
    reads, from its TTIR in Triton's cache (`arg_access.write_only_args`)."""
    from triton.runtime.cache import get_cache_manager

    from .arg_access import write_only_args

    fn = getattr(src, "fn", None)
    if not hasattr(fn, "params"):
        return set()  # compiled from IR: no parameters to name
    path = get_cache_manager(metadata.hash).get_file(f"{metadata.name}.ttir")
    if path is None:
        return set()
    params = [p.name for p in fn.params if not p.is_constexpr]
    names = write_only_args(Path(path).read_text(), params)
    return {i for i, n in enumerate(fn.arg_names) if n in names}


class NPULauncher(object):
    # Placeholder replaced with the real kernel name at compile time.
    kernel_placeholder_name = "KERNEL_NAME_PLACEHOLDER"

    # Instance attributes, declared here so every instance has a well-defined
    # shape even if compilation raises before they are assigned in _finalize.
    output_format: "str | None" = None
    npu_cache_dir: "str | None" = None
    launch = None  # callable(gridX, gridY, gridZ, stream, function, *args)

    def __init__(self, src, metadata, runtime="xrt"):
        """Build the host launcher for ``src`` targeting ``runtime``.

        ``runtime`` is "xrt" (xclbin/ELF via XRT) or "hsa" (hsaco-packed
        PDI+insts or full ELF via HSA/ROCR); it is bound by ``NPUDriver`` when
        it constructs the launcher.
        """
        if getattr(metadata, "npu_superkernel", False):
            from .superkernel_jit import Launcher

            self.launch = Launcher(src, metadata)
            return
        constants, signature = extract_signature_and_constants(src)
        if runtime == "hsa":
            # HSA consumes a packed hsaco (xclbin/PDI+insts or full ELF) and
            # links ROCR. Import lazily so the (large) HSA codegen module is
            # only loaded when the HSA path is used.
            from .hsa_launcher import _generate_hsa_launcher

            # Detect output format the same way the XRT branch does: ELF for
            # npu2, xclbin for npu1. Both are packed into an hsaco before dispatch.
            self.output_format = _get_output_format(runtime=runtime)
            launcher_src = _generate_hsa_launcher(
                constants,
                signature,
                self.kernel_placeholder_name,
                written=written_pointer_args(src),
            )
            link_profile = "hsa"
        else:
            # Detect output format: ELF for npu2, xclbin for npu1. Pass the
            # bound runtime so the format decision matches this launcher's
            # runtime rather than the (possibly different) global config.
            self.output_format = _get_output_format(runtime=runtime)
            if self.output_format == "elf":
                launcher_src = _generate_elf_launcher(
                    constants,
                    signature,
                    self.kernel_placeholder_name,
                    write_only=(
                        _write_only_args(src, metadata)
                        if npu_config.skip_write_only_upload
                        else ()
                    ),
                )
            else:
                launcher_src = _generate_launcher(
                    constants, signature, self.kernel_placeholder_name
                )
            link_profile = "xrt"

        self._finalize(src, launcher_src, link_profile=link_profile)

    def _finalize(self, src, launcher_src: str, link_profile: str = "xrt") -> None:
        """Extract padding sizes, wire the cache-dir callback, and JIT-compile.

        Uses ``self.output_format`` (set by ``__init__``). Shared by the XRT and
        HSA paths so the compile/caching tail is defined once; ``link_profile``
        selects which runtime the launcher links against.
        """
        actual_sizes = extract_actual_sizes(src)

        self.npu_cache_dir = None

        def _on_cache_resolved(cache_dir):
            self.npu_cache_dir = cache_dir

        self.launch = compile_module(
            launcher_src,
            self.kernel_placeholder_name,
            self.output_format,
            actual_sizes=actual_sizes,
            on_cache_resolved=_on_cache_resolved,
            link_profile=link_profile,
            signature=extract_signature_and_constants(src)[1],
        )

    def __call__(self, gridX, gridY, gridZ, stream, function, *args):
        self.launch(gridX, gridY, gridZ, stream, function, *args)


def get_npu_cache_dir(compiled_kernel):
    """Return the NPU binary cache directory for a compiled kernel.

    The NPU backend stores hardware-specific artifacts in a separate cache
    directory from Triton's main compiler cache. Depending on the selected
    output format and link profile, the directory contains:

    * xclbin output (xrt): ``aie.xclbin``, ``insts.bin``, and
      ``__npu_dispatch.so``
    * elf output (xrt): ``aie.elf``, ``elf_kernel_name.txt``, and
      ``__npu_dispatch.so``
    * hsa (either output format, packed into one hsaco): the above
      format-specific artifacts, plus ``kernel.hsaco`` and
      ``__npu_dispatch.so``

    This function returns the path to that directory.

    The directory is only populated after the first kernel invocation,
    since NPU binary compilation is deferred to launch time.

    Args:
        compiled_kernel: A triton.compiler.compiler.CompiledKernel instance
            compiled for the NPU backend.

    Returns:
        str | None: Absolute path to the NPU binary cache directory, or
            None if the kernel has not been launched yet or does not expose
            an NPU launcher via ``_run``.

    Raises:
        TypeError: If ``compiled_kernel._run`` exists but is not an
            ``NPULauncher`` instance.

    Example::

        compiled_kernel = my_kernel[grid](a, b, c, N, BLOCK_SIZE_N=1024)
        npu_cache = get_npu_cache_dir(compiled_kernel)
        print(f"NPU artifacts at: {npu_cache}")
    """
    launcher = getattr(compiled_kernel, "_run", None)
    if launcher is None:
        return None
    if not isinstance(launcher, NPULauncher):
        raise TypeError(
            f"Expected an NPULauncher but got {type(launcher).__name__}. "
            "Is the NPU backend active?"
        )
    return launcher.npu_cache_dir


class NPUUtils(object):
    def __new__(cls):
        if not hasattr(cls, "instance"):
            cls.instance = super(NPUUtils, cls).__new__(cls)
        return cls.instance

    # Note:
    # nvidia and amd backends have their corresponding driver.c file that exposes
    # get_device_properties and load_binary using python bindings.
    # (see third_party/nvidia/backend/driver.c)
    # These methods are then used in compiler.py to initialize handles before running
    # the triton kernels.
    # Since we recompile the kernel every time (see compile_module above),
    # and the metadata generated by these functions aren't applicable to the npu
    # backend, just define the same functions with dummy implementation.
    @staticmethod
    def get_device_properties(device):
        return {
            "max_shared_mem": 2**20,
            "multiprocessor_count": None,
            "sm_clock_rate": None,
            "mem_clock_rate": None,
            "mem_bus_width": None,
        }

    @staticmethod
    def unload_module(module):
        """Nothing to release: load_binary keeps no module."""

    # Important note:
    # Since we cannot easy pass function pointers around, we pass along the
    # assembly source code so that compile_module above can recompile the
    # module every time.
    @staticmethod
    def load_binary(name, kernel_asm, shared, device):
        return (
            None,  # module
            kernel_asm,  # function
            None,  # n_regs
            None,  # n_spills
            sys.maxsize,  # n_max_threads
        )


class NPUDriver(DriverBase):

    def __init__(self, runtime=None):
        """Create the NPU driver for a launch runtime.

        ``runtime`` selects how kernels are dispatched:

        * ``"xrt"`` -- XRT (xclbin on npu1, ELF on npu2).
        * ``"hsa"`` -- HSA/ROCR AIE dispatch (hsaco-packed PDI+insts or full ELF).

        Defaults to ``npu_config.runtime`` (the ``AMD_TRITON_NPU_RUNTIME`` env
        var, itself defaulting to ``"xrt"``), so ``NPUDriver()`` honors the
        environment while ``NPUDriver("hsa")`` / ``NPUDriver("xrt")`` force it.
        """
        _make_active_driver_per_thread()
        super().__init__()
        if runtime is None:
            # Already validated + normalized by the config property.
            runtime = npu_config.runtime
        elif isinstance(runtime, str):
            runtime = runtime.lower()  # match npu_config.runtime normalization
        if runtime not in _VALID_RUNTIMES:
            raise ValueError(
                f"runtime must be one of {sorted(_VALID_RUNTIMES)}; got {runtime!r}"
            )
        # Exposed for introspection (e.g. triton.runtime.driver.active.runtime).
        self.runtime = runtime
        # Do this once, up front, so every later XRT consumer in the process
        # sees a sane environment (see _neutralize_hostile_xilinx_xrt).
        _neutralize_hostile_xilinx_xrt()
        # See _hold_xrt_device. Under HSA, ROCR opens the node itself.
        if runtime == "xrt":
            _hold_xrt_device()
        else:
            _release_xrt_device_hold()
        self.utils = NPUUtils()
        # Triton instantiates the launcher as ``launcher_cls(src, metadata)`` and
        # never passes the driver, so bind the chosen runtime here.
        self.launcher_cls = functools.partial(NPULauncher, runtime=runtime)
        self.binary_ext = "ttsharedir"

    # NPU driver won't be automatically chosen unless explicitly set through
    # triton.runtime.driver.set_active(NPUDriver()) / NPUDriver("hsa").
    @staticmethod
    def is_active():
        return False

    def do_bench(
        self,
        fn,
        warmup=25,
        rep=100,
        grad_to_none=None,
        quantiles=None,
        return_mode="mean",
    ):
        assert return_mode in ["min", "max", "mean", "median", "all"]

        global autotune_time
        autotune_time = True

        fn()

        # Estimate the runtime of the function
        estimate_us = 0.0
        for _ in range(5):
            fn()
            with open("data.txt", "r") as f:
                value_str = f.read().strip()
            value = float(value_str)
            estimate_us += value

        estimate_ms = estimate_us / (5 * 1000)

        from triton import knobs

        verbose = knobs.autotuning.print
        if verbose:
            print("NPU estimate ms: ", estimate_ms)
        # compute number of warmup and repeat
        n_warmup = max(1, int(25 / estimate_ms))
        n_repeat = max(5, int(100 / estimate_ms))

        # Warm-up
        for _ in range(n_warmup):
            fn()

        times = [0.0 for i in range(n_repeat)]
        # Benchmark
        for i in range(n_repeat):
            # we don't want `fn` to accumulate gradient values
            # if it contains a backward pass. So we clear the
            # provided gradients
            if grad_to_none is not None:
                for x in grad_to_none:
                    x.grad = None
            fn()
            with open("data.txt", "r") as f:
                value_str = f.read().strip()
            times[i] = float(value_str) / 1000

        if verbose:
            print("NPU KERNEL TIME (ms): ", ", ".join(str(t) for t in times))
        autotune_time = False

        from triton.testing import _summarize_statistics

        return _summarize_statistics(times, quantiles, return_mode)

    def get_benchmarker(self):
        return self.do_bench

    def get_device_capability(self):
        return ("npu", 0)

    def get_current_stream(self, device):
        return None

    def get_current_device(self):
        # NPU doesn't have a device to return. Return something.
        return "npu"

    def set_current_device(self, device):
        # NPU doesn't have a device to set
        assert device == "npu"
        return

    def get_current_target(self):
        return GPUTarget("npu", 0, 0)

    def get_active_torch_device(self):
        import torch

        return torch.device("npu")

    def assemble_tensormap_to_arg(self, tensormaps_info, args):
        return args

    def map_python_to_cpp_type(self, ty: str) -> str:
        return ty_to_cpp(ty)
