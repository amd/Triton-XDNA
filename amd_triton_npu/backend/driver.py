# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

import collections
import itertools
import math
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
from air.ir import (
    Context,
    DenseI64ArrayAttr,
    FloatAttr,
    IndexType,
    InsertionPoint,
    IntegerAttr,
    IntegerType,
    Location,
    MemRefType,
    Module,
    OpResult,
    RankedTensorType,
    StridedLayoutAttr,
    UnitAttr,
)


from .config import npu_config, _VALID_RUNTIMES
from .codegen import (
    EVAL_BUDGET,
    GRID_ARGS,
    _PIPELINE,
    _Eval,
    _Unknown,
    _enclosing_loops,
    _kernel_func,
    each_point,
    fold_uniform,
    grid_programs,
    kernel_static_params,
    specialize as specialize_kernel,
    written_pointer_args,
    extract_actual_sizes,
    extract_signature_and_constants,
    extracted_type,
    format_of,
    ty_to_cpp,
)
from .transform_inject import _inject_transform_library
from .bfp16_rewrite import emulate_f16
from . import decoded_operands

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


def _run_compile(cmd, env=None, quiet_failure=False):
    """Run a compiler/build subprocess, echoing its output to stderr on failure.

    Honors ``npu_config.debug`` (streams output live). On a non-zero exit,
    writes the captured combined stdout/stderr to our stderr and raises
    ``subprocess.CalledProcessError``. Shared by the aircc, launcher, and
    HSA-runtime-lib builds.

    With ``quiet_failure`` the output is captured in debug mode too and left
    to the caller on a failure (``CalledProcessError.output``), for a failure
    the caller may recover from.
    """
    if npu_config.debug and not quiet_failure:
        subprocess.check_call(cmd, env=env)
        return
    result = subprocess.run(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env
    )
    if npu_config.debug and result.stdout:
        sys.stderr.write(result.stdout.decode("utf-8", errors="replace"))
    if result.returncode != 0 and quiet_failure:
        raise subprocess.CalledProcessError(
            result.returncode, cmd, output=result.stdout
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
@functools.lru_cache(maxsize=None)
def array_resources(npu_version):
    """The compute cores, the bytes of L2 (memory tiles) and the columns of
    the array of `npu_version` ("npu1", "npu2"), from mlir-aie's target
    model."""
    from aie.dialects.aie import AIEDevice, get_target_model

    tm = get_target_model(getattr(AIEDevice, npu_version))
    tiles = [(c, r) for c in range(tm.columns()) for r in range(tm.rows())]
    cores = sum(tm.is_core_tile(c, r) for c, r in tiles)
    mem_tiles = sum(tm.is_mem_tile(c, r) for c, r in tiles)
    return cores, mem_tiles * tm.get_mem_tile_size(), tm.columns()


NPU_MODELS = {
    "npu1": ["npu1", "Phoenix"],
    "npu2": ["npu4", "Strix", "npu5", "Strix Halo", "npu6", "Krackan"],
    "npu3": ["npu3", "npu9"],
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
        f"npu_config.target) to one of {sorted(NPU_MODELS)} to override, or "
        "add the name to NPU_MODELS if it is supported."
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
            f"AMD_TRITON_NPU_TARGET (or npu_config.target) to one of "
            f"{sorted(NPU_MODELS)} to override, or add the name to "
            "NPU_AGENT_NAMES if it is supported."
        )
    return version


def detect_npu_version(runtime=None):
    """Map known device names to internal NPU version strings.

    If ``npu_config.target`` is set (programmatically or via the
    ``AMD_TRITON_NPU_TARGET`` env var), use that value directly
    (a key of ``NPU_MODELS``). This enables cross-compilation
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
    If not set, defaults to "xclbin" on npu1 and "elf" otherwise. npu1 (AIE2)
    has no ELF flow and npu3 (AIE4) has nothing else.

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
    if runtime == "hsa" and npu_version == "npu3":
        raise RuntimeError("the HSA runtime does not support npu3 (AIE4) yet")
    configured_format = npu_config.output_format
    if configured_format is not None:
        if configured_format == "elf" and npu_version == "npu1":
            raise RuntimeError(
                "ELF output format is not supported on npu1 (AIE2) devices. "
                "Unset or change AMD_TRITON_NPU_OUTPUT_FORMAT, or set "
                "npu_config.output_format to 'xclbin', 'pdi', or None."
            )
        if configured_format != "elf" and npu_version == "npu3":
            raise RuntimeError(
                f"output_format={configured_format!r} is not supported on npu3 "
                "(AIE4) devices, which have only the ELF flow. Unset "
                "AMD_TRITON_NPU_OUTPUT_FORMAT, or set npu_config.output_format "
                "to 'elf' or None."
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
    return "xclbin" if npu_version == "npu1" else "elf"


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

    With ``k_tail``, ``normalize_boundary`` has peeled the K loop's last step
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
        # there (bfp16_rewrite.emulate_f16).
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
    if npu_version == "npu3":
        # The schedule's packed vector.contract has no AIE4 lowering.
        raise NotImplementedError("matmul is not supported on npu3 (AIE4) yet")
    elif npu_version == "npu2":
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
    # per-core one inside it. The decodes run in such a loop, a step at a
    # time; a kernel of one K step has had its loop folded away, and is that
    # step.
    l1_k = None
    k_loop = info.get("k_loop", False) or bool(info.get("decoded"))
    if k_loop:
        l1_k, l2_k = l2_k, k
        if info.get("decoded"):
            # (a core decodes its operands a K step at a time, and each step
            # takes a transfer of each tensor it decodes from: steps of up
            # to 256 keep those few. A step is whole blocks of a scale's 32
            # elements along K (16 for some formats), and the schedule has
            # no K tail for the decodes.)
            # The decodes write 8x8 blocks (decoded_operands.PACK), the
            # schedule's packs on npu2.
            steps = [d for d in range(32, min(k, 256) + 1, 32) if k % d == 0]
            if not steps or info.get("k_tail"):
                return None
            if (pack_m, pack_n) != (decoded_operands.PACK,) * 2:
                return None
            l1_k = max(steps)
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
        "k_loop": k_loop,
        "epilogue": info.get("epilogue", False),
        "k_tail": info.get("k_tail"),
        **({"decoded": info["decoded"]} if info.get("decoded") else {}),
    }


def _get_transform_ir_string(matmul_info=None, elementwise_info=None, rows_info=None):
    """
    Get the transform IR string for tiling operations.

    Priority: (1) a user-supplied script via
    ``npu_config.transform_tiling_script`` / ``AIR_TRANSFORM_TILING_SCRIPT``;
    (2) an auto-generated matmul schedule when ``matmul_info`` (kwargs for
    ``generate_matmul_transform``) is provided; (3) the elementwise schedule
    when ``elementwise_info`` (from ``_detect_elementwise``) is provided; (4)
    the row schedule when ``rows_info`` (from ``_detect_rows``) is; (5) the
    built-in default tiling IR string.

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

    if elementwise_info is not None:
        return _inject_transform_library(_elementwise_transform(**elementwise_info))
    if rows_info is not None:
        return _inject_transform_library(_rows_transform(**rows_info))

    # Default hardcoded transform IR string
    matmul_tiling_size_l1_m = 32
    matmul_tiling_size_l1_n = 32
    matmul_tiling_size_l1_k = 32

    return f"""
        module attributes {{transform.with_named_sequence}} {{
          transform.named_sequence @__transform_main(%arg1: !transform.any_op {{transform.readonly}}) {{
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


#: integer multiplies the cores' vector unit has no form of at 32 bits (it
#: multiplies 16-bit and narrower integers)
_NO_VECTOR_FORM = ("arith.muli", "arith.mului_extended", "arith.mulsi_extended")


#: math the vector unit has no form of at all (a log: the only vector
#: transcendentals are exp2 and tanh), left to the core's scalar unit
_SCALAR_MATH = ("math.log", "math.log2", "math.log10", "math.log1p")


def _no_vector_form(op):
    """Whether `op` (one of _NO_VECTOR_FORM or _SCALAR_MATH) has no form in
    the vector unit: a log, or a multiply of integers wider than 16 bits."""
    if op.name in _SCALAR_MATH:
        return True
    t = op.operands[0].type
    return isinstance(t, IntegerType) and IntegerType(t).width > 16


def _fuse_elementwise_chain(module):
    """Fuse `module`'s elementwise linalg ops into one another (upstream
    linalg-fuse-elementwise-ops, which also folds fills of constants into
    their consumers) when that leaves one linalg op: a kernel that computes
    an elementwise result in several steps (a mask, then a select) is then
    the one elementwise op the elementwise schedule takes."""
    probe = Module.parse(str(module), context=module.context)
    pipeline = "builtin.module(func.func(linalg-fuse-elementwise-ops,canonicalize,cse))"
    air.passmanager.PassManager.parse(pipeline, context=module.context).run(
        probe.operation
    )
    ops = [
        o
        for o in _walk(probe.operation)
        if o.name.startswith("linalg.") and o.name not in _LINALG_BODY_OPS
    ]
    if len(ops) == 1:
        air.passmanager.PassManager.parse(pipeline, context=module.context).run(
            module.operation
        )


def _detect_elementwise(module):
    """The schedule parameters of a kernel whose only linalg op is one
    elementwise generic, or None: {"types": the element types of its
    operands, "npu_version"}. The generic must read and write tensors of one
    shape through identity maps (what the schedule flattens and splits), and
    be an elementwise op: one upstream's linalg-specialize-generic-ops makes a
    linalg.elementwise of, or, when its body has several steps (a fused
    chain), scalar arithmetic on the elements and their indices only."""
    ops = [
        o
        for o in _walk(module.operation)
        if o.name.startswith("linalg.") and o.name not in _LINALG_BODY_OPS
    ]
    if len(ops) != 1 or ops[0].name != "linalg.generic":
        return None
    op = ops[0]
    kinds = [str(t) for t in op.attributes["iterator_types"]]
    if any(t != "#linalg.iterator_type<parallel>" for t in kinds):
        return None
    ds = ",".join(f"d{i}" for i in range(len(kinds)))
    if any(
        str(m).replace(" ", "") != f"affine_map<({ds})->({ds})>"
        for m in op.attributes["indexing_maps"]
    ):
        return None
    tensors = []
    for x in op.operands:
        try:
            tensors.append(RankedTensorType(x.type))
        except ValueError:
            return None  # a scalar or a buffer
    if len({tuple(t.shape) for t in tensors}) != 1:
        return None
    types = [str(t.element_type) for t in tensors]
    if not set(types) <= {"f32", "bf16", "f16", "i32"} or not set(types) - {"i32"}:
        return None
    body = [o.operation for o in op.regions[0].blocks[0].operations]
    if len(body) > 2:
        # Several steps fused into one op (see _fuse_elementwise_chain):
        # elementwise when each is scalar arithmetic on the elements (and
        # their indices).
        if any(
            not o.name.startswith(("arith.", "math.")) and o.name != "linalg.index"
            for o in body[:-1]
        ) or any(
            not isinstance(r.type, (IntegerType, FloatType, IndexType))
            for o in body[:-1]
            for r in o.results
        ):
            return None
        info = {"types": types, "npu_version": detect_npu_version()}
        if any(o.name in _NO_VECTOR_FORM and _no_vector_form(o) for o in body):
            info["vector"] = False
        return info
    probe = Module.parse(str(module), context=module.context)
    air.passmanager.PassManager.parse(
        "builtin.module(func.func(linalg-specialize-generic-ops))",
        context=module.context,
    ).run(probe.operation)
    if not any(o.name == "linalg.elementwise" for o in _walk(probe.operation)):
        return None
    return {"types": types, "npu_version": detect_npu_version()}


def _detect_rows(module):
    """The schedule parameters of a kernel whose loop `distribute_rows`
    spread over cores and whose loop body works on one row: elementwise ops
    on rows, reductions of a row and fills only. None otherwise:
    {"types": the element types, "npu_version"}."""
    foralls = [
        o
        for o in _walk(module.operation)
        if o.name == "scf.forall" and str(o.attributes["mapping"]) == _CORES_MAPPING
    ]
    if not foralls:
        return None
    types, lengths = set(), set()
    for forall in foralls:
        for o in _walk(forall):
            if not o.name.startswith("linalg.") or o.name in _LINALG_BODY_OPS:
                continue
            if o.name not in ("linalg.generic", "linalg.reduce", "linalg.fill"):
                return None
            for x in o.operands:
                try:
                    st = ShapedType(x.type)
                except ValueError:
                    continue  # a scalar
                if st.rank > 1:
                    return None
                types.add(str(st.element_type))
                if st.rank == 1 and o.name != "linalg.fill":
                    lengths.add(st.shape[0])
    # (i32 and i1: a row's column indices and a mask on them)
    if not types <= {"f32", "bf16", "f16", "i32", "i1"} or len(lengths) != 1:
        return None
    types -= {"i32", "i1"}
    if not types:
        return None
    length = lengths.pop()
    info = {
        "types": sorted(types),
        "length": length,
        "npu_version": detect_npu_version(),
    }
    if length * (4 if "f32" in types else 2) <= _ROW_IN_L1:
        return info
    # A row too long for a core's memory goes through it in chunks: the part
    # its load reads (the rest is the load's padding) and the rest each
    # divided into chunks of whole vectors. Not a row stored over its own
    # load shifted: a chunk stored would overwrite input a later one reads.
    if _SHIFTED_IN_PLACE in module.operation.attributes:
        return None
    valid = _loaded_length(foralls, length)
    lanes = _row_lanes(types, npu_version=info["npu_version"])
    if valid is None or valid % lanes or (length - valid) % lanes:
        return None
    return {**info, "valid": valid}


#: marks a module whose loops share channels (aircc --fuse-sequential-loops)
_SEQUENTIAL_LOOPS = "npu.fuse_sequential_loops"
#: a module whose matmul operands the cores decode (decoded_operands.py):
#: each core takes a tensor's bytes and its scales on one channel, and a
#: memtile its inputs from the host likewise (--air-channel-multiplexing)
_DECODED_OPERANDS = "npu.decoded_operands"

#: marks a module whose cores read several blocks from the host in each trip
#: of a loop (see _reads_host_blocks_in_turn)
_FEEDS_IN_PROGRAM_ORDER = "npu.feeds_in_program_order"


def _memrefs(op):
    """The memref operands of `op`, in order (a copy's destination, then its
    source)."""
    return [
        x for x in op.operands if isinstance(x.type, (MemRefType, UnrankedMemRefType))
    ]


def _in_host_memory(t):
    """Whether memref type `t` is in the host's memory (no memory space, or
    space 0)."""
    space = t.memory_space
    return space is None or IntegerAttr(space).value == 0


def _loops_reading_host_blocks(air_module):
    """The loops of `air_module`'s cores that read two or more blocks from the
    host's memory in each trip (an attention's K and V blocks of a key
    step)."""
    loops = []
    for herd in [o for o in _walk(air_module.operation) if o.name == "air.herd"]:
        for loop in [o for o in _walk(herd) if o.name == "scf.for"]:
            body = loop.regions[0].blocks[0]
            reads = [
                o
                for o in body.operations
                if o.operation.name == "air.dma_memcpy_nd"
                and _in_host_memory(_memrefs(o)[1].type)
            ]
            if len(reads) >= 2:
                loops.append(loop)
    return loops


def _reads_host_blocks_in_turn(air_module):
    """Whether a core of `air_module` reads two or more blocks from the host's
    memory in each trip of a loop (an attention's K and V blocks of a key
    step). The core takes them in turn, so the host must send them in that
    order, a launch iteration (one program) after another: split into a loop
    per shim channel, a channel's tasks run ahead of the other's and wait on
    a core that needs the other's next block. aircc is asked to keep the
    launch's order (air.preserve_shim_dma_order), to send those blocks on one
    channel in the loop's order (--air-channel-multiplexing=L1), and to give
    a descriptor back only once its transfer is done (--unroll-feed-loops).
    A block every core reads (B, when the output is one column of tiles)
    goes to each on that channel too, not broadcast (--omit-auto-broadcast):
    a broadcast takes a channel of its own, whose blocks the host would send
    after all of the loop's others."""
    return bool(_loops_reading_host_blocks(air_module))


#: the longest row (in bytes) a core holds whole; a longer one is streamed
_ROW_IN_L1 = 16384
#: the largest chunk (in bytes) of a streamed row
_ROW_CHUNK = 4096


_MAX_KINDS = ("#vector.kind<maxnumf>", "#vector.kind<maximumf>")


def _exact_f32_max(module):
    """Take the f32 maxima of `module` (vector reductions and elementwise
    maxima) on integers: the cores have no f32 vector max, and one rounded
    to bf16 is not the row's max, which softmax subtracts before exp (a row
    of 100000s would get 99840, and exp(160) overflows). An f32's bits as an
    i32, with the bits other than the sign flipped when it is negative,
    order as the floats do; the integer max of those is the float max's.
    NaNs are keyed by the kind of max: below everything for maxnumf, so
    that a number wins over a NaN (and only NaNs give a NaN), above
    everything for maximumf, so that a NaN wins."""
    from air.dialects import arith, vector

    i32 = IntegerType.get_signless(32, context=module.context)

    def same_shape(t, elem):
        if isinstance(t, VectorType):
            return VectorType.get(t.shape, elem)
        return elem

    def const(t, value):
        if isinstance(t, VectorType):
            return arith.ConstantOp(
                t, DenseElementsAttr.get_splat(t, IntegerAttr.get(i32, value))
            ).result
        return arith.ConstantOp(t, IntegerAttr.get(i32, value)).result

    def flip(bits):
        """The order-preserving map between f32 bits and i32 (its own
        inverse: the sign bit is kept)."""
        t = bits.type
        neg = arith.CmpIOp(arith.CmpIPredicate.slt, bits, const(t, 0)).result
        mask = arith.SelectOp(neg, const(t, 0x7FFFFFFF), const(t, 0)).result
        return arith.XOrIOp(bits, mask).result

    def key(v, kind):
        """`v`'s key for a max of `kind` ("maxnumf" or "maximumf")."""
        bits = arith.BitcastOp(same_shape(v.type, i32), v).result
        t = bits.type
        mag = arith.AndIOp(bits, const(t, 0x7FFFFFFF)).result
        nan = arith.CmpIOp(arith.CmpIPredicate.sgt, mag, const(t, 0x7F800000)).result
        # (a NaN's key unkeys to a NaN: INT_MIN to all ones, INT_MAX to itself)
        nan_key = -(1 << 31) if kind == "maxnumf" else (1 << 31) - 1
        return arith.SelectOp(nan, const(t, nan_key), flip(bits)).result

    def unkey(k, f32_type):
        return arith.BitcastOp(f32_type, flip(k)).result

    def is_f32(t):
        elem = t.element_type if isinstance(t, VectorType) else t
        return isinstance(elem, F32Type)

    for o in list(_walk(module.operation)):
        if o.name == "vector.reduction" and str(o.attributes["kind"]) in _MAX_KINDS:
            if not is_f32(o.operands[0].type):
                continue
            kind = str(o.attributes["kind"]).split("<")[1].rstrip(">")
            with InsertionPoint(o), Location.unknown(module.context):
                r = vector.ReductionOp(
                    i32,
                    Attribute.parse("#vector.kind<maxsi>", module.context),
                    key(o.operands[0], kind),
                ).result
                # (the accumulator apart: mlir-aie lowers an integer max
                # reduction with one through a float compare)
                if len(o.operands) > 1:
                    r = arith.MaxSIOp(r, key(o.operands[1], kind)).result
                o.results[0].replace_all_uses_with(unkey(r, o.results[0].type))
            o.erase()
        elif o.name in ("arith.maxnumf", "arith.maximumf"):
            if not is_f32(o.results[0].type):
                continue
            kind = o.name.split(".")[1]
            with InsertionPoint(o), Location.unknown(module.context):
                m = arith.MaxSIOp(
                    key(o.operands[0], kind), key(o.operands[1], kind)
                ).result
                o.results[0].replace_all_uses_with(unkey(m, o.results[0].type))
            o.erase()


def _row_lanes(types, npu_version):
    """The vector width of the row schedule for element types `types`."""
    return 32 if set(types) == {"bf16"} and npu_version != "npu1" else 16


def _loaded_length(foralls, length):
    """How much of the rows of `length` elements in `foralls` their load
    reads: the size of the copy into the start of each row's buffer (the rest
    is the load's padding), the same for all; None when that is not so."""
    sizes = set()
    for forall in foralls:
        for o in _walk(forall):
            if o.name != "memref.alloc" or MemRefType(o.results[0].type).shape != [
                length
            ]:
                continue
            loaded = length
            for u in o.results[0].uses:
                sub = u.owner.operation
                if sub.name != "memref.subview" or _mixed(sub, *OFFSETS) != [0]:
                    continue
                if any(
                    w.owner.operation.name == "memref.copy" and w.operand_number == 1
                    for w in sub.results[0].uses
                ):
                    loaded = _mixed(sub, *SIZES)[0]
            sizes.add(loaded)
    if len(sizes) != 1 or not isinstance(next(iter(sizes)), int):
        return None
    return sizes.pop()


def _row_chunk(n, lanes, nbytes):
    """The largest chunk of whole vectors of `lanes` that divides `n` and
    holds at most _ROW_CHUNK bytes of `nbytes`-byte elements."""
    most = max(lanes, _ROW_CHUNK // nbytes)
    return max(c for c in range(lanes, min(n, most) + 1, lanes) if n % c == 0)


def _rows_transform(types, length, npu_version, valid=None):
    """The schedule of a kernel `distribute_rows` spread over cores: each
    core's body fused (elementwise ops into one another, so that a row is
    read by each reduction and then by the last elementwise op), bufferized,
    tiled to vector width and vectorized; its forall becomes the herd. exp,
    which the cores only have in bf16, runs in bf16 (the AIE2P exp2
    instruction's); a row's max, which they have no f32 form of either, is
    then taken exactly on integers (see _exact_f32_max). The driver then
    places the herd's buffers in L1.

    With `valid` (how much of a row its load reads), the row is too long for
    a core's memory: each op is split where the load's padding starts and
    each part tiled into chunks, each chunk of the row copied into the
    core's memory; then (see _stream_rows) the chunks come straight from the
    load's source or its padding, and go straight to the store's
    destination. A reduction then reads its elementwise producer's operands
    rather than a row of its results."""
    lanes = _row_lanes(types, npu_version)
    # A row shorter than a vector is one; vectors divide a longer one.
    lanes = math.gcd(lanes, length)
    chunks = ""
    if valid is not None:
        nbytes = 4 if "f32" in types else 2
        parts = []
        if valid:
            parts.append(("head", _row_chunk(valid, lanes, nbytes)))
        if valid < length:
            parts.append(("tail", _row_chunk(length - valid, lanes, nbytes)))
        if len(parts) == 2:
            split = f"""
      %parts = transform.structured.split %g after {valid} {{dimension = 0}}
          : !transform.any_op
      %head, %tail = transform.split_handle %parts
          : (!transform.any_op) -> (!transform.any_op, !transform.any_op)"""
        else:
            split = f"""
      %{parts[0][0]} = transform.cast %g : !transform.any_op to !transform.any_op"""
        tiles = "".join(
            f"""
      %t_{name}, %l_{name} = transform.structured.tile_using_for %{name}
          tile_sizes [{chunk}] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)"""
            for name, chunk in parts
        )
        chunks = f"""
    %row_ops = transform.structured.match ops{{["linalg.generic"]}} in %arg1
        : (!transform.any_op) -> !transform.any_op
    transform.foreach %row_ops : !transform.any_op {{
    ^bb0(%g: !transform.any_op):{split}{tiles}
    }}
    transform.include @canonicalize_with_cse failures(propagate)
        (%arg1) : (!transform.any_op) -> ()
    %chunk_ops = transform.structured.match ops{{["linalg.generic"]}} in %arg1
        : (!transform.any_op) -> !transform.any_op
    transform.foreach %chunk_ops : !transform.any_op {{
    ^bb0(%c: !transform.any_op):
      %padded, %pad, %copy = transform.structured.pad %c <{{
          padding_values=["0.0", "0.0"], padding_dimensions=[0],
          nofold_flags=[1, 1], copy_back_op="linalg.copy"}}>
          : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op)
      %pad_dps = transform.structured.rewrite_in_destination_passing_style %pad
          : (!transform.any_op) -> !transform.any_op
      %in = transform.get_producer_of_operand %padded[0]
          : (!transform.any_op) -> (!transform.any_op)
      %in_l1, %in_new = transform.structured.bufferize_to_allocation %in
          <{{memory_space = 2, bufferize_destination_only, emit_dealloc}}> : !transform.any_op
    }}
    transform.include @canonicalize_with_cse failures(propagate)
        (%arg1) : (!transform.any_op) -> ()"""
        # (reductions generalized first, so that exp fuses into the sum)
        generalize_first = """
    %reduces0 = transform.structured.match ops{["linalg.reduce"]} in %arg1
        : (!transform.any_op) -> !transform.any_op
    %reduces0_g = transform.structured.generalize %reduces0
        : (!transform.any_op) -> !transform.any_op"""
    else:
        generalize_first = ""
    casts = "".join(
        f"""
    %c{i} = transform.structured.match ops{{["{op}"]}}{attrs} in %arg1
        : (!transform.any_op) -> !transform.any_op
    %d{i} = transform.air.vector_type_cast %c{i} <{{target_element_type = bf16}}>
        : (!transform.any_op) -> !transform.any_op"""
        for i, (op, attrs) in enumerate([("math.exp", "")])
    )
    return f"""
module attributes {{transform.with_named_sequence}} {{
  transform.named_sequence @__transform_main(
      %arg1: !transform.any_op {{transform.readonly}}) {{
    transform.include @canonicalize_with_fold_dims failures(propagate)
        (%arg1) : (!transform.any_op) -> (){generalize_first}
    %func = transform.structured.match ops{{["func.func"]}} in %arg1
        : (!transform.any_op) -> !transform.any_op
    %fused = transform.air.fuse_elementwise_linalg %func
        : (!transform.any_op) -> !transform.any_op
    transform.include @canonicalize_with_cse failures(propagate)
        (%arg1) : (!transform.any_op) -> (){chunks}
    transform.include @one_shot_bufferize failures(propagate)
        (%arg1) : (!transform.any_op) -> ()
    transform.include @post_bufferize_cleanup failures(propagate)
        (%arg1) : (!transform.any_op) -> ()
    %reduces = transform.structured.match ops{{["linalg.reduce"]}} in %arg1
        : (!transform.any_op) -> !transform.any_op
    %reduces_g = transform.structured.generalize %reduces
        : (!transform.any_op) -> !transform.any_op
    %generics = transform.structured.match ops{{["linalg.generic"]}} in %arg1
        : (!transform.any_op) -> !transform.any_op
    %tiled, %loops = transform.structured.tile_using_for %generics
        tile_sizes [{lanes}] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    %foralls = transform.structured.match ops{{["scf.forall"]}} in %arg1
        : (!transform.any_op) -> !transform.any_op
    transform.foreach %foralls : !transform.any_op {{
    ^bb0(%forall: !transform.any_op):
      %parallel = transform.loop.forall_to_parallel %forall
          : (!transform.any_op) -> !transform.any_op
      %herd = transform.air.par_to_herd %parallel
          : (!transform.any_op) -> !transform.any_op
    }}
    %vgens = transform.structured.match ops{{["linalg.generic"]}} in %arg1
        : (!transform.any_op) -> !transform.any_op
    transform.structured.vectorize %vgens : !transform.any_op
    %vfunc = transform.structured.match ops{{["func.func"]}} in %arg1
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %vfunc {{
      transform.apply_patterns.vector.lower_masked_transfers
      transform.apply_patterns.vector.transfer_permutation_patterns
      transform.apply_patterns.canonicalization
    }} : !transform.any_op{casts}
    transform.include @post_vectorize_reduce_cleanup failures(propagate)
        (%arg1) : (!transform.any_op) -> ()
    transform.yield
  }}
}}
"""


def _detect_tiles(module):
    """The schedule parameters of a kernel `distribute_rows` put on cores
    whose body accumulates 2-D tiles in a loop and reduces them along one dim,
    or accumulates products of them (a persistent program's loops, see
    _loops_over_products): {"types": the float element types, "npu_version"};
    None otherwise."""
    foralls = [
        o
        for o in _walk(module.operation)
        if o.name == "scf.forall"
        and "mapping" in o.attributes
        and str(o.attributes["mapping"]) == _CORES_MAPPING
    ]
    if not foralls or not all(_works_on_tiles(f, products=True) for f in foralls):
        return None
    # A tile is partial along its rows only: a part of its columns (the last
    # program's, when the columns are not a multiple of the tile) would need
    # the padding path.
    for f in foralls:
        for o in _walk(f):
            if o.name == "memref.subview" and any(
                not isinstance(s, int) for s in _mixed(o, *SIZES)[1:]
            ):
                return None
    types = set()
    for f in foralls:
        for o in _walk(f):
            if not o.name.startswith("linalg.") or o.name in _LINALG_BODY_OPS:
                continue
            for x in o.operands:
                if isinstance(x.type, ShapedType):
                    types.add(str(ShapedType(x.type).element_type))
    floats = types - {"i32", "i1"}
    if not floats or not floats <= {"f32", "bf16", "f16"}:
        return None
    return {"types": sorted(floats), "npu_version": detect_npu_version()}


#: the vector width of the tile schedule
_TILE_LANES = 16


def _schedule_tiles(module, ctx, types, npu_version):
    """The schedule of a kernel accumulating tiles in a loop (_detect_tiles):
    the body fused; each loop-carried tile updated in place (the fused op
    writes into the tile it reads, see _write_carried_in_place); bufferized;
    every op tiled to one row of vector width (2-D) or vector width (1-D),
    vectorized; the forall made the herd. The driver then places the herd's
    buffers in L1."""

    def run(body):
        script = f"""
module attributes {{transform.with_named_sequence}} {{
  transform.named_sequence @__transform_main(
      %arg1: !transform.any_op {{transform.readonly}}) {{{body}
    transform.yield
  }}
}}
"""
        run_transform(
            Module.parse(_inject_transform_library(script), context=ctx), module
        )

    _read_tiles_from_source(module)
    packed = any(o.name == "linalg.matmul" for o in _walk(module.operation))
    if packed:
        # (a product added to a tile accumulates into it: one tile, not a
        # product's and a sum's besides)
        run("""
    transform.include @fold_add_into_matmul_init failures(propagate)
        (%arg1) : (!transform.any_op) -> ()""")
    run("""
    transform.include @canonicalize_with_fold_dims failures(propagate)
        (%arg1) : (!transform.any_op) -> ()
    %func = transform.structured.match ops{["func.func"]} in %arg1
        : (!transform.any_op) -> !transform.any_op
    %fused = transform.air.fuse_elementwise_linalg %func
        : (!transform.any_op) -> !transform.any_op
    transform.include @canonicalize_with_cse failures(propagate)
        (%arg1) : (!transform.any_op) -> ()""")
    if packed:
        _pack_tile_contractions(module, run, npu_version)
        _reciprocal_of_broadcast_divisor(module)
        _dump_stage(module, "packed")
    _write_carried_in_place(module)
    # The ops reading tiles from the host's memory take them a chunk of rows
    # at a time, into the core's memory, and accumulate into their result.
    # An op reading a partial tile (rows from the host, then padding) is
    # first split where the padding starts, and the padding's fill fused
    # into the part past it, which then reads the host's rows only.
    run("""
    %f0 = transform.structured.match ops{["func.func"]} in %arg1
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %f0 {
      transform.apply_patterns.linalg.erase_unnecessary_inputs
    } : !transform.any_op""")
    splits = ""
    for k, (g, shape, loaded, _) in enumerate(_host_streams(module)):
        if loaded < shape[0]:
            g.attributes[f"{_TILE_STREAM}_{k}"] = UnitAttr.get(ctx)
            splits += f"""
    %s{k} = transform.structured.match ops{{["linalg.generic"]}}
        attributes{{{_TILE_STREAM}_{k}}} in %arg1 : (!transform.any_op) -> !transform.any_op
    %parts{k} = transform.structured.split %s{k} after {loaded} {{dimension = 0}}
        : !transform.any_op"""
    if splits:
        run(splits + """
    transform.include @canonicalize_with_cse failures(propagate)
        (%arg1) : (!transform.any_op) -> ()""")
        _fold_slices_of_inserts(module)
        run("""
    transform.include @canonicalize_with_cse failures(propagate)
        (%arg1) : (!transform.any_op) -> ()
    %f1 = transform.structured.match ops{["func.func"]} in %arg1
        : (!transform.any_op) -> !transform.any_op
    %fused1 = transform.apply_registered_pass "linalg-fuse-elementwise-ops" to %f1
        : (!transform.any_op) -> !transform.any_op
    transform.include @canonicalize_with_cse failures(propagate)
        (%arg1) : (!transform.any_op) -> ()""")
    streams = _host_streams(module)
    body = ""
    for k, (g, shape, loaded, host) in enumerate(streams):
        if loaded != shape[0]:
            continue  # (a partial tile left whole: not streamed)
        nbytes = max(
            (_bits(x.type) + 7) // 8
            for x in g.operands
            if isinstance(x.type, RankedTensorType)
        )
        # the fewest rows that divide the tile in at most _TILE_CHUNKS chunks
        least = -(-shape[0] // _TILE_CHUNKS)
        chunk = min(r for r in range(least, shape[0] + 1) if shape[0] % r == 0)
        n = len(g.operands)
        flags = ", ".join("1" if i in host else "0" for i in range(n))
        values = ", ".join('"0.0"' for _ in range(n))
        promote = "".join(f"""
    %in{k}_{i} = transform.get_producer_of_operand %pd{k}[{i}]
        : (!transform.any_op) -> (!transform.any_op)
    %l1{k}_{i}, %new{k}_{i} = transform.structured.bufferize_to_allocation
        %in{k}_{i} <{{memory_space = 2, bufferize_destination_only, emit_dealloc}}>
        : !transform.any_op""" for i in host)
        g.attributes[f"{_TILE_STREAM}_t{k}"] = UnitAttr.get(ctx)
        body += f"""
    %g{k} = transform.structured.match ops{{["linalg.generic"]}}
        attributes{{{_TILE_STREAM}_t{k}}} in %arg1 : (!transform.any_op) -> !transform.any_op
    %t{k}, %l{k} = transform.structured.tile_using_for %g{k} tile_sizes [{chunk}, 0]
        : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    %pd{k}, %p{k}, %c{k} = transform.structured.pad %t{k} <{{
        padding_values=[{values}], padding_dimensions=[0],
        nofold_flags=[{flags}], copy_back_op="none"}}>
        : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op)
    %dps{k} = transform.structured.rewrite_in_destination_passing_style %p{k}
        : (!transform.any_op) -> !transform.any_op{promote}"""
    if body:
        run(body + """
    transform.include @canonicalize_with_cse failures(propagate)
        (%arg1) : (!transform.any_op) -> ()""")
    # (after the last CSE, which would merge them again)
    _one_empty_per_op(module)
    if packed:
        _copy_carried_back(module)
    # (the parts of a split op write into the tile, not each a tile of its own)
    run("""
    %fe = transform.structured.match ops{["func.func"]} in %arg1
        : (!transform.any_op) -> !transform.any_op
    transform.bufferization.eliminate_empty_tensors %fe : !transform.any_op
    transform.include @one_shot_bufferize failures(propagate)
        (%arg1) : (!transform.any_op) -> ()
    transform.include @post_bufferize_cleanup failures(propagate)
        (%arg1) : (!transform.any_op) -> ()
    %reduces = transform.structured.match ops{["linalg.reduce"]} in %arg1
        : (!transform.any_op) -> !transform.any_op
    %reduces_g = transform.structured.generalize %reduces
        : (!transform.any_op) -> !transform.any_op""")
    lanes = _TILE_LANES
    if packed:
        _unpack_into_copy_destination(module)
        _erase_write_only_buffers(module)
        _copy_straight_into_place(module)
    _dump_stage(module, "bufferized")
    if packed:
        # (a core's fills as the elementwise ops they are: tiled and
        # vectorized with them, rather than left to a loop of scalar stores
        # LLVM unrolls, which takes the program memory of a block of the
        # core's code)
        # (but a fill of part of a block's rows, `_zero_window_starts`: a
        # vector of part of a row is no vector the cores store; scalar
        # stores, few of them)
        for f in _walk(module.operation):
            if f.name == "linalg.fill" and not _fills_part_of_rows(f):
                f.attributes[_VECTOR_FILL] = UnitAttr.get(ctx)
        run(f"""
    %ffa = transform.structured.match ops{{["scf.forall"]}} in %arg1
        : (!transform.any_op) -> !transform.any_op
    %ffi = transform.structured.match ops{{["linalg.fill"]}} attributes{{{_VECTOR_FILL}}} in %ffa
        : (!transform.any_op) -> !transform.any_op
    %ffg = transform.structured.generalize %ffi
        : (!transform.any_op) -> !transform.any_op""")
        tiling = _packed_tiling(module, ctx, lanes)
    else:
        # (the script tiles 2-D and 1-D ops with tile sizes of their rank)
        for g in [o for o in _walk(module.operation) if o.name == "linalg.generic"]:
            ranks = [x.type.rank for x in g.operands if isinstance(x.type, ShapedType)]
            g.attributes[_TILE_RANK[max(ranks, default=1)]] = UnitAttr.get(ctx)
        tiling = f"""
    %g2 = transform.structured.match ops{{["linalg.generic"]}}
        attributes{{{_TILE_RANK[2]}}} in %arg1 : (!transform.any_op) -> !transform.any_op
    %t2, %l21, %l22 = transform.structured.tile_using_for %g2 tile_sizes [1, {lanes}]
        : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op)
    %g1 = transform.structured.match ops{{["linalg.generic"]}}
        attributes{{{_TILE_RANK[1]}}} in %arg1 : (!transform.any_op) -> !transform.any_op
    %t1, %l11 = transform.structured.tile_using_for %g1 tile_sizes [{lanes}]
        : (!transform.any_op) -> (!transform.any_op, !transform.any_op)"""
    # (a product of blocks vectorized as the matmul schedule does: into the
    # contraction the matrix unit runs, its unit dims then dropped)
    # (the patterns vectorize_children_and_apply_patterns runs after it,
    # applied together so that a broadcasting read's broadcast folds into the
    # contraction; on the generics only, so that copies stay DMAs)
    vectorize = f"""
    %vgens = transform.structured.match ops{{["linalg.generic"]}}{
        f" attributes{{{_VEC_FIRST}}}" if packed else ""} in %arg1
        : (!transform.any_op) -> !transform.any_op
    transform.structured.vectorize %vgens : !transform.any_op"""
    run(f"""{tiling}
    %foralls = transform.structured.match ops{{["scf.forall"]}} in %arg1
        : (!transform.any_op) -> !transform.any_op
    transform.foreach %foralls : !transform.any_op {{
    ^bb0(%forall: !transform.any_op):
      %parallel = transform.loop.forall_to_parallel %forall
          : (!transform.any_op) -> !transform.any_op
      %herd = transform.air.par_to_herd %parallel
          : (!transform.any_op) -> !transform.any_op
    }}
{vectorize}
    %vfunc = transform.structured.match ops{{["func.func"]}} in %arg1
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %vfunc {{
      transform.apply_patterns.vector.lower_masked_transfers
      transform.apply_patterns.vector.transfer_permutation_patterns
      transform.apply_patterns.canonicalization
    }} : !transform.any_op
    transform.include @post_vectorize_reduce_cleanup failures(propagate)
        (%arg1) : (!transform.any_op) -> ()""")
    if packed:
        # The blocks' vectors made rank 1; the ops the vector unit has in
        # bf16 only cast to it, and the products' operands too (the matrix
        # unit multiplies bf16, accumulating in f32).
        run("""
    %herds = transform.structured.match ops{["air.herd"]} in %arg1
        : (!transform.any_op) -> !transform.any_op
    %lin = transform.air.linearize_vectors %herds
        : (!transform.any_op) -> !transform.any_op""")
        # (the vector ones only: an op left to the scalar unit keeps f32)
        casts = {
            _BF16_ONLY: ("", ""),
            "npu.cast_cmpf": ("input_indices = [0, 1]", ""),
            "npu.cast_select": ("input_indices = [1, 2]", "output_indices = [0]"),
        }
        tagged = set()
        for o in _walk(module.operation):
            if not any(
                isinstance(x.type, VectorType) for x in [*o.operands, *o.results]
            ):
                continue
            tag = (
                _BF16_ONLY
                if o.name in _BF16_ONLY_OPS
                else {
                    "arith.cmpf": "npu.cast_cmpf",
                    "arith.select": "npu.cast_select",
                }.get(o.name)
            )
            if tag == "npu.cast_select" and not isinstance(
                VectorType(o.results[0].type).element_type, FloatType
            ):
                tag = None  # (a select of integers: no float to cast)
            if tag:
                o.attributes[tag] = UnitAttr.get(ctx)
                tagged.add(tag)
        script = ""
        for k, tag in enumerate(t for t in casts if t in tagged):
            ins, outs = casts[tag]
            props = ", ".join(x for x in ("target_element_type = bf16", ins, outs) if x)
            script += f"""
    %c{k} = transform.structured.match attributes{{{tag}}} in %arg1
        : (!transform.any_op) -> !transform.any_op
    %cc{k} = transform.air.vector_type_cast %c{k} <{{{props}}}>
        : (!transform.any_op) -> !transform.any_op"""
        if script:
            run(script)
        run(f"""
    %vc = transform.structured.match ops{{["linalg.generic"]}} attributes{{{_VEC_CONTRACT}}} in %arg1
        : (!transform.any_op) -> !transform.any_op
    transform.structured.vectorize %vc : !transform.any_op
    %vfold = transform.structured.match ops{{["func.func"]}} in %arg1
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %vfold {{
      transform.apply_patterns.vector.transfer_permutation_patterns
      transform.apply_patterns.vector.sink_ops
      transform.apply_patterns.vector.reduction_to_contract
      transform.apply_patterns.canonicalization
      transform.apply_patterns.memref.fold_memref_alias_ops
    }} : !transform.any_op
    %vfolded = transform.air.fold_unit_extent_dims %vfold
        : (!transform.any_op) -> !transform.any_op""")
        _fold_cast_round_trips(module)
    # (in either schedule, a product's or not)
    _expand_vector_math(module)


#: math the vector unit has no form of (its transcendentals are exp2 and
#: tanh) that MLIR expands as polynomials in f32 vector arithmetic
_POLYNOMIAL_MATH = (
    "math.log",
    "math.log2",
    "math.log1p",
    "math.asin",
    "math.acos",
    "math.atan",
    "math.atan2",
    "math.cbrt",
    "math.erfc",
    "math.expm1",
)


def _expand_vector_math(module):
    """Expand `module`'s vector math of _POLYNOMIAL_MATH (a log, an asin) as
    polynomials in f32 vector arithmetic, and mark the module for aircc's bf16
    emulation, which runs their multiplies on bf16 inputs and keeps their sums
    in f32. Left as it is, such an op reaches the backend, which has no form of
    it (G_FASIN), or (scalarized) the core's scalar unit, which has no float
    arithmetic and calls a library function for each operation. Run after the
    casts of the bf16-only ops, so that the expansion's ops stay f32."""
    if not any(
        o.name in _POLYNOMIAL_MATH and isinstance(o.results[0].type, VectorType)
        for o in _walk(module.operation)
    ):
        return
    ctx = module.context
    script = """
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(
      %arg1: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["func.func"]} in %arg1
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %f {
      transform.apply_patterns.math.polynomial_approximation
    } : !transform.any_op
    transform.yield
  }
}
"""
    run_transform(Module.parse(script, context=ctx), module)
    # (its fused multiply-adds as vector.fma, the form bf16 emulation takes:
    # bf16 inputs, an f32 accumulator; math.fma's is the same operation, which
    # the cores have no f32 form of)
    from air.dialects import vector

    for f in [o for o in _walk(module.operation) if o.name == "math.fma"]:
        if not isinstance(f.results[0].type, VectorType):
            continue
        with InsertionPoint(f), Location.unknown(ctx):
            v = vector.FMAOp(*f.operands).result
        f.results[0].replace_all_uses_with(v)
        f.erase()
    module.operation.attributes[_BF16_EMULATION] = UnitAttr.get(ctx)


def _fold_cast_round_trips(module):
    """A value of `module` extended and truncated back to its own type
    (truncf(extf(x)), x bf16) is x: an op cast to bf16 (see the casts by tag
    above) extends its result to f32, and the next one cast to bf16 truncates
    it again. Each conversion is an instruction on the core and takes program
    memory, of which a causal attention's two step loops need all there is.
    The extension is dropped when nothing else uses it."""
    for t in [o for o in _walk(module.operation) if o.name == "arith.truncf"]:
        e = _owner(t.operands[0])
        if (
            e is None
            or e.name != "arith.extf"
            or e.operands[0].type != t.results[0].type
        ):
            continue
        t.results[0].replace_all_uses_with(e.operands[0])
        t.erase()
        if not any(True for _ in e.results[0].uses):
            e.erase()


def _uses_value(op, v):
    """Whether `op` or an op nested in it uses value `v`."""
    return any(x == v for o in _walk(op) for x in o.operands)


def _unpack_into_copy_destination(module):
    """An unpack (on buffers) into a buffer that is then copied whole to the
    host's memory, and not used otherwise, becomes one copy of the packed
    buffer, read as it lies, into the destination viewed in the packed
    order (its dims split into blocks, the blocks' dims last): one DMA from
    the core's blocks to the host's rows, its access pattern on the host's
    side (a core tile's DMA takes three dims; a block's 2-D tiles of 2-D
    blocks take four)."""
    from air.dialects import memref

    for u in [o for o in _walk(module.operation) if o.name == "linalg.unpack"]:
        dest = u.operands[1]
        a = _owner(dest)
        if a is None or a.name != "memref.alloc":
            continue
        users = [x.owner for x in dest.uses]
        # (the whole buffer copied, or a part of it from its origin: a tile
        # narrower than the matrix's, its part in it)
        part = None
        for o in users:
            if o.name == "memref.subview" and len(list(o.results[0].uses)) == 1:
                c = next(iter(o.results[0].uses)).owner
                if c.name == "memref.copy" and c.operands[0] == o.results[0]:
                    if not any(_mixed(o, *OFFSETS)) and all(
                        isinstance(x, int) for x in _mixed(o, *SIZES)
                    ):
                        part = o
        copies = [o for o in users if o.name == "memref.copy" and o.operands[0] == dest]
        if part is not None and not copies:
            copies = [next(iter(part.results[0].uses)).owner]
        if len(copies) != 1:
            continue
        copy = copies[0]
        known = [x for x in (u, copy, part) if x is not None]
        if any(o not in known and o.name != "memref.dealloc" for o in users):
            continue
        # (nothing between the unpack and the copy reading or writing the
        # buffer but the part's view, nor touching the packed buffer, which
        # the copy reads in the unpack's place: a write or a dealloc of it
        # there would change what the copy reads)
        ops = [o.operation for o in u.block.operations]
        if copy not in ops or ops.index(copy) < ops.index(u):
            continue
        between = ops[ops.index(u) + 1 : ops.index(copy)]
        if any(
            ((part is None or o != part) and _uses_value(o, dest))
            or _uses_value(o, u.operands[0])
            for o in between
        ):
            continue
        target = copy.operands[1]
        tt = MemRefType(target.type)
        want = MemRefType(copy.operands[0].type).shape
        if tt.shape != want:
            continue
        try:
            strides, _ = tt.get_strides_and_offset()
        except Exception:
            continue
        if "outer_dims_perm" in u.attributes:
            outer_perm = [int(d) for d in u.attributes["outer_dims_perm"]]
        else:
            outer_perm = list(range(tt.rank))
        inner = [int(d) for d in u.attributes["inner_dims_pos"]]
        tiles = [int(t) for t in u.attributes["static_inner_tiles"]]
        tile_of = dict(zip(inner, tiles))
        # (whole tiles only: an unpack drops a partial tile's padding, which
        # the packed buffer's copy would write past the destination)
        if any(tt.shape[d] % t for d, t in tile_of.items()):
            continue
        src = u.operands[0]
        src_t = MemRefType(src.type)
        sizes, view_strides = list(src_t.shape), []
        for k, d in enumerate(outer_perm):
            sizes[k] = tt.shape[d] // tile_of.get(d, 1)
            view_strides.append(strides[d] * tile_of.get(d, 1))
        for d in inner:
            view_strides.append(strides[d])
        with InsertionPoint(copy), Location.unknown(module.context):
            if sizes != list(src_t.shape):
                # (the blocks of the part: from the packed buffer's origin)
                src = memref.subview(src, [0] * len(sizes), sizes, [1] * len(sizes))
            meta = memref.ExtractStridedMetadataOp(target)
            view_t = MemRefType.get(
                sizes,
                tt.element_type,
                Attribute.parse(
                    f"strided<[{', '.join(str(x) for x in view_strides)}], offset: ?>"
                ),
                tt.memory_space,
            )
            view = memref.ReinterpretCastOp(
                view_t,
                target,
                [meta.offset],
                [],
                [],
                static_offsets=[ShapedType.get_dynamic_stride_or_offset()],
                static_sizes=sizes,
                static_strides=view_strides,
            ).result
            memref.CopyOp(src, view)
        copy.erase()
        if part is not None:
            part.erase()
        u.erase()
        for d in [x.owner for x in dest.uses if x.owner.name == "memref.dealloc"]:
            d.erase()
        a.erase()


def _erase_write_only_buffers(module):
    """Erase each buffer of `module` that is only filled (and deallocated),
    never read, with its fills: a core's memory is too small to keep one."""
    for a in [o for o in _walk(module.operation) if o.name == "memref.alloc"]:
        users = [u.owner for u in a.results[0].uses]
        if not users or any(
            u.name not in ("linalg.fill", "memref.dealloc")
            or (u.name == "linalg.fill" and u.operands[0] == a.results[0])
            for u in users
        ):
            continue
        for u in users:
            u.erase()
        a.erase()


def _right_after(op, later):
    """Whether `later` follows `op` in its block with only constants (or
    other ops without memory effects that make no value it reads) between."""
    ops = [o.operation for o in op.block.operations]
    if later not in ops or op not in ops:
        return False
    i, j = ops.index(op), ops.index(later)
    return i < j and all(
        o.name in ("arith.constant", "memref.cast", "memref.reinterpret_cast")
        for o in ops[i + 1 : j]
    )


def _loop_sizes(g):
    """The static extent of each loop of linalg op `g` (from the operands
    that index it)."""
    n = len(list(g.attributes["iterator_types"]))
    sizes = [None] * n
    for x, m in zip(g.operands, g.attributes["indexing_maps"]):
        try:
            shape = ShapedType(x.type).shape
        except ValueError:
            continue
        for j, e in enumerate(AffineMapAttr(m).value.results):
            if isinstance(e, AffineDimExpr) and sizes[e.position] is None:
                sizes[e.position] = shape[j]
    return [1 if s is None else s for s in sizes]


#: mark a packed tile program's products, and its other generics, which
#: are vectorized first
_VEC_CONTRACT = "npu.vec_contract"
_VEC_FIRST = "npu.vec_first"
#: marks a module whose f32 vector arithmetic runs on bf16 inputs (aircc
#: --bf16-emulation)
_BF16_EMULATION = "npu.bf16_emulation"
#: marks a vector op cast to bf16 (the ops the vector unit has in bf16 only,
#: as type_casting.mlir's match_bf16_only_op lists them)
_BF16_ONLY = "npu.cast_bf16"
_BF16_ONLY_OPS = (
    "math.exp",
    "math.tanh",
    "arith.addf",
    "arith.subf",
    "arith.mulf",
    "arith.maxnumf",
    "arith.minnumf",
    "arith.maximumf",
    "arith.minimumf",
    "vector.multi_reduction",
)


def _packed_tiling(module, ctx, lanes):
    """The tiling of a packed tile program's ops (_pack_tile_contractions),
    each tagged with its tile sizes: a product of blocks (rank 6) one block
    product at a time, the matrix unit's; a reduction its reduced dims whole
    and one of everything else; an elementwise op one run of `lanes`
    contiguous elements of a block (its last dims), one of every dim
    before."""
    groups = {}
    for g in [o for o in _walk(module.operation) if o.name == "linalg.generic"]:
        its = [str(t) for t in g.attributes["iterator_types"]]
        reduces = ["reduction" in t for t in its]
        n = len(its)
        if n == 6 and any(reduces):
            sizes = [1, 1, 1, 0, 0, 0]
        elif any(reduces):
            # one of each parallel dim; of the reduced dims, the innermost
            # whole and the outer ones tiled so that a step reduces at most
            # `lanes` elements
            loops = _loop_sizes(g)
            sizes = [1] * n
            left = lanes
            for d in reversed(range(n)):
                if not reduces[d]:
                    continue
                if loops[d] <= left:
                    sizes[d] = 0
                    left //= loops[d]
                else:
                    sizes[d] = max(1, left)
                    left = 1
        else:
            out = RankedTensorType(g.results[0].type) if g.results else None
            shape = (
                list(out.shape)
                if out
                else list(MemRefType(g.operands[len(g.operands) - 1].type).shape)
            )
            last = shape[-1]
            sizes = [1] * n
            if last >= lanes or n == 1:
                sizes[-1] = min(lanes, last)
            else:
                sizes[-1] = last
                sizes[-2] = max(1, lanes // last)
        # (a product vectorized after the rest is made rank 1, so that its
        # operands' f16 reads stay the form emulate_f16 retypes)
        g.attributes[_VEC_CONTRACT if n == 6 and any(reduces) else _VEC_FIRST] = (
            UnitAttr.get(ctx)
        )
        key = tuple(sizes)
        name = f"npu.tile_{'_'.join(str(x) for x in key)}"
        g.attributes[name] = UnitAttr.get(ctx)
        groups[name] = key
    script = ""
    for k, (name, sizes) in enumerate(groups.items()):
        loops = sum(1 for x in sizes if x)
        outs = ", ".join(["!transform.any_op"] * (loops + 1))
        names = ", ".join([f"%tt{k}"] + [f"%tl{k}_{i}" for i in range(loops)])
        script += f"""
    %tg{k} = transform.structured.match ops{{["linalg.generic"]}}
        attributes{{{name}}} in %arg1 : (!transform.any_op) -> !transform.any_op
    {names} = transform.structured.tile_using_for %tg{k} tile_sizes {list(sizes)}
        : (!transform.any_op) -> ({outs})"""
    return script


def _copy_carried_back(module):
    """A loop-carried tile of `module` whose new value is not written over
    it (its old value is read after the new one is computed: a running max
    the step's rescale reads) is copied into it last, after every read of the
    old one: bufferized, the loop then updates its tile in place. (Run right
    before bufferization: canonicalization folds a copy of tensors away.)"""
    from air.dialects import linalg, tensor

    for loop in [o for o in _walk(module.operation) if o.name == "scf.for"]:
        body = loop.regions[0].blocks[0]
        order = {o.operation: i for i, o in enumerate(body.operations)}
        carried = list(body.arguments)[1:]
        yld = list(body.operations)[-1].operation
        for k, v in enumerate(yld.operands):
            if not isinstance(v.type, RankedTensorType) or v == carried[k]:
                continue
            g = _owner(v)
            if g is not None and g.name.startswith("linalg."):
                if g.operands[len(g.operands) - 1] == carried[k]:
                    # Written over the old value, which is still read after:
                    # into a tensor of its own instead (a copy of the old
                    # value, when the op reads its output).
                    later = any(
                        order.get(u.owner.operation, -1) > order.get(g, -1)
                        and u.owner.operation != yld
                        for u in carried[k].uses
                    )
                    if not later:
                        continue
                    out_arg = list(g.regions[0].blocks[0].arguments)[-1]
                    with InsertionPoint(g), Location.unknown(module.context):
                        t = RankedTensorType(v.type)
                        fresh = tensor.EmptyOp(t.shape, t.element_type).result
                        if any(True for _ in out_arg.uses):
                            fresh = linalg.copy(carried[k], outs=[fresh])
                        g.operands[len(g.operands) - 1] = fresh
            with InsertionPoint(yld), Location.unknown(module.context):
                yld.operands[k] = linalg.copy(v, outs=[carried[k]])


#: marks a row reduction `_pack_tile_contractions` packs like its input
_ROW_REDUCE = "npu.row_reduce"
#: marks a loop carrying tiles, for the pack hoisting
_CARRIES_TILES = "npu.carries_tiles"
#: the attributes that make up a pack's (or an unpack's) layout
_PACK_LAYOUT = ("inner_dims_pos", "outer_dims_perm", "static_inner_tiles")


def _pack_layout(op):
    return tuple(
        str(op.attributes[a]) if a in op.attributes else "" for a in _PACK_LAYOUT
    )


def _pack_tile_contractions(module, run, npu_version):
    """Put the products of tiles of a tile program (_detect_tiles) in the
    blocked layout of the cores' matrix unit, and everything they feed or
    are fed by in the same layout, so that no tile is reblocked on a core:
    each product packed in blocks of the unit's shape (as the matmul schedule
    packs its operands); each op reading a tile a product makes (through its
    unpack) packed in the same blocks, in the same order within a block (so
    that the unpack and the op's pack cancel), until none does; the packs
    and unpacks propagated through the rest (upstream's data layout
    propagation); a loop's carried tiles carried packed
    (air.hoist_loop_carried_pack). What is left reblocks a tile from or to
    the host, which the DMAs do."""
    from air.dialects import tensor

    pm, pn, pk = (8, 8, _PACK_K) if npu_version == "npu2" else (4, 4, _PACK_K)
    # A tensor allocated only to be written (an elementwise op's output) is
    # a tensor.empty, which the propagation can rebuild in another layout.
    for a in [
        o for o in _walk(module.operation) if o.name == "bufferization.alloc_tensor"
    ]:
        if len(a.operands) or "memory_space" in a.attributes:
            continue
        t = RankedTensorType(a.results[0].type)
        if not t.has_static_shape:
            continue
        with InsertionPoint(a), Location.unknown(module.context):
            a.results[0].replace_all_uses_with(
                tensor.EmptyOp(t.shape, t.element_type).result
            )
        a.erase()
    propagate = """
    %fp = transform.structured.match ops{["func.func"]} in %arg1
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %fp {
      transform.apply_patterns.linalg.data_layout_propagation
      transform.apply_patterns.tensor.fold_into_pack_and_unpack
      transform.apply_patterns.linalg.fold_pack_unpack_into_empty
      transform.apply_patterns.canonicalization
    } : !transform.any_op
    transform.include @canonicalize_with_cse failures(propagate)
        (%arg1) : (!transform.any_op) -> ()"""
    # (a transpose fused into the reduction or product that reads it)
    run(f"""
    %red = transform.structured.match ops{{["linalg.reduce", "linalg.transpose"]}} in %arg1
        : (!transform.any_op) -> !transform.any_op
    %red_g = transform.structured.generalize %red : (!transform.any_op) -> !transform.any_op
    %f0 = transform.structured.match ops{{["func.func"]}} in %arg1
        : (!transform.any_op) -> !transform.any_op
    %f1 = transform.apply_registered_pass "linalg-fuse-elementwise-ops" to %f0
        : (!transform.any_op) -> !transform.any_op
    %mm = transform.structured.match ops{{["linalg.matmul"]}} in %arg1
        : (!transform.any_op) -> !transform.any_op
    transform.foreach %mm : !transform.any_op {{
    ^bb0(%m: !transform.any_op):
      %p = transform.structured.pack %m packed_sizes = [{pm}, {pn}, {pk}]
          : (!transform.any_op) -> (!transform.any_op)
    }}""" + propagate)
    # A block read from memory in the order it lies there (its last dim the
    # source's contiguous one: the last, or the first of a column-major
    # operand, as tutorial 09's B): the DMA that packs it then moves runs of
    # elements, where the other order would step by one element in an outer
    # dim (a 2-byte step, which a DMA does not take).
    transposes, k = "", 0
    for pack in [o for o in _walk(module.operation) if o.name == "linalg.pack"]:
        src = _owner(pack.operands[0])
        partial = _partial_host_tile(pack.operands[0])
        if partial is not None:
            src = partial[0]  # (a tile narrower than the matrix's: as whole)
        if src is None or src.name != "bufferization.to_tensor":
            continue
        dims = [int(d) for d in pack.attributes["inner_dims_pos"]]
        rank = RankedTensorType(pack.operands[0].type).rank
        if len(dims) != 2 or dims[-1] == _contiguous_dim(src.operands[0], rank):
            continue
        users = [u.owner for u in pack.results[0].uses]
        if len(users) != 1 or users[0].name != "linalg.generic":
            continue
        name = f"{_ROW_REDUCE}_src{k}"
        pack.attributes[name] = UnitAttr.get(module.context)
        users[0].attributes[name] = UnitAttr.get(module.context)
        transposes += f"""
    %sp{k} = transform.structured.match ops{{["linalg.pack"]}} attributes{{{name}}} in %arg1
        : (!transform.any_op) -> !transform.any_op
    %sg{k} = transform.structured.match ops{{["linalg.generic"]}} attributes{{{name}}} in %arg1
        : (!transform.any_op) -> !transform.any_op
    %spc{k}, %spp{k}, %spu{k} = transform.structured.pack_transpose %sp{k} with_compute_op(%sg{k})
        inner_perm = [1, 0] : (!transform.any_op, !transform.any_op)
        -> (!transform.any_op, !transform.any_op, !transform.any_op)"""
        k += 1
    if transposes:
        run(transposes + propagate)
    _pack_partial_tiles(module)
    _zero_window_starts(module)
    for _ in range(4):
        if not _pack_readers_of_unpacks(module, run):
            break
        run(propagate)
    _dump_stage(module, "propagated")
    # (the loops carrying tiles: a persistent program's loop over its tiles
    # carries only their index)
    for lp in _walk(module.operation):
        if lp.name == "scf.for" and any(
            isinstance(r.type, RankedTensorType) for r in lp.results
        ):
            lp.attributes[_CARRIES_TILES] = UnitAttr.get(module.context)
    run(f"""
    %loops = transform.structured.match ops{{["scf.for"]}} attributes{{{_CARRIES_TILES}}} in %arg1
        : (!transform.any_op) -> !transform.any_op
    transform.foreach %loops : !transform.any_op {{
    ^bb0(%l: !transform.any_op):
      %lp, %hp = transform.air.hoist_loop_carried_pack %l
          : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    }}
    transform.include @canonicalize_with_cse failures(propagate)
        (%arg1) : (!transform.any_op) -> ()""")
    for lp in _walk(module.operation):
        if _CARRIES_TILES in lp.attributes:
            del lp.attributes[_CARRIES_TILES]
    # (the ops after the loop, now reading its results' unpacks)
    for _ in range(4):
        if not _pack_readers_of_unpacks(module, run):
            break
        run(propagate)
    _rank1_packs_to_reshapes(module)
    # (a block loop-invariant tile, as the q a loop multiplies by every
    # step's keys, packed once: one transfer to the core, not one a step)
    # out of the step loop only (not out of the forall: what it holds is
    # the core's)
    run("""
    %fl = transform.structured.match ops{["scf.for"]} in %arg1
        : (!transform.any_op) -> !transform.any_op
    transform.apply_licm to %fl : !transform.any_op""")
    _merge_alike_packs(module)


def _transposed_b_operands(module):
    """In `module`, the B of each matmul a tile buffer filled by copies from
    views whose first dim (K) is the contiguous one (a column-major B, as
    tutorial 09's), read as a tensor (sliced and padded for a K tail): B
    filled in the views' order instead, a buffer of the transposed shape
    (N x K), its slice and padding transposed, and read transposed by the
    matmul (its indexing maps). The DMAs filling it then move runs of
    elements; into a K x N buffer they would step by one element (a 2-byte
    step, which a DMA does not take). Every matmul's B or none, so that a
    K tail's B is laid out as the loop's. Whether they were."""
    d = [AffineDimExpr.get(x, module.context) for x in range(3)]
    maps = lambda b_dims: ArrayAttr.get(  # noqa: E731
        [
            AffineMapAttr.get(AffineMap.get(3, 0, [d[0], d[2]])),
            AffineMapAttr.get(AffineMap.get(3, 0, [d[i] for i in b_dims])),
            AffineMapAttr.get(AffineMap.get(3, 0, [d[0], d[1]])),
        ]
    )
    chains = []
    for mm in [o for o in _walk(module.operation) if o.name == "linalg.matmul"]:
        if str(mm.attributes["indexing_maps"]) != str(maps([2, 1])):
            return False
        chain = _column_major_b(mm)
        if chain is None:
            return False
        chains.append(chain)
    if not chains:
        return False
    with Location.unknown(module.context):
        for chain in chains:
            _transpose_b(chain)
            chain["matmul"].attributes["indexing_maps"] = maps([1, 2])
    return True


def _static_view(op):
    """The static offsets, sizes and strides of `op` (a subview or a slice),
    or None when one is dynamic or a stride is not 1."""
    if len(op.operands) != 1:
        return None
    vals = [
        list(DenseI64ArrayAttr(op.attributes[a])) for a, _ in (OFFSETS, SIZES, STRIDES)
    ]
    if any(x != 1 for x in vals[2]):
        return None
    return vals


def _column_major_b(mm):
    """The B of matmul `mm` as `_transposed_b_operands` takes it: {"matmul",
    "tensor" (the to_tensor), "slice", "pad" (or None), "alloc", "views" (the
    buffer's subviews, outer first), "copies"}; None when B is not such a
    buffer, or a copy into it is not from a view with K contiguous."""
    chain = _column_major_tile(mm.operands[1])
    return None if chain is None else {"matmul": mm, **chain}


def _column_major_tile(v):
    """`_column_major_b` of a 2-D tensor `v` read from a tile buffer (without
    "matmul"): None when it is not such a buffer, or a copy into it is not
    from a view whose first dim is the contiguous one."""
    pad = _owner(v)
    if pad is not None and pad.name == "tensor.pad":
        if len(pad.operands) != 1 or len(list(pad.results[0].uses)) != 1:
            return None
        v = pad.operands[0]
    else:
        pad = None
    cut = _owner(v)
    if cut is not None and cut.name == "tensor.extract_slice":
        if _static_view(cut) is None:
            return None
        v = cut.operands[0]
    else:
        cut = None
    tt = _owner(v)
    if tt is None or tt.name != "bufferization.to_tensor":
        return None
    if len(list(tt.results[0].uses)) != 1:
        return None
    a = _owner(tt.operands[0])
    if a is None or a.name != "memref.alloc" or len(a.operands):
        return None
    t = MemRefType(a.results[0].type)
    if t.rank != 2 or not t.has_static_shape:
        return None
    views, copies = [], []

    def visit(buf):
        for u in buf.uses:
            o = u.owner.operation
            if o == tt or o.name == "memref.dealloc":
                continue
            if o.name == "memref.copy" and u.operand_number == 1:
                copies.append(o)
            elif o.name == "memref.subview" and u.operand_number == 0:
                if _static_view(o) is None:
                    return False
                views.append(o)
                if not visit(o.results[0]):
                    return False
            else:
                return False
        return True

    if not visit(a.results[0]) or not copies:
        return None
    if any(_contiguous_dim(c.operands[0], 2) != 0 for c in copies):
        return None
    return {
        "tensor": tt,
        "slice": cut,
        "pad": pad,
        "alloc": a,
        "views": views,
        "copies": copies,
    }


def _transpose_b(chain):
    """Rewrite one `_column_major_b` chain transposed (see
    `_transposed_b_operands`)."""
    from air.dialects import memref

    a = chain["alloc"]
    t = MemRefType(a.results[0].type)
    k, n = t.shape
    swap = lambda xs: [xs[1], xs[0]]  # noqa: E731
    with InsertionPoint(a):
        buf_t = memref.AllocOp(
            MemRefType.get([n, k], t.element_type, memory_space=t.memory_space),
            [],
            [],
        ).result
    # (the K tail's marks: the schedule gives the loop and the tail one
    # staging buffer each, L2_MARKS)
    for mark in L2_MARKS.values():
        if mark in a.attributes:
            _owner(buf_t).attributes[mark] = UnitAttr.get()
    new = {a.results[0]: buf_t}
    for v in chain["views"]:
        offs, sizes, _ = _static_view(v)
        with InsertionPoint(v):
            new[v.results[0]] = memref.subview(
                new[v.operands[0]], swap(offs), swap(sizes), [1, 1]
            )
    for c in chain["copies"]:
        src = c.operands[0]
        st = MemRefType(src.type)
        (s0, s1), off = st.get_strides_and_offset()
        o = "?" if off == ShapedType.get_dynamic_stride_or_offset() else off
        with InsertionPoint(c):
            src_t = memref.TransposeOp(
                MemRefType.get(
                    swap(st.shape),
                    st.element_type,
                    Attribute.parse(f"strided<[{s1}, {s0}], offset: {o}>"),
                    st.memory_space,
                ),
                src,
                AffineMapAttr.get(AffineMap.get_permutation([1, 0])),
            ).result
        c.operands[0] = src_t
        c.operands[1] = new[c.operands[1]]
    tt = chain["tensor"]
    tt.operands[0] = buf_t
    tt.results[0].set_type(RankedTensorType.get([n, k], t.element_type))
    cut, pad = chain["slice"], chain["pad"]
    if cut is not None:
        offs, sizes, strides = _static_view(cut)
        for (name, _), xs in zip((OFFSETS, SIZES, STRIDES), (offs, sizes, strides)):
            cut.attributes[name] = DenseI64ArrayAttr.get(swap(xs))
        cut.results[0].set_type(RankedTensorType.get(swap(sizes), t.element_type))
    if pad is not None:
        for name in ("static_low", "static_high"):
            pad.attributes[name] = DenseI64ArrayAttr.get(
                swap(list(DenseI64ArrayAttr(pad.attributes[name])))
            )
        shape = RankedTensorType(pad.results[0].type).shape
        pad.results[0].set_type(RankedTensorType.get(swap(shape), t.element_type))
    for u in list(a.results[0].uses):
        if u.owner.operation.name == "memref.dealloc":
            u.owner.operation.operands[0] = buf_t
    for v in reversed(chain["views"]):
        v.erase()
    a.erase()


def _contiguous_dim(buf, rank):
    """The dim of memref `buf` (of `rank` dims) whose elements are next to
    one another: the one of stride 1, the last when none is known to be."""
    t = MemRefType(buf.type)
    try:
        strides, _ = t.get_strides_and_offset()
    except ValueError:
        return rank - 1
    unit = [d for d, x in enumerate(strides) if x == 1]
    return unit[0] if len(unit) == 1 else rank - 1


def _partial_host_tile(v):
    """When tensor `v` is a tile of which a part, from its origin, comes from
    the host and the rest is a fill (as `_read_tiles_from_source` leaves a
    tile narrower than the matrix's: the matrix narrower than a tile, or K
    shorter than a step): (the part's to_tensor, its sizes, the fill's
    value); None otherwise."""
    ins = _owner(v)
    if ins is None or ins.name != "tensor.insert_slice" or len(ins.operands) != 2:
        return None
    tt, fill = _owner(ins.operands[0]), _owner(ins.operands[1])
    if tt is None or tt.name != "bufferization.to_tensor":
        return None
    if fill is None or fill.name != "linalg.fill":
        return None
    offs, sizes = (
        list(DenseI64ArrayAttr(ins.attributes[a])) for a, _ in (OFFSETS, SIZES)
    )
    if DYNAMIC in offs + sizes or any(offs):
        return None
    return tt, sizes, fill.operands[0]


def _pack_partial_tiles(module):
    """Pack each tile of `module` partly read from the host
    (`_partial_host_tile`) as the host's whole tiles are: from the host into
    the packed layout, the rest of the packed tile filled with the fill's
    value. Along each partial dim the part is the blocks the host fills
    whole and the block it fills in part (its inner tile the extent in it),
    so the DMAs move the host's elements into the packed layout; packing the
    tile on the core would take a buffer of its own, and a copy from it a
    core's DMA does not take. Only the rest is filled: the core writes what
    no DMA does, so it need not wait for a DMA filling the tile again (whose
    lock it does not hold while it fills)."""
    from air.dialects import bufferization, linalg, memref, tensor

    for pack in [o for o in _walk(module.operation) if o.name == "linalg.pack"]:
        found = _partial_host_tile(pack.operands[0])
        # (no padding value: the source and the destination only)
        if found is None or len(pack.operands) != 2:
            continue
        tt, extents, value = found
        dims = [int(x) for x in pack.attributes["inner_dims_pos"]]
        tiles = [int(x) for x in pack.attributes["static_inner_tiles"]]
        rank = len(extents)
        perm = (
            [int(x) for x in pack.attributes["outer_dims_perm"]]
            if "outer_dims_perm" in pack.attributes
            else list(range(rank))
        )
        if sorted(dims) != list(range(rank)):
            continue
        out_t = RankedTensorType(pack.results[0].type)
        elem = out_t.element_type
        view = tt.operands[0]
        # per dim: (start, size, inner tile) of the whole blocks, the rest
        pieces = []
        for d in range(rank):
            tile = tiles[dims.index(d)]
            whole, rest = extents[d] // tile * tile, extents[d] % tile
            pieces.append(
                [(a, n, t) for a, n, t in ((0, whole, tile), (whole, rest, rest)) if n]
            )
        ctx = module.context
        with InsertionPoint(pack), Location.unknown(ctx):
            # (a tensor of its own, not one CSE would share with another
            # tile's: the tail's and the steps' would then be one, which
            # bufferizing copies for each)
            packed = bufferization.AllocTensorOp(out_t, []).result
            for offs, sizes in _packed_rest(extents, dims, tiles, perm, out_t.shape):
                rest = linalg.fill(value, outs=[tensor.empty(sizes, elem)])
                packed = tensor.insert_slice(
                    rest, packed, [], [], [], offs, sizes, [1] * len(sizes)
                )
            for combo in itertools.product(*pieces):
                offs = [a for a, _, _ in combo]
                sizes = [n for _, n, _ in combo]
                part = memref.subview(view, offs, sizes, [1] * rank)
                src = bufferization.ToTensorOp(
                    RankedTensorType.get(sizes, elem), part, restrict=True
                ).result
                ptiles = [combo[d][2] for d in dims]
                pshape = [0] * (2 * rank)
                at = [0] * (2 * rank)
                for d in range(rank):
                    pshape[perm.index(d)] = sizes[d] // combo[d][2]
                    at[perm.index(d)] = offs[d] // tiles[dims.index(d)]
                    pshape[rank + dims.index(d)] = combo[d][2]
                # (packed into its place in the tile, which bufferizes in
                # place: the DMA writes there)
                place = tensor.ExtractSliceOp(
                    RankedTensorType.get(pshape, elem),
                    packed,
                    [],
                    [],
                    [],
                    DenseI64ArrayAttr.get(at),
                    DenseI64ArrayAttr.get(pshape),
                    DenseI64ArrayAttr.get([1] * len(pshape)),
                ).result
                p = linalg.pack(
                    src,
                    place,
                    dims,
                    ptiles,
                    outer_dims_perm=(
                        perm if "outer_dims_perm" in pack.attributes else None
                    ),
                )
                packed = tensor.insert_slice(
                    p, packed, [], [], [], at, pshape, [1] * len(pshape)
                )
            if _ZERO_FIRST_K in tt.attributes:
                packed = _window_start_zeroed(packed, tt, pack)
        pack.results[0].replace_all_uses_with(packed)
        pack.erase()


def _packed_rest(extents, dims, tiles, perm, shape):
    """The boxes (offsets, sizes) of a packed tile of `shape` (packed with
    inner dims `dims`, inner tiles `tiles` and outer order `perm`) that lie
    outside its first `extents` along each dim of the tile: the rest of a
    tile the host fills that part of. Per dim, the part is whole blocks and
    the first elements of the next, its rest the other elements of that
    block and the blocks after; outside the part is outside it along some
    dim, inside it along the dims before."""
    rank = len(extents)
    inside, outside = [], []
    for d in range(rank):
        t, e = tiles[dims.index(d)], extents[d]
        n = shape[perm.index(d)]
        q, r = divmod(e, t)
        # (outer offset, outer size, inner offset, inner size)
        inside.append([b for b in ((0, q, 0, t), (q, 1, 0, r)) if b[1] and b[3]])
        if r:
            out = [(q, 1, r, t - r), (q + 1, n - q - 1, 0, t)]
        else:
            out = [(q, n - q, 0, t)]
        outside.append([b for b in out if b[1] > 0])
    boxes = []
    for d in range(rank):
        for out in outside[d]:
            for before in itertools.product(*inside[:d]):
                offs, sizes = [0] * (2 * rank), list(shape)
                for j, (oo, on, io, isz) in enumerate(list(before) + [out]):
                    offs[perm.index(j)], sizes[perm.index(j)] = oo, on
                    offs[rank + dims.index(j)], sizes[rank + dims.index(j)] = io, isz
                boxes.append((offs, sizes))
    return boxes


def _copy_straight_into_place(module):
    """A buffer of `module` filled by one copy (or pack) from the host's
    memory and only copied on into a view of another buffer (a part of a
    tile narrower than the matrix's, `_pack_partial_tiles`): the first made
    to write that view instead, and the buffer dropped. (At the second's
    place: the tile is filled before; the host's memory, which a core does
    not write, is the same there.)"""
    for a in [o for o in _walk(module.operation) if o.name == "memref.alloc"]:
        buf = a.results[0]
        into, outof, other = [], [], False
        for u in buf.uses:
            o = u.owner.operation
            if o.name in ("memref.copy", "linalg.pack") and u.operand_number == 1:
                into.append(o)  # (a pack: from the host into the layout)
            elif o.name == "memref.copy" and u.operand_number == 0:
                outof.append(o)
            elif o.name != "memref.dealloc":
                other = True
        if other or len(into) != 1 or len(outof) != 1:
            continue
        first, second = into[0], outof[0]
        root = _owner(_views(first.operands[0])[0])
        if root is None or root.name != "memref.reinterpret_cast":
            continue  # (not from the host)
        if first.parent != second.parent:
            continue
        first.move_before(second)
        first.operands[1] = second.operands[1]
        second.erase()
        for u in list(buf.uses):
            u.owner.operation.erase()
        a.erase()


def _merge_alike_packs(module):
    """Make each pack of one tensor into one layout once. A loop-invariant
    tile that several loops one after another read (a causal attention's q,
    the blocks of keys before its diagonal and then those on it) is packed
    in each and hoisted ahead of each, and each pack would be a transfer to
    the core of its own. Only packs into an empty tensor, in one block: the
    first then comes before the others."""
    kept = []
    for p in [o for o in _walk(module.operation) if o.name == "linalg.pack"]:
        dest = _owner(p.operands[1])
        if len(p.operands) != 2 or dest is None or dest.name != "tensor.empty":
            continue
        same = next(
            (
                k
                for k in kept
                if k.operands[0] == p.operands[0]
                and k.results[0].type == p.results[0].type
                and _pack_layout(k) == _pack_layout(p)
                and k.operation.block == p.operation.block
            ),
            None,
        )
        if same is None:
            kept.append(p)
            continue
        p.results[0].replace_all_uses_with(same.results[0])
        p.erase()


def _rank1_packs_to_reshapes(module):
    """A pack of a 1-D tensor into whole blocks, or an unpack to one, is a
    reshape: [n] and [n / t, t] lie in memory alike. Rewritten as one, so
    that it moves nothing (an unpack before a store would otherwise be a
    copy between two buffers of the core)."""
    from air.dialects import tensor

    for o in list(_walk(module.operation)):
        if o.name not in ("linalg.pack", "linalg.unpack"):
            continue
        if "outer_dims_perm" in o.attributes or len(o.operands) != 2:
            continue
        flat, blocked = (
            (o.operands[0], o.results[0])
            if o.name == "linalg.pack"
            else (o.results[0], o.operands[0])
        )
        ft, bt = RankedTensorType(flat.type), RankedTensorType(blocked.type)
        if ft.rank != 1 or bt.rank != 2 or ft.shape[0] != bt.shape[0] * bt.shape[1]:
            continue
        with InsertionPoint(o), Location.unknown(module.context):
            i64 = IntegerType.get_signless(64)
            reassoc = ArrayAttr.get(
                [ArrayAttr.get([IntegerAttr.get(i64, d) for d in (0, 1)])]
            )
            if o.name == "linalg.pack":
                r = tensor.ExpandShapeOp(
                    bt, o.operands[0], reassoc, [], bt.shape
                ).result
            else:
                r = tensor.CollapseShapeOp(ft, o.operands[0], reassoc).result
        o.results[0].replace_all_uses_with(r)
        o.erase()


def _pack_readers_of_unpacks(module, run):
    """Pack each linalg.generic of `module` that reads an unpack (and is not
    packed itself) in the unpack's blocks: each of its loops in the tile of
    the dim it indexes the unpack with. Then each pack one reads from an
    unpack, if its blocks are in another order, transposed to the unpack's.
    Whether any was packed."""
    marked = {}
    for g in _walk(module.operation):
        if g.name != "linalg.generic" or _ROW_REDUCE in g.attributes:
            continue
        n_ins = len(g.operands) - len(g.results)
        maps = list(g.attributes["indexing_maps"])
        n_loops = len(list(g.attributes["iterator_types"]))
        for k, x in enumerate(list(g.operands)[:n_ins]):
            u = _owner(x)
            if u is None or u.name != "linalg.unpack":
                continue
            amap = AffineMapAttr(maps[k]).value
            dims = [int(d) for d in u.attributes["inner_dims_pos"]]
            tiles = [int(t) for t in u.attributes["static_inner_tiles"]]
            sizes = [0] * n_loops
            for j, e in enumerate(amap.results):
                if j in dims and isinstance(e, AffineDimExpr):
                    sizes[e.position] = tiles[dims.index(j)]
            if any(sizes):
                marked[g] = sizes
                break
    if not marked:
        return False
    body = ""
    for k, (g, sizes) in enumerate(marked.items()):
        name = f"{_ROW_REDUCE}_g{k}"
        g.attributes[name] = UnitAttr.get(module.context)
        body += f"""
    %r{k} = transform.structured.match ops{{["linalg.generic"]}} attributes{{{name}}} in %arg1
        : (!transform.any_op) -> !transform.any_op
    %p{k} = transform.structured.pack %r{k} packed_sizes = {sizes}
        : (!transform.any_op) -> (!transform.any_op)
    transform.annotate %p{k} "{_ROW_REDUCE}" : !transform.any_op"""
    run(body)
    transposes = ""
    k = 0
    for g in list(_walk(module.operation)):
        if g.name != "linalg.generic" or _ROW_REDUCE not in g.attributes:
            continue
        n_ins = len(g.operands) - len(g.results)
        for x in list(g.operands)[:n_ins]:
            pack = _owner(x)
            if pack is None or pack.name != "linalg.pack":
                continue
            u = _owner(pack.operands[0])
            if u is None or u.name != "linalg.unpack":
                continue
            have = [int(d) for d in pack.attributes["inner_dims_pos"]]
            want = [int(d) for d in u.attributes["inner_dims_pos"]]
            if sorted(have) != sorted(want) or have == want:
                continue
            perm = [have.index(d) for d in want]
            name = f"{_ROW_REDUCE}_t{k}"
            pack.attributes[name] = UnitAttr.get(module.context)
            g.attributes[name] = UnitAttr.get(module.context)
            transposes += f"""
    %pk{k} = transform.structured.match ops{{["linalg.pack"]}} attributes{{{name}}} in %arg1
        : (!transform.any_op) -> !transform.any_op
    %g{k} = transform.structured.match ops{{["linalg.generic"]}} attributes{{{name}}} in %arg1
        : (!transform.any_op) -> !transform.any_op
    %pc{k}, %pp{k}, %pu{k} = transform.structured.pack_transpose %pk{k} with_compute_op(%g{k})
        inner_perm = {perm} : (!transform.any_op, !transform.any_op)
        -> (!transform.any_op, !transform.any_op, !transform.any_op)"""
            k += 1
    if transposes:
        run(transposes)
    return True


def _dump_stage(module, name):
    """With AMD_TRITON_NPU_DUMP_STAGES set, `module` written to that
    directory as `name`.mlir (a schedule's intermediate IR)."""
    d = os.environ.get("AMD_TRITON_NPU_DUMP_STAGES")
    if d:
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, f"{name}.mlir"), "w") as f:
            f.write(str(module))


def _one_empty_per_op(module):
    """Give each linalg op of `module` writing into a tensor.empty that other
    ops write into too an empty of its own: bufferized, a shared one is one
    buffer, which an op may then overwrite while the copy out of what the
    one before it wrote there still reads it."""
    for e in [o for o in _walk(module.operation) if o.name == "tensor.empty"]:
        users = [
            u for u in e.results[0].uses if u.owner.operation.name.startswith("linalg.")
        ]
        for u in users[1:]:
            fresh = e.clone(InsertionPoint(u.owner.operation))
            u.owner.operation.operands[u.operand_number] = fresh.results[0]


def _read_tiles_from_source(module):
    """A tile buffer of `module` only read as a tensor, filled by one copy
    from the host: the tensor read from the copy's source instead, so that
    the schedule brings it to the core a chunk at a time. A buffer filled
    with a value and then copied into its first rows (a partial tile, the
    rest padding) becomes that value's tile with the source inserted into
    those rows."""
    from air.dialects import bufferization, linalg, tensor

    for a in [o for o in _walk(module.operation) if o.name == "memref.alloc"]:
        buf = a.results[0]
        t = MemRefType(buf.type)
        if t.rank != 2 or not t.has_static_shape:
            continue
        tensors, fills, parts, copies, other = [], [], [], [], False
        for u in buf.uses:
            o = u.owner.operation
            if o.name == "bufferization.to_tensor":
                tensors.append(o)
            elif o.name == "linalg.fill" and u.operand_number == 1:
                fills.append(o)
            elif o.name == "memref.copy" and u.operand_number == 1:
                copies.append(o)
            elif o.name == "memref.subview":
                parts.append(o)
            else:
                other = True
        if other or not tensors:
            continue
        if not fills and not parts and len(copies) == 1:
            src = copies[0].operands[0]
            if MemRefType(src.type).shape != t.shape:
                continue
            for x in tensors:
                x.operands[0] = src
                if "writable" in x.attributes:
                    del x.attributes["writable"]  # (the host's input)
            copies[0].erase()
            a.erase()
            continue
        if len(fills) != 1 or len(parts) != 1 or copies:
            continue
        part = parts[0]
        into = [u.owner.operation for u in part.results[0].uses]
        if len(into) != 1 or into[0].name != "memref.copy":
            continue
        rows = _mixed(part, *SIZES)
        if _mixed(part, *OFFSETS) != [0, 0] or not all(
            isinstance(x, int) for x in rows
        ):
            continue
        # (a part from the origin along any dims: rows past the matrix's, a
        # K shorter than a step)
        if not all(0 < r <= n for r, n in zip(rows, t.shape)) or list(rows) == list(
            t.shape
        ):
            continue
        copy, fill = into[0], fills[0]
        src = copy.operands[0]
        with InsertionPoint(tensors[0]), Location.unknown():
            loaded = bufferization.ToTensorOp(
                RankedTensorType.get(rows, t.element_type), src, restrict=True
            ).result
            for mark in (_ZERO_FIRST_K, _K_DIM):
                if mark in tensors[0].attributes:
                    _owner(loaded).attributes[mark] = tensors[0].attributes[mark]
            empty = tensor.EmptyOp(t.shape, t.element_type).result
            padded = linalg.fill(fill.operands[0], outs=[empty])
            whole = tensor.InsertSliceOp(
                loaded,
                padded,
                [],
                [],
                [],
                DenseI64ArrayAttr.get([0, 0]),
                DenseI64ArrayAttr.get(rows),
                DenseI64ArrayAttr.get([1, 1]),
            ).result
        for x in tensors:
            x.results[0].replace_all_uses_with(whole)
            x.erase()
        copy.erase()
        part.erase()
        fill.erase()
        a.erase()


def _fold_slices_of_inserts(module):
    """Each static extract_slice of `module` taken from a static insert_slice
    reads, when its window lies within the inserted part, from the part, and
    when it misses it, from what it was inserted into (a split op's parts of
    a partial tile: the rows from the host, and the padding past them)."""
    from air.dialects import tensor

    def window(o):
        offs, sizes = _mixed(o, *OFFSETS), _mixed(o, *SIZES)
        if not all(isinstance(v, int) for v in offs + sizes):
            return None
        if _mixed(o, *STRIDES) != [1] * len(offs):
            return None
        return offs, sizes

    for e in [o for o in _walk(module.operation) if o.name == "tensor.extract_slice"]:
        ins = _owner(e.operands[0])
        if ins is None or ins.name != "tensor.insert_slice":
            continue
        we, wi = window(e), window(ins)
        if we is None or wi is None:
            continue
        (eo, es), (io, isz) = we, wi
        inside = all(i <= a and a + n <= i + m for a, n, i, m in zip(eo, es, io, isz))
        apart = any(a + n <= i or i + m <= a for a, n, i, m in zip(eo, es, io, isz))
        if not inside and not apart:
            continue
        src = ins.operands[0] if inside else ins.operands[1]
        offs = [a - i for a, i in zip(eo, io)] if inside else eo
        with InsertionPoint(e), Location.unknown():
            new = tensor.ExtractSliceOp(
                e.results[0].type,
                src,
                [],
                [],
                [],
                DenseI64ArrayAttr.get(offs),
                DenseI64ArrayAttr.get(es),
                DenseI64ArrayAttr.get([1] * len(es)),
            ).result
        e.results[0].replace_all_uses_with(new)
        e.erase()
    # A slice of a fill is a fill of the slice's shape, which fusion folds
    # into the op reading it.
    from air.dialects import linalg

    for e in [o for o in _walk(module.operation) if o.name == "tensor.extract_slice"]:
        fill = _owner(e.operands[0])
        if fill is None or fill.name != "linalg.fill":
            continue
        t = RankedTensorType(e.results[0].type)
        if not t.has_static_shape:
            continue
        with InsertionPoint(e), Location.unknown():
            empty = tensor.EmptyOp(t.shape, t.element_type).result
            new = linalg.fill(fill.operands[0], outs=[empty])
        e.results[0].replace_all_uses_with(new)
        e.erase()


def _host_streams(module):
    """The 2-D ops of `module` reading tiles from the host's memory: (op, its
    tile's shape, the rows of them from there (the tile's height but for a
    partial tile), the positions of those inputs)."""
    streams = []
    for g in [o for o in _walk(module.operation) if o.name == "linalg.generic"]:
        if len(g.results) != 1 or RankedTensorType(g.results[0].type).rank != 2:
            continue
        shape = RankedTensorType(g.results[0].type).shape
        host = [
            (k, _host_rows(x))
            for k, x in enumerate(list(g.operands)[:-1])
            if _host_rows(x) is not None
        ]
        if not host:
            continue
        loaded = min(n for _, n in host)
        if any(n not in (loaded, shape[0]) for _, n in host):
            continue  # (partial tiles of different heights)
        streams.append((g, shape, loaded, [k for k, _ in host]))
    return streams


def _host_rows(x):
    """When tensor `x` is a tile read from the host's memory (see
    _read_tiles_from_source), how many of its rows come from there (the rest
    padding); None otherwise."""
    o = _owner(x)
    if o is not None and o.name == "tensor.extract_slice":
        # (a part of a whole tile, as a split leaves it)
        offs, sizes = _mixed(o, *OFFSETS), _mixed(o, *SIZES)
        whole = _host_rows(o.operands[0])
        if whole is None or not all(isinstance(v, int) for v in offs + sizes):
            return None
        if whole != RankedTensorType(o.operands[0].type).shape[0]:
            return None
        return sizes[0]
    if o is not None and o.name == "tensor.insert_slice":
        loaded = _host_rows(o.operands[0])
        sizes = _mixed(o, *SIZES)
        if (
            loaded is None
            or _mixed(o, *OFFSETS) != [0, 0]
            or not isinstance(sizes[0], int)
        ):
            return None
        fill = _owner(o.operands[1])
        if fill is None or fill.name != "linalg.fill":
            return None
        return sizes[0]
    if o is None or o.name != "bufferization.to_tensor":
        return None
    root = _owner(_views(o.operands[0])[0])
    if root is None or root.name != "memref.reinterpret_cast":
        return None
    return RankedTensorType(x.type).shape[0]


def _bits(t):
    """The bit width of the element type of shaped type `t`."""
    e = ShapedType(t).element_type
    return e.width if hasattr(e, "width") else 32


#: the most chunks a tile is streamed from the host in: each is a transfer,
#: and a core's transfers share its 16 buffer descriptors
_TILE_CHUNKS = 4
#: marks the ops of a tile loop streamed from the host (_schedule_tiles)
_TILE_STREAM = "npu.tile_stream"
#: marks a generic by the rank of its tile (_schedule_tiles)
_TILE_RANK = {1: "npu.tile_1d", 2: "npu.tile_2d"}


def _reciprocal_of_broadcast_divisor(module):
    """An elementwise op of a packed tile program dividing by a value
    broadcast along some of its dims (an attention's output by its rows' sums
    of weights) multiplies by that value's reciprocal instead, computed once
    for each element of the value rather than for each element divided. The
    cores have no vector division: each lane's quotient is a call, a / b as a
    times the reciprocal of b (and the multiply then runs on the vector unit,
    on bf16 inputs, as an attention's normalization does in its reference,
    npu_precision.attention_reference)."""
    from air.dialects import arith, linalg, tensor

    for g in [o for o in _walk(module.operation) if o.name == "linalg.generic"]:
        if len(g.results) != 1 or any(
            str(t) != "#linalg.iterator_type<parallel>"
            for t in g.attributes["iterator_types"]
        ):
            continue
        maps = [AffineMapAttr(m).value for m in g.attributes["indexing_maps"]]
        block = g.regions[0].blocks[0]
        args = list(block.arguments)
        n_in = len(g.operands) - 1
        divs = [o for o in block.operations if o.operation.name == "arith.divf"]
        if len(divs) != 1:
            continue
        div = divs[0]
        b = div.operands[1]
        if not isinstance(b, BlockArgument) or b.owner != block:
            continue
        k = b.arg_number
        if (
            k >= n_in
            or len(maps[k].results) >= maps[k].n_dims
            or div.operands[0] == b
            or any(u.owner != div.operation for u in b.uses)
        ):
            continue
        l = g.operands[k]
        t = RankedTensorType(l.type)
        if not isinstance(t.element_type, FloatType) or t.element_type != b.type:
            continue
        ctx = module.context
        with InsertionPoint(g), Location.unknown(ctx):
            empty = tensor.EmptyOp(t.shape, t.element_type).result
            ident = AffineMap.get_identity(t.rank)
            par = Attribute.parse("#linalg.iterator_type<parallel>")
            r = linalg.GenericOp(
                [t],
                [l],
                [empty],
                ArrayAttr.get([AffineMapAttr.get(ident)] * 2),
                ArrayAttr.get([par] * t.rank),
            )
            rb = r.regions[0].blocks.append(t.element_type, t.element_type)
            with InsertionPoint(rb):
                one = arith.ConstantOp(t.element_type, 1.0).result
                q = arith.DivFOp(one, rb.arguments[0]).result
                linalg.YieldOp([q])
        g.operands[k] = r.results[0]
        with InsertionPoint(div), Location.unknown(ctx):
            m = arith.MulFOp(div.operands[0], b).result
        div.results[0].replace_all_uses_with(m)
        div.erase()


def _write_carried_in_place(module):
    """An elementwise op of `module` that writes a fresh tensor and reads one
    of the same type that nothing reads after it (an accumulator: a loop's
    carried tile it yields, or the last read of a value) writes its result
    into that one instead: bufferized, it updates the tile in place. The
    tile has to be read where each element is written (the same indexing
    map as the result); the op's other inputs may be broadcasts (a row's
    scale of a tile)."""

    def in_place(g, k):
        """Whether `g` may write its result over its input `k`."""
        maps = [str(m) for m in g.attributes["indexing_maps"]]
        out_arg = list(g.regions[0].blocks[0].arguments)[-1]
        return (
            len(g.results) == 1
            and set(str(t) for t in g.attributes["iterator_types"])
            == {"#linalg.iterator_type<parallel>"}
            and maps[k] == maps[-1]
            and not any(True for _ in out_arg.uses)
        )

    for loop in [o for o in _walk(module.operation) if o.name == "scf.for"]:
        body = loop.regions[0].blocks[0]
        carried = list(body.arguments)[1:]
        yld = list(body.operations)[-1].operation
        for k, v in enumerate(yld.operands):
            g = _owner(v)
            if g is None or g.name != "linalg.generic":
                continue
            ins = list(g.operands)[:-1]
            if carried[k] not in ins or carried[k].type != g.results[0].type:
                continue
            if in_place(g, ins.index(carried[k])):
                g.operands[len(g.operands) - 1] = carried[k]
    for g in [o for o in _walk(module.operation) if o.name == "linalg.generic"]:
        out = _owner(g.operands[len(g.operands) - 1])
        if out is None or out.name != "tensor.empty":
            continue
        for k, x in enumerate(list(g.operands)[:-1]):
            uses = [u.owner.operation for u in x.uses]
            if (
                x.type == g.results[0].type
                and uses == [g]
                and _host_rows(x) is None
                and in_place(g, k)
            ):
                g.operands[len(g.operands) - 1] = x
                break


def _elementwise_transform(types, npu_version, vector=True):
    """The schedule of one elementwise generic with operands of element types
    `types` (inputs, then the output): the op flattened and split over the
    array's columns, each core's part padded into its memory, then
    vectorized, or with `vector` False left to the core's scalar unit (an op
    the vector unit has no form of, as a 32-bit integer multiply). f16
    arithmetic has been rewritten to f32 by then."""
    n = len(types)
    pads = ", ".join(f"{'0' if t.startswith('i') else '0.0'} : {t}" for t in types)
    dims = ", ".join(str(i) for i in range(n))
    promote = "".join(
        f"""
    %p{i} = transform.get_producer_of_operand %padded[{i}]
        : (!transform.any_op) -> (!transform.any_op)
    %b{i}, %n{i} = transform.structured.bufferize_to_allocation %p{i}
        <{{memory_space = 2, bufferize_destination_only, emit_dealloc}}> : !transform.any_op"""
        for i in range(n)
    )
    # bf16 runs 32 lanes on AIE2P; f32 (and f16, computed in f32) 16. AIE4
    # core code is left scalar, since its vector code does not lower yet; so
    # is an op the vector unit has no form of (`vector` False).
    if npu_version == "npu3":
        flatten = "_aie4"
    elif npu_version == "npu2":
        lanes = 32 if set(types) == {"bf16"} else 16
        flatten = "_aie2p"
    else:
        lanes, flatten = 16, ""
    if npu_version == "npu3" or not vector:
        vectorize = ""
        mapping = "air_herd_mapping"
    else:
        vectorize = f"""
    transform.include @vectorize_generics_at_{lanes} failures(propagate)
        (%arg1) : (!transform.any_op) -> ()"""
        mapping = "air_herd_mapping_and_vectorize"
    return f"""
module attributes {{transform.with_named_sequence}} {{
  transform.named_sequence @__transform_main(
      %arg1: !transform.any_op {{transform.readonly}}) {{
    transform.include @flatten_tile_forall{flatten} failures(propagate)
        (%arg1) : (!transform.any_op) -> ()
    transform.include @canonicalize_with_cse failures(propagate)
        (%arg1) : (!transform.any_op) -> ()
    %op = transform.structured.match ops{{["linalg.generic"]}} in %arg1
        : (!transform.any_op) -> !transform.any_op
    %padded, %pad, %copy = transform.structured.pad %op <{{padding_values=[{pads}],
        padding_dimensions=[{dims}], nofold_flags=[{", ".join("1" * n)}],
        copy_back_op="linalg.copy"}}>
        : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op)
    %pad_dps = transform.structured.rewrite_in_destination_passing_style %pad
        : (!transform.any_op) -> !transform.any_op{promote}
    transform.include @canonicalize_with_cse failures(propagate)
        (%arg1) : (!transform.any_op) -> ()
    transform.include @one_shot_bufferize failures(propagate)
        (%arg1) : (!transform.any_op) -> ()
    transform.include @post_bufferize_cleanup failures(propagate)
        (%arg1) : (!transform.any_op) -> (){vectorize}
    %vh = transform.include @{mapping}
        failures(propagate) (%arg1) : (!transform.any_op) -> !transform.any_op
    transform.yield
  }}
}}
"""


#: A kernel argument's view: its element type, constant offset if any, and
#: strides.
_ARG_VIEW = re.compile(
    r"memref\.reinterpret_cast %arg\d+ to offset: \[(\d+|[^\]]*)\], sizes: "
    r"\[[^\]]*\], strides: \[([\d, ]+)\] : memref<\*x(\w+)>"
)
_SUBWORD_BYTES = {"bf16": 2, "f16": 2, "i16": 2, "ui16": 2, "i8": 1, "ui8": 1}
#: the granularity of the NPU's DMA addresses and lengths, in bytes
DMA_WORD_BYTES = 4


def check_word_rows(asm_src):
    """Raise if a view of a kernel argument in `asm_src` (a specialized
    module) has rows or a start that are not on a DMA word, as a 16-bit
    matrix with an odd row length has."""
    for m in _ARG_VIEW.finditer(asm_src.decode()):
        offset, strides, ty = m.group(1), m.group(2), m.group(3)
        nbytes = _SUBWORD_BYTES.get(ty)
        if nbytes is None:
            continue
        for stride in (int(x) for x in strides.split(",")):
            if stride != 1 and stride * nbytes % DMA_WORD_BYTES:
                raise RuntimeError(
                    f"rows of {stride} {ty} elements ({stride * nbytes} bytes) "
                    f"do not start on {DMA_WORD_BYTES}-byte words, which the "
                    "NPU's DMAs need: give the rows a multiple of "
                    f"{DMA_WORD_BYTES // nbytes} elements"
                )
        if offset.isdigit() and int(offset) * nbytes % DMA_WORD_BYTES:
            raise RuntimeError(
                f"a view of {ty} elements at element {offset} does not start "
                f"on a {DMA_WORD_BYTES}-byte word, which the NPU's DMAs need"
            )


# -- boundary tiles: the form the NPU's padding path takes ----------------------
#
# Rewrite the boundary tiles of a specialized matmul or elementwise kernel
# into the form the NPU's padding path takes.
#
# A Triton kernel whose shape is not a multiple of its block loads a boundary
# tile through a mask or a wrapped index (`offs % M`), and stores only the part
# of its output tile inside the matrix. On the NPU the data movement pads
# boundary tiles instead: given the matrix's actual sizes,
# air-split-launch-for-padding pads the transfers of the boundary programs.
# `normalize_boundary` rewrites the output of `codegen.specialize` so that
#
# 1. the program ids are the tile coordinates: a 1-D grid that the kernel maps
#    to 2-D output tiles (for example in grouped order) becomes the 2-D grid
#    of their coordinates. Programs are independent, so renumbering them is
#    safe. A 1-D output keeps its grid;
# 2. masked or wrapped loads load the whole tile, when the elements that
#    change only reach output elements the kernel does not store;
# 3. the output tile is stored whole, and the matrix's extents are returned as
#    the actual sizes, so that the boundary programs store only their part;
# 4. a K loop whose last step is partial (K not a multiple of the block) has
#    that step peeled off, its tiles being the in-bounds part padded with
#    zeros.
#
# Each step is checked by evaluating the kernel's scalar computation over every
# program and loop iteration (`codegen.each_point`). If a step cannot be
# shown to hold, the kernel is returned unchanged.

DYNAMIC = -(1 << 63)


class _Decline(Exception):
    """The kernel does not have the form `normalize` handles."""


def _log(reason):
    if os.environ.get("AMD_TRITON_NPU_DEBUG") == "1":
        print(f"[boundary] not normalized: {reason}")


def _segment(op, seg):
    """The operand positions of segment `seg` of `op`."""
    sizes = [int(x) for x in op.attributes["operandSegmentSizes"]]
    start = sum(sizes[:seg])
    return list(range(start, start + sizes[seg]))


def _mixed(op, attr, seg):
    """The static list `attr` of `op` with each dynamic entry replaced by the
    position of its operand (a tuple), from operand segment `seg`."""
    dyn = iter(_segment(op, seg))
    return [(next(dyn),) if s == DYNAMIC else s for s in op.attributes[attr]]


# offsets, sizes and strides: (attribute, operand segment)
OFFSETS, SIZES, STRIDES = (
    ("static_offsets", 1),
    ("static_sizes", 2),
    (
        "static_strides",
        3,
    ),
)


def _get(ev, op, entry):
    return ev(op.operands[entry[0]]) if isinstance(entry, tuple) else entry


def _ints(ev, op, which):
    return [_get(ev, op, e) for e in _mixed(op, *which)]


def _walk(op):
    yield op
    for region in op.regions:
        for block in region.blocks:
            for inner in block.operations:
                yield from _walk(inner.operation)


def _owner(v):
    return v.owner.operation if isinstance(v, OpResult) else None


def _set_sizes(op, which, shape):
    """Set the sizes of view `op` (a subview, a slice or a reinterpret_cast
    whose result has the sizes' shape) to `shape`: its dynamic sizes become
    constants, its static ones and its result type are changed. A None in
    `shape` leaves that size as it is."""
    from air.dialects import arith

    static = list(op.attributes[which[0]])
    shape = [
        (e if isinstance(e, int) else DYNAMIC) if w is None else w
        for e, w in zip(_mixed(op, *which), shape)
    ]
    for entry, want in zip(_mixed(op, *which), shape):
        if want == DYNAMIC:
            continue
        if isinstance(entry, tuple):
            with InsertionPoint(op), Location.unknown():
                c = arith.ConstantOp(IndexType.get(), want)
            op.operands[entry[0]] = c.result
    if all(s in (DYNAMIC, w) or w == DYNAMIC for s, w in zip(static, shape)):
        return
    result = op.results[0]
    old = list(result.type.shape)
    if len(old) != len(shape) or any(
        s != DYNAMIC and o != s for s, o in zip(static, old)
    ):
        raise _Decline(f"{op.name} whose result is not its sizes")
    new = [w if s != DYNAMIC else o for s, w, o in zip(static, shape, old)]
    op.attributes[which[0]] = DenseI64ArrayAttr.get(
        [w if s != DYNAMIC else s for s, w in zip(static, shape)]
    )
    t = result.type
    if isinstance(t, MemRefType):
        t = MemRefType(t)
        result.set_type(MemRefType.get(new, t.element_type, t.layout, t.memory_space))
    else:
        t = RankedTensorType(t)
        result.set_type(RankedTensorType.get(new, t.element_type, t.encoding))


# -- 1. the grid of tile coordinates ------------------------------------------


def _pid_slice(pid):
    """The integer values computed from `pid` by arith ops, in order."""
    out, seen, todo = [], set(), [pid]
    while todo:
        v = todo.pop()
        for use in v.uses:
            o = use.owner.operation
            if not o.name.startswith("arith."):
                continue
            for r in o.results:
                if r not in seen and isinstance(r.type, (IntegerType, IndexType)):
                    seen.add(r)
                    out.append(r)
                    todo.append(r)
    return out


def _live_through(pid, replaced):
    """Whether `pid` still reaches an op other than integer arithmetic once
    the uses of the values in `replaced` are redirected."""
    memo = {}

    def live(v):
        if v in replaced:
            return False
        if v in memo:
            return memo[v]
        memo[v] = False
        result = False
        for use in v.uses:
            o = use.owner.operation
            if not o.name.startswith("arith.") or any(live(r) for r in o.results):
                result = True
                break
        memo[v] = result
        return result

    return live(pid)


def delinearize(func, grid):
    """Make a 1-D grid the 2-D grid of the tile coordinates the kernel
    computes from its program id. Returns the new grid, or None when the
    kernel has no such pair of coordinates."""
    gx, gy, gz = grid
    if gy != 1 or gz != 1 or gx < 2:
        return None
    args = list(func.regions[0].blocks[0].arguments)
    pid_x, pid_y = args[-3], args[-2]
    if any(True for _ in pid_y.uses) or any(True for _ in args[-1].uses):
        return None  # y and z ids are 0 in a 1-D grid; they are used as such
    grid_env, programs = grid_programs(func, grid)
    values = {}
    for v in [pid_x] + _pid_slice(pid_x):
        try:
            values[v] = tuple(_Eval({**grid_env, **p}, [1 << 20])(v) for p in programs)
        except _Unknown:
            continue
    # a coordinate takes every value of [0, n)
    coords = [
        (v, max(xs) + 1)
        for v, xs in values.items()
        if set(xs) == set(range(max(xs) + 1))
    ]
    pairs = [
        (x, a, y, b)
        for (x, a), (y, b) in itertools.permutations(coords, 2)
        if a * b == gx and a > 1 and b > 1 and len(set(zip(values[x], values[y]))) == gx
    ]
    for x, a, y, b in pairs:
        if _live_through(pid_x, {x, y}):
            continue
        for v, arg in ((x, pid_x), (y, pid_y)):
            new = arg
            if v.type != arg.type:
                from air.dialects import arith

                with (
                    InsertionPoint.at_block_begin(func.regions[0].blocks[0]),
                    Location.unknown(),
                ):
                    new = arith.IndexCastOp(v.type, arg).result
            v.replace_all_uses_with(new)
        return (a, b, 1)
    return None


# -- 2. and 3. the boundary tiles --------------------------------------------


def _store(func):
    """The kernel's one store of part of its output tile to host memory, as
    (the store, the extract_slice of the part stored, the host subview, the
    host view it is a subview of)."""
    _stored_tile(func)
    st = next(
        o
        for o in _walk(func.operation)
        if o.name == "bufferization.materialize_in_destination"
    )
    part = _owner(st.operands[0])
    if part is None or part.name != "tensor.extract_slice":
        raise _Decline("the stored tile is not a slice")
    dest = _owner(st.operands[1])
    while dest is not None and dest.name == "memref.cast":
        dest = _owner(dest.operands[0])
    if dest is None or dest.name != "memref.subview":
        raise _Decline("the store's destination is not a subview")
    view = _owner(dest.operands[0])
    if view is None or view.name != "memref.reinterpret_cast":
        raise _Decline("the store is not to an argument")
    for op in (part, dest):
        if any(x != 0 for x in _mixed(op, *OFFSETS)):
            raise _Decline("a stored part not at the tile's origin")
    return st, part, dest, view


MATMUL_MAPS = [
    "affine_map<(d0,d1,d2)->(d0,d2)>",
    "affine_map<(d0,d1,d2)->(d2,d1)>",
    "affine_map<(d0,d1,d2)->(d0,d1)>",
]


def _stored_tile(func):
    """The output tile the kernel's one store writes (whole or a slice)."""
    stores = [
        o
        for o in _walk(func.operation)
        if o.name == "bufferization.materialize_in_destination"
    ]
    for o in _walk(func.operation):
        if o.name in ("memref.store", "linalg.copy"):
            raise _Decline(f"a {o.name}")
    if len(stores) != 1:
        raise _Decline(f"{len(stores)} stores")
    tile = stores[0].operands[0]
    part = _owner(tile)
    if part is not None and part.name == "tensor.extract_slice":
        tile = part.operands[0]
    return tile


def _is_identity_elementwise(op):
    kinds = [str(t) for t in op.attributes["iterator_types"]]
    if any(t != "#linalg.iterator_type<parallel>" for t in kinds):
        return False
    ds = ",".join(f"d{i}" for i in range(len(kinds)))
    return all(
        str(m).replace(" ", "") == f"affine_map<({ds})->({ds})>"
        for m in op.attributes["indexing_maps"]
    )


def _scalar_of_arguments(v):
    """Whether `v` is computed by scalar arith ops from constants and the
    kernel's scalar arguments only (no element of a tensor or buffer)."""
    seen = set()
    todo = [v]
    while todo:
        x = todo.pop()
        if x in seen:
            continue
        seen.add(x)
        o = _owner(x)
        if o is None:
            # a block argument: the kernel's (a scalar), not a loop's
            if x.owner.owner.operation.name != "func.func":
                return False
            continue
        if not o.name.startswith("arith.") or any(
            isinstance(y.type, ShapedType) for y in o.operands
        ):
            return False
        todo.extend(o.operands)
    return True


def _reaches(v, args):
    """Whether value `v` is computed (through any ops' operands) from one of
    block arguments `args`."""
    seen = set()
    todo = [v]
    while todo:
        x = todo.pop()
        if x in seen:
            continue
        seen.add(x)
        if x in args:
            return True
        o = _owner(x)
        if o is not None:
            todo.extend(o.operands)
    return False


def _tiles(tile, pids=None):
    """The tile buffers the stored output tile `tile` is computed from: {alloc
    op: dims}, where dims gives, for each dim of the buffer, the dim of the
    output tile it is indexed with (None for a reduction).

    With `pids` (the kernel's program id arguments), raises _Decline unless
    each element is computed from the elements at its own coordinate alone:
    no seed computed from a program id, no constant that is not a splat, and
    no elementwise op reading its position (linalg.index) or a value from
    outside it that is not a scalar of the kernel's arguments. A tile moved
    to another window then stores the values any tile stores there."""
    found = {}
    seen = set()
    todo = [(tile, tuple(range(len(RankedTensorType(tile.type).shape))))]
    while todo:
        v, dims = todo.pop()
        if (v, dims) in seen:
            continue
        seen.add((v, dims))
        o = _owner(v)
        if o is None:  # a loop-carried value
            block = v.owner
            loop = block.owner.operation
            if loop.name != "scf.for" or v.arg_number == 0:
                raise _Decline("a tile from a block argument")
            i = v.arg_number - 1
            todo.append((loop.operands[3 + i], dims))
            todo.append((list(block.operations)[-1].operation.operands[i], dims))
            continue
        name = o.name
        if name == "linalg.fill":
            # A fill of a value computed from elements (a reduction of the
            # tile, as a softmax's max) depends on every element it is
            # computed from; one of scalar arithmetic on constants and
            # scalar arguments (a seed) depends on none.
            if not _scalar_of_arguments(o.operands[0]):
                raise _Decline("a fill of a computed value")
            if pids is not None and _reaches(o.operands[0], pids):
                raise _Decline("a fill of a program's own value")
            continue
        if name == "arith.constant" and pids is not None:
            value = o.attributes["value"]
            if not (
                DenseElementsAttr.isinstance(value)
                and DenseElementsAttr(value).is_splat
            ):
                raise _Decline("a tile of a constant that is not a splat")
            continue
        if name in ("tensor.empty", "arith.constant"):
            continue
        if name == "scf.for":
            i = list(o.results).index(v)
            body = o.regions[0].blocks[0]
            todo.append((list(body.operations)[-1].operation.operands[i], dims))
            todo.append((o.operands[3 + i], dims))
            continue
        if name == "linalg.generic":
            if not _is_identity_elementwise(o):
                raise _Decline("a generic that is not elementwise")
            if pids is not None:
                body = list(_walk(o))[1:]
                if any(b.name == "linalg.index" for b in body):
                    raise _Decline("an elementwise op reading its position")
                inner = {r for b in body for r in b.results}
                inner |= {a for r in o.regions for k in r.blocks for a in k.arguments}
                for b in body:
                    for x in b.operands:
                        if x not in inner and (
                            not _scalar_of_arguments(x) or _reaches(x, pids)
                        ):
                            raise _Decline("an elementwise op of a program's value")
            for x in o.operands:
                todo.append((x, dims))
            continue
        if name == "linalg.matmul":
            if (
                "indexing_maps" in o.attributes
                and [str(x).replace(" ", "") for x in o.attributes["indexing_maps"]]
                != MATMUL_MAPS
            ):
                raise _Decline("a matmul with other indexing maps")
            a, b, c = o.operands
            todo += [(a, (dims[0], None)), (b, (None, dims[1])), (c, dims)]
            continue
        if name == "bufferization.to_tensor":
            alloc = _owner(o.operands[0])
            if alloc is None or alloc.name != "memref.alloc":
                raise _Decline("a tile that is not a buffer")
            if found.get(alloc, dims) != dims:
                raise _Decline("a buffer used along different dims")
            found[alloc] = dims
            continue
        raise _Decline(f"a tile computed by {name}")
    return found


class _Load:
    """How tile buffer `alloc` is loaded: its pieces, each a copy from a host
    view to a part of the buffer, and the fills of what they do not cover."""

    def __init__(self, alloc):
        self.alloc = alloc
        self.shape = MemRefType(alloc.results[0].type).shape
        self.pieces = (
            []
        )  # (copy, source subview or None, host view, dest subview or None)
        self.fills = []
        self.masked_reduction = False
        for use in alloc.results[0].uses:
            o = use.owner.operation
            if o.name == "bufferization.to_tensor":
                continue
            if o.name == "linalg.fill":
                self.fills.append(o)
            elif o.name == "memref.copy":
                self.pieces.append(self._piece(o, None))
            elif o.name == "memref.subview":
                for u in o.results[0].uses:
                    c = u.owner.operation
                    if c.name == "linalg.fill":
                        self.fills.append(c)
                    elif c.name == "memref.copy" and u.operand_number == 1:
                        self.pieces.append(self._piece(c, o))
                    else:
                        raise _Decline(f"a tile buffer's view used by {c.name}")
            else:
                raise _Decline(f"a tile buffer used by {o.name}")
        origin = [p for p in self.pieces if self._at_origin(p[3])]
        if len(origin) != 1:
            raise _Decline("no single piece at the tile's origin")
        self.first = origin[0]
        if len({p[0].parent for p in self.pieces}) != 1:
            raise _Decline("pieces under different parent ops")

    @staticmethod
    def _piece(copy, dest):
        src = _owner(copy.operands[0])
        sub = None
        if src is not None and src.name == "memref.subview":
            sub = src
            if any(x != 0 for x in _mixed(sub, *OFFSETS)):
                raise _Decline("a piece's source not at its view's origin")
            src = _owner(sub.operands[0])
        if src is None or src.name != "memref.reinterpret_cast":
            raise _Decline("a piece not read from an argument")
        return copy, sub, src, dest

    @staticmethod
    def _at_origin(dest):
        return dest is None or all(x == 0 for x in _mixed(dest, *OFFSETS))

    def _sizes(self, ev, piece):
        copy, sub, view, dest = piece
        return _ints(ev, sub if sub is not None else view, SIZES)

    def check(self, ev, live, dims):
        """Checks, at one point of the evaluation, that the first piece covers
        every element of the buffer the stored part reaches (`live` per dim;
        `dims` as for `_tiles`) and the other pieces cover none of them.
        Raises _Decline otherwise.
        """
        first = self._sizes(ev, self.first)
        for s, l, d in zip(first, live, dims):
            if s < l and d is None:
                # A masked reduction (a K tail): the elements the mask leaves
                # out are zeros the sum needs. The mask and the fill stay, and
                # `_peel_k_tail` makes the last K step a step of its own.
                self.masked_reduction = True
                continue
            if s < l:
                raise _Decline("a tile whose first piece misses stored elements")
        for p in self.pieces:
            if p is self.first:
                continue
            sizes = self._sizes(ev, p)
            offs = _ints(ev, p[3], OFFSETS) if p[3] is not None else [0] * len(sizes)
            if not any(z == 0 or o >= l for z, o, l in zip(sizes, offs, live)):
                raise _Decline("a tile whose other pieces reach stored elements")

    def rewrite(self, dims):
        """Make the first piece load the whole buffer along the output's dims
        (`dims` as for `_tiles`) and drop the other pieces. Along the
        reduction dim the copied part keeps its size and the fills stay: the
        elements the mask leaves out there are zeros the sum needs."""
        copy, sub, view, dest = self.first
        shape = [n if d is not None else None for n, d in zip(self.shape, dims)]
        _set_sizes(view, SIZES, self.shape)
        if sub is not None:
            _set_sizes(sub, SIZES, shape)
        if dest is not None:
            _set_sizes(dest, SIZES, shape)
        for p in self.pieces:
            if p is not self.first:
                p[0].erase()
        if not self.masked_reduction:
            for f in self.fills:
                f.erase()


def args_of(func):
    return list(func.regions[0].blocks[0].arguments)


def _swap_xy(func):
    """Exchange the x and y program ids of `func`."""
    from air.dialects import arith

    args = list(func.regions[0].blocks[0].arguments)
    x, y = args[-3], args[-2]
    with InsertionPoint.at_block_begin(func.regions[0].blocks[0]), Location.unknown():
        tmp = arith.ConstantOp(x.type, IntegerAttr.get(x.type, 0)).result
    x.replace_all_uses_with(tmp)
    y.replace_all_uses_with(x)
    tmp.replace_all_uses_with(y)
    tmp.owner.erase()


def _stores(func, grid, st, part, view):
    """The stored part's extents and the store's host offset at each program
    ({program ids: (extents, offset)}), and the dim of the output tile each
    launch dim moves the store along ({launch dim: tile dim})."""
    grid_env, programs = grid_programs(func, grid)
    pids = list(func.regions[0].blocks[0].arguments)[-3:]
    stored = {}

    def at_store(ev):
        key = tuple(ev(p) for p in pids)
        stored[key] = (_ints(ev, part, SIZES), _ints(ev, view, OFFSETS)[0])

    each_point(st, func.operation, grid_env, programs, [EVAL_BUDGET], at_store)
    if len(stored) != len(programs):
        raise _Decline("a program that does not store")
    strides = _mixed(view, *STRIDES)
    if not all(isinstance(x, int) for x in strides):
        raise _Decline("a store with computed strides")
    tile = list(RankedTensorType(part.operands[0].type).shape)

    # The store's offset is base + sum over launch dims of id * tile size *
    # stride of the tile dim it moves along.
    base = stored[(0, 0, 0)][1]
    dim_of = {}
    for l, g in enumerate(grid):
        if g == 1:
            continue
        e = [0, 0, 0]
        e[l] = 1
        step = stored[tuple(e)][1] - base
        ds = [d for d in range(len(tile)) if step == tile[d] * strides[d]]
        if len(ds) != 1 or ds[0] in dim_of.values():
            raise _Decline("a store offset that is not the tile coordinates")
        dim_of[l] = ds[0]
    for key, (_, off) in stored.items():
        if off != base + sum(key[l] * tile[d] * strides[d] for l, d in dim_of.items()):
            raise _Decline("a store offset that is not affine in the grid")
    return stored, dim_of, tile


def normalize_boundary(asm_src, grid, pack_k=8):
    """`asm_src` (specialized) with its boundary tiles in the form the padding
    path takes (see the module's doc): (the source, the grid it is then
    compiled for, the actual sizes and tile sizes along the launch's dims or
    None for whole tiles, the K tail's extent in bounds (its tiles are padded
    to a multiple of `pack_k`) or None for none). For whole tiles everywhere,
    `_delinearized`'s result. None when it is not of that form."""
    with Context() as ctx, Location.unknown():
        m = Module.parse(asm_src.decode("utf-8"))
        func = _kernel_func(m)
        if func is None or len(func.regions[0].blocks[0].arguments) < 6:
            return None
        top = [
            o.operation
            for o in func.regions[0].blocks[0].operations
            if o.operation.name == "scf.for"
        ]
        if _loops_over_products(top) or _PRODUCTS_ON_CORES in m.operation.attributes:
            return None  # (a persistent program's tiles: distribute_rows)
        pm = air.passmanager.PassManager.parse(_PIPELINE, context=ctx)
        new_grid, actual, tile = tuple(grid), None, None
        whole = False
        try:
            tile = _stored_tile(func)
        except _Decline:
            return None  # not a kernel that stores one tile
        try:
            # A whole tile is stored as it is, or as a slice of all of it.
            st = next(
                o
                for o in _walk(func.operation)
                if o.name == "bufferization.materialize_in_destination"
            )
            part = _owner(st.operands[0])
            whole = part is None or part.name != "tensor.extract_slice"
            if not whole:
                whole = _mixed(part, *SIZES) == list(RankedTensorType(tile.type).shape)
            if not whole:
                if len(RankedTensorType(tile.type).shape) == 1 and grid[1:] == (1, 1):
                    new_grid = tuple(grid)
                else:
                    new_grid = _tile_grid(func, grid, pm, m)
                func = _kernel_func(m)
                st, part, dest, view = _store(func)
                actual, tile = _normalize_tiles(func, new_grid, st, part, dest, view)
                pm.run(m.operation)
                func = _kernel_func(m)
            k_tail = _peel_k_tail(m, func, new_grid, pm, pack_k)
            if whole and k_tail is None:
                return _delinearized(asm_src, grid)  # whole tiles everywhere
        except (_Decline, _Unknown) as e:
            _log(e)
            return _delinearized(asm_src, grid) if whole else None
        pm.run(m.operation)
        return str(m).encode("utf-8"), new_grid, actual, tile, k_tail


def _delinearized(asm_src, grid):
    """For a kernel whose tiles are all whole: `asm_src` launched over the
    grid of tile coordinates, as normalize_boundary returns it, or None when
    the grid is not 1-D or the kernel computes no such coordinates. The
    host's transfers are then affine in the launch's indices rather than a
    division and a remainder of one, so they fold into DMA strides instead
    of being unrolled per program."""
    with Context() as ctx, Location.unknown():
        m = Module.parse(asm_src.decode("utf-8"))
        new_grid = delinearize(_kernel_func(m), grid)
        if new_grid is None:
            return None
        air.passmanager.PassManager.parse(_PIPELINE, context=ctx).run(m.operation)
        return str(m).encode("utf-8"), new_grid, None, None, None


def _tile_grid(func, grid, pm, m):
    """Step 1 of the module's doc: the grid of tile coordinates, its x the
    output tile's rows and its y its columns, as air-split-launch-for-padding
    takes them. Returns that grid."""
    st, part, dest, view = _store(func)
    if len(RankedTensorType(part.operands[0].type).shape) != 2:
        raise _Decline("an output tile that is not 2-D")
    new_grid = delinearize(func, grid)
    if new_grid is not None:
        pm.run(m.operation)
        func = _kernel_func(m)
        st, part, dest, view = _store(func)
    new_grid = new_grid or tuple(grid)
    _, dim_of, _ = _stores(func, new_grid, st, part, view)
    if dim_of.get(0) == 1 or dim_of.get(1) == 0:
        if new_grid[2] != 1:
            raise _Decline("a 3-D grid")
        _swap_xy(func)
        new_grid = (new_grid[1], new_grid[0], 1)
    return new_grid


# -- 4. the K tail -------------------------------------------------------------

#: Marks on A's and B's staging buffers of a K loop with a peeled tail, by the
#: output dims each is indexed with (`_tiles`). The matmul transform script
#: matches them.
L2_MARKS = {(0, None): "k_stage_a", (None, 1): "k_stage_b"}

_PEEL = """
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%m: !transform.any_op {transform.readonly}) {
    %l = transform.structured.match ops{["scf.for"]} attributes{k_tail_loop} in %m : (!transform.any_op) -> !transform.op<"scf.for">
    %main, %tail = transform.loop.peel %l : (!transform.op<"scf.for">) -> (!transform.any_op, !transform.any_op)
    transform.yield
  }
}
"""


def _count_k_elements(loop, sizes, step_k):
    """Make K `loop`, counting its steps from 0 (`sizes` their K extents,
    whole steps of `step_k` then a tail), count elements instead (0 to K by
    the step), so that its last step is a partial one `transform.loop.peel`
    takes off; mark it for `_PEEL`."""
    from air.dialects import arith

    lb, ub, inc = (loop.operands[i] for i in range(3))
    ev = _Eval({}, [EVAL_BUDGET])
    if (ev(lb), ev(ub), ev(inc)) != (0, len(sizes), 1):
        raise _Decline("a K loop that does not count its steps from 0")

    # The loop counts elements (0 to K by the step), so the step number is
    # iv / step.
    iv = loop.regions[0].blocks[0].arguments[0]
    t = iv.type
    k_total = (len(sizes) - 1) * step_k + sizes[-1]
    with InsertionPoint(loop):
        new_ub = arith.ConstantOp(t, IntegerAttr.get(t, k_total)).result
        new_step = arith.ConstantOp(t, IntegerAttr.get(t, step_k)).result
    loop.operands[1] = new_ub
    loop.operands[2] = new_step
    with InsertionPoint.at_block_begin(loop.regions[0].blocks[0]):
        count = arith.DivUIOp(iv, new_step)
    iv.replace_all_uses_except(count.result, count.operation)
    loop.attributes["k_tail_loop"] = UnitAttr.get()


def _peel_k_tail(m, func, grid, pm, pack_k):
    """Peel off the last step of a K loop whose loads are masked along K (K
    not a multiple of the step). The loop then runs the whole steps, and the
    last step's A and B tiles are the in-bounds part padded with zeros to a
    multiple of `pack_k` (zeros past that add nothing to the sum).

    The loop counts steps, as triton-shared emits it. Rewritten to run over
    elements (0 to K by the step), it has a partial last step, which
    `transform.loop.peel` takes
    off. Returns that step's K extent in bounds, or None without a K tail."""
    from air.compiler.util import run_transform
    from air.dialects import arith

    loads = _tiles(_stored_tile(func))
    if all(None not in dims for dims in loads.values()):
        return None  # no reduction
    if any(tuple(dims) not in L2_MARKS for dims in loads.values()):
        raise _Decline("a tile that is not a matmul's A or B")
    loops = [
        o.operation
        for o in func.regions[0].blocks[0].operations
        if o.operation.name == "scf.for"
    ]
    # The K extent of each load at each step of the loop, as evaluated.
    grid_env, programs = grid_programs(func, grid)
    extents = {}  # step -> {K extents}
    full = set()  # the tiles' K extents
    for alloc, dims in loads.items():
        load = _Load(alloc)
        k = list(dims).index(None)
        full.add(load.shape[k])
        around = _enclosing_loops(load.first[0], func.operation)
        if not around:
            continue

        def visit(ev, load=load, k=k, around=around):
            step = tuple(ev(l.regions[0].blocks[0].arguments[0]) for l in around)
            extents.setdefault(step, set()).add(load._sizes(ev, load.first)[k])
            return False

        each_point(
            load.first[0],
            func.operation,
            grid_env,
            programs,
            [EVAL_BUDGET],
            visit,
        )
    if all(e <= full for e in extents.values()):
        return None  # every step whole
    if len(loops) != 1 or len(full) != 1 or any(len(e) != 1 for e in extents.values()):
        raise _Decline("a K tail not in one loop, or different per program")
    (loop,) = loops
    (step_k,) = full
    sizes = [next(iter(extents[step])) for step in sorted(extents)]
    if any(z != step_k for z in sizes[:-1]) or not 0 < sizes[-1] < step_k:
        raise _Decline(f"K extents {sizes} per step: not whole steps and a tail")
    if len(sizes) < 2:
        raise _Decline("a K loop of one, partial step")
    _count_k_elements(loop, sizes, step_k)
    # Mark A's and B's staging buffers for the transform script, which gives
    # the loop and the tail one buffer each (`L2_MARKS`).
    for alloc, dims in loads.items():
        alloc.attributes[L2_MARKS[tuple(dims)]] = UnitAttr.get()
    run_transform(Module.parse(_PEEL), m)
    pm.run(m.operation)
    func = _kernel_func(m)
    if fold_uniform(func, grid):
        pm.run(m.operation)
    func = _kernel_func(m)
    _erase_overwritten_fills(func)
    _coarsen_k_loop(func)
    tail, tail_buffers = _pad_tail(func, pack_k)
    # If a loop remains, the schedule hoists its staging buffers out of it and
    # frees them at the end. The tail shares those buffers, so its own are
    # freed there too.
    if any(o.name == "scf.for" for o in _walk(func.operation)):
        from air.dialects import memref

        ret = list(func.regions[0].blocks[0].operations)[-1]
        with InsertionPoint(ret):
            for buf in tail_buffers:
                memref.DeallocOp(buf)
    return tail


def _erase_overwritten_fills(func):
    """Erase each fill of a buffer of `func` that one copy then overwrites
    whole, with an scf.if that holds only it: the padding of a partial tile
    whose copy the tile's rows (or columns) were made whole for, in the K
    steps before the tail (whose fill, padding K, stays). Nothing may use
    the buffer between the fill and the copy."""

    def untouched_between(op, later, buf):
        ops = [o.operation for o in op.block.operations]
        if op not in ops or later not in ops:
            return False
        i, j = ops.index(op), ops.index(later)
        return i < j and not any(
            u.owner.operation in ops[i + 1 : j]
            or any(x == u.owner.operation for o in ops[i + 1 : j] for x in _walk(o))
            for u in buf.uses
        )

    for a in [o for o in _walk(func.operation) if o.name == "memref.alloc"]:
        buf = a.results[0]
        uses = [u.owner.operation for u in buf.uses]
        whole = [o for o in uses if o.name == "memref.copy" and o.operands[1] == buf]
        if len(whole) != 1:
            continue
        for fill in [o for o in uses if o.name == "linalg.fill"]:
            if fill.parent != whole[0].parent:
                guard = fill.parent
                if (
                    guard.name != "scf.if"
                    or guard.parent != whole[0].parent
                    or len(guard.regions[1].blocks)
                    or len(list(guard.regions[0].blocks[0].operations)) != 2
                    or not untouched_between(guard, whole[0], buf)
                ):
                    continue
                guard.erase()
            elif untouched_between(fill, whole[0], buf):
                fill.erase()


#: the maximum number of steps the K loop before a tail keeps
#: (`_coarsen_k_loop`)
MAX_K_STEPS = 4


def _coarsen_k_loop(func):
    """If the K loop before the peeled tail of `func` has more than
    `MAX_K_STEPS` steps, make each of its steps take u of the old ones, u the
    fewest that leave at most `MAX_K_STEPS`; the steps left over join the
    tail.

    The loop's transfers followed by the tail's, which differ in shape, take
    one buffer descriptor per step on the memtiles, whose descriptors are
    few. Fewer, larger steps take fewer, at the cost of u times larger
    staging tiles. A loop or a tail not of the form `_peel_k_tail` leaves is
    left unchanged."""
    from air.dialects import arith

    loops = [
        o
        for o in _walk(func.operation)
        if o.name == "scf.for" and "k_tail_loop" in o.attributes
    ]
    if len(loops) != 1:
        return
    (loop,) = loops
    ev = _Eval({}, [EVAL_BUDGET])
    try:
        lb, ub, inc = (ev(loop.operands[i]) for i in range(3))
    except _Unknown:
        return
    steps = (ub - lb) // inc
    if lb != 0 or steps <= MAX_K_STEPS:
        return
    u = -(-steps // MAX_K_STEPS)
    body = loop.regions[0].blocks[0]
    iv = body.arguments[0]
    if any(True for _ in iv.uses):
        return  # offsets computed from the step count

    # The staging buffers (marked by `_peel_k_tail`), in the loop and in the
    # tail, each with its K dim, and the ops that take their shape.
    def k_dim(alloc):
        dims = [d for d, mark in L2_MARKS.items() if mark in alloc.attributes]
        return list(dims[0]).index(None) if len(dims) == 1 else None

    staged = [o for o in _walk(func.operation) if o.name == "memref.alloc"]
    staged = [o for o in staged if k_dim(o) is not None]
    in_loop = [o for o in staged if o in set(_walk(loop))]
    in_tail = [o for o in staged if o not in in_loop]
    if len(in_loop) != 2 or len(in_tail) != 2:
        return
    plans = []
    for alloc in staged:
        try:
            load = _Load(alloc)
        except _Decline:
            return
        tensors = [
            use.owner.operation
            for use in alloc.results[0].uses
            if use.owner.operation.name == "bufferization.to_tensor"
        ]
        if len(load.pieces) != 1 or len(tensors) != 1:
            return
        sub, dest = load.first[1], load.first[3]
        if alloc in in_loop and (sub is not None or dest is not None):
            return  # the loop's copy takes the whole buffer
        if alloc not in in_loop and (sub is None or dest is None):
            return  # the tail's copy takes part of it
        plans.append((alloc, load.first, tensors[0]))
    # The yields that step the loop's index iter_args (host offsets) by a
    # constant.
    yields = list(body.operations)[-1]
    increments = []
    for arg, val in zip(body.arguments[1:], yields.operands):
        if not isinstance(arg.type, IndexType):
            continue
        add = _owner(val)
        if add is None or add.name != "arith.addi" or add.operands[0] != arg:
            return
        try:
            increments.append((add, ev(add.operands[1])))
        except _Unknown:
            return

    t = loop.operands[0].type
    with InsertionPoint(loop), Location.unknown():
        new_ub = arith.ConstantOp(t, IntegerAttr.get(t, steps // u * u * inc))
        new_inc = arith.ConstantOp(t, IntegerAttr.get(t, u * inc))
    loop.operands[1] = new_ub.result
    loop.operands[2] = new_inc.result
    for add, c in increments:
        with InsertionPoint(add), Location.unknown():
            add.operands[1] = arith.ConstantOp(IndexType.get(), c * u).result
    left = steps - steps // u * u  # steps the tail takes on
    for alloc, (copy, sub, view, dest), tensor in plans:
        k = k_dim(alloc)
        mt = MemRefType(alloc.results[0].type)
        shape = list(mt.shape)
        shape[k] *= u
        alloc.results[0].set_type(
            MemRefType.get(shape, mt.element_type, memory_space=mt.memory_space)
        )
        _set_sizes(view, SIZES, shape)
        rt = RankedTensorType(tensor.results[0].type)
        tensor.results[0].set_type(RankedTensorType.get(shape, rt.element_type))
        if alloc in in_loop:
            continue
        # The tail's copy also covers the steps that did not fill a whole
        # coarsened step.
        box = list(MemRefType(sub.results[0].type).shape)
        box[k] += left * inc
        _set_sizes(sub, SIZES, box)
        _set_sizes(dest, SIZES, box)
        strides = [1] * len(shape)
        for d in range(len(shape) - 2, -1, -1):
            strides[d] = strides[d + 1] * shape[d + 1]
        dt = MemRefType(dest.results[0].type)
        dest.results[0].set_type(
            MemRefType.get(box, dt.element_type, StridedLayoutAttr.get(0, strides))
        )


def _split_last_block(copy, k, box, pack_k):
    """Split `copy` of a K tail's tile along dim `k` of `box` into its whole
    `pack_k` blocks and its last, partial block. The last block goes to the
    cores on its own, padded; loading it on its own makes each part of the
    staging buffer filled by one transfer and read by one."""
    from air.dialects import memref

    full = box[k] // pack_k * pack_k
    if full == 0 or full == box[k]:
        return
    src, dst = copy.operands[0], copy.operands[1]
    with InsertionPoint(copy):
        for start, size in ((0, full), (full, box[k] - full)):
            offsets = [0] * len(box)
            sizes = list(box)
            offsets[k], sizes[k] = start, size
            ones = [1] * len(box)
            part_src = memref.subview(src, offsets, sizes, ones)
            part_dst = memref.subview(dst, offsets, sizes, ones)
            memref.CopyOp(part_src, part_dst)
    copy.erase()


def _fills_zero(fill):
    """Whether linalg.fill `fill` fills with a constant zero."""
    c = _owner(fill.operands[0])
    if c is None or c.name != "arith.constant":
        return False
    v = c.attributes["value"]
    if isinstance(v, (FloatAttr, IntegerAttr)):
        return v.value == 0
    return False


def _pad_tail(func, pack_k):
    """Make the last contraction of `func`, the peeled K step's, read A and B
    as `tensor.pad` of the in-bounds part of their buffers, and drop the
    fills of the buffers: the padding gives the zeros past that part. The
    buffers keep the loop's shape. Returns the K extent in bounds and the
    buffers."""
    from air.dialects import arith, tensor

    mm = [o for o in _walk(func.operation) if o.name == "linalg.matmul"][-1]
    k_tail = None
    buffers = []
    for i in (0, 1):
        tt = _owner(mm.operands[i])
        alloc = _owner(tt.operands[0]) if tt is not None else None
        if tt is None or tt.name != "bufferization.to_tensor" or alloc is None:
            raise _Decline("a K tail tile that is not a loaded buffer")
        load = _Load(alloc)
        if len(load.pieces) != 1 or not _Load._at_origin(load.pieces[0][3]):
            raise _Decline("a K tail tile not one box at its origin")
        # The padding is zeros, so the fills it replaces must be.
        if not all(_fills_zero(f) for f in load.fills):
            raise _Decline("a K tail tile filled with other than zero")
        box = MemRefType(load.pieces[0][0].operands[0].type).shape
        if any(n == DYNAMIC for n in box):
            raise _Decline("a K tail of computed extent")
        k = 1 - i  # A is M x K, B is K x N
        padded = list(box)
        padded[k] = -(-box[k] // pack_k) * pack_k
        if k_tail not in (None, box[k]):
            raise _Decline("A's and B's K tails differ")
        k_tail = box[k]
        _split_last_block(load.pieces[0][0], k, box, pack_k)
        elem = RankedTensorType(tt.results[0].type).element_type
        alloc.attributes[L2_MARKS[(0, None) if i == 0 else (None, 1)]] = UnitAttr.get()
        with InsertionPoint(mm):
            part = tensor.ExtractSliceOp(
                RankedTensorType.get(box, elem),
                tt.results[0],
                [],
                [],
                [],
                DenseI64ArrayAttr.get([0] * len(box)),
                DenseI64ArrayAttr.get(box),
                DenseI64ArrayAttr.get([1] * len(box)),
            )
            high = [n - b for n, b in zip(padded, box)]
            pad = tensor.PadOp(
                RankedTensorType.get(padded, elem),
                part.result,
                [],
                [],
                DenseI64ArrayAttr.get([0] * len(box)),
                DenseI64ArrayAttr.get(high),
            )
            body = pad.regions[0].blocks.append(*[IndexType.get()] * len(box))
            with InsertionPoint(body):
                zero = arith.ConstantOp(
                    elem,
                    (
                        IntegerAttr.get(elem, 0)
                        if isinstance(elem, IntegerType)
                        else FloatAttr.get(elem, 0.0)
                    ),
                )
                tensor.YieldOp(zero.result)
        mm.operands[i] = pad.result
        for f in load.fills:
            f.erase()
        buffers.append(alloc.results[0])
    return k_tail, buffers


def _normalize_tiles(func, grid, st, part, dest, view):
    """Steps 2 and 3 of the module's doc on `func`, whose launch dims are the
    output tile's dims. Returns the actual sizes and the tile sizes."""
    stored, dim_of, tile = _stores(func, grid, st, part, view)
    if any(l != d for l, d in dim_of.items()):
        raise _Decline("launch dims that are not the tile's")

    # The matrix's extent along each tile dim; every program stores the part
    # of its tile inside it.
    extent = []
    for d in range(len(tile)):
        extent.append(
            max(key[d] * tile[d] + ext[d] for key, (ext, _) in stored.items())
        )
        for key, (ext, _) in stored.items():
            if ext[d] != max(0, min(extent[d] - key[d] * tile[d], tile[d])):
                raise _Decline("a stored part that is not the matrix's")
    # A program that stores nothing (more blocks than the matrix fills) would
    # store a whole tile: the padding path does not clip a launch whose
    # extent is a multiple of the tile.
    if any(0 in ext for ext, _ in stored.values()):
        raise _Decline("a program that stores nothing")

    # For each tile buffer, the first piece must cover every element the
    # stored part reaches, and the other pieces none of them.
    grid_env, programs = grid_programs(func, grid)
    pids = list(func.regions[0].blocks[0].arguments)[-3:]
    loads = [(_Load(alloc), dims) for alloc, dims in _tiles(part.operands[0]).items()]
    whole = tuple(range(len(tile)))
    elementwise = all(tuple(dims) == whole for _, dims in loads)
    if elementwise and len(tile) > 1:
        # The padding path clips each input along one launch dim; a 2-D tile
        # of an elementwise kernel needs both.
        raise _Decline("an elementwise tile that is not 1-D")
    if elementwise:
        # Each load must move with the tile, as the store does, for the
        # padding path to clip it along the vector.
        for load, _ in loads:
            view = load.first[2]
            stride = _mixed(view, *STRIDES)[0]

            def offset(p, view=view):
                env = {**grid_env, pids[0]: p, pids[1]: 0, pids[2]: 0}
                return _ints(_Eval(env, [EVAL_BUDGET]), view, OFFSETS)[0]

            if not isinstance(stride, int) or offset(1) - offset(0) != tile[0] * stride:
                raise _Decline("a load that does not move with the tile")
    if not elementwise:
        # A contraction: A, padded along its rows, must be the first argument
        # and B, padded along its columns, the second, as the padding path
        # assumes where their offsets do not say.
        for load, dims in loads:
            want = {(0, None): 0, (None, 1): 1}.get(tuple(dims))
            if want is None:
                raise _Decline(f"a tile buffer indexed along {dims}, not A's or B's")
            for p in load.pieces:
                if p[2].operands[0] != args_of(func)[want]:
                    raise _Decline("A or B not read from the first two arguments")
        if len(loads) != 2 or {tuple(d) for _, d in loads} != {(0, None), (None, 1)}:
            raise _Decline("not one A and one B tile")
    for load, dims in loads:

        def visit(ev, load=load, dims=dims):
            ext = stored[tuple(ev(p) for p in pids)][0]
            live = [load.shape[i] if d is None else ext[d] for i, d in enumerate(dims)]
            load.check(ev, live, dims)
            return False

        each_point(
            load.first[0],
            func.operation,
            grid_env,
            programs,
            [EVAL_BUDGET],
            visit,
        )

    for load, dims in loads:
        load.rewrite(dims)
    _set_sizes(part, SIZES, tile)
    _set_sizes(dest, SIZES, tile)
    # 0: a dim without a boundary. A 1-D tile is padded as an M x 1 one.
    actual = [e if e != g * t else 0 for e, g, t in zip(extent, grid, tile)]
    return actual + [0] * (2 - len(actual)), list(tile) + [1] * (2 - len(tile))


# -- a program's loop over rows, spread over cores ------------------------------
#
# A persistent program loops over pieces of work, as many programs running as
# the device holds. When the pieces are rows (each iteration reduces a row and
# computes from it) and independent, the iterations run on the cores of a
# herd, mlir-air's warps: the loop becomes an scf.forall over C cores, each
# running every C-th iteration in an scf.for. Iterations are independent when
# no two of them access the same memory with one of them storing to it,
# checked on the host addresses the kernel is launched with.

#: the mapping that marks the forall: a forall without one and with a single
#: iteration is folded away, and the herd with it
_CORES_MAPPING = "[#gpu.thread<x>]"


def _arg_view(v, func):
    """The views from kernel argument to `v` (a reinterpret_cast of the
    argument, then subviews and casts), outermost first, and the argument's
    position."""
    chain = []
    o = _owner(v)
    while o is not None and o.name in ("memref.subview", "memref.cast"):
        chain.append(o)
        o = _owner(o.operands[0])
    if o is None or o.name != "memref.reinterpret_cast":
        raise _Decline("an access not through a view of an argument")
    args = args_of(func)
    if o.operands[0] not in args:
        raise _Decline("a view of something other than an argument")
    return [o] + chain[::-1], args.index(o.operands[0])


def _span(ev, views):
    """The first and last element of the argument that the last of `views`
    (as `_arg_view` gives them) covers; the last before the first when it
    covers none (a tile wholly past the matrix)."""
    off = _ints(ev, views[0], OFFSETS)[0]
    sizes = _ints(ev, views[0], SIZES)
    strides = _ints(ev, views[0], STRIDES)
    for v in views[1:]:
        if v.name == "memref.cast":
            continue
        sub_sizes = _ints(ev, v, SIZES)
        if len(sub_sizes) != len(sizes):
            raise _Decline("a rank-reducing subview")
        off += sum(o * st for o, st in zip(_ints(ev, v, OFFSETS), strides))
        strides = [s * st for s, st in zip(_ints(ev, v, STRIDES), strides)]
        sizes = sub_sizes
    if any(st < 0 for st in strides):
        raise _Decline("a negative stride")
    if 0 in sizes:
        return off, off - 1
    return off, off + sum((n - 1) * st for n, st in zip(sizes, strides))


def _loop_accesses(loop, func):
    """The accesses of kernel arguments in the body of `loop`: [(the op, its
    views as `_arg_view` gives them, the argument's position, whether it
    stores)]."""
    accesses = []
    for o in _walk(loop):
        if o is loop:
            continue
        if o.name == "memref.copy":
            for k, store in ((0, False), (1, True)):
                try:
                    accesses.append((o, *_arg_view(o.operands[k], func), store))
                except _Decline:
                    pass  # a buffer of the kernel's own
        elif o.name == "bufferization.materialize_in_destination":
            accesses.append((o, *_arg_view(o.operands[1], func), True))
        elif o.name in ("memref.load", "memref.store"):
            # (a buffer each iteration allocates for itself is its own)
            buf = _owner(_views(o.operands[0 if o.name == "memref.load" else 1])[0])
            inside = buf is not None and buf.name == "memref.alloc"
            p = buf.parent if inside else None
            while p is not None and p != loop:
                p = p.parent
            if p is None:
                raise _Decline(f"a {o.name} in the loop")
    return accesses


def _independent(loop, func, grid, bases, rerun=False):
    """Whether the iterations of `loop` (in each program of `grid`) touch
    disjoint memory where one of them stores; with `rerun`, also whether
    each may run again (it loads nothing it stores to). `bases` gives each
    pointer argument's host address and element size ({position: (address,
    bytes)}): arguments can alias. Raises _Decline when it cannot tell."""
    accesses = _loop_accesses(loop, func)
    if not any(store for *_, store in accesses):
        raise _Decline("a loop that stores nothing")
    grid_env, programs = grid_programs(func, grid)
    iv = loop.regions[0].blocks[0].arguments[0]
    for program in programs:
        spans = []  # (first byte, last byte, iteration, stores)
        for op, views, arg, store in accesses:
            if arg not in bases:
                raise _Decline("an argument without a host address")
            base, size = bases[arg]

            def visit(ev, views=views, base=base, size=size, store=store):
                first, last = _span(ev, views)
                if first <= last:
                    spans.append(
                        (
                            base + first * size,
                            base + (last + 1) * size - 1,
                            ev(iv),
                            store,
                        )
                    )
                return False

            each_point(op, func.operation, grid_env, [program], [EVAL_BUDGET], visit)
        # Two spans of different iterations, one a store, must not overlap.
        spans.sort()
        open_ = []  # spans that may still overlap the next one
        for lo, hi, it, store in spans:
            open_ = [t for t in open_ if t[1] >= lo]
            if any(
                (t[2] != it and (t[3] or store)) or (rerun and t[3] != store)
                for t in open_
            ):
                _log("loop iterations that access the same memory")
                return False
            open_.append((lo, hi, it, store))
    return True


#: marks a module whose row is stored over its own load, shifted: a row
#: streamed through a core a chunk at a time would overwrite input its later
#: chunks still read, so such a row is not streamed
_SHIFTED_IN_PLACE = "npu.rows_stored_shifted"
#: On a module whose program's loop accumulating a product of tiles goes on
#: a core as a persistent program's loop over its tiles does (the padding
#: path cannot read its tiles: `windows_for_column_major_b`).
_PRODUCTS_ON_CORES = "npu.products_on_cores"


def _stored_shifted(scope, func, grid, bases):
    """Whether an iteration of the work in `scope` (a loop over rows, or the
    kernel's body) stores over memory it loads without storing exactly where
    it loads (`bases` as for `_independent`). True when it cannot tell."""
    iv = scope.regions[0].blocks[0].arguments[0] if scope.name == "scf.for" else None
    try:
        accesses = _loop_accesses(scope, func)
        grid_env, programs = grid_programs(func, grid)
        for program in programs:
            spans = {}  # iteration: [(first byte, last byte, stores)]
            for op, views, arg, store in accesses:
                if arg not in bases:
                    return True
                base, size = bases[arg]

                def visit(ev, views=views, base=base, size=size, store=store):
                    first, last = _span(ev, views)
                    it = ev(iv) if iv is not None else 0
                    if first <= last:
                        spans.setdefault(it, []).append(
                            (base + first * size, base + (last + 1) * size - 1, store)
                        )
                    return False

                each_point(
                    op, func.operation, grid_env, [program], [EVAL_BUDGET], visit
                )
            for group in spans.values():
                for lo, hi, store in group:
                    if not store:
                        continue
                    for lo2, hi2, store2 in group:
                        if (
                            not store2
                            and lo <= hi2
                            and lo2 <= hi
                            and (lo, hi) != (lo2, hi2)
                        ):
                            return True
    except (_Decline, _Unknown):
        return True
    return False


#: ops of a linalg op's body, not ops on rows themselves
_LINALG_BODY_OPS = ("linalg.yield", "linalg.index")


def _stage_scalar_stores(func):
    """In `func`, a scalar stored straight to a kernel argument (a row's
    mean, say) stored into a buffer of one element instead, which is then
    copied there: a core cannot store to the host's memory, only copy a
    buffer of its own there."""
    from air.dialects import arith, memref

    for o in [
        o for o in _walk(func.operation) if o.name in ("affine.store", "memref.store")
    ]:
        dst = o.operands[1]
        if _owner(_views(dst)[0]) is None:
            continue
        if _owner(_views(dst)[0]).name != "memref.reinterpret_cast":
            continue
        t = MemRefType(dst.type)
        if t.shape != [1]:
            continue
        with InsertionPoint(o), Location.unknown():
            buf = memref.AllocOp(MemRefType.get([1], t.element_type), [], []).result
            zero = arith.ConstantOp(IndexType.get(), 0).result
            memref.StoreOp(o.operands[0], buf, [zero])
            memref.CopyOp(buf, dst)
        o.erase()


def _load_of(alloc):
    """When `alloc` is a load's buffer -- written by one copy into a view of
    it and by fills of other views (the load's padding), both right in its
    block, and otherwise only read -- that copy and those fills; else None."""
    copy, fills = None, []
    stack = [alloc.results[0]]
    while stack:
        for u in stack.pop().uses:
            o = u.owner.operation
            if o.name in ("memref.subview", "memref.cast"):
                stack.append(o.results[0])
            elif o.name == "memref.copy" and u.operand_number == 1:
                if copy is not None:
                    return None
                copy = o
            elif o.name == "linalg.fill" and u.operand_number == 1:
                fills.append(o)
            elif not (
                o.name == "bufferization.to_tensor"
                or (o.name == "memref.copy" and u.operand_number == 0)
            ):
                return None
    if copy is None or any(w.parent != alloc.parent for w in [copy] + fills):
        return None
    return copy, fills


def _same_load(a, b):
    """Whether loads `a` and `b` (as _load_of gives them) write the same
    elements: the same source to the same window, the same fills."""
    (ca, fa), (cb, fb) = a, b
    if ca.operands[0] != cb.operands[0]:
        return False
    if _window(ca.operands[1]) != _window(cb.operands[1]) or len(fa) != len(fb):
        return False
    key = lambda f: _window(f.operands[1])  # noqa: E731
    return all(
        key(x) == key(y) and key(x) is not None and x.operands[0] == y.operands[0]
        for x, y in zip(sorted(fa, key=key), sorted(fb, key=key))
    )


def _stores_miss(src, first, last, func, grid, bases, at=None):
    """Whether no store to a kernel argument from `first` up to `last` (ops
    of one block) touches the memory `src`, a view of an argument, covers in
    the same program (where it is at `at`, at `first` by default). `bases`
    as for `_independent`."""
    ops = [o.operation for o in _block_of(first).operations]
    i = next(k for k, o in enumerate(ops) if o == first)
    j = next(k for k, o in enumerate(ops) if o == last)
    stores = []
    for o in ops[i:j]:
        for x in _walk(o):
            if x.name == "memref.copy":
                dst = x.operands[1]
            elif x.name == "bufferization.materialize_in_destination":
                dst = x.operands[1]
            elif x.name in ("memref.store", "affine.store"):
                dst = x.operands[1]
            else:
                continue
            if _owner(_views(dst)[0]) is not None and (
                _owner(_views(dst)[0]).name == "memref.alloc"
            ):
                continue  # a buffer of the kernel's own
            stores.append((x, dst))
    if not stores:
        return True
    grid_env, programs = grid_programs(func, grid)

    def spans(op, v, program):
        views, arg = _arg_view(v, func)
        if arg not in bases:
            raise _Decline("an argument without a host address")
        base, size = bases[arg]
        out = []

        def visit(ev):
            lo, hi = _span(ev, views)
            if lo <= hi:
                out.append((base + lo * size, base + (hi + 1) * size - 1))
            return False

        each_point(op, func.operation, grid_env, [program], [EVAL_BUDGET], visit)
        return out

    try:
        for program in programs:
            loaded = spans(at or first, src, program)
            for x, dst in stores:
                for lo, hi in spans(x, dst, program):
                    if any(lo <= h and l <= hi for l, h in loaded):
                        return False
    except (_Decline, _Unknown) as e:
        _log(e)
        return False
    return True


def _erase_dead_views(v):
    """Erase the subviews and casts of `v`, and theirs, that nothing uses."""
    for u in list(v.uses):
        o = u.owner.operation
        if o.name in ("memref.subview", "memref.cast"):
            _erase_dead_views(o.results[0])
            if not any(True for _ in o.results[0].uses):
                o.erase()


def _merge_repeated_loads(func, grid, bases):
    """In `func`, a load of a row that an earlier load in the same block
    already brought in (the same source, the same padding), with nothing
    stored over that source in between, made the earlier one's buffer: one
    buffer and one transfer, not one per load. The buffer is then read
    only: an op that would update it in place copies it first."""
    for block_op in [func.operation] + [
        o for o in _walk(func.operation) if o.name in ("scf.for", "scf.forall")
    ]:
        block = block_op.regions[0].blocks[0]
        loads = []  # (alloc, load)
        for o in list(block.operations):
            o = o.operation
            if o.name != "memref.alloc" or MemRefType(o.results[0].type).rank != 1:
                continue
            load = _load_of(o)
            if load is None:
                continue
            same = [
                (a, ld)
                for a, ld in loads
                if a.results[0].type == o.results[0].type and _same_load(ld, load)
            ]
            if not same or not _stores_miss(
                load[0].operands[0], same[0][1][0], load[0], func, grid, bases
            ):
                loads.append((o, load))
                continue
            keep = same[0][0]
            for w in [load[0]] + load[1]:
                w.erase()
            _erase_dead_views(o.results[0])
            o.results[0].replace_all_uses_with(keep.results[0])
            o.erase()
            # One tensor of the buffer for all its loads (a buffer may have
            # only one restrict to_tensor), read only.
            tensors = [
                u.owner.operation
                for u in keep.results[0].uses
                if u.owner.operation.name == "bufferization.to_tensor"
            ]
            ops = [x.operation for x in block.operations]
            tensors.sort(key=lambda t: next(k for k, x in enumerate(ops) if x == t))
            for t in tensors[1:]:
                t.results[0].replace_all_uses_with(tensors[0].results[0])
                t.erase()
            if "writable" in tensors[0].attributes:
                del tensors[0].attributes["writable"]


def _works_on_rows(op):
    """Whether the linalg ops in `op` work on rows: elementwise ops, fills
    and reductions of 1-D tensors and buffers, with at least one reduction
    of a row (to a 0-D tensor)."""
    reduces = 0
    for o in _walk(op):
        if not o.name.startswith("linalg.") or o.name in _LINALG_BODY_OPS:
            continue
        if o.name not in ("linalg.generic", "linalg.reduce", "linalg.fill"):
            return False
        ranks = []
        for x in o.operands:
            try:
                ranks.append(ShapedType(x.type).rank)
            except ValueError:
                pass  # a scalar
        if any(r > 1 for r in ranks):
            return False
        reduces += o.name == "linalg.reduce" and ranks[:1] == [1]
    return reduces > 0


def _whole_tiles(m, func, grid, ctx):
    """Make the tiles the loop of `func` loads static: when its last
    iteration loads part of one (the rows left over, a mask past them), that
    iteration is peeled off, and the sizes that then take one value over
    the programs of `grid` and the iterations folded. Whether no size is left
    computed."""
    from air.dialects import arith

    def computed():
        return any(
            o.name == "memref.subview"
            and any(isinstance(x, tuple) for x in _mixed(o, *SIZES))
            for o in _walk(_kernel_func(m).operation)
        )

    pm = air.passmanager.PassManager.parse(_PIPELINE, context=ctx)
    if fold_uniform(func, grid):
        pm.run(m.operation)
    if not computed():
        return True
    func = _kernel_func(m)
    loops = [o for o in _walk(func.operation) if o.name == "scf.for"]
    if len(loops) != 1:
        return False
    loop = loops[0]
    ev = _Eval({}, [EVAL_BUDGET])
    try:
        lb, ub, step = (ev(loop.operands[i]) for i in range(3))
    except _Unknown:
        return False
    trips = -(-(ub - lb) // step) if step > 0 else 0
    if trips < 1:
        return False
    # the loop's last iteration in a loop of its own after it
    last = lb + (trips - 1) * step
    it = IntegerType(loop.regions[0].blocks[0].arguments[0].type)
    tail = loop.clone(InsertionPoint(loop))
    tail.move_after(loop)
    with InsertionPoint(loop), Location.unknown():
        at = arith.ConstantOp(it, IntegerAttr.get(it, last)).result
    loop.operands[1] = at
    tail.operands[0] = at
    for i, r in enumerate(loop.results):
        for u in list(r.uses):
            if u.owner.operation != tail:
                u.owner.operation.operands[u.operand_number] = tail.results[i]
        tail.operands[3 + i] = r
    pm.run(m.operation)
    if fold_uniform(_kernel_func(m), grid):
        pm.run(m.operation)
    return not computed()


#: linalg ops of 2-D tiles besides elementwise ops, fills and reductions:
#: products of two tiles and transposes of one
_TILE_CONTRACTIONS = ("linalg.matmul", "linalg.transpose")


def _works_on_tiles(op, products=False):
    """Whether the linalg ops in `op` work on 2-D tiles: elementwise ops,
    fills, products and transposes of them, with at least one reduction of a
    tile along one dim (to a 1-D tensor), or with `products`, at least one
    product."""
    reduces = 0
    for o in _walk(op):
        if not o.name.startswith("linalg.") or o.name in _LINALG_BODY_OPS:
            continue
        if o.name not in (
            "linalg.generic",
            "linalg.reduce",
            "linalg.fill",
            *_TILE_CONTRACTIONS,
        ):
            return False
        ranks = []
        for x in o.operands:
            try:
                ranks.append(ShapedType(x.type).rank)
            except ValueError:
                pass  # a scalar
        if any(r > 2 for r in ranks):
            return False
        reduces += o.name == "linalg.reduce" and ranks[:2] == [2, 1]
        reduces += products and o.name == "linalg.matmul"
    return reduces > 0


def _loops_over_products(loops):
    """Whether one of `loops` runs loops that accumulate a product of tiles:
    a persistent program's loop over its tiles, each a K loop; or, carrying
    no tile, computes a product (each tile's K one step). Or whether two of
    `loops`, one after the other, each accumulate a product (K loops): a
    program computing a tile of each of several products in turn, as one of
    a grouped GEMM does when each group gives it one tile."""

    def accumulates(loop):
        # (every value it carries a matmul's: no other state, as an
        # attention's row maxima and sums)
        body = loop.regions[0].blocks[0]
        yielded = list(body.operations)[-1].operands
        return len(yielded) > 0 and all(
            _owner(v) is not None and _owner(v).name == "linalg.matmul" for v in yielded
        )

    if sum(1 for loop in loops if accumulates(loop)) > 1:
        return True
    for loop in loops:
        if not any(isinstance(r.type, RankedTensorType) for r in loop.results) and any(
            x.name == "linalg.matmul" for x in _walk(loop)
        ):
            return True
        for o in _walk(loop):
            if o == loop or o.name != "scf.for":
                continue
            if any(isinstance(r.type, RankedTensorType) for r in o.results) and any(
                x.name == "linalg.matmul" for x in _walk(o)
            ):
                return True
    return False


def _fill_the_rest(op):
    """In `op`, make a fill of a buffer that a copy then writes the start of
    (a masked load's padding: fill, then copy the part in bounds) fill the
    rest only. The two writes are then disjoint and need no order: a core's
    next row can arrive while it pads this one."""
    from air.dialects import memref

    for alloc in [o for o in _walk(op) if o.name == "memref.alloc"]:
        buf = alloc.results[0]
        shape = MemRefType(buf.type).shape
        if len(shape) != 1:
            continue
        fills, parts = [], []
        for u in buf.uses:
            o = u.owner.operation
            if o.name == "linalg.fill" and u.operand_number == 1:
                fills.append(o)
            elif o.name == "memref.subview":
                parts.append(o)
        if len(fills) != 1 or len(parts) != 1:
            continue
        part = parts[0]
        offs, sizes = _mixed(part, *OFFSETS), _mixed(part, *SIZES)
        copies = [
            u.owner.operation
            for u in part.results[0].uses
            if u.owner.operation.name == "memref.copy" and u.operand_number == 1
        ]
        if offs != [0] or not isinstance(sizes[0], int) or len(copies) != 1:
            continue
        n = sizes[0]
        if not 0 < n < shape[0]:
            continue
        fill = fills[0]
        with InsertionPoint(fill), Location.unknown():
            rest = memref.SubViewOp(
                MemRefType.get(
                    [shape[0] - n],
                    MemRefType(buf.type).element_type,
                    Attribute.parse(f"strided<[1], offset: {n}>"),
                    MemRefType(buf.type).memory_space,
                ),
                buf,
                [],
                [],
                [],
                DenseI64ArrayAttr.get([n]),
                DenseI64ArrayAttr.get([shape[0] - n]),
                DenseI64ArrayAttr.get([1]),
            ).result
        fill.operands[1] = rest


def _views(v):
    """The buffer `v` is a view of (through subviews and casts), and the
    subviews from it to `v`, outermost first."""
    chain = []
    o = _owner(v)
    while o is not None and o.name in ("memref.subview", "memref.cast"):
        if o.name == "memref.subview":
            chain.append(o)
        v = o.operands[0]
        o = _owner(v)
    return v, chain[::-1]


def _window(v):
    """The elements [first, last + 1) of its buffer that `v`, a rank-1
    unit-stride view of it, lies in (the outermost subview's), None unless
    static."""
    buf, chain = _views(v)
    if any(_mixed(o, *STRIDES) != [1] for o in chain):
        return None
    shape = MemRefType(buf.type).shape
    if shape[0] == DYNAMIC:
        return None
    if not chain:
        return 0, shape[0]
    off, size = _mixed(chain[0], *OFFSETS)[0], _mixed(chain[0], *SIZES)[0]
    if isinstance(off, tuple):
        # (a chunk at a loop's offset: somewhere in the buffer)
        return 0, shape[0]
    if isinstance(size, tuple):
        return None
    return off, off + size


def _view_on(root, chain, shift, ip):
    """`chain` (as `_views` gives it) rebuilt on `root`, its outermost
    offset moved by `shift`, at `ip`."""
    from air.dialects import memref

    v = root
    with ip, Location.unknown():
        for k, sub in enumerate(chain):
            offs, sizes = _mixed(sub, *OFFSETS), _mixed(sub, *SIZES)
            static_offs = [DYNAMIC if isinstance(x, tuple) else x for x in offs]
            static_sizes = [DYNAMIC if isinstance(x, tuple) else x for x in sizes]
            if k == 0 and shift:
                # (_window gives a dynamic offset the whole buffer, which
                # only a view of all of it holds: no shift then)
                assert static_offs[0] != DYNAMIC
                static_offs[0] += shift
            vt = MemRefType(v.type)
            _, base = vt.get_strides_and_offset()
            at = (
                "?"
                if base == DYNAMIC or static_offs[0] == DYNAMIC
                else base + static_offs[0]
            )
            v = memref.SubViewOp(
                MemRefType.get(
                    static_sizes,
                    vt.element_type,
                    Attribute.parse(
                        "strided<[1]>" if at == 0 else f"strided<[1], offset: {at}>"
                    ),
                    vt.memory_space,
                ),
                v,
                [sub.operands[x[0]] for x in offs if isinstance(x, tuple)],
                [sub.operands[x[0]] for x in sizes if isinstance(x, tuple)],
                [],
                DenseI64ArrayAttr.get(static_offs),
                DenseI64ArrayAttr.get(static_sizes),
                DenseI64ArrayAttr.get([1]),
            ).result
    return v


def _hoist(v, before):
    """Move what defines `v` in the block of `before`, and what that uses,
    up to just before `before` when it comes after it."""
    o = _owner(v)
    if o is None or o.parent != before.parent:
        return
    for x in o.operands:
        _hoist(x, before)
    if before.is_before_in_block(o):
        o.move_before(before)


def _effects_inside(loop):
    """Whether everything `loop` writes is a buffer allocated in it."""
    for o in _walk(loop):
        if o.name == "memref.copy":
            written = [o.operands[1]]
        elif o.name in ("memref.store", "vector.transfer_write", "vector.store"):
            written = [o.operands[1]]
        elif o.name.startswith("linalg."):
            written = [x for x in o.operands if isinstance(x.type, MemRefType)][-1:]
        elif o.name in ("func.call", "air.dma_memcpy_nd"):
            return False
        else:
            continue
        for w in written:
            buf = _owner(_views(w)[0])
            if buf is None or buf.name != "memref.alloc":
                return False
            p = buf.parent
            while p is not None and p != loop:
                p = p.parent
            if p is None:
                return False
    return True


def _stream_rows(module, length):
    """In each herd of `module`, the row schedule's chunks of a row too long
    for a core (see _rows_transform) taken straight from where the row comes
    from, and put straight where it goes: a chunk of the row's buffer that its
    load copied there is copied from the load's source instead, one that the
    load's padding filled is filled; a chunk of the result's buffer that is
    then stored is stored, one that is not is not computed. The row's and the
    result's buffers (of `length` elements) are then gone. Returns whether
    every herd's were."""
    herds = [o for o in _walk(module.operation) if o.name == "air.herd"]
    done = True
    for herd in herds:
        allocs = [
            o
            for o in _walk(herd)
            if o.name == "memref.alloc"
            and MemRefType(o.results[0].type).shape == [length]
        ]
        for alloc in allocs:
            if not (_forward_loaded(alloc) or _forward_stored(alloc)):
                done = False
        _erase_idle_loops(herd)
        for alloc in allocs:
            _erase_unused(alloc)
        blocks = []
        for loop in [o for o in _walk(herd) if o.name == "scf.for"]:
            b = _block_of(loop)
            if not any(b == x for x in blocks):
                blocks.append(b)
        for b in blocks:
            _share_loop_buffers(b)
    return done


def _erase_idle_loops(op):
    """Erase the loops in `op` that write nothing but buffers of their own
    and whose results nothing uses."""
    for region in op.regions:
        for block in region.blocks:
            for o in list(block.operations):
                o = o.operation
                if (
                    o.name == "scf.for"
                    and not any(any(True for _ in r.uses) for r in o.results)
                    and _effects_inside(o)
                ):
                    o.erase()
                else:
                    _erase_idle_loops(o)


def _block_of(op):
    """The block `op` is in."""
    for region in op.parent.regions:
        for block in region.blocks:
            if any(o.operation == op for o in block.operations):
                return block
    return None


def _share_loop_buffers(block):
    """The buffers the loops of `block` (run one after the other) allocate
    each for itself, the k-th of a type in one loop and in another, made one
    buffer allocated before them: the chunks of a streamed row's passes go
    through the same core memory, and so can share a channel (aircc
    --fuse-sequential-loops). Only buffers written the same way are made
    one: a buffer the core fills is not ordered against a transfer into it
    (locks order the core's reads of what transfers bring), so a chunk of
    padding filled by the core must not share a buffer that the next pass's
    first chunk is brought into."""

    def written_by(a):
        """How `a` is written: by transfers, by the core, or both."""
        how = set()
        stack = [a.results[0]]
        while stack:
            v = stack.pop()
            for u in v.uses:
                o = u.owner.operation
                if o.name in ("memref.subview", "memref.cast"):
                    stack.append(o.results[0])
                elif o.name == "memref.copy" and u.operand_number == 1:
                    how.add("transfer")
                elif o.name == "vector.transfer_write" or (
                    o.name.startswith("linalg.")
                    and u.operand_number == len(o.operands) - 1
                ):
                    how.add("core")
        return tuple(sorted(how))

    shared = {}  # (type, k, how written) -> the alloc kept
    for o in list(block.operations):
        loop = o.operation
        if loop.name != "scf.for":
            continue
        seen = {}
        for a in list(loop.regions[0].blocks[0].operations):
            a = a.operation
            if a.name != "memref.alloc" or len(a.operands):
                continue
            t = (str(a.results[0].type), written_by(a))
            k = seen[t] = seen.get(t, -1) + 1
            for u in list(a.results[0].uses):
                if u.owner.operation.name == "memref.dealloc":
                    u.owner.operation.erase()
            if (t, k) not in shared:
                a.move_before(loop)
                shared[(t, k)] = a
            else:
                a.results[0].replace_all_uses_with(shared[(t, k)].results[0])
                a.erase()


def _accesses(buf):
    """The copies from and to views of `buf`, and whether it has other users:
    (reads, writes, fills, other)."""
    reads, writes, fills, other = [], [], [], False
    stack = [buf.results[0]]
    while stack:
        v = stack.pop()
        for u in v.uses:
            o = u.owner.operation
            if o.name in ("memref.subview", "memref.cast"):
                stack.append(o.results[0])
            elif o.name == "memref.copy":
                (reads if u.operand_number == 0 else writes).append(o)
            elif o.name == "linalg.fill" and u.operand_number == 1:
                fills.append(o)
            elif o.name != "memref.dealloc":
                other = True
    return reads, writes, fills, other


def _forward_loaded(alloc):
    """A row's buffer that a copy and a fill write (the load) and copies of
    its chunks read: each chunk copied from the copy's source or filled
    instead."""
    reads, writes, fills, other = _accesses(alloc)
    if other or len(writes) > 1 or len(fills) > 1 or not reads:
        return False
    sources = []  # (window, the writer)
    for w in writes + fills:
        if w.parent != (writes + fills)[0].parent:
            return False
        win = _window(w.operands[1])
        if win is None:
            return False
        sources.append((win, w))
    plan = []
    for r in reads:
        win = _window(r.operands[0])
        if win is None or any(
            _top(r, w) is None or not w.is_before_in_block(_top(r, w))
            for _, w in sources
        ):
            return False
        hit = [(sw, w) for sw, w in sources if sw[0] <= win[0] and win[1] <= sw[1]]
        if not hit:
            return False
        plan.append((r, *hit[0]))
    for r, sw, w in plan:
        if w.name == "memref.copy":
            # the chunk's offset in the copy's source: its offset in the
            # buffer, less where the copy put the source's start
            inner = _views(r.operands[0])[1]
            src_view = _view_on(w.operands[0], inner, -sw[0], InsertionPoint(r))
            r.operands[0] = src_view
        else:
            fill = w.clone(InsertionPoint(r))
            fill.operands[1] = r.operands[1]
            r.erase()
    for w in writes + fills:
        w.erase()
    return True


def _top(op, anchor):
    """The ancestor of `op` (or `op`) in the block of `anchor`, None if it
    has none there."""
    target = anchor.parent
    while op is not None:
        parent = op.parent
        if parent is None:
            return None
        if parent == target:
            return op
        op = parent
    return None


def _forward_stored(alloc):
    """A result's buffer that copies of its chunks write and one copy
    stores (its part in the store's window, at least): each chunk in the
    window stored instead, the others not written."""
    reads, writes, fills, other = _accesses(alloc)
    # (a read in whose block every write lies, after them)
    stores = [
        r
        for r in reads
        if writes
        and all(
            _top(w, r) is not None and _top(w, r).is_before_in_block(r) for w in writes
        )
    ]
    if other or fills or len(stores) != 1:
        return False
    store = stores[0]
    win = _window(store.operands[0])
    if win is None:
        return False
    plan = []
    for w in writes:
        ww = _window(w.operands[1])
        if ww is None:
            return False
        if win[0] <= ww[0] and ww[1] <= win[1]:
            plan.append((w, True))
        elif ww[1] <= win[0] or win[1] <= ww[0]:
            plan.append((w, False))
        else:
            return False
    for r in reads:
        if r is store:
            continue
        rw = _window(r.operands[0])
        # (a chunk of the result read back, as a computation's initial
        # value, only outside the window: it goes with its computation)
        if rw is None or not (rw[1] <= win[0] or win[1] <= rw[0]):
            return False
    dest = store.operands[1]
    first = store
    for w in writes:
        if _top(w, store).is_before_in_block(first):
            first = _top(w, store)
    _hoist(dest, first)
    for w, stored in plan:
        if stored:
            inner = _views(w.operands[1])[1]
            w.operands[1] = _view_on(dest, inner, -win[0], InsertionPoint(w))
        else:
            w.erase()
    store.erase()
    return True


def _erase_unused(alloc):
    """Erase `alloc` and its views when nothing but deallocs and unused
    views use it."""

    def dead(v):
        return all(
            u.owner.operation.name == "memref.dealloc"
            or (
                u.owner.operation.name in ("memref.subview", "memref.cast")
                and dead(u.owner.operation.results[0])
            )
            for u in v.uses
        )

    if not dead(alloc.results[0]):
        return

    def erase(v):
        for u in list(v.uses):
            o = u.owner.operation
            if o.name in ("memref.subview", "memref.cast"):
                erase(o.results[0])
            o.erase()

    erase(alloc.results[0])
    alloc.erase()


def _invariant_view(v, forall):
    """Whether `v` is a view of a kernel argument at static offsets made of
    nothing defined in `forall` but the view ops themselves: the same for
    every program and every core."""
    o = _owner(v)
    while o is not None and o.name in ("memref.subview", "memref.cast"):
        if o.name == "memref.subview" and len(o.operands) != 1:
            return False
        o = _owner(o.operands[0])
    return (
        o is not None
        and o.name == "memref.reinterpret_cast"
        and len(o.operands) == 1
        and _owner(o.operands[0]) is None
    )


def _rebase(old, new):
    """Make the users of `old` (a buffer or view) use `new`, a view with the
    same shape: subviews of it are rebuilt on `new`, as are theirs."""
    from air.dialects import memref

    for u in list(old.uses):
        o = u.owner.operation
        if o.name == "memref.subview":
            rebuilt = _view_on(new, [o], 0, InsertionPoint(o))
            _rebase(o.results[0], rebuilt)
            o.erase()
        else:
            o.operands[u.operand_number] = new


#: marks a load's copy that no store before it in its program overlaps, so
#: that it may move ahead of them (see _gather_shared_loads)
_GATHERABLE = "npu.gatherable"


def _mark_gatherable(block, func, grid, bases):
    """Mark (_GATHERABLE) the copies of the loads in `block`, the work of one
    program (or loop iteration), that no store to an argument before them in
    `block` overlaps, on the launch's host addresses (`bases` as for
    `_independent`)."""
    ops = [
        o.operation for o in block.operations if o.operation.name != "arith.constant"
    ]
    if not ops:
        return
    for o in ops:
        if o.name != "memref.alloc" or MemRefType(o.results[0].type).rank != 1:
            continue
        load = _load_of(o)
        if load is None:
            continue
        copy = load[0]
        if _stores_miss(copy.operands[0], ops[0], copy, func, grid, bases, at=copy):
            copy.attributes[_GATHERABLE] = UnitAttr.get()


def _gather_shared_loads(func):
    """In each forall of cores in `func` whose body loads more rows than a
    core takes streams (two), the rows every program and core loads alike (a
    layer norm's weight and bias) gathered: copied into one shared buffer
    outside the forall, which one transfer brings to the core, each load's
    buffer a part of it. mlir-air's layer_norm example packs weight and bias
    into one buffer on the host for the same reason: a core's routing caps
    the streams it takes from the host's memory. Only loads _mark_gatherable
    marked move: a store ahead of one in its program may overlap its source."""
    from air.dialects import memref

    for forall in [
        o
        for o in _walk(func.operation)
        if o.name == "scf.forall"
        and "mapping" in o.attributes
        and str(o.attributes["mapping"]) == _CORES_MAPPING
    ]:
        block = forall.regions[0].blocks[0]
        loads = []
        for o in block.operations:
            o = o.operation
            if o.name != "memref.alloc" or MemRefType(o.results[0].type).rank != 1:
                continue
            load = _load_of(o)
            if load is not None:
                loads.append((o, load))
        shared = [
            (a, ld)
            for a, ld in loads
            if _GATHERABLE in ld[0].attributes
            and _invariant_view(ld[0].operands[0], forall)
        ]
        if len(loads) <= 2 or len(shared) < 2:
            continue
        t0 = MemRefType(shared[0][0].results[0].type)
        shared = [
            (a, ld)
            for a, ld in shared
            if MemRefType(a.results[0].type).element_type == t0.element_type
            and MemRefType(a.results[0].type).has_static_shape
        ]
        if len(shared) < 2:
            continue
        sizes = [MemRefType(a.results[0].type).shape[0] for a, _ in shared]
        total = sum(sizes)
        # (before every shared buffer, whose views and padding fills, ahead
        # of its copy, become views of this one)
        first = min(
            (a for a, _ in shared),
            key=lambda a: next(
                k for k, x in enumerate(block.operations) if x.operation == a
            ),
        )
        with Location.unknown():
            with InsertionPoint(forall):
                gathered = memref.AllocOp(
                    MemRefType.get([total], t0.element_type), [], []
                ).result
            with InsertionPoint(first):
                local = memref.AllocOp(
                    MemRefType.get([total], t0.element_type), [], []
                ).result
                memref.CopyOp(gathered, local)
                views = []
                start = 0
                for n in sizes:
                    views.append(_subview(local, start, n))
                    start += n
            start = 0
            parts = []
            for (a, (copy, fills)), n in zip(shared, sizes):
                # the load's source, from outside the forall, into its part
                src = copy.operands[0]
                _hoist_out(src, forall)
                dst_chain = _views(copy.operands[1])[1]
                with InsertionPoint(forall):
                    part = _subview(gathered, start, n)
                    dst = (
                        _view_on(part, dst_chain, 0, InsertionPoint(forall))
                        if dst_chain
                        else part
                    )
                    memref.CopyOp(src, dst)
                copy.erase()
                parts.append((a, start, n))
                start += n
            for (a, _, _), view in zip(parts, views):
                _rebase(a.results[0], view)
                a.erase()


def _unmark_gatherable(func):
    """Drop the marks _mark_gatherable left."""
    for o in _walk(func.operation):
        if _GATHERABLE in o.attributes:
            del o.attributes[_GATHERABLE]


def _subview(buf, start, n):
    """The view of elements [start, start + n) of rank-1 `buf`."""
    from air.dialects import memref

    t = MemRefType(buf.type)
    return memref.SubViewOp(
        MemRefType.get(
            [n],
            t.element_type,
            Attribute.parse(f"strided<[1], offset: {start}>"),
            t.memory_space,
        ),
        buf,
        [],
        [],
        [],
        DenseI64ArrayAttr.get([start]),
        DenseI64ArrayAttr.get([n]),
        DenseI64ArrayAttr.get([1]),
    ).result


def _hoist_out(v, region_op):
    """Move what defines `v` inside `region_op` out, before it."""
    o = _owner(v)
    if o is None:
        return
    p = o
    while p is not None and p != region_op:
        p = p.parent
    if p is None:
        return  # already outside
    for x in o.operands:
        _hoist_out(x, region_op)
    o.move_before(region_op)


def _on_cores(m, func, ctx, grid, bases, cores):
    """`m` with the body of `func` (but its constants), one program, in a
    forall of cores: of as many programs of a one-dimensional `grid` as there
    are cores (at most `cores`), launched together (programs may run at
    once). When they do not divide the grid, the cores past its last program
    run that one again, which it must allow: it loads nothing it stores to.
    The module notes the programs per launch (_PROGRAMS_PER_LAUNCH)."""
    from air.dialects import arith, scf

    n_programs = grid[0] if grid[1] == grid[2] == 1 else 1
    count = max(1, min(cores, n_programs, _cores_streams_allow(func)))
    if n_programs % count and not _program_reruns(func, grid, bases):
        count = max(c for c in range(1, count + 1) if n_programs % c == 0)
    block = func.regions[0].blocks[0]
    _mark_gatherable(block, func, grid, bases)
    ops = [
        o.operation
        for o in block.operations
        if o.operation.name not in ("arith.constant", "func.return")
    ]
    forall = scf.ForallOp(
        [0],
        [count],
        [1],
        mapping=Attribute.parse(_CORES_MAPPING),
        ip=InsertionPoint(ops[0]),
    )
    body = forall.regions[0].blocks[0]
    with InsertionPoint(body):
        scf.InParallelOp()
    for o in ops:
        o.move_before(list(body.operations)[-1])
    if count > 1:
        # program id: launch * count + core, at most the last program
        pid = args_of(func)[-GRID_ARGS // 2]
        it = IntegerType(pid.type)
        with InsertionPoint.at_block_begin(body), Location.unknown():
            c = lambda x: arith.ConstantOp(
                it, IntegerAttr.get(it, x)
            ).result  # noqa: E731
            core = arith.IndexCastOp(it, body.arguments[0]).result
            first = arith.MulIOp(pid, c(count)).result
            program = arith.AddIOp(first, core).result
            if n_programs % count:
                program = arith.MinSIOp(program, c(n_programs - 1)).result
        for u in list(pid.uses):
            o = u.owner.operation
            if o != first.owner.operation:
                o.operands[u.operand_number] = program
        m.operation.attributes[_PROGRAMS_PER_LAUNCH] = IntegerAttr.get(
            IntegerType.get_signless(64), count
        )
    _fill_the_rest(forall.operation)
    _gather_shared_loads(func)
    _unmark_gatherable(func)
    air.passmanager.PassManager.parse(
        "builtin.module(canonicalize,cse)", context=ctx
    ).run(m.operation)
    return str(m).encode("utf-8")


#: of the DMA channels each shim tile has into the host's memory (two) and
#: out of it (two), how many programs spread over cores may take: one. The
#: placer keeps a herd's shim transfers near it; on npu2 it placed 12 of the
#: 16 output channels for four cores of a layer norm, not 15 for five.
_SHIM_CHANNELS = 1


def _cores_streams_allow(func):
    """How many cores, each running the body of `func`, the shim tiles can
    feed: each core takes a channel per copy between it and an argument, in
    and out (_SHIM_CHANNELS per shim tile); copies into a buffer every core
    shares are counted as a core's."""
    columns = array_resources(detect_npu_version())[2]
    budget = _SHIM_CHANNELS * columns
    per_core = [0, 0]  # into the cores, out of them
    for o in _walk(func.operation):
        if o.name != "memref.copy":
            continue
        for k in (0, 1):
            root = _owner(_views(o.operands[k])[0])
            if root is not None and root.name == "memref.reinterpret_cast":
                per_core[k] += 1
    return max(1, min(budget // max(n, 1) for n in per_core))


#: marks a module whose launches each run this many programs, on as many cores
_PROGRAMS_PER_LAUNCH = "npu.programs_per_launch"


def _stores_program_free(loop, func):
    """Whether every tile `loop` stores is computed from the tiles it loads
    alone (`_tiles` with the program ids): no seed of a program's id, no
    position read. A program running another's tile then stores the values
    that one stores."""
    pids = list(func.regions[0].blocks[0].arguments)[-GRID_ARGS // 2 :]
    try:
        for st in _walk(loop):
            if st.name != "bufferization.materialize_in_destination":
                continue
            tile = st.operands[0]
            o = _owner(tile)
            if o is not None and o.name == "tensor.extract_slice":
                tile = o.operands[0]
            _tiles(tile, pids)
    except (_Decline, _Unknown) as e:
        _log(e)
        return False
    return True


def _program_reruns(func, grid, bases, across=False):
    """Whether a program of `func` over `grid` may run again with the same
    result: it loads nothing it stores to. With `across`, whether no program
    loads what any stores to. `bases` as for `_independent`."""
    grid_env, programs = grid_programs(func, grid)
    loads, stores = [], []
    for o in _walk(func.operation):
        if o.name == "memref.copy":
            for k, lst in ((0, loads), (1, stores)):
                try:
                    lst.append((o, *_arg_view(o.operands[k], func)))
                except _Decline:
                    pass
        elif o.name == "bufferization.materialize_in_destination":
            try:
                stores.append((o, *_arg_view(o.operands[1], func)))
            except _Decline:
                return False
        elif o.name in ("memref.store", "affine.store", "memref.load", "affine.load"):
            mem = o.operands[1] if o.name.endswith("store") else o.operands[0]
            root = _owner(_views(mem)[0])
            if root is None or root.name != "memref.alloc":
                return False  # (one element of an argument: not traced)
    try:
        spans = {}
        for program in programs:
            if not across:
                spans = {}
            for kind, lst in (("load", loads), ("store", stores)):
                out = spans.setdefault(kind, [])
                for op, views, arg in lst:
                    if arg not in bases:
                        return False
                    base, size = bases[arg]

                    def visit(ev, views=views, base=base, size=size, out=out):
                        lo, hi = _span(ev, views)
                        if lo <= hi:
                            out.append((base + lo * size, base + (hi + 1) * size - 1))
                        return False

                    each_point(
                        op, func.operation, grid_env, [program], [EVAL_BUDGET], visit
                    )
            if any(
                lo <= h and l <= hi
                for lo, hi in spans["load"]
                for l, h in spans["store"]
            ):
                return False
    except (_Decline, _Unknown) as e:
        _log(e)
        return False
    return True


def _view_moved_back(view, back, ip):
    """A copy of host view `view` (a reinterpret_cast with one computed
    offset), at `ip`, `back` elements (an index value) before it."""
    from air.dialects import arith, memref

    (at,) = _segment(view, 1)
    with ip, Location.unknown(view.context):
        off = arith.SubIOp(view.operands[at], back).result
        return memref.ReinterpretCastOp(
            view.results[0].type,
            view.operands[0],
            [off],
            [view.operands[i] for i in _segment(view, 2)],
            [view.operands[i] for i in _segment(view, 3)],
            view.attributes["static_offsets"],
            view.attributes["static_sizes"],
            view.attributes["static_strides"],
        ).result


def _boundary_tiles_as_windows(func, grid, bases):
    """Make each tile of a persistent program (`loop`'s iteration) whole: a
    tile that passes the matrix's last row (or column) is the window of
    whole rows ending there instead, its loads read whole and its store
    written whole. The rows it then repeats are another tile's, computed
    from the same rows of A and columns of B in the same order: the values
    stored again are the ones stored there. The cores then move whole tiles
    only, of one size (a part of one is a transfer of another size, which a
    core's descriptors do not take). Whether there was a partial tile;
    raises _Decline when the matrix is smaller than a tile, or the tiles
    are not independent (as when the output overlaps an input)."""
    from air.dialects import arith

    st = next(
        o
        for o in _walk(func.operation)
        if o.name == "bufferization.materialize_in_destination"
    )
    if _owner(st.operands[0]) is None or _owner(st.operands[0]).name != (
        "tensor.extract_slice"
    ):
        return False  # (whole tiles stored)
    st, part, dest, view = _store(func)
    tile = RankedTensorType(part.operands[0].type).shape
    if len(tile) != 2:
        raise _Decline("an output tile that is not 2-D")
    sizes = _mixed(part, *SIZES)
    if all(isinstance(s, int) and s == n for s, n in zip(sizes, tile)):
        return False
    grid_env, programs = grid_programs(func, grid)
    extents = [set(), set()]

    def visit(ev):
        for d in (0, 1):
            extents[d].add(_ints(ev, part, SIZES)[d])
        return False

    each_point(st, func.operation, grid_env, programs, [EVAL_BUDGET], visit)
    # A dim whose every tile is the same part (the matrix narrower than a
    # tile) stays that part, static; a dim of whole tiles and a part needs
    # the windows, and a whole tile to end one at.
    moved = [len(e) > 1 for e in extents]
    # (a dim with tiles wholly past the matrix, as a block split among
    # sub-programs leaves: their windows end at the matrix's edge too, moved
    # back by how far the tile's end passes it)
    past = [0 in e for e in extents]
    # (the window along a dim moved: a whole tile, or, of a matrix narrower
    # than a tile, the one part every tile in it is, which tiles wholly past
    # it take too)
    window = [max(e) for e in extents]
    if any(
        m and w != n and e - {0} != {w}
        for m, e, n, w in zip(moved, extents, tile, window)
    ):
        raise _Decline("a dim of tiles of several parts, none whole")
    if not any(moved):
        return False
    if not _program_reruns(func, grid, bases, across=True):
        raise _Decline("a store that reaches what a load reads")
    pids = list(func.regions[0].blocks[0].arguments)[-GRID_ARGS // 2 :]
    loads = [(_Load(a), dims) for a, dims in _tiles(part.operands[0], pids).items()]
    idx = IndexType.get()
    for load, dims in loads:
        copy, sub, src, dst = load.first
        if sub is None:
            continue  # (whole along every dim)
        if len(load.pieces) != 1:
            raise _Decline("a tile not loaded as one part")
        strides = _mixed(src, *STRIDES)
        size = _mixed(sub, *SIZES)
        back = None
        with InsertionPoint(sub), Location.unknown(func.context):
            for i, d in enumerate(dims):
                if d is None or size[i] == load.shape[i] or not moved[d]:
                    continue
                full = arith.ConstantOp(idx, window[d]).result
                ext = (
                    sub.operands[size[i][0]]
                    if isinstance(size[i], tuple)
                    else arith.ConstantOp(idx, size[i]).result
                )
                shift = (
                    _past_edge(ext, window[d])
                    if past[d]
                    else arith.SubIOp(full, ext).result
                )
                step = arith.MulIOp(
                    shift, arith.ConstantOp(idx, strides[i]).result
                ).result
                back = step if back is None else arith.AddIOp(back, step).result
        if back is None:
            continue
        whole = _view_moved_back(src, back, InsertionPoint(sub))
        # (whole along the output's dims; along K, a K tail's part)
        sub.operands[0] = whole
        if not list(src.results[0].uses):
            src.erase()
        shape = [window[d] if d is not None and moved[d] else None for d in dims]
        _set_sizes(sub, SIZES, shape)
        if dst is not None:
            _set_sizes(dst, SIZES, shape)
        if any(
            (window[d] if d is not None and moved[d] else size[i]) != load.shape[i]
            for i, d in enumerate(dims)
        ):
            continue  # (a K tail's zeros, or a static part: its fills stay)
        for f in load.fills:
            guard = f.parent
            f.erase()
            if (
                guard.name == "scf.if"
                and len(list(guard.regions[0].blocks[0].operations)) == 1
            ):
                guard.erase()
    # The store: its window moved back as its loads', whole along the dims
    # moved (a static part along the others).
    strides = _mixed(view, *STRIDES)
    dsizes = _mixed(dest, *SIZES)
    back = None
    with InsertionPoint(dest), Location.unknown(func.context):
        for d in (0, 1):
            if not moved[d]:
                continue
            ext = (
                dest.operands[dsizes[d][0]]
                if isinstance(dsizes[d], tuple)
                else arith.ConstantOp(idx, dsizes[d]).result
            )
            shift = (
                _past_edge(ext, window[d])
                if past[d]
                else arith.SubIOp(arith.ConstantOp(idx, window[d]).result, ext).result
            )
            step = arith.MulIOp(shift, arith.ConstantOp(idx, strides[d]).result).result
            back = step if back is None else arith.AddIOp(back, step).result
    dest.operands[0] = _view_moved_back(view, back, InsertionPoint(dest))
    if not list(view.results[0].uses):
        view.erase()
    shape = [window[d] if moved[d] else None for d in (0, 1)]
    _set_sizes(part, SIZES, shape)
    _set_sizes(dest, SIZES, shape)
    return True


def _k_shorter_than_a_step(func):
    """Whether the tile `func` stores (or a slice of it) is a product of
    tiles that are part of a block along K, with no loop over K (K shorter
    than a step): the padding path's schedule takes a K loop, or K whole."""
    if any(o.name == "scf.for" for o in _walk(func.operation)):
        return False
    st = [
        o
        for o in _walk(func.operation)
        if o.name == "bufferization.materialize_in_destination"
    ]
    if len(st) != 1:
        return False
    tile = st[0].operands[0]
    if _owner(tile) is not None and _owner(tile).name == "tensor.extract_slice":
        tile = _owner(tile).operands[0]
    if len(RankedTensorType(tile.type).shape) != 2:
        return False
    for alloc, dims in _tiles(tile).items():
        load = _Load(alloc)
        copy = load.first[0]
        box = MemRefType(copy.operands[0].type).shape
        if any(
            d is None and n != DYNAMIC and n < m
            for d, n, m in zip(dims, box, load.shape)
        ):
            return True
    return False


def _past_edge(ext, full):
    """How far a tile of `full` elements from its start passes the matrix's
    edge, max(start + full - edge, 0), from `ext`, the extent of it in the
    matrix as triton-shared computes it from a mask `offs < edge`:
    max(min(end, edge), start) - start (min(end, edge) folded to the edge
    when the end is known past it), bounded by `full` or not. Raises
    _Decline for another form."""
    from air.dialects import arith

    def op(v, name):
        o = _owner(v)
        if o is None or o.name != name:
            raise _Decline("a tile's extent not of a mask's form")
        return o

    sub = _owner(ext)
    if sub is not None and sub.name == "arith.minsi":
        sub = _owner(sub.operands[0])  # (the bound by `full`, when kept)
    sub = op(sub.results[0] if sub is not None else ext, "arith.subi")
    start = sub.operands[1]
    hi = op(sub.operands[0], "arith.maxsi")
    if start not in (hi.operands[0], hi.operands[1]):
        raise _Decline("a tile's extent not of a mask's form")
    other = hi.operands[1] if hi.operands[0] == start else hi.operands[0]
    # (min(end, edge), or the edge alone when the end is known past it)
    bound = _owner(other)
    edge = other if bound is not None and bound.name == "arith.constant" else None
    if edge is None:
        edge = op(other, "arith.minsi").operands[1]
    idx = IndexType.get()
    end = arith.AddIOp(start, arith.ConstantOp(idx, full).result).result
    return arith.MaxSIOp(
        arith.SubIOp(end, edge).result, arith.ConstantOp(idx, 0).result
    ).result


def windows_for_column_major_b(asm_src, grid, bases):
    """`asm_src` (specialized) with its boundary tiles made whole windows
    (`_boundary_tiles_as_windows`) when its B lies column by column (as a
    transposed view gives) and its output's last columns are a part of a
    tile: the padding path pads B along its second dim, which is K for such
    a B. When no tile can be a window (the matrix narrower than a tile),
    `asm_src` marked _PRODUCTS_ON_CORES instead: the program goes on a core
    with its tiles' static parts (`distribute_rows`). So is a program whose
    K is shorter than a step (`_k_shorter_than_a_step`), its B either way.
    None otherwise, or when the tiles cannot be windows."""
    with Context() as ctx, Location.unknown():
        m = Module.parse(asm_src.decode("utf-8"))
        func = _kernel_func(m)
        if func is None:
            return None
        try:
            if _k_shorter_than_a_step(func):
                m.operation.attributes[_PRODUCTS_ON_CORES] = UnitAttr.get(ctx)
                return str(m).encode("utf-8")
            st, part, dest, view = _store(func)
            sizes = _mixed(part, *SIZES)
            tile = RankedTensorType(part.operands[0].type).shape
            if len(tile) != 2 or sizes[1] == tile[1]:
                return None
            b = [
                load
                for load, dims in (
                    (_Load(a), d) for a, d in _tiles(part.operands[0]).items()
                )
                if tuple(dims) == (None, 1)
            ]
            if len(b) != 1 or _contiguous_dim(b[0].first[2].results[0], 2) != 0:
                return None
            if not _boundary_tiles_as_windows(func, grid, bases):
                m.operation.attributes[_PRODUCTS_ON_CORES] = UnitAttr.get(ctx)
                return str(m).encode("utf-8")
        except (_Decline, _Unknown) as e:
            _log(e)
            return None
        air.passmanager.PassManager.parse(_PIPELINE, context=ctx).run(m.operation)
        return str(m).encode("utf-8")


def _peel_program_k_tail(m, func, grid, pm):
    """In a persistent program (`_loops_over_products`), peel off the last
    step of the K loop of each tile when its loads are masked along K (K not
    a multiple of the step), as `_peel_k_tail` does for one tile a program:
    every tile's K tail is the same, so the steps before it load whole
    blocks, and the tail a whole block too (`_tail_as_shifted_window`).
    Whether there was a tail."""
    from air.compiler.util import run_transform

    k_loops = [
        o
        for o in _walk(func.operation)
        if o.name == "scf.for"
        and o.parent != func
        and any(isinstance(r.type, RankedTensorType) for r in o.results)
        and any(x.name == "linalg.matmul" for x in _walk(o))
    ]
    if len(k_loops) != 1:
        return False
    (loop,) = k_loops
    mms = [o for o in _walk(loop) if o.name == "linalg.matmul"]
    if len(mms) != 1:
        return False
    loads = []
    for i in (0, 1):
        tt = _owner(mms[0].operands[i])
        if tt is None or tt.name != "bufferization.to_tensor":
            return False
        alloc = _owner(tt.operands[0])
        if alloc is None or alloc.name != "memref.alloc":
            return False
        loads.append((_Load(alloc), 1 - i))  # A is M x K, B is K x N
    grid_env, programs = grid_programs(func, grid)
    extents, full = {}, set()
    iv = loop.regions[0].blocks[0].arguments[0]
    for load, k in loads:
        full.add(load.shape[k])

        def visit(ev, load=load, k=k):
            extents.setdefault(ev(iv), set()).add(load._sizes(ev, load.first)[k])
            return False

        each_point(
            load.first[0],
            func.operation,
            grid_env,
            programs,
            [EVAL_BUDGET],
            visit,
        )
    if all(e <= full for e in extents.values()):
        return False  # every step whole
    if len(full) != 1 or any(len(e) != 1 for e in extents.values()):
        raise _Decline("a K tail different per tile or per program")
    (step_k,) = full
    sizes = [next(iter(extents[step])) for step in sorted(extents)]
    if any(z != step_k for z in sizes[:-1]) or not 0 < sizes[-1] < step_k:
        raise _Decline(f"K extents {sizes} per step: not whole steps and a tail")
    if len(sizes) < 2:
        raise _Decline("a K loop of one, partial step")
    _count_k_elements(loop, sizes, step_k)
    run_transform(Module.parse(_PEEL), m)
    pm.run(m.operation)
    func = _kernel_func(m)
    if fold_uniform(func, grid):
        pm.run(m.operation)
    _erase_overwritten_fills(_kernel_func(m))
    _tail_as_shifted_window(_kernel_func(m), step_k)
    pm.run(m.operation)
    return True


#: on a K tail's tile (`_tail_as_shifted_window`): how many of its first
#: elements along K, its dim `_K_DIM`, to zero
_ZERO_FIRST_K = "npu.zero_first_k"
_K_DIM = "npu.k_dim"
#: the fills a tile schedule vectorizes (_schedule_tiles)
_VECTOR_FILL = "npu.vector_fill"


def _fills_part_of_rows(fill):
    """Whether linalg.fill `fill` writes part of each innermost row of a
    buffer (a view of it narrower there)."""
    out = fill.operands[1]
    if not isinstance(out.type, MemRefType):
        return False
    base = _views(out)[0]
    return MemRefType(out.type).shape[-1] != MemRefType(base.type).shape[-1]


def _zero_window_starts(module):
    """Zero the first elements along K of each packed tile `_ZERO_FIRST_K`
    marks (a K tail's window, `_tail_as_shifted_window`): the whole blocks
    before the mark, and the first elements of the block it falls in, each
    a part of the tile written with zeros (no arithmetic: a fill of each
    part)."""
    for pack in [o for o in _walk(module.operation) if o.name == "linalg.pack"]:
        tt = _owner(pack.operands[0])
        if tt is None or _ZERO_FIRST_K not in tt.attributes:
            continue
        users = [u for u in pack.results[0].uses]
        with InsertionPoint.after(pack), Location.unknown(module.context):
            v = _window_start_zeroed(pack.results[0], tt, pack)
        for u in users:
            u.owner.operands[u.operand_number] = v


def _window_start_zeroed(v, tt, pack):
    """`v`, a tile packed as `pack` packs the tile `tt` marks
    (`_zero_window_starts`), with its window's first elements along K zeroed,
    at the insertion point."""
    from air.dialects import arith, linalg, tensor

    shift = IntegerAttr(tt.attributes[_ZERO_FIRST_K]).value
    k = IntegerAttr(tt.attributes[_K_DIM]).value
    dims = [int(x) for x in pack.attributes["inner_dims_pos"]]
    tiles = [int(x) for x in pack.attributes["static_inner_tiles"]]
    rank = len(dims)
    perm = (
        [int(x) for x in pack.attributes["outer_dims_perm"]]
        if "outer_dims_perm" in pack.attributes
        else list(range(rank))
    )
    outer, inner, tile = perm.index(k), rank + dims.index(k), tiles[dims.index(k)]
    t = RankedTensorType(v.type)
    # (the whole blocks, then the part of the next)
    parts = []
    if shift // tile:
        offs, sizes = [0] * t.rank, list(t.shape)
        sizes[outer] = shift // tile
        parts.append((offs, sizes))
    if shift % tile:
        offs, sizes = [0] * t.rank, list(t.shape)
        offs[outer], sizes[outer], sizes[inner] = shift // tile, 1, shift % tile
        parts.append((offs, sizes))
    e = t.element_type
    zero = arith.ConstantOp(
        e,
        IntegerAttr.get(e, 0) if isinstance(e, IntegerType) else FloatAttr.get(e, 0.0),
    ).result
    for offs, sizes in parts:
        z = linalg.fill(zero, outs=[tensor.EmptyOp(sizes, e).result])
        v = tensor.InsertSliceOp(
            z,
            v,
            [],
            [],
            [],
            DenseI64ArrayAttr.get(offs),
            DenseI64ArrayAttr.get(sizes),
            DenseI64ArrayAttr.get([1] * t.rank),
        ).result
    return v


def _tail_as_shifted_window(func, step_k):
    """Make the K tail of a persistent program's tiles (the product after
    its K loop, `_peel_program_k_tail`) read whole blocks, as the loop's
    steps do: the last `step_k` of K (a window ending at K, inside the
    matrix), its part the steps before took (the first `step_k` less the
    tail's extent) zeroed in both A and B. The cores then take a tail's
    blocks as they take a step's, on the same channels; a part of a block
    would take a transfer of its own. Zeroing both keeps a non-finite value
    there out of the sum (0 * inf is not 0). A tile that is part of a block
    along its other dim (a matrix that dim shorter than a block, the whole
    of it) reads that part of the window, as the loop's steps do."""
    from air.dialects import arith, memref

    mm = [o for o in _walk(func.operation) if o.name == "linalg.matmul"][-1]
    plans = []
    for i in (0, 1):
        tt = _owner(mm.operands[i])
        alloc = _owner(tt.operands[0]) if tt is not None else None
        if tt is None or tt.name != "bufferization.to_tensor" or alloc is None:
            raise _Decline("a K tail tile that is not a loaded buffer")
        load = _Load(alloc)
        if len(load.pieces) != 1 or not all(_fills_zero(f) for f in load.fills):
            raise _Decline("a K tail tile not one part and zeros")
        copy, sub, view, dest = load.pieces[0]
        k = 1 - i  # A is M x K, B is K x N
        box = MemRefType(copy.operands[0].type).shape
        if any(n == DYNAMIC for n in box) or box[k] >= step_k:
            raise _Decline("a K tail of computed extent")
        strides = _mixed(view, *STRIDES)
        if not isinstance(strides[k], int) or len(list(view.results[0].uses)) != 1:
            raise _Decline("a K tail tile read with a computed stride")
        plans.append((tt, alloc, load, k, step_k - box[k], strides[k]))
    for tt, alloc, load, k, shift, stride in plans:
        copy, sub, view, dest = load.pieces[0]
        at = _segment(view, 1)  # (its one offset, when computed)
        if at:
            with InsertionPoint(view), Location.unknown(func.context):
                back = arith.ConstantOp(IndexType.get(), shift * stride).result
                view.operands[at[0]] = arith.SubIOp(view.operands[at[0]], back).result
        else:
            (off,) = DenseI64ArrayAttr(view.attributes[OFFSETS[0]])
            off -= shift * stride
            view.attributes[OFFSETS[0]] = DenseI64ArrayAttr.get([off])
            t = MemRefType(view.results[0].type)
            steps, _ = t.get_strides_and_offset()
            layout = f"strided<[{', '.join(map(str, steps))}], offset: {off}>"
            view.results[0].set_type(
                MemRefType.get(
                    t.shape, t.element_type, Attribute.parse(layout), t.memory_space
                )
            )
        part = [MemRefType(copy.operands[0].type).shape[d] for d in (0, 1)]
        part[k] = load.shape[k]
        if part != list(load.shape):
            # (a static part along the other dim: the window's part, into
            # the same part of the tile, the rest still filled, as the
            # loop's steps load it)
            shape = [None, None]
            shape[k] = load.shape[k]
            _set_sizes(sub, SIZES, shape)
            _set_sizes(dest, SIZES, shape)
            if not at:  # (the view's offset static, moved: the part's too)
                t = MemRefType(sub.results[0].type)
                steps, _ = t.get_strides_and_offset()
                offs = list(DenseI64ArrayAttr(sub.attributes[OFFSETS[0]]))
                o = off + sum(a * b for a, b in zip(offs, steps))
                layout = f"strided<[{', '.join(map(str, steps))}], offset: {o}>"
                sub.results[0].set_type(
                    MemRefType.get(
                        t.shape, t.element_type, Attribute.parse(layout), t.memory_space
                    )
                )
            tt.attributes[_ZERO_FIRST_K] = IntegerAttr.get(
                IntegerType.get_signless(64), shift
            )
            tt.attributes[_K_DIM] = IntegerAttr.get(IntegerType.get_signless(64), k)
            continue
        with InsertionPoint(copy), Location.unknown(func.context):
            memref.CopyOp(view.results[0], alloc.results[0])
        copy.erase()
        for v in (sub, dest):
            if v is not None and not list(v.results[0].uses):
                v.erase()
        for f in load.fills:
            guard = f.parent
            f.erase()
            if (
                guard.name == "scf.if"
                and len(list(guard.regions[0].blocks[0].operations)) == 1
            ):
                guard.erase()
        # (the window's first `shift` along K zeroed once the tile is
        # packed, `_zero_window_starts`: on the 2-D tile, a generic reading
        # it would be taken for one streaming rows from the host)
        tt.attributes[_ZERO_FIRST_K] = IntegerAttr.get(
            IntegerType.get_signless(64), shift
        )
        tt.attributes[_K_DIM] = IntegerAttr.get(IntegerType.get_signless(64), k)


def _uniform_program_loops(func, grid, bases):
    """Make each loop of the body of `func` whose bounds depend on the
    program run from 0 by 1, its index then computed from its iteration: a
    persistent program's loop over its tiles, from the program's first by the
    number of programs. A core's transfers in it then depend on the core
    through their offsets, not only through the loop's bounds (which hoisting
    them out of the herd loses). Programs running fewer iterations than
    others (tiles not a multiple of the programs) run their last one again
    instead, which must then give the same result (no program loads what one
    stores, `_program_reruns`); programs with no iteration run the loop's last
    one, another program's, whose stored values must not depend on the
    program (`_stores_program_free`). Whether every such loop could be made
    so.
    `bases` as for `_independent`."""
    from air.dialects import arith

    grid_env, programs = grid_programs(func, grid)
    block = func.regions[0].blocks[0]
    for loop in [o.operation for o in block.operations]:
        if loop.name != "scf.for":
            continue
        bounds = [_owner(loop.operands[i]) for i in range(3)]
        if all(b is not None and b.name == "arith.constant" for b in bounds):
            continue
        counts = set()
        try:
            for program in programs:
                ev = _Eval({**grid_env, **program}, [EVAL_BUDGET])
                lb, ub, step = (ev(loop.operands[i]) for i in range(3))
                if step <= 0:
                    raise _Decline("a loop step that is not positive")
                counts.add(max(0, -(-(ub - lb) // step)))
        except (_Decline, _Unknown) as e:
            _log(e)
            return False
        uneven = len(counts) != 1
        # (programs with no iteration of it, as a grouped GEMM's programs
        # past a small group's tiles: they run its last tile instead)
        idle = uneven and min(counts) < 1
        if uneven and (
            max(counts) < 1
            or len(loop.results)
            or not _program_reruns(func, grid, bases, across=True)
            or (idle and not _stores_program_free(loop, func))
        ):
            _log("programs running different numbers of iterations of a loop")
            return False
        t = loop.operands[0].type
        lb, ub, step = loop.operands[0], loop.operands[1], loop.operands[2]
        body = loop.regions[0].blocks[0]
        iv = body.arguments[0]
        with InsertionPoint.at_block_begin(body), Location.unknown():
            trip = iv
            if uneven and not idle:
                # the program's last iteration: (ub - lb - 1) / step
                one = arith.ConstantOp(t, IntegerAttr.get(t, 1)).result
                span = arith.SubIOp(arith.SubIOp(ub, lb).result, one).result
                last = arith.DivSIOp(span, step).result
                trip = arith.MinSIOp(iv, last).result
            k = arith.MulIOp(trip, step).result
            index = arith.AddIOp(lb, k).result
            if idle:
                # past its own: the loop's last index, ub - 1
                one = arith.ConstantOp(t, IntegerAttr.get(t, 1)).result
                index = arith.MinSIOp(index, arith.SubIOp(ub, one).result).result
        first = (trip if uneven and not idle else k).owner.operation
        for u in [u for u in iv.uses if u.owner.operation != first]:
            u.owner.operation.operands[u.operand_number] = index
        n = max(counts)
        with InsertionPoint(loop), Location.unknown():
            c = lambda x: arith.ConstantOp(t, IntegerAttr.get(t, x)).result
            loop.operands[0], loop.operands[1] = c(0), c(n)
            loop.operands[2] = c(1)
        _carried_inductions_computed(loop, n)
    return True


def _carried_inductions_computed(loop, n):
    """In `loop` (from 0 by 1, `n` iterations), compute each integer it
    carries that each iteration adds a value from outside the loop to (a
    persistent kernel's second count of its tiles) from the iteration: its
    initial value plus the iteration times the step. The loop then carries
    none of them (canonicalize drops them)."""
    from air.dialects import arith

    body = loop.regions[0].blocks[0]
    iv = body.arguments[0]
    yld = list(body.operations)[-1]
    for k, arg in enumerate(list(body.arguments)[1:]):
        if not isinstance(arg.type, IntegerType):
            continue
        add = _owner(yld.operands[k])
        if add is None or add.name != "arith.addi":
            continue
        if arg not in (add.operands[0], add.operands[1]):
            continue
        step = add.operands[1] if add.operands[0] == arg else add.operands[0]
        if _defined_in(step, loop):
            continue
        init = loop.operands[3 + k]
        if iv.type != arg.type:
            continue
        with InsertionPoint.at_block_begin(body), Location.unknown():
            at = arith.AddIOp(init, arith.MulIOp(iv, step).result).result
        for u in [u for u in arg.uses if u.owner.operation != at.owner.operation]:
            u.owner.operation.operands[u.operand_number] = at
        with InsertionPoint(loop), Location.unknown():
            count = arith.ConstantOp(arg.type, IntegerAttr.get(arg.type, n)).result
            end = arith.AddIOp(init, arith.MulIOp(count, step).result).result
        loop.results[k].replace_all_uses_with(end)
        yld.operands[k] = arg


def _defined_in(v, op):
    """Whether value `v` is defined in `op` (an op of its regions, or one of
    their arguments)."""
    o = _owner(v) if isinstance(v, OpResult) else v.owner.owner
    while o is not None:
        if o == op:
            return True
        o = o.parent
        o = o.operation if o is not None else None
    return False


def distribute_rows(asm_src, grid, bases, cores):
    """`asm_src` (specialized) with its kernel's loop over independent
    iterations of work on rows spread over at most `cores` cores (see
    above), or a program that is one such iteration put on a core; None
    otherwise. `bases` as for `_independent`."""
    with Context() as ctx, Location.unknown():
        m = Module.parse(asm_src.decode("utf-8"))
        func = _kernel_func(m)
        if func is None:
            return None
        _stage_scalar_stores(func)
        air.passmanager.PassManager.parse("builtin.module(cse)", context=ctx).run(
            m.operation
        )
        _merge_repeated_loads(func, grid, bases)
        block = func.regions[0].blocks[0]
        loops = [o.operation for o in block.operations if o.operation.name == "scf.for"]
        alone = _PRODUCTS_ON_CORES in m.operation.attributes
        if not loops:
            if _works_on_tiles(func.operation, products=alone) and not _works_on_rows(
                func.operation
            ):
                # tiles reduced with no loop (a loop of one iteration,
                # folded away): the program on a core, its tiles whole
                # (a product's tiles past the matrix windows inside it)
                if alone:
                    try:
                        if _boundary_tiles_as_windows(func, grid, bases):
                            air.passmanager.PassManager.parse(
                                _PIPELINE, context=ctx
                            ).run(m.operation)
                            func = _kernel_func(m)
                    except (_Decline, _Unknown) as e:
                        _log(e)
                        return None
                if not _whole_tiles(m, func, grid, ctx):
                    return None
                func = _kernel_func(m)
                return _on_cores(m, func, ctx, grid, bases, cores)
            if not _works_on_rows(func.operation):
                return None
            if _stored_shifted(func.operation, func, grid, bases):
                m.operation.attributes[_SHIFTED_IN_PLACE] = UnitAttr.get(ctx)
            return _on_cores(m, func, ctx, grid, bases, cores)
        products = _loops_over_products(loops) or alone
        if (
            all(len(lp.results) for lp in loops)
            and _works_on_tiles(func.operation)
            or products
            and _works_on_tiles(func.operation, products=True)
        ):
            # A loop accumulating tiles (its results), then reductions of them:
            # the program goes on a core as it is, its loop's tiles whole. So
            # do loops one after another accumulating the same tiles (the
            # blocks of keys before a causal attention's diagonal, then those
            # on it, masked). So does a persistent program's loop over its
            # tiles, each a loop accumulating a product.
            try:
                if products:
                    pm = air.passmanager.PassManager.parse(_PIPELINE, context=ctx)
                    if _boundary_tiles_as_windows(func, grid, bases):
                        pm.run(m.operation)
                        func = _kernel_func(m)
                    _peel_program_k_tail(m, func, grid, pm)
                    func = _kernel_func(m)
            except (_Decline, _Unknown) as e:
                _log(e)
                return None
            if not _whole_tiles(m, func, grid, ctx):
                return None
            func = _kernel_func(m)
            # (a persistent program's loop over its tiles; a loop whose bounds
            # differ by program for another reason, as a causal attention's
            # blocks before its diagonal, stays as it is)
            if products and not _uniform_program_loops(func, grid, bases):
                return None
            return _on_cores(m, func, ctx, grid, bases, cores)
        if len(loops) != 1 or len(loops[0].results) or not _works_on_rows(loops[0]):
            return None
        loop = loops[0]
        try:
            grid_env, programs = grid_programs(func, grid)
            trips = set()
            for program in programs:
                ev = _Eval({**grid_env, **program}, [EVAL_BUDGET])
                lb, ub, step = (ev(loop.operands[i]) for i in range(3))
                if step <= 0:
                    raise _Decline("a loop step that is not positive")
                trips.add(max(0, -(-(ub - lb) // step)))
            fewest, trips = min(trips), max(trips)
            if fewest < 1:
                raise _Decline("a program running no iteration")
            # Programs running fewer iterations than others run their last
            # one again instead, which must then give the same result.
            uneven = fewest != trips
            # (a single iteration has nothing to be independent of)
            if (trips > 1 or uneven) and not _independent(
                loop, func, grid, bases, rerun=uneven
            ):
                return None
            n_cores = min(cores, trips)
            # the iterations every program runs, spread evenly
            whole = fewest // n_cores
            rest = trips - whole * n_cores
            if rest > n_cores:
                raise _Decline("programs running too different numbers of iterations")
        except (_Decline, _Unknown) as e:
            _log(e)
            return None
        if _stored_shifted(loop, func, grid, bases):
            m.operation.attributes[_SHIFTED_IN_PLACE] = UnitAttr.get(ctx)
        from air.dialects import arith, scf

        it = IntegerType(loop.regions[0].blocks[0].arguments[0].type)
        lb, ub, step = loop.operands[0], loop.operands[1], loop.operands[2]

        def spread(target, count, first, last=None):
            """Run `target`'s iterations first + k * count + c for c the core
            and k from 0 to its trip count, on `count` cores; with `last`
            (the program's last iteration), none past it."""
            ip = InsertionPoint(target)
            forall = scf.ForallOp(
                [0], [count], [1], mapping=Attribute.parse(_CORES_MAPPING), ip=ip
            )
            body = forall.regions[0].blocks[0]
            with InsertionPoint(body):
                core = arith.IndexCastOp(it, body.arguments[0]).result
                scf.InParallelOp()
            target.move_before(list(body.operations)[-1])
            loop_body = target.regions[0].blocks[0]
            iv = loop_body.arguments[0]
            with InsertionPoint.at_block_begin(loop_body):
                c = lambda x: arith.ConstantOp(it, IntegerAttr.get(it, x)).result
                k = arith.MulIOp(iv, c(count)).result
                i = arith.AddIOp(arith.AddIOp(k, core).result, c(first)).result
                if last is not None:
                    i = arith.MinSIOp(i, last).result
                orig = arith.AddIOp(lb, arith.MulIOp(i, step).result).result
            uses = [u for u in iv.uses if u.owner.operation != k.owner.operation]
            for u in uses:
                u.owner.operation.operands[u.operand_number] = orig
            with InsertionPoint(target):
                zero = arith.ConstantOp(it, IntegerAttr.get(it, 0)).result
                one = arith.ConstantOp(it, IntegerAttr.get(it, 1)).result
            target.operands[0] = zero
            target.operands[2] = one

        def bound(target, n):
            with InsertionPoint(target):
                target.operands[1] = arith.ConstantOp(it, IntegerAttr.get(it, n)).result

        _mark_gatherable(loop.regions[0].blocks[0], func, grid, bases)
        if rest:
            tail = loop.clone(InsertionPoint(loop))
            # Moved below the main loop: the remaining iterations, one each.
            tail.move_after(loop)
            bound(tail, 1)
            last = None
            if uneven:
                with InsertionPoint(tail):
                    # (ub - lb - 1) / step: the program's last iteration
                    one = arith.ConstantOp(it, IntegerAttr.get(it, 1)).result
                    span = arith.SubIOp(arith.SubIOp(ub, lb).result, one).result
                    last = arith.DivSIOp(span, step).result
            spread(tail, rest, whole * n_cores, last)
        if whole:
            bound(loop, whole)
            spread(loop, n_cores, 0)
        else:
            loop.erase()
        _fill_the_rest(func.operation)
        _gather_shared_loads(func)
        _unmark_gatherable(func)
        air.passmanager.PassManager.parse(
            "builtin.module(canonicalize,cse)", context=ctx
        ).run(m.operation)
        return str(m).encode("utf-8")


#: whether each scalar argument of a kernel is used, by (module text, position)
_used_cache = {}


def _used_scalar(asm_src, k):
    """Whether the kernel function in `asm_src` uses its argument `k`."""
    key = (asm_src, k)
    if key not in _used_cache:
        with Context():
            m = Module.parse(asm_src.decode("utf-8"))
            func = _kernel_func(m)
            args = args_of(func) if func is not None else []
            _used_cache[key] = k < len(args) and any(True for _ in args[k].uses)
    return _used_cache[key]


#: specialized module text by (module text, specialized values, grid)
_specialized_cache = {}
#: distribute_rows's result by (specialized module text, grid, cores, where
#: the arguments lie)
_rows_cache = {}
#: the most layouts _rows_cache keeps; the oldest goes first
_ROWS_CACHE_SIZE = 64


def _storage_span(arg):
    """The bytes [start, end) of the memory `arg` (a tensor) lies in, or None
    when it does not tell."""
    try:
        st = arg.untyped_storage()
        return st.data_ptr(), st.data_ptr() + st.nbytes()
    except (AttributeError, RuntimeError, TypeError):
        return None


def _alias_layout(bases, spans):
    """Where the arguments (`bases` as for `_independent`, `spans` their
    memory as `_storage_span` gives it) lie relative to each other, as far as
    `distribute_rows` can tell them apart: arguments in memory no other one
    overlaps are each at offset 0, the others by their offset from the first
    of the memory they share. Exact offsets when a span is not known."""
    if any(spans.get(k) is None for k in bases):
        first = min((b for b, _ in bases.values()), default=0)
        return tuple((k, 0, b - first, e) for k, (b, e) in sorted(bases.items()))
    # group arguments whose memory overlaps
    group = {k: k for k in bases}

    def find(k):
        while group[k] != k:
            k = group[k]
        return k

    ks = sorted(bases)
    for a, b in itertools.combinations(ks, 2):
        (s0, e0), (s1, e1) = spans[a], spans[b]
        if s0 < e1 and s1 < e0:
            group[find(b)] = find(a)
    first = {}
    for k in ks:
        g = find(k)
        first[g] = min(first.get(g, bases[k][0]), bases[k][0])
    return tuple((k, find(k), bases[k][0] - first[find(k)], bases[k][1]) for k in ks)


#: normalize_boundary's result by (specialized module text, grid)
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
        if matmul_info is not None:
            # (the matmul schedule stages its operands in L2 as they are
            # filled; the tile schedule packs them from the host itself)
            # (not with B's columns padded: the padding path pads B along
            # its second dim, which transposed is K)
            n_padded = actual_sizes and int(actual_sizes.split(",")[1]) != 0
            with air_context:
                if not n_padded and _transposed_b_operands(air_module):
                    matmul_info = {**matmul_info, "b_k_contiguous": True}
            if (matmul_info.get("decoded") or ((), ()))[1]:
                # A decoded B's blocks K-innermost: a byte holds two values
                # along K (tl.dot_scaled packs along K), and the core decodes
                # a block's rows from runs of bytes into runs of values.
                matmul_info = {**matmul_info, "b_k_contiguous": True}
            if matmul_info.get("decoded"):
                # (the decodes write the packed operands; see
                # decoded_operands.py)
                with air_context, air.ir.Location.unknown():
                    rewritten = decoded_operands.rewrite(
                        air_module, matmul_info.get("b_k_contiguous", False)
                    )
                    if rewritten is None:
                        raise RuntimeError(
                            "the decodes of the matmul's operands were not found "
                            "after the conversion to AIR"
                        )
                    tiles, views = rewritten
                    air_module.operation.attributes[_DECODED_OPERANDS] = UnitAttr.get(
                        air_context
                    )
                matmul_info = {
                    **matmul_info,
                    "decoded_tiles": tuple(tiles),
                    "decoded_views": tuple(views),
                }
        pm = air.passmanager.PassManager.parse(pipeline, context=air_context)
        pm.run(air_module.operation)
        # MLIR-AIR compilation step 2: tiling the launch body
        elementwise_info = rows_info = tiles_info = None
        if matmul_info is None and not npu_config.transform_tiling_script:
            rows_info = _detect_rows(air_module)
            tiles_info = None if rows_info else _detect_tiles(air_module)
            if not (rows_info or tiles_info):
                _fuse_elementwise_chain(air_module)
            elementwise_info = (
                None if rows_info or tiles_info else _detect_elementwise(air_module)
            )
            info = elementwise_info or rows_info or tiles_info or {}
            if "f16" in info.get("types", []):
                # The cores have no f16 arithmetic: compute in f32, between
                # conversions emulate_f16 rewrites. f32's 24-bit significand
                # is at least twice f16's 11 bits plus two, so +, -, *, /
                # rounded to f32 and then to f16 round as f16 arithmetic does.
                air.passmanager.PassManager.parse(
                    "builtin.module(func.func(arith-emulate-unsupported-floats"
                    "{source-types=f16 target-type=f32}))",
                    context=air_context,
                ).run(air_module.operation)
        if tiles_info:
            _schedule_tiles(air_module, air_context, **tiles_info)
            # A K loop before a tail taking its blocks into the loop's
            # buffers, on its channels (`_tail_as_shifted_window`): buffers
            # alternating between the steps would leave the tail's in the
            # other buffer every other tile, as the steps are odd or even.
            # (and the tail's transfers on the loop's channels, which the
            # buffers are filled through: aircc --fuse-sequential-loops)
            for lp in _walk(air_module.operation):
                if lp.name == "scf.for" and "k_tail_loop" in lp.attributes:
                    lp.attributes["air.disable_ping_pong"] = UnitAttr.get(air_context)
                    air_module.operation.attributes[_SEQUENTIAL_LOOPS] = UnitAttr.get(
                        air_context
                    )
        else:
            transform_ir_string = _get_transform_ir_string(
                matmul_info=matmul_info,
                elementwise_info=elementwise_info,
                rows_info=rows_info,
            )
            transform_ir = Module.parse(transform_ir_string, context=air_context)
            run_transform(transform_ir, air_module)
            _expand_vector_math(air_module)
        if rows_info or tiles_info:
            _exact_f32_max(air_module)
        if rows_info and "valid" in rows_info:
            if _stream_rows(air_module, rows_info["length"]):
                # (read by launch: the passes over a row share channels)
                air_module.operation.attributes[_SEQUENTIAL_LOOPS] = UnitAttr.get(
                    air_context
                )
            else:
                _log("a streamed row's buffers are left in the core's memory")
        if rows_info or tiles_info:
            # The herd's buffers, each core's row (or tiles) and what it
            # computes from it, are the core's.
            air.passmanager.PassManager.parse(
                "builtin.module(air-override-memref-memory-space"
                "{scope=herd memory-space=2})",
                context=air_context,
            ).run(air_module.operation)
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
        if tiles_info:
            # Loops one after another (a causal attention's blocks before its
            # diagonal, then those on it) each read their tiles into buffers
            # of their own; one buffer for each tile, so that a core's memory
            # holds one set and each channel fills one buffer. Loops reading
            # different memory one after another (a grouped GEMM's groups,
            # each its own matrices) share them too: their transfers go on
            # one channel in program order (_SEQUENTIAL_LOOPS).
            across = (
                " across_sources"
                if len(_loops_reading_host_blocks(air_module)) > 1
                else ""
            )
            run_transform(
                Module.parse(
                    f"""
module attributes {{transform.with_named_sequence}} {{
  transform.named_sequence @__transform_main(
      %arg1: !transform.any_op {{transform.readonly}}) {{
    %herds = transform.structured.match ops{{["air.herd"]}} in %arg1
        : (!transform.any_op) -> !transform.any_op
    %reused = transform.air.reuse_herd_allocs %herds{across}
        : (!transform.any_op) -> !transform.any_op
    transform.yield
  }}
}}""",
                    context=air_context,
                ),
                air_module,
            )
        if tiles_info:
            _share_refilled_tiles(air_module)
        # The cores have no f16 arithmetic: f16 conversions become integer
        # operations.
        with air_context, Location.unknown():
            emulate_f16(air_module)
            if _reads_host_blocks_in_turn(air_module):
                air_module.operation.attributes[_FEEDS_IN_PROGRAM_ORDER] = (
                    UnitAttr.get()
                )
                for launch in [
                    o for o in _walk(air_module.operation) if o.name == "air.launch"
                ]:
                    launch.attributes["air.preserve_shim_dma_order"] = UnitAttr.get()
            if len(_loops_reading_host_blocks(air_module)) > 1:
                # (loops one after another reading the same tiles: one
                # channel each, across the loops)
                air_module.operation.attributes[_SEQUENTIAL_LOOPS] = UnitAttr.get()
        if (
            matmul_info
            and matmul_info.get("k_tail")
            and not npu_config.transform_tiling_script
        ):
            _l1_tiles_per_core(air_module)
        with open(dst_path, "w") as f:
            f.write(str(air_module))
        _dump_ir_if_needed([dst_path])
        return air_module


def _l1_tiles_per_core(module):
    """Give each core its own slice of the L1 buffers allocated outside the
    herds that every core of a herd uses whole: a K loop's herd and its
    tail's share their A and B tiles (so that their transfers share a
    channel), and the schedule allocates them once, ahead of both. An L1
    buffer outside a herd is one buffer, not one for each core, so each such
    buffer gets the herds' sizes as two leading dimensions and each herd body
    uses the slice of its tile. Buffers a core reads or writes at offsets
    from its tile (the accumulator) are left as they are."""
    from air.dialects import memref

    def const(v):
        o = _owner(v)
        if o is None or o.name != "arith.constant":
            return None
        return IntegerAttr(o.attributes["value"]).value

    def in_herd(op):
        p = op.parent
        while p is not None and p.name != "builtin.module":
            if p.name == "air.herd":
                return True
            p = p.parent
        return False

    def tile_dependent(herd):
        """The values of `herd`'s body computed from its tile ids."""
        body = herd.regions[0].blocks[0]
        dep = {body.arguments[0], body.arguments[1]}
        for op in _walk(herd):
            if op == herd:
                continue
            if any(x in dep for x in op.operands):
                dep.update(op.results)
                for region in op.regions:
                    for block in region.blocks:
                        dep.update(block.arguments)
        return dep

    def indices(use):
        """The operands that say where `use` accesses its buffer, or None
        for an op not known to access it in place."""
        o = use.owner.operation
        if o.name == "memref.copy" or o.name.startswith("linalg."):
            return []
        if o.name == "air.dma_memcpy_nd":
            seg = [int(x) for x in o.attributes["operandSegmentSizes"]]
            start = list(itertools.accumulate([0] + seg))
            side = 1 if use.operand_number == start[1] else 5
            return list(o.operands)[start[side + 1] : start[side + 4]]
        if o.name in (
            "vector.transfer_read",
            "vector.transfer_write",
            "vector.load",
            "vector.store",
            "memref.load",
            "memref.store",
        ):
            return [x for x in o.operands if isinstance(x.type, IndexType)]
        return None

    allocs = [
        o
        for o in _walk(module.operation)
        if o.name == "memref.alloc"
        and MemRefType(o.results[0].type).memory_space is not None
        and IntegerAttr(MemRefType(o.results[0].type).memory_space).value == 2
        and not in_herd(o)
    ]
    dep = {}
    for a in allocs:
        buf = a.results[0]
        uses = []  # (herd, its block argument for the buffer)
        for u in buf.uses:
            o = u.owner.operation
            if o.name == "memref.dealloc":
                continue
            if o.name != "air.herd":
                uses = None
                break
            body = o.regions[0].blocks[0]
            first = len(o.operands) - (len(body.arguments) - 4)
            if u.operand_number < first:
                uses = None
                break
            uses.append((o, body.arguments[4 + u.operand_number - first]))
        if not uses:
            continue
        sizes = {
            (
                const(h.operands[-len(h.regions[0].blocks[0].arguments) + 2]),
                const(h.operands[-len(h.regions[0].blocks[0].arguments) + 3]),
            )
            for h, _ in uses
        }
        if len(sizes) != 1:
            continue
        ((sx, sy),) = sizes
        if sx is None or sy is None or sx * sy == 1:
            continue
        whole = True
        for h, arg in uses:
            if h not in dep:
                dep[h] = tile_dependent(h)
            for u in arg.uses:
                at = indices(u)
                if at is None or any(x in dep[h] for x in at):
                    whole = False
        if not whole:
            continue
        with Location.unknown(module.context):
            t = MemRefType(buf.type)
            shape = [sx, sy] + list(t.shape)
            strides = [1] * len(shape)
            for d in range(len(shape) - 2, -1, -1):
                strides[d] = strides[d + 1] * shape[d + 1]
            full = MemRefType.get(shape, t.element_type, memory_space=t.memory_space)
            dyn = ShapedType.get_dynamic_stride_or_offset()
            part = MemRefType.get(
                list(t.shape),
                t.element_type,
                layout=StridedLayoutAttr.get(dyn, strides[2:]),
                memory_space=t.memory_space,
            )
            buf.set_type(full)
            for h, arg in uses:
                body = h.regions[0].blocks[0]
                arg.set_type(full)
                with InsertionPoint.at_block_begin(body):
                    mine = memref.subview(
                        arg,
                        [body.arguments[0], body.arguments[1]] + [0] * len(t.shape),
                        [1, 1] + list(t.shape),
                        [1] * len(shape),
                        result_type=part,
                    )
                for u in list(arg.uses):
                    o = u.owner.operation
                    if o != _owner(mine):
                        o.operands[u.operand_number] = mine


def _share_refilled_tiles(module):
    """Read each core buffer copied whole into another, then read from that
    other only, in place: a tile of which a part comes from the host each
    step and the rest is a fill done once (`_pack_partial_tiles`, its fill
    hoisted), which bufferizing copies each step to keep the fill's tensor.
    The first then holds what the copies would make of the second, until it
    is written again: so only when nothing writes it after the copy in the
    copy's block (its next part comes in the next step)."""

    def views(buf):
        out, todo = [], [buf]
        while todo:
            v = todo.pop()
            out.append(v)
            for u in v.uses:
                if u.owner.operation.name == "memref.subview":
                    todo.extend(u.owner.operation.results)
        return out

    def reads(u):
        o = u.owner.operation
        return (o.name == "memref.copy" and u.operand_number == 0) or (
            o.name in ("vector.transfer_read", "memref.load", "memref.subview")
            and u.operand_number == 0
        )

    def same_part(x, y):
        return (
            all(
                str(x.attributes[a]) == str(y.attributes[a])
                for a, _ in (OFFSETS, SIZES, STRIDES)
            )
            and len(x.operands) == len(y.operands) == 1
        )

    def share_one():
        for cp in [o for o in _walk(module.operation) if o.name == "memref.copy"]:
            a, b = _owner(cp.operands[0]), _owner(cp.operands[1])
            if (
                a is None
                or b is None
                or a.name != "memref.alloc"
                or b.name != "memref.alloc"
            ):
                continue
            t = MemRefType(a.results[0].type)
            if a.results[0].type != b.results[0].type or _in_host_memory(t):
                continue
            if IntegerAttr(t.memory_space).value != 2:
                continue
            # b: the copy, parts of a copied again into it, reads, its dealloc
            again, ok = [], True
            for u in b.results[0].uses:
                o = u.owner.operation
                if (
                    o == cp
                    or o.name == "memref.dealloc"
                    or reads(u)
                    and o.name != "memref.subview"
                ):
                    continue
                if o.name == "memref.subview":
                    users = [w.owner.operation for w in o.results[0].uses]
                    src = (
                        _owner(users[0].operands[0])
                        if len(users) == 1 and users[0].name == "memref.copy"
                        else None
                    )
                    if (
                        src is not None
                        and src.name == "memref.subview"
                        and src.operands[0] == a.results[0]
                        and same_part(src, o)
                        and users[0].operands[1] == o.results[0]
                    ):
                        again.append((users[0], o))
                        continue
                ok = False
            if not ok:
                continue
            aliases = views(a.results[0])
            after = list(cp.block.operations)
            after = after[[o.operation for o in after].index(cp) + 1 :]

            def in_after(op):
                return any(op == x.operation or _defined_in_op(op, x) for x in after)

            # (b used only after the copy in its block, where the check
            # below covers what writes a: a read elsewhere, as after the
            # loop the copy is in, sees writes to a that check does not)
            if any(
                u.owner.operation != cp
                and u.owner.operation.name != "memref.dealloc"
                and not in_after(u.owner.operation)
                for v in views(b.results[0])
                for u in v.uses
            ):
                continue
            if any(
                u.owner.operation != cp
                and not reads(u)
                and any(
                    u.owner.operation == x.operation
                    or _defined_in_op(u.owner.operation, x)
                    for x in after
                )
                for v in aliases
                for u in v.uses
            ):
                continue
            for copy, view in again:
                copy.erase()
                view.erase()
            cp.erase()
            for u in list(b.results[0].uses):
                if u.owner.operation.name == "memref.dealloc":
                    u.owner.operation.erase()
            b.results[0].replace_all_uses_with(a.results[0])
            b.erase()
            return True
        return False

    # (one at a time: a rewrite erases copies a list of them would hold)
    while share_one():
        pass


def _defined_in_op(op, outer):
    """Whether `op` is nested in `outer`."""
    p = op.parent
    while p is not None:
        if p == outer.operation:
            return True
        p = p.parent
    return False


def _overlaps(a, b):
    """C++ condition: pointer arguments `a` and `b` lie in memory that
    overlaps without being the same (same address and size)."""
    return (
        f"((const char*)arg{a} < (const char*)arg{b} + size{b} && "
        f"(const char*)arg{b} < (const char*)arg{a} + size{a} && "
        f"!((const void*)arg{a} == (const void*)arg{b} && size{a} == size{b}))"
    )


def _overlap_shadows(ptrs, out_args):
    """C++, before the arguments are staged, that keeps a copy of each
    argument copied back (`out_args`) whose memory overlaps another's
    without being the same. Each has a buffer of its own, so copying back
    one the kernel did not change would bring its stale copy of the other's
    elements over the other's results: `_overlap_changed` tells them apart."""
    outs = [i for i in ptrs if i in out_args]
    if len(outs) < 2:
        return ""
    code = [f"std::vector<char> shadow{i};" for i in outs]
    for a, b in itertools.combinations(outs, 2):
        code.append(
            f"if ({_overlaps(a, b)}) {{ "
            + " ".join(
                f"if (shadow{k}.empty()) shadow{k}.assign((const char*)arg{k}, "
                f"(const char*)arg{k} + size{k});"
                for k in (a, b)
            )
            + " }"
        )
    return " ".join(code)


def _overlap_changed(ptrs, out_args):
    """C++, after the results are in the buffers `buf<i>` and before they
    are copied back, that sets `changed<i>` for each argument copied back:
    false for one `_overlap_shadows` kept a copy of whose buffer still
    holds it (the kernel left it as it was, so it is not copied back). Two
    overlapping arguments the kernel both changed cannot both be copied
    back, and throw."""
    outs = [i for i in ptrs if i in out_args]
    if len(outs) < 2:
        return " ".join(f"bool changed{i} = true;" for i in outs)
    code = [
        f"bool changed{i} = shadow{i}.empty() || "
        f"memcmp(buf{i}, shadow{i}.data(), size{i}) != 0;"
        for i in outs
    ]
    for a, b in itertools.combinations(outs, 2):
        code.append(
            f"if (!shadow{a}.empty() && !shadow{b}.empty() && changed{a} && "
            f"changed{b} && {_overlaps(a, b)}) "
            f'throw std::runtime_error("arguments {a} and {b} overlap without '
            f"being the same memory and the kernel wrote both, which the NPU "
            f'launcher cannot stage");'
        )
    return " ".join(code)


def _alias_chain(ptrs, i, assign):
    """C++ that makes pointer argument `i` share the buffer of the first
    earlier argument in `ptrs` it is the same memory as (same address and
    size): `assign(j)` is the statement doing so for argument j; the chain
    ends in an `else` for the argument's own buffer, or is empty. An
    argument passed twice is then one buffer, so the kernel sees its own
    stores through either, and a copy back cannot bring the other's stale
    copy over them."""
    earlier = [j for j in ptrs if j < i]
    return "".join(
        f"if ((const void*)arg{i} == (const void*)arg{j} && size{i} == size{j}) "
        f"{assign(j)} else "
        for j in earlier
    )


def _generate_launcher(constants, signature, kernel_name, written=None):
    """Generate the C++ launcher for an xclbin. ``written`` are the positional
    indices of the pointer arguments the kernel may store to
    (``codegen.written_pointer_args``), copied back after the run; None for
    all of them."""
    ptrs = [i for i, ty in signature.items() if i not in constants and ty[0] == "*"]
    out_args = [i for i in ptrs if written is None or i in written]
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

    {_overlap_shadows(ptrs, out_args)}
    {' '.join(f'xrt::bo bo_{i}; ' + _alias_chain(ptrs, i, lambda j, i=i: f'bo_{i} = bo_{j};') + f'bo_{i} = xrt::bo(device, size{i}, XRT_BO_FLAGS_HOST_ONLY, kernel.group_id({i+3}));' for i in ptrs)}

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
    {' '.join(f'bo_{i}.sync(XCL_BO_SYNC_BO_FROM_DEVICE);' for i in out_args)}
    {_overlap_changed(ptrs, out_args)}
    {' '.join(f'if (changed{i}) memcpy(arg{i}, buf{i}, size{i});' for i in out_args)}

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


def _generate_elf_launcher(
    constants, signature, kernel_name, write_only=(), written=None
):
    """Generate C++ launcher code using XRT ELF APIs (for NPU2/AIE2P only).

    ``write_only`` are positional indices of pointer arguments that are not
    staged host-to-device (``npu_config.skip_write_only_upload``). ``written``
    are those the kernel may store to (``codegen.written_pointer_args``),
    copied back after the run; None for all of them.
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
    out_args = [i for i, ty in ptr_args if written is None or i in written]

    # Build set_arg lines for kernel invocation
    set_arg_lines = "\n    ".join(
        f"run.set_arg({idx}, *p{i});" for idx, (i, ty) in enumerate(ptr_args)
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
    {_overlap_shadows([j for j, _ in ptr_args], out_args)}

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
    {' '.join(f'xrt::bo* p{i} = &b.bo_{i}; ' + _alias_chain([j for j, _ in ptr_args], i, lambda j, i=i: f'p{i} = p{j};') + ';' for i, ty in ptr_args)}
    lock.unlock();

    if (verbosity >= 1)
        std::cout << "Writing data into buffer objects." << std::endl;
    {' '.join(f'void *buf{i} = p{i}->map<void *>();' + ('' if i in write_only else f' if (buf{i} != arg{i}) tritonNpuStagingCopy(buf{i}, arg{i}, size{i});') for i, ty in ptr_args)}

    {' '.join(f'p{i}->sync(XCL_BO_SYNC_BO_TO_DEVICE);' for i, ty in ptr_args if i not in write_only)}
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
    {' '.join(f'p{i}->sync(XCL_BO_SYNC_BO_FROM_DEVICE);' for i in out_args)}
    run_lock.unlock();
    {_overlap_changed([j for j, _ in ptr_args], out_args)}
    {' '.join(f'if (changed{i} && buf{i} != arg{i}) tritonNpuStagingCopy(arg{i}, buf{i}, size{i});' for i in out_args)}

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


#: aiecc's report of a core whose stack_size is less than it measures the core
#: needs (one line a core)
_STACK_NEEDED = re.compile(
    rb"stack_size = \d+ is insufficient: this core needs (\d+) bytes"
)


def _aircc_compile(
    air_mlir_path,
    output_format,
    npu_version,
    air_proj_path,
    bf16_emulation=None,
    stack_size=2048,
    extra_args=None,
    runtime_loop_tiling_sizes=(4, 4),
    fit_stack=False,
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
        fit_stack: if a core needs more stack than ``stack_size`` (aiecc
            measures it), compile again with what it needs.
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
    if not fit_stack:
        _run_compile(aircc_cmd)
    else:
        try:
            _run_compile(aircc_cmd, quiet_failure=True)
        except subprocess.CalledProcessError as e:
            # aiecc measures each core's stack: compile again with the most
            # any core needs, once.
            needed = [int(n) for n in _STACK_NEEDED.findall(e.output or b"")]
            if not needed or max(needed) <= stack_size:
                if e.output and not npu_config.debug:
                    sys.stderr.write(e.output.decode("utf-8", errors="replace"))
                raise
            logger.debug("Core stack %d -> %d bytes", stack_size, max(needed))
            aircc_cmd[aircc_cmd.index("--stack-size") + 1] = str(max(needed))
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


#: relower's results, by (TTIR, the launch's scalars, grid, the block split,
#: whether multiplies and adds fuse, the launch's tables)
_relowered_cache = {}

#: windows_for_column_major_b's results, by (source, grid, where the
#: arguments lie relative to each other); at most _ROWS_CACHE_SIZE of them
_windows_cache = {}


#: the most elements of an integer argument read as a table
_MAX_TABLE = 4096


def _launch_tables(args, params):
    """The integer tensors of a launch's arguments small enough to give its
    kernel as tables (`triton-fold-table-loads`): {position among the
    kernel's parameters: [elements]}. The kernel reads them at the launch's
    run; given then, the values are the ones it would read."""
    import torch

    tables = {}
    for k, i in enumerate(params):
        arg = args[i]
        dtype = getattr(arg, "dtype", None)
        if dtype is None or dtype.is_floating_point or dtype == torch.bool:
            continue
        if not hasattr(arg, "numel") or arg.numel() > _MAX_TABLE:
            continue
        # (the kernel reads its elements at consecutive addresses from the
        # first: their order in memory, which a strided view's is not)
        if not arg.is_contiguous():
            continue
        tables[k] = [int(x) for x in arg.reshape(-1).tolist()]
    return tables


def _extern_args(asm_src, grid, first):
    """For each argument of the kernel in `asm_src` from position `first`
    standing for memory the launch does not pass (`triton-extern-buffers`,
    its address in npu.extern_buffers): (its address, the first and last
    byte any program over `grid` reads or writes past it, whether one
    writes, the bytes of its elements). None when an access is not one the
    driver follows, as one element read or written alone."""
    text = asm_src.decode() if isinstance(asm_src, bytes) else asm_src
    found = re.search(r"npu\.extern_buffers = \[([-\d, ]*)\]", text)
    if not found:
        return []
    addresses = [int(x) for x in found.group(1).split(",")]
    with Context(), Location.unknown():
        m = Module.parse(text)
        func = _kernel_func(m)
        grid_env, programs = grid_programs(func, grid)
        spans = {k: [None, None, False, 1] for k in range(len(addresses))}
        for o in _walk(func.operation):
            if o.name == "memref.copy":
                accesses = [(o.operands[0], False), (o.operands[1], True)]
            elif o.name == "bufferization.materialize_in_destination":
                accesses = [(o.operands[1], True)]
            elif o.name in (
                "memref.load",
                "affine.load",
                "memref.store",
                "affine.store",
            ):
                # (one element of an extern buffer: its span not followed)
                mem = o.operands[1] if o.name.endswith("store") else o.operands[0]
                args = args_of(func)
                if mem in args:
                    arg = args.index(mem)
                else:
                    try:
                        _, arg = _arg_view(mem, func)
                    except _Decline:
                        continue
                if arg - first in spans:
                    _log("an element of an extern buffer read or written alone")
                    return None
                continue
            else:
                continue
            for v, store in accesses:
                try:
                    views, arg = _arg_view(v, func)
                except _Decline:
                    continue
                k = arg - first
                if k not in spans:
                    continue
                size = _bits(views[0].results[0].type) // 8
                span = spans[k]

                def visit(ev, views=views, size=size, span=span):
                    lo, hi = _span(ev, views)
                    if lo <= hi:
                        lo, hi = lo * size, (hi + 1) * size - 1
                        span[0] = lo if span[0] is None else min(span[0], lo)
                        span[1] = hi if span[1] is None else max(span[1], hi)
                    return False

                try:
                    each_point(
                        o, func.operation, grid_env, programs, [EVAL_BUDGET], visit
                    )
                except (_Decline, _Unknown) as e:
                    _log(f"an extern buffer's span: {e}")
                    return None
                span[2] |= store
                span[3] = size
    out = []
    for k, address in enumerate(addresses):
        lo, hi, written, size = spans[k]
        if lo is None:
            lo, hi = 0, -1
        if lo < 0:
            return None
        out.append((address, lo, hi, written, size))
    return out


def _without_extern_buffers(asm_src):
    """`asm_src` without its module's npu.extern_buffers attribute (the
    addresses its extern arguments had at one launch)."""
    text = asm_src.decode() if isinstance(asm_src, bytes) else asm_src
    found = re.search(r"module attributes \{(.*?)\} \{", text)
    if found and "npu.extern_buffers" in found.group(1):
        attrs = [
            a
            for a in re.split(r", (?![^\[]*\])", found.group(1))
            if not a.startswith("npu.extern_buffers")
        ]
        head = f"module attributes {{{', '.join(attrs)}}} {{" if attrs else "module {"
        text = text[: found.start()] + head + text[found.end() :]
    return text.encode() if isinstance(asm_src, bytes) else text


def _with_written(written, more):
    """`written` (`written_pointer_args`) with the positions `more`: None
    (every argument written) stays None."""
    return None if written is None else set(written) | set(more)


def _extern_tensor(address, nbytes, size):
    """The `nbytes` bytes of host memory at `address`, as a tensor of
    `size`-byte integers sharing them (no copy)."""
    import ctypes

    import torch

    dtype = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[size]
    if nbytes <= 0:
        return torch.empty(0, dtype=dtype)
    return torch.frombuffer(
        (ctypes.c_uint8 * nbytes).from_address(address), dtype=torch.uint8
    ).view(dtype)


def _tables_key(tables):
    """A hashable form of `tables`."""
    return tuple(sorted((k, tuple(v)) for k, v in (tables or {}).items()))


def _lower_for_launch(ttir, specialized, grid, fp_fusion, parts=None, tables=None):
    """`ttir` lowered to triton-shared's IR, specialized for a launch (see
    `relower`), its `tables` ({position: [elements]}) given; None when that
    fails."""
    from .compiler import (
        _allow_fp_contraction,
        _optimize_ttsharedir,
        _ttir_to_ttsharedir,
    )

    try:
        text = _ttir_to_ttsharedir(ttir, specialize=(specialized, grid, parts, tables))
    except subprocess.CalledProcessError:
        return None
    if fp_fusion:
        text = _allow_fp_contraction(text)
    return _optimize_ttsharedir(text, {})


def relower(
    ttir,
    asm_src,
    specialized,
    grid,
    fp_fusion,
    parts=None,
    unsplit_grid=None,
    tables=None,
):
    """`ttir` lowered to triton-shared's IR again, specialized for a launch
    giving the scalars `specialized` ({position: value}) over `grid`, or None
    when that is no better than `asm_src` (`_relowered_better`: fewer loads
    lowered element by element, or as many and no block left split in two at
    a modulo). A kernel clamping a block's offsets with tl.where(offs < M,
    offs, 0) (Triton's persistent matmul tutorial) has its loads lowered as
    gathers until M and the programs' ids are known; for a launch whose
    programs keep the offsets in bounds, the clamp folds away and the loads
    are blocks again. With `parts` (`_block_parts`), each program's block
    split among that many sub-programs, `grid` theirs (`unsplit_grid` the
    kernel's): None when it could not be, or leaves more gathers. A split
    kernel is lowered again whatever its gathers. With `tables` (the launch's
    integer tables, `_launch_tables`), a kernel making pointers from what
    they hold (tptr ops, which the NPU path does not take) is lowered again
    when no such pointer is left."""
    from .compiler import count_gathers

    text = _lower_for_launch(ttir, specialized, grid, fp_fusion, parts, tables)
    if text is None:
        return None
    src_text = asm_src.decode() if isinstance(asm_src, bytes) else asm_src
    if tables and "tptr." in src_text:
        if "tptr." in text:
            return None
        return text.encode() if isinstance(asm_src, bytes) else text
    if parts:
        # (the split taken: blocks of the parts' size, and no more gathers
        # than the kernel lowered for the launch unsplit)
        whole = _lower_for_launch(
            ttir, specialized, unsplit_grid, fp_fusion, tables=tables
        )
        before, after = _product_blocks(whole), _product_blocks(text)
        if (
            count_gathers(text) > count_gathers(whole)
            or before is None
            or after is None
            or (after[0] * parts[0], after[1] * parts[1]) != before[:2]
        ):
            return None
    elif not _relowered_better(text, asm_src):
        return None
    return text.encode() if isinstance(asm_src, bytes) else text


def _relowered_better(text, asm_src):
    """Whether `text`, the kernel lowered again for a launch, is to be taken
    over `asm_src`: fewer loads lowered as gathers, or as many and no block
    split in two at a modulo where `asm_src` has some (`% M` on the offsets of
    programs that all keep them in bounds folds away). With some wraps left,
    the launch's boundary programs still wrap, and the boundary normalization
    takes the kernel in its own form."""
    from .compiler import count_gathers, count_wraps

    gathers, before = count_gathers(text), count_gathers(asm_src)
    return gathers < before or (
        gathers == before and count_wraps(text) == 0 < count_wraps(asm_src)
    )


#: the most a core's buffers of one program's block of a product may take:
#: its A and B blocks twice (one filled while the other is read), its f32
#: accumulator and its output block, as a 64x64x64 bf16 block's take
_CORE_BLOCK_BYTES = 56 * 1024
#: the smallest part of a block's rows or columns a sub-program takes
_MIN_BLOCK_PART = 16

# `_block_parts` of a kernel lowered for a launch, by (TTIR, the launch's
# scalars, grid, whether multiplies and adds fuse, the launch's tables)
_parts_cache = {}


def _product_blocks(asm_src):
    """The blocks of the product a program of `asm_src` the cores run whole
    accumulates, (rows, columns, K, input element bytes, output element
    bytes): a persistent program (`_loops_over_products`), or one with no
    loop (K one step, or shorter: `_k_shorter_than_a_step`). None for
    another kernel."""
    with Context(), Location.unknown():
        m = Module.parse(asm_src.decode() if isinstance(asm_src, bytes) else asm_src)
        func = _kernel_func(m)
        if func is None:
            return None
        top = [
            o.operation
            for o in func.regions[0].blocks[0].operations
            if o.operation.name == "scf.for"
        ]
        if top and not _loops_over_products(top):
            return None
        mms = [o for o in _walk(func.operation) if o.name == "linalg.matmul"]
        stores = [
            o
            for o in _walk(func.operation)
            if o.name == "bufferization.materialize_in_destination"
        ]
        # (one product, or one of the same blocks for each part of the work,
        # as a grouped GEMM's groups)
        if not mms or len(stores) != len(mms):
            return None
        shapes = {
            tuple(tuple(RankedTensorType(m.operands[i].type).shape) for i in (0, 1))
            for m in mms
        }
        outs = {str(ShapedType(st.operands[0].type).element_type) for st in stores}
        if len(shapes) != 1 or len(outs) != 1:
            return None
        a, b = (RankedTensorType(mms[0].operands[i].type) for i in (0, 1))
        if a.rank != 2 or b.rank != 2:
            return None
        return (
            a.shape[0],
            b.shape[1],
            a.shape[1],
            (_bits(mms[0].operands[0].type) + 7) // 8,
            (_bits(stores[0].operands[0].type) + 7) // 8,
        )


def _block_bytes(rows, cols, k, in_bytes, out_bytes):
    """What a core's buffers of a program's block take (_CORE_BLOCK_BYTES)."""
    return 2 * (rows * k + k * cols) * in_bytes + rows * cols * (4 + out_bytes)


def _block_parts(asm_src):
    """For a persistent program of `asm_src` (`_product_blocks`) whose block
    a core's memory does not hold: the parts of its rows and of its columns
    that each take a sub-program, (rows, columns), the fewest that fit (the
    larger halved first); None when it fits whole, or no parts do."""
    blocks = _product_blocks(asm_src)
    if blocks is None:
        return None
    rows, cols, k, in_bytes, out_bytes = blocks
    parts = [1, 1]
    while (
        _block_bytes(rows // parts[0], cols // parts[1], k, in_bytes, out_bytes)
        > _CORE_BLOCK_BYTES
    ):
        d = 0 if rows // parts[0] >= cols // parts[1] else 1
        n = (rows, cols)[d] // parts[d]
        if n % 2 or n // 2 < _MIN_BLOCK_PART:
            return None
        parts[d] *= 2
    return tuple(parts) if parts != [1, 1] else None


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
    launcher_for=None,
):
    """Lower a kernel and JIT-compile its host launcher shared object.

    ``launcher_for(extra, written)`` gives the launcher's source for the
    signature with ``extra`` ({position: type}) appended, those in
    ``written`` copied back: for a kernel given memory it reads through
    pointers held in its tables (`_extern_args`).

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
    launcher_src0, signature0 = launcher_src, signature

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
        launcher_src, signature = launcher_src0, signature0
        asm_src = cu_function
        kernel_name = kernel_metadata[6]  # see pack_metadata in compiler.py

        # Scalar arguments are compiled in as constants: integers that set
        # host-memory offsets, sizes, strides or loop bounds so that the
        # AIE's transfers, runtime sequence and loops are static, and every
        # other scalar (an epsilon, a scale) because the launchers pass the
        # kernel only its buffers. The kernel function's parameters are the
        # signature's non-constexpr arguments, in order.
        launch_sizes = actual_sizes
        launch_tiles = None
        k_tail = None
        specialized = {}
        # (a kernel making pointers from integers it reads, lowered to
        # triton-shared's pointer dialect, which only its lowering for a
        # launch's tables leaves: every integer argument given)
        ptr_casts = b"tptr." in asm_src
        static, computed = (
            (set(), set()) if ptr_casts else kernel_static_params(asm_src)
        )
        tables = {}
        if signature is not None:
            params = [i for i, ty in signature.items() if ty != "constexpr"]
            for k, i in enumerate(params):
                arg = args[i]
                if type(arg) is float or (type(arg) is int and k in static):
                    specialized[k] = arg
                elif type(arg) is int and (ptr_casts or _used_scalar(asm_src, k)):
                    specialized[k] = arg
            if ptr_casts:
                tables = _launch_tables(args, params)
        grid = (gridX, gridY, gridZ)
        # A kernel whose loads triton-shared lowered element by element is
        # lowered again from its TTIR with this launch's values (relower).
        # So is one whose programs go on cores (a persistent program's loop
        # over its tiles) with a block too big for a core's memory: each
        # program's block split among sub-programs (`_block_parts`), a
        # program of the launch for each.
        ttir = kernel_metadata[7] if len(kernel_metadata) > 7 else None
        parts = None
        if (
            ttir is not None
            and signature is not None
            and not npu_config.transform_tiling_script
            and grid[1] == grid[2] == 1
        ):
            # (of the kernel lowered for this launch: its loops of one step
            # folded away)
            pkey = (
                ttir,
                tuple(sorted(specialized.items())),
                grid,
                kernel_metadata[8],
                _tables_key(tables),
            )
            if pkey not in _parts_cache:
                text = _lower_for_launch(
                    ttir, specialized, grid, kernel_metadata[8], tables=tables
                )
                _parts_cache[pkey] = None if text is None else _block_parts(text)
            parts = _parts_cache[pkey]
        if ttir is not None:
            # (split if it can be, else as it is)
            for split in [parts, None] if parts else [None]:
                split_grid = (grid[0] * split[0] * split[1], 1, 1) if split else grid
                rkey = (
                    ttir,
                    tuple(sorted(specialized.items())),
                    split_grid,
                    split,
                    kernel_metadata[8],
                    _tables_key(tables),
                )
                if rkey not in _relowered_cache:
                    _relowered_cache[rkey] = relower(
                        ttir,
                        asm_src,
                        specialized,
                        split_grid,
                        kernel_metadata[8],
                        split,
                        grid,
                        tables,
                    )
                if _relowered_cache[rkey] is not None:
                    asm_src = _relowered_cache[rkey]
                    static, computed = kernel_static_params(asm_src)
                    grid = split_grid
                    gridX, gridY, gridZ = grid
                    break
                if split:
                    _log(f"its block not split in {split}")
        # Memory the kernel reaches through pointers its tables hold (a
        # grouped GEMM's matrices): arguments of its own, after the
        # kernel's, each the host memory any program reads or writes there,
        # passed (and, written, copied back) as any other.
        if signature is not None and b"npu.extern_buffers" in asm_src:
            n_params = sum(1 for ty in signature.values() if ty != "constexpr")
            ext = _extern_args(asm_src, grid, n_params)
            if ext is None or launcher_for is None:
                raise RuntimeError(
                    "a pointer the kernel reads from its arguments reaches "
                    "memory the NPU launcher cannot work out"
                )
            first = len(signature)
            extra = {first + j: "*u8" for j in range(len(ext))}
            written = {first + j for j, e in enumerate(ext) if e[3]}
            args = tuple(args) + tuple(
                _extern_tensor(a, hi + 1, size) for a, _, hi, _, size in ext
            )
            signature = {**signature, **extra}
            params = [i for i, ty in signature.items() if ty != "constexpr"]
            launcher_src = launcher_for(extra, written)
            # (the addresses are this launch's arguments now: kept in the
            # module, they would key its compilation to the allocations)
            asm_src = _without_extern_buffers(asm_src)
        if specialized or computed:
            spec_key = (asm_src, tuple(sorted(specialized.items())), grid)
            if spec_key not in _specialized_cache:
                spec = specialize_kernel(asm_src, specialized, grid)
                check_word_rows(spec)
                _specialized_cache[spec_key] = spec
            asm_src = _specialized_cache[spec_key]
        # Boundary tiles (a shape that is not a multiple of the block) go
        # to the padding path. The grid may become the grid of tile
        # coordinates. (Also for a kernel whose scalars are all constexpr,
        # with nothing to specialize.)
        if launch_sizes is None and signature is not None:
            # (a column-major B's last columns: whole windows, not padded)
            wbases, wspans = {}, {}
            for k, i in enumerate(
                i for i, ty in signature.items() if ty != "constexpr"
            ):
                if hasattr(args[i], "data_ptr"):
                    wbases[k] = (args[i].data_ptr(), args[i].dtype.itemsize)
                    wspans[k] = _storage_span(args[i])
            # (keyed as _rows_cache is: by where the arguments lie relative
            # to each other, the oldest dropped first)
            wkey = (asm_src, grid, _alias_layout(wbases, wspans))
            if wkey not in _windows_cache:
                if len(_windows_cache) >= _ROWS_CACHE_SIZE:
                    _windows_cache.pop(next(iter(_windows_cache)))
                _windows_cache[wkey] = windows_for_column_major_b(asm_src, grid, wbases)
            if _windows_cache[wkey] is not None:
                asm_src = _windows_cache[wkey]
        if launch_sizes is None:
            bkey = (asm_src, grid)
            if bkey not in _boundary_cache:
                _boundary_cache[bkey] = normalize_boundary(
                    asm_src, grid, pack_k=_PACK_K
                )
            if _boundary_cache[bkey] is not None:
                asm_src, (gridX, gridY, gridZ), sizes, tiles, k_tail = _boundary_cache[
                    bkey
                ]
                if sizes is not None:
                    launch_sizes = ",".join(str(x) for x in sizes + [1])
                    launch_tiles = ",".join(str(x) for x in tiles)
        # A program's loop over independent iterations goes to its warps,
        # the cores of a herd: num_warps of them, a row of the array when
        # it is not given, never more.
        on_cores = False
        if (
            launch_sizes is None
            and signature is not None
            and not npu_config.transform_tiling_script
        ):
            bases, spans = {}, {}
            for k, i in enumerate(params):
                if hasattr(args[i], "data_ptr"):
                    bases[k] = (args[i].data_ptr(), args[i].dtype.itemsize)
                    spans[k] = _storage_span(args[i])
            columns = array_resources(detect_npu_version())[2]
            warps = kernel_metadata[0]
            cores = min(warps, columns) if warps > 0 else columns
            rkey = (asm_src, grid, cores, _alias_layout(bases, spans))
            if rkey not in _rows_cache:
                if len(_rows_cache) >= _ROWS_CACHE_SIZE:
                    _rows_cache.pop(next(iter(_rows_cache)))
                _rows_cache[rkey] = distribute_rows(asm_src, grid, bases, cores)
            if _rows_cache[rkey] is not None:
                asm_src = _rows_cache[rkey]
                on_cores = True

        # Auto-generate a matmul tiling schedule when the IR is a plain matmul
        # and no user script is supplied. f32 matmul additionally turns on
        # bf16 emulation (no native f32 MAC on AIE). The emulation decision is
        # keyed off the detected input dtype, not off whether a schedule could
        # be derived, so an f32 matmul still enables it even when derivation
        # fails and we fall back to the default tiling.
        user_script = npu_config.transform_tiling_script
        matmul_params = None
        matmul_dtype = None
        # (programs put on cores take the tile schedule, products included)
        if not user_script and not on_cores:
            # (operands the cores decode, such as tl.dot_scaled's: detected
            # as the plain matmul they feed)
            decoded, mm_text = decoded_operands.plain(
                asm_src.decode("utf-8", errors="ignore")
            )
            _mm_info = _detect_matmul(mm_text, k_tail=k_tail)
            if _mm_info is not None:
                matmul_dtype = _mm_info["in_elem"]
                if decoded:
                    _mm_info["decoded"] = decoded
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
        # boundary tiles normalize to the same IR and grid. And so is the
        # target, since two targets can share an output format.
        npu_version = detect_npu_version(link_profile)
        input_key = hashlib.md5(
            asm_src + f"_{gridX}_{gridY}_{gridZ}_{kernel_name}"
            f"_{autotune_time}_{output_format}_{link_profile}_{npu_version}"
            f"_{effective_bf16}_{user_script or ''}"
            f"_{hashlib.md5(launcher_src.encode()).hexdigest()}"
            f"_{npu_config.core_stack_size}_{npu_config.core_stack_size_is_set}"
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
        # (a launch of programs spread over cores runs several programs)
        per = re.search(rf"{_PROGRAMS_PER_LAUNCH} = (\d+)", asm_src.decode("utf-8"))
        air_gridX = -(-gridX // int(per.group(1))) if per else gridX
        air_output = _ttshared_to_air(
            asm_src,
            air_gridX,
            gridY,
            gridZ,
            actual_sizes=launch_sizes,
            tile_sizes=launch_tiles,
            matmul_info=matmul_params,
        )
        with open(Path(os.path.join(air_proj_path, "asm_air_output.mlir")), "w") as f:
            f.write(str(air_output))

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
            # (a default one may grow to what aiecc measures; a set one not)
            + f"_{npu_config.core_stack_size_is_set}"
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
                    bf16_emulation=effective_bf16
                    or _BF16_EMULATION in air_output.operation.attributes,
                    stack_size=npu_config.core_stack_size,
                    fit_stack=not npu_config.core_stack_size_is_set,
                    # A peeled K tail's transfers share the loop's channels
                    # and buffers, after the loop's; so do a streamed row's
                    # passes.
                    extra_args=(
                        (
                            ["--fuse-sequential-loops"]
                            if k_tail
                            or _SEQUENTIAL_LOOPS in air_output.operation.attributes
                            else []
                        )
                        + (
                            [
                                "--air-channel-multiplexing=L1",
                                "--unroll-feed-loops",
                                "--omit-auto-broadcast",
                            ]
                            if _FEEDS_IN_PROGRAM_ORDER
                            in air_output.operation.attributes
                            else []
                        )
                        + (
                            [
                                "--air-channel-multiplexing=L1",
                                "--air-channel-multiplexing=L2",
                            ]
                            if _DECODED_OPERANDS in air_output.operation.attributes
                            else []
                        )
                        or None
                    ),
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

            def generate(extra, more_written):
                return _generate_hsa_launcher(
                    constants,
                    {**signature, **extra},
                    self.kernel_placeholder_name,
                    written=_with_written(written_pointer_args(src), more_written),
                )

            link_profile = "hsa"
        else:
            # Detect output format: ELF for npu2, xclbin for npu1. Pass the
            # bound runtime so the format decision matches this launcher's
            # runtime rather than the (possibly different) global config.
            self.output_format = _get_output_format(runtime=runtime)
            if self.output_format == "elf":

                def generate(extra, more_written):
                    return _generate_elf_launcher(
                        constants,
                        {**signature, **extra},
                        self.kernel_placeholder_name,
                        write_only=(
                            _write_only_args(src, metadata)
                            if npu_config.skip_write_only_upload
                            else ()
                        ),
                        written=_with_written(written_pointer_args(src), more_written),
                    )

            else:

                def generate(extra, more_written):
                    return _generate_launcher(
                        constants,
                        {**signature, **extra},
                        self.kernel_placeholder_name,
                        written=_with_written(written_pointer_args(src), more_written),
                    )

            link_profile = "xrt"

        # (the launcher for the signature with arguments appended: memory
        # the kernel reaches through pointers in its tables)
        self._launcher_for = generate
        self._finalize(src, generate({}, ()), link_profile=link_profile)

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
            launcher_for=getattr(self, "_launcher_for", None),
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

    # The GPU terms, as mlir-air's compute model maps them (docs/
    # AIRComputeModel.md): a Triton program is an air.launch instance, its
    # warps are the PEs of an air.herd (AIE cores), and its shared memory is
    # L2. A program's segment spans the array, so the NPU holds one program at
    # a time: one "multiprocessor", whose registers are the array's cores
    # (each warp takes at least one, and a warp is one instruction stream) and
    # whose shared memory is the array's L2.
    @staticmethod
    def get_device_properties(device):
        cores, l2, _ = array_resources(detect_npu_version())
        return {
            "max_shared_mem": l2,
            "multiprocessor_count": 1,
            "max_num_regs": cores,
            "warpSize": 1,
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
            1,  # n_regs: a core per warp (see get_device_properties)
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
        # The NPU generation is the arch, so that the cache keeps kernels
        # compiled for each apart; a warp is one thread (see NPUUtils).
        return GPUTarget("npu", detect_npu_version(), 1)

    def get_active_torch_device(self):
        import torch

        # Kernels take host tensors: the launcher hands their memory to XRT.
        # torch has no "npu" device.
        return torch.device("cpu")

    def assemble_tensormap_to_arg(self, tensormaps_info, args):
        return args

    def map_python_to_cpp_type(self, ty: str) -> str:
        return ty_to_cpp(ty)
