# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""
Process-global configuration for the Triton-XDNA NPU backend.

Provides a Python API to control settings that were previously only
available via environment variables. Programmatic values always take
priority over environment variables, which in turn take priority over
built-in defaults.

Usage::

    from triton.backends.amd_triton_npu.config import npu_config, set_config

    # Direct attribute assignment
    npu_config.bf16_emulation = True
    npu_config.compile_only = True
    npu_config.target = "npu2"  # cross-compile for npu2

    # Or dict-style
    set_config(bf16_emulation=True, compile_only=False, target="npu1")

    # Temporary overrides via context manager
    from triton.backends.amd_triton_npu.config import config_context
    with config_context(compile_only=True, target="npu2"):
        kernel[grid](a, b, c)

    # Forward an optional value: pass MISSING to mean "don't override"
    from dataclasses import MISSING
    with config_context(transform_tiling_script=user_opts.get("script", MISSING)):
        kernel[grid](a, b, c)

    # Environment variables still work as fallback
    # AMD_TRITON_NPU_TARGET=npu2 python my_script.py
"""

import contextlib
import logging
import os
from dataclasses import MISSING
from pathlib import Path

_VALID_TARGETS = frozenset(("npu1", "npu2"))
_VALID_RUNTIMES = frozenset(("xrt", "hsa"))


class _NPUConfig:
    """Process-global configuration for the NPU backend.

    Each property falls back to its corresponding environment variable
    when no programmatic value has been set. Call ``reset()`` to clear
    all programmatic overrides.
    """

    def __init__(self):
        self._compile_only = MISSING
        self._transform_tiling_script = MISSING
        self._bf16_emulation = MISSING
        self._output_format = MISSING
        self._air_project_path = MISSING
        self._debug = MISSING
        self._target = MISSING
        self._runtime = MISSING
        self._xrt_dir = MISSING
        self._shared_cache = MISSING
        self._shared_cache_bytes = MISSING
        self._core_stack_size = MISSING
        self._reciprocal_divide = MISSING
        self._skip_write_only_upload = MISSING

    # ---- compile_only ----

    @property
    def compile_only(self) -> bool:
        """If True, compile kernels but skip XRT launch.

        Env var fallback: ``AMD_TRITON_NPU_COMPILE_ONLY`` (``"1"`` to enable).
        """
        if self._compile_only is not MISSING:
            return self._compile_only
        return os.getenv("AMD_TRITON_NPU_COMPILE_ONLY", "0") == "1"

    @compile_only.setter
    def compile_only(self, value: bool):
        self._compile_only = bool(value)

    # ---- transform_tiling_script ----

    @property
    def transform_tiling_script(self):
        """Path to a custom MLIR Transform dialect tiling script.

        When set, the backend loads this file instead of the built-in
        default tiling strategy. Set to ``None`` to use the default.

        Env var fallback: ``AIR_TRANSFORM_TILING_SCRIPT``.
        """
        if self._transform_tiling_script is not MISSING:
            return self._transform_tiling_script
        return os.getenv("AIR_TRANSFORM_TILING_SCRIPT")

    @transform_tiling_script.setter
    def transform_tiling_script(self, value):
        self._transform_tiling_script = value

    # ---- bf16_emulation ----

    @property
    def bf16_emulation(self) -> bool:
        """If True, pass ``--bf16-emulation`` to aircc.

        This enables hardware truncation of f32 to bf16 before multiply,
        with f32 accumulation.

        Env var fallback: ``AMD_TRITON_NPU_BF16_EMULATION`` (``"1"`` to enable).
        """
        if self._bf16_emulation is not MISSING:
            return self._bf16_emulation
        return os.getenv("AMD_TRITON_NPU_BF16_EMULATION", "0") == "1"

    @bf16_emulation.setter
    def bf16_emulation(self, value: bool):
        self._bf16_emulation = bool(value)

    # ---- output_format ----

    @property
    def output_format(self):
        """Force the output format to ``"elf"``, ``"xclbin"``, or ``"pdi"``.

        Set to ``None`` for auto-detection (ELF on npu2, xclbin on npu1).
        ELF format is only supported on npu2 (AIE2P) devices. PDI format
        produces a raw ``aie.pdi`` plus an ``insts.bin`` sidecar for an
        alternative (non-XRT) runtime; it works on all NPU generations.

        Env var fallback: ``AMD_TRITON_NPU_OUTPUT_FORMAT``.
        """
        if self._output_format is not MISSING:
            return self._output_format
        v = os.getenv("AMD_TRITON_NPU_OUTPUT_FORMAT", "").lower()
        return v if v in ("elf", "xclbin", "pdi") else None

    @output_format.setter
    def output_format(self, value):
        if value is not None and value not in ("elf", "xclbin", "pdi"):
            raise ValueError(
                f"output_format must be 'elf', 'xclbin', 'pdi', or None; got {value!r}"
            )
        self._output_format = value

    # ---- air_project_path ----

    @property
    def air_project_path(self) -> Path:
        """Directory where intermediate IR files and compiled artifacts are written.

        Defaults to ``./air_project/`` relative to the current working directory.

        Env var fallback: ``AMD_TRITON_NPU_AIR_PROJECT_PATH``.
        """
        if self._air_project_path is not MISSING:
            return Path(self._air_project_path)
        custom = os.getenv("AMD_TRITON_NPU_AIR_PROJECT_PATH")
        if custom:
            return Path(custom)
        return Path(os.getcwd()) / "air_project"

    @air_project_path.setter
    def air_project_path(self, value):
        if value is None:
            self._air_project_path = MISSING
            return
        self._air_project_path = value

    # ---- debug ----

    @property
    def debug(self) -> bool:
        """If True, enable verbose logging from subprocesses and the C++ launcher.

        Env var fallback: ``AMD_TRITON_NPU_DEBUG`` (``"1"`` to enable).
        """
        if self._debug is not MISSING:
            return self._debug
        return os.getenv("AMD_TRITON_NPU_DEBUG", "0") == "1"

    @debug.setter
    def debug(self, value: bool):
        self._debug = bool(value)
        # Keep the driver logger level in sync so logger.debug() calls
        # are enabled/suppressed when the flag is toggled programmatically.
        _drv = logging.getLogger("triton.backends.amd_triton_npu.driver")
        _drv.setLevel(logging.DEBUG if self._debug else logging.CRITICAL)

    # ---- target ----

    @property
    def target(self):
        """Force the NPU target to ``"npu1"`` or ``"npu2"``.

        When set, ``detect_npu_version()`` uses this value instead of
        querying hardware via xrt-smi.  This enables cross-compilation
        without local NPU hardware.

        Set to ``None`` for auto-detection from installed hardware.

        Env var fallback: ``AMD_TRITON_NPU_TARGET``.  If the environment
        variable is set to a non-empty unsupported value, a ``ValueError``
        is raised.
        """
        if self._target is not MISSING:
            return self._target
        v = os.getenv("AMD_TRITON_NPU_TARGET", "")
        if not v:
            return None
        v = v.lower()
        if v not in _VALID_TARGETS:
            raise ValueError(
                f"AMD_TRITON_NPU_TARGET must be one of {sorted(_VALID_TARGETS)} "
                f"or empty/unset; got {v!r}"
            )
        return v

    @target.setter
    def target(self, value):
        if value is not None:
            value = value.lower()
            if value not in _VALID_TARGETS:
                raise ValueError(
                    f"target must be one of {sorted(_VALID_TARGETS)} or None; "
                    f"got {value!r}"
                )
        self._target = value

    # ---- runtime ----

    @property
    def runtime(self):
        """Select the launch runtime: ``"xrt"`` (default) or ``"hsa"``.

        ``"xrt"`` dispatches through XRT (xclbin/ELF). ``"hsa"`` dispatches
        Triton-generated kernels through HSA using the AIE agent path;
        under HSA the backend produces PDI + insts artifacts.

        Env var fallback: ``AMD_TRITON_NPU_RUNTIME``. If the environment
        variable is set to a non-empty unsupported value, a ``ValueError``
        is raised.
        """
        if self._runtime is not MISSING:
            return self._runtime
        v = os.getenv("AMD_TRITON_NPU_RUNTIME", "")
        if not v:
            return "xrt"
        v = v.lower()
        if v not in _VALID_RUNTIMES:
            raise ValueError(
                f"AMD_TRITON_NPU_RUNTIME must be one of {sorted(_VALID_RUNTIMES)} "
                f"or empty/unset; got {v!r}"
            )
        return v

    @runtime.setter
    def runtime(self, value):
        if value is None:
            self._runtime = MISSING
            return
        value = value.lower()
        if value not in _VALID_RUNTIMES:
            raise ValueError(
                f"runtime must be one of {sorted(_VALID_RUNTIMES)} or None; "
                f"got {value!r}"
            )
        self._runtime = value

    # ---- xrt_dir ----

    @property
    def xrt_dir(self):
        """Directory holding the XRT *development* files (``include/xrt`` + ``lib``).

        Set this to point the JIT compiler at an XRT SDK in a non-standard
        location. Prefer it over ``XILINX_XRT``: on Windows that variable is
        also read by ``xrt_coreutil.dll``, which then insists on ``xrt_core.dll``
        -- a file the NPU-only driver stack does not ship -- so setting it
        breaks device detection and kernel dispatch.

        Env var fallback: ``AMD_TRITON_NPU_XRT_DIR``. Set to ``None`` to fall
        back to the normal search (``XRT_DEV_DIR``, ``XILINX_XRT``, then the
        platform default).
        """
        if self._xrt_dir is not MISSING:
            return self._xrt_dir
        return os.getenv("AMD_TRITON_NPU_XRT_DIR") or None

    @xrt_dir.setter
    def xrt_dir(self, value):
        self._xrt_dir = value

    # ---- shared_cache ----

    @property
    def shared_cache(self) -> bool:
        """Whether closing a ``shared.SharedBuffer`` pools its pages for reuse.

        On by default. Mapping a shared buffer costs milliseconds and does not
        scale with its size, so reuse is what makes allocating one per
        iteration affordable; see ``shared._Pool``.

        Turn it off to have ``close()`` unmap at once -- which is what a
        measurement of mapping cost wants, and what a caller wants who needs a
        closed buffer to stop being reachable from the NPU immediately.

        Env var fallback: ``AMD_TRITON_NPU_SHARED_CACHE`` (``"0"`` to disable).
        """
        if self._shared_cache is not MISSING:
            return self._shared_cache
        return os.getenv("AMD_TRITON_NPU_SHARED_CACHE", "1") != "0"

    @shared_cache.setter
    def shared_cache(self, value: bool):
        self._shared_cache = bool(value)
        # Turning it off has to drain what is already held, or the setting
        # would only apply to buffers closed from here on.
        if not self._shared_cache:
            from .shared import empty_cache

            empty_cache()

    # ---- shared_cache_bytes ----

    @property
    def shared_cache_bytes(self) -> int:
        """How many bytes of retired shared-buffer pages to keep mapped.

        Past this the oldest are really released. Sized to hold a few working
        buffers rather than a whole model's worth: these are pinned or device
        pages, and on the APUs shared buffers exist for they come out of the
        same DRAM the CPU is using.

        Env var fallback: ``AMD_TRITON_NPU_SHARED_CACHE_BYTES``.
        """
        if self._shared_cache_bytes is not MISSING:
            return self._shared_cache_bytes
        return int(os.getenv("AMD_TRITON_NPU_SHARED_CACHE_BYTES", 512 << 20))

    @shared_cache_bytes.setter
    def shared_cache_bytes(self, value: int):
        self._shared_cache_bytes = int(value)

    @property
    def reciprocal_divide(self) -> bool:
        """Rewrite ``a / b`` to ``a * (1.0 / b)`` before lowering.

        On AIE2P only ``1.0 / x`` reaches the hardware reciprocal. Off by
        default: it rounds twice, and ``1.0 / b`` can overflow or underflow
        (the ``-freciprocal-math`` trade).

        Env var fallback: ``AMD_TRITON_NPU_RECIPROCAL_DIVIDE`` (``"1"``).
        """
        if self._reciprocal_divide is not MISSING:
            return self._reciprocal_divide
        return os.getenv("AMD_TRITON_NPU_RECIPROCAL_DIVIDE", "0") == "1"

    @reciprocal_divide.setter
    def reciprocal_divide(self, value: bool):
        self._reciprocal_divide = bool(value)

    @property
    def skip_write_only_upload(self) -> bool:
        """Do not stage an argument the kernel only writes into device memory.

        Off by default: an output then no longer keeps its previous value where
        the kernel does not store. Enable for kernels that write every element
        of their output. Only arguments proven unread
        (`codegen.write_only_pointer_args`) are skipped.

        Env var fallback: ``AMD_TRITON_NPU_SKIP_WRITE_ONLY_UPLOAD`` (``"1"``).
        """
        if self._skip_write_only_upload is not MISSING:
            return self._skip_write_only_upload
        return os.getenv("AMD_TRITON_NPU_SKIP_WRITE_ONLY_UPLOAD", "0") == "1"

    @skip_write_only_upload.setter
    def skip_write_only_upload(self, value: bool):
        self._skip_write_only_upload = bool(value)

    @property
    def core_stack_size(self) -> int:
        """AIE core stack size in bytes, passed to aircc as ``--stack-size``.

        Raise it when aircc reports ``stack_size = N is insufficient``.

        Env var fallback: ``AMD_TRITON_NPU_CORE_STACK_SIZE``.
        """
        if self._core_stack_size is not MISSING:
            return self._core_stack_size
        return int(os.getenv("AMD_TRITON_NPU_CORE_STACK_SIZE", 2048))

    @core_stack_size.setter
    def core_stack_size(self, value: int):
        self._core_stack_size = int(value)

    # ---- utilities ----

    def reset(self):
        """Clear all programmatic overrides, reverting to env var / default values."""
        self._compile_only = MISSING
        self._transform_tiling_script = MISSING
        self._bf16_emulation = MISSING
        self._output_format = MISSING
        self._air_project_path = MISSING
        self._debug = MISSING
        self._target = MISSING
        self._runtime = MISSING
        self._xrt_dir = MISSING
        self._shared_cache = MISSING
        self._shared_cache_bytes = MISSING
        self._core_stack_size = MISSING
        self._reciprocal_divide = MISSING
        self._skip_write_only_upload = MISSING


# Module-level singleton
npu_config = _NPUConfig()


def set_config(**kwargs):
    """Set multiple configuration options at once.

    Example::

        set_config(compile_only=True, bf16_emulation=True)

    Values that are ``dataclasses.MISSING`` (identity comparison) are
    skipped, so callers can forward optional overrides without branching::

        from dataclasses import MISSING
        set_config(target=user_opts.get("target", MISSING))

    Raises ``ValueError`` for unknown keys.
    """
    valid_keys = {
        "compile_only",
        "debug",
        "transform_tiling_script",
        "bf16_emulation",
        "output_format",
        "air_project_path",
        "target",
        "runtime",
        "xrt_dir",
        "shared_cache",
        "shared_cache_bytes",
        "core_stack_size",
        "reciprocal_divide",
        "skip_write_only_upload",
    }
    for key, value in kwargs.items():
        if key not in valid_keys:
            raise ValueError(
                f"Unknown config key: {key!r}. Valid keys: {sorted(valid_keys)}"
            )
        if value is MISSING:
            continue
        setattr(npu_config, key, value)


@contextlib.contextmanager
def config_context(**kwargs):
    """Temporarily override configuration settings, restoring on exit.

    Example::

        with config_context(compile_only=True):
            kernel[grid](a, b, c)
    """
    saved = npu_config.__dict__.copy()
    try:
        set_config(**kwargs)
        yield npu_config
    finally:
        npu_config.__dict__.clear()
        npu_config.__dict__.update(saved)
