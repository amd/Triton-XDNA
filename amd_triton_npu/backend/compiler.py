# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

from triton.backends.compiler import BaseBackend, GPUTarget, Language
from triton._C.libtriton import ir, passes
from dataclasses import dataclass
from typing import Any, Dict, Tuple
from types import ModuleType
import hashlib
import sys
import tempfile
import os
import re
import shutil
import subprocess
import functools
import sys
from pathlib import Path

from . import bfp16_rewrite
from .config import npu_config

IS_WINDOWS = sys.platform == "win32"


def _get_amd_triton_npu_opt_path() -> str:
    binary_name = "triton-shared-opt.exe" if IS_WINDOWS else "triton-shared-opt"
    path = Path(__file__).resolve().parent.parent.parent / "triton_shared" / binary_name
    if not os.path.isdir(path.parent):
        raise RuntimeError(f"Could not find triton-shared binaries at {path}")
    return path


def _get_llvm_bin_path(bin_name: str) -> str:
    path = os.getenv("LLVM_BINARY_DIR", "")
    if path == "":
        raise Exception("LLVM_BINARY_DIR is not set.")
    if IS_WINDOWS and not bin_name.endswith(".exe"):
        bin_name += ".exe"
    return os.path.join(path, bin_name)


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


def _ttir_to_ttsharedir(mod, specialize=None):
    """`mod` (TTIR) in triton-shared's IR. With `specialize`, (the integer
    arguments a launch gives, {position: value}, and its grid), the TTIR is
    first specialized for that launch (triton-specialize-launch) and what the
    launch's values decide is folded (integer range analysis): a load whose
    offsets a launch keeps in bounds, clamped with tl.where(offs < M, offs, 0),
    is then a block rather than a gather."""
    # Get Triton-MLIR as string
    ttir_code = str(mod)
    with tempfile.TemporaryDirectory() as tmpdir:
        src_path = os.path.join(tmpdir, "tt.mlir")
        dst_path = os.path.join(tmpdir, "ttshared.mlir")
        Path(src_path).write_text(ttir_code)
        amd_triton_npu_opt_path = _get_amd_triton_npu_opt_path()
        cmd = [
            amd_triton_npu_opt_path,
            src_path,
            *_specialize_passes(specialize),
            "--triton-to-linalg-experimental",
            "--mlir-print-debuginfo",
            "-o",
            dst_path,
        ]
        if npu_config.debug:
            subprocess.check_call(cmd)
        else:
            result = subprocess.run(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
            )
            if result.returncode != 0:
                if result.stdout:
                    stderr_buf = getattr(sys.stderr, "buffer", None)
                    if stderr_buf is not None:
                        stderr_buf.write(result.stdout)
                    else:
                        sys.stderr.write(
                            result.stdout.decode("utf-8", errors="replace")
                        )
                raise subprocess.CalledProcessError(
                    result.returncode, cmd, output=result.stdout
                )
        _dump_ir_if_needed([src_path])
        return Path(dst_path).read_text()


# `%r = arith.mulf %a, %b [fastmath<flags>] : type`, as printed.
_FP_OP = re.compile(r"(arith\.(?:mulf|addf|subf) [^:\n]*?)(?: fastmath<([a-z,]+)>)? :")


def _specialize_passes(specialize):
    """triton-shared-opt's passes specializing TTIR for one launch."""
    if specialize is None:
        return []
    args, grid, *rest = specialize
    split = rest[:1]
    tables = rest[1] if len(rest) > 1 else None
    ints = sorted((k, v) for k, v in args.items() if type(v) is int)
    spec = f"grid={','.join(str(g) for g in grid)}"
    if ints:
        spec += f" arg-indices={','.join(str(k) for k, _ in ints)}"
        spec += f" arg-values={','.join(str(v) for _, v in ints)}"
    # (each program's block split among sub-programs, `grid` theirs)
    parts = split[0] if split and split[0] else None
    return [
        *([f"--triton-split-blocks=parts={parts[0]},{parts[1]}"] if parts else []),
        f"--triton-specialize-launch={spec}",
        "--canonicalize",
        # (a count of the tiles a persistent program carries, before the
        # ranges: it is then the loop's index, whose range is known)
        "--triton-compute-carried-counts",
        "--canonicalize",
        "--int-range-optimizations",
        "--canonicalize",
        "--cse",
        # (the clamps left: of the programs whose rows or columns pass the
        # bound, when the store masks those off)
        "--triton-mask-dead-clamps",
        "--canonicalize",
        *(_table_passes(tables) if tables else []),
    ]


def _table_passes(tables):
    """The passes folding a launch's integer tables, {position: [elements]}
    (`triton-fold-table-loads`): reads of them folded, the pointers made from
    what they hold arguments of their own, a program's while loops over the
    tiles of each part (each group of a grouped GEMM) made for loops."""
    order = sorted(tables)
    spec = (
        f"table-indices={','.join(map(str, order))}"
        f" table-sizes={','.join(str(len(tables[k])) for k in order)}"
        f" table-values={','.join(str(v) for k in order for v in tables[k])}"
    )
    return [
        f"--triton-fold-table-loads={spec}",
        "--canonicalize",
        "--triton-extern-buffers",
        "--triton-uplift-tile-whiles",
        "--canonicalize",
        "--int-range-optimizations",
        "--canonicalize",
        "--cse",
    ]


#: what a load or store triton-shared lowered element by element (or row by
#: row) reads, an element at an index: of the buffer, whose shape it does not
#: know, or of the tensor of offsets
_GATHER_READ = re.compile(
    r"tensor\.extract %[\w#]+\[[^\]]+\] : tensor<(?:\?[^>]*|[\dx]+xi\d+)>"
)


def count_gathers(ttsharedir) -> int:
    """How many reads in `ttsharedir` belong to loads or stores triton-shared
    lowered element by element (or row by row)."""
    if isinstance(ttsharedir, bytes):
        ttsharedir = ttsharedir.decode()
    return len(_GATHER_READ.findall(ttsharedir))


#: an offset triton-shared wraps around a modulo (`(pid * B + arange) % M`):
#: the block's load or store split in two at it, with sizes known at run time
_WRAP = re.compile(r"arith\.remsi [^\n]*: index")


def count_wraps(ttsharedir) -> int:
    """How many offsets in `ttsharedir` triton-shared wraps around a modulo,
    each a load or store split in two."""
    if isinstance(ttsharedir, bytes):
        ttsharedir = ttsharedir.decode()
    return len(_WRAP.findall(ttsharedir))


def _allow_fp_contraction(ttsharedir: str) -> str:
    """`ttsharedir` with its float multiplies, adds and subtracts marked
    `contract` (`enable_fp_fusion`): the AIE lowering may then fuse a multiply
    into the add that takes it.

    Done on the text: the module may hold triton-shared's types and
    attributes (tptr), which only triton-shared's tools can parse."""

    def mark(m):
        flags = set((m.group(2) or "").split(",")) - {"", "none"} | {"contract"}
        return f"{m.group(1)} fastmath<{','.join(sorted(flags))}> :"

    return _FP_OP.sub(mark, ttsharedir)


def _optimize_ttsharedir(ttsharedir: str, metadata):
    pattern = r"func.func @(\w+)\(.+"
    matches = re.findall(pattern, ttsharedir)
    assert len(matches) == 1, f"one public kernel function, found {matches}"
    metadata["name"] = matches[0]
    return bfp16_rewrite.rewrite(ttsharedir)


def _superkernel_ttir(mod, metadata):
    """A superkernel's TTIR (see `tl.extra.air`), or None for any
    other kernel. It is kept as TTIR: its launcher compiles each of its
    kernels on its own."""
    text = str(mod)
    if "air.herd" not in text:
        return None
    metadata["name"] = mod.get_entry_func_name()
    metadata["npu_superkernel"] = True
    return text


def _llir_to_bin(llir: str, metadata):
    pattern = r"define void @(\w+)\(.+"
    matches = re.findall(pattern, llir)
    assert len(matches) == 1
    metadata["name"] = matches[0]
    with tempfile.TemporaryDirectory() as tmpdir:
        src_path = os.path.join(tmpdir, "kernel.ll")
        dst_path = os.path.join(tmpdir, "kernel.o")
        Path(src_path).write_text(llir)
        llc_path = _get_llvm_bin_path("llc")
        subprocess.check_call([llc_path, src_path, "-o", dst_path])
        # Actually it's text-format assembly.  Use read_text().
        return Path(dst_path).read_text()


@dataclass(frozen=True)
class NPUOptions:
    debug: bool = False
    arch: str = None
    num_warps: int = 0
    num_ctas: int = 0
    num_stages: int = 1
    warp_size: int = 32  # TODO: Update to reflect NPU arch.
    backend_name: str = "npu"
    enable_warp_specialization: bool = False
    enable_fp_fusion: bool = True
    extern_libs = None
    cluster_dims: tuple = (1, 1, 1)
    shared: bool = False
    # Disable FP8 here since this is a sample NPU backend.
    # Target specific backends can eanble it with supported types.
    supported_fp8_dtypes: Tuple[str] = ()
    allow_fp8e4nv: bool = False
    allowed_dot_input_precisions: Tuple[str] = ("ieee",)
    sanitize_overflow: bool = True
    instrumentation_mode: str = ""
    fpsan_homomorphic_casts: bool = False
    # Block shapes need not be powers of two: that rule is a GPU layout
    # assumption (third_party/triton.patch).
    allow_non_pow2: bool = True
    # AMD GPU tuning options, as passed by autotune configs written for GPUs.
    # They are accepted so that such kernels run unchanged, and ignored.
    matrix_instr_nonkdim: int = 0
    waves_per_eu: int = 0
    kpack: int = 1
    # CUDA's programmatic dependent launch. A launch on the NPU finishes
    # before the next one starts, so there is no next launch to start early.
    launch_pdl: bool = False

    def __post_init__(self):
        pass

    def hash(self):
        key = "_".join([f"{name}-{val}" for name, val in self.__dict__.items()])
        return hashlib.md5(key.encode("utf-8")).hexdigest()


class NPUBackend(BaseBackend):
    binary_ext = "ttsharedir"

    @staticmethod
    def supports_target(target: GPUTarget):
        return target.backend == "npu"

    def __init__(self, target: GPUTarget) -> None:
        super().__init__(target)

    def get_target_name(self, options) -> str:
        return f"npu"

    def parse_options(self, opts) -> Any:
        args = {"arch": self.target.arch}
        args.update(
            {k: opts[k] for k in NPUOptions.__dataclass_fields__.keys() if k in opts}
        )
        return NPUOptions(**args)

    def get_codegen_implementation(self, options):
        codegen_fns = {"min_dot_size": lambda lhsType, rhsType: (1, 1, 1)}
        return codegen_fns

    def pack_metadata(self, metadata):
        # Note: We actually don't need any of these except for the name which is
        # used in the launch function in driver.py. Putting these in so we're
        # consistent with other backends
        return (
            metadata.num_warps,
            metadata.num_ctas,
            metadata.shared,
            metadata.cluster_dims[0],
            metadata.cluster_dims[1],
            metadata.cluster_dims[2],
            metadata.name,
            # the TTIR a launch may lower again (see `lower`), and whether
            # fp contraction applies to what it lowers to
            getattr(metadata, "npu_ttir", None),
            metadata.enable_fp_fusion,
        )

    # Our compilation pipeline isn't in python like nvidia or amd, no need to load
    # dialects. See `amd_triton_npu.cc`
    def load_dialects(self, ctx):
        return

    @staticmethod
    def make_ttir(mod, metadata, options):
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()
        passes.common.add_inliner(pm)
        passes.ttir.add_rewrite_tensor_descriptor_to_pointer(pm)
        passes.common.add_canonicalizer(pm)
        passes.ttir.add_combine(pm)
        passes.ttir.add_reorder_broadcast(pm)
        passes.common.add_cse(pm)
        # triton-licm with one more rule; see NpuLoopInvariantCodeMotion.cpp
        from triton._C.libtriton import amd_triton_npu as _plugin

        _plugin.add_npu_licm(pm)
        passes.common.add_symbol_dce(pm)
        passes.ttir.add_loop_unroll(pm)
        passes.common.add_cse(pm)
        pm.run(mod, "make_ttir")
        return mod

    @staticmethod
    def gluon_to_ttgir(src, metadata, options):
        mod = src
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()

        passes.gluon.add_inliner(pm)
        passes.gluon.add_resolve_auto_encodings(pm)
        passes.common.add_sccp(pm)
        passes.ttir.add_loop_aware_cse(pm)
        passes.gluon.add_canonicalizer(pm)
        passes.ttgpuir.add_combine_tensor_select_and_if(pm)

        pm.run(mod)
        return mod

    def add_stages(self, stages, options, language):
        if language == Language.TRITON:
            stages["ttir"] = lambda src, metadata: self.make_ttir(
                src, metadata, options
            )
        elif language == Language.GLUON:
            stages["ttgir"] = lambda src, metadata: self.gluon_to_ttgir(
                src, metadata, options
            )

        def ttsharedir(src, metadata):
            text = _ttir_to_ttsharedir(src)
            if options.enable_fp_fusion:
                text = _allow_fp_contraction(text)
            return _optimize_ttsharedir(text, metadata)

        def lower(src, metadata):
            text = _superkernel_ttir(src, metadata) or ttsharedir(src, metadata)
            if count_gathers(text) or "linalg.matmul" in text or "tptr." in text:
                # (a launch may make them blocks, split a block too big for
                # a core, or give the tables pointers are read from: see
                # relower in driver.py)
                metadata["npu_ttir"] = str(src)
            # The shared memory a program uses, in the GPU's terms: a
            # program's segment spans the array, L2 included (see
            # NPUUtils.get_device_properties).
            from .driver import array_resources, detect_npu_version

            metadata["shared"] = array_resources(detect_npu_version())[1]
            return text

        stages["ttsharedir"] = lower

    @functools.lru_cache()
    def hash(self):
        return self.target

    # The NPU backend does not use any extra python modules, return an empty dictionary
    def get_module_map(self) -> Dict[str, ModuleType]:
        # tl.extra.libdevice: what triton-shared lowers to the math dialect
        from triton.language.extra.npu import libdevice

        return {"triton.language.extra.libdevice": libdevice}
