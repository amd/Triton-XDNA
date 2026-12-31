# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""``tl.extra.air.extern``: a core function written by a generator, called
from a herd's kernel, as mlir-air's ``air.api.extern``.

A generator (an assembly or code generator, such as mlir-air's AIE2P GEMM
microkernel generator) writes an object file; the object's functions are
declared with ``extern`` and called with ``call`` on the core's own buffers
and ints:

    def gen_stripe(out_dir):          # writes the object, returns its path
        ...

    OBJ = air.objects("gemm_stripe", gen_stripe, key=(64, 112))
    STRIPE = air.extern("gemm_stripe", OBJ,
                        [air.buffer(4608, tl.int8), air.buffer(8064, tl.int8),
                         air.buffer(28672, tl.int8), tl.int32, tl.int32, tl.int32],
                        no_lock_acquires=True, spread_operands_across_banks=True)

    @triton.jit
    def core(...):
        ...
        air.call(STRIPE, a, b, c, 0, 3584, first)

The compiler runs the generator when a kernel first calls one of the
object's functions, once per content of `key` and the generator's source,
and keeps the object in the cache (TRITON_CACHE_DIR/npu_extern/<hash>). The
call's declaration names that file (``link_with``), so a change of the
generator, or of what it is passed, is a change of the AIR module and of
every cache keyed on it.

A buffer argument is an L1 buffer of the core, whole: one the kernel
allocates (``air.alloc``) or a per-core one it is passed (``per_core``), not
a pointer into one (an offset goes to the function as an int). The function
gets a view of ``elements`` elements of it; the declaration in AIR takes
``memref<elements x dtype, 2 : i32>`` (a per-core buffer's view of the
segment's at a dynamic offset), as air.api's does.
"""

import hashlib
import inspect
import os
import shutil
import threading
from pathlib import Path

from triton._C.libtriton import ir
from triton.language import core

# the attributes of an extern's declaration in TTIR (read by the backend:
# superkernel_jit -> superkernel._lower_externs)
LINK = "air.extern_link"
ELEMENTS = "air.extern_elements"
NAME = "air.extern_name"
NO_LOCKS = "air.extern_no_lock_acquires"
SPREAD = "air.extern_spread_operands_across_banks"

_LOCK = threading.Lock()


class buffer:
    """An extern's buffer parameter: a view of `shape` (an int: that many
    elements; a tuple: that shape, as the function's memref) of `dtype` in
    the core's memory."""

    def __init__(self, shape, dtype):
        self.shape = (int(shape),) if isinstance(shape, int) else tuple(map(int, shape))
        self.elements = 1
        for d in self.shape:
            self.elements *= d
        self.dtype = dtype

    def __repr__(self):
        return f"air.buffer({'x'.join(map(str, self.shape))}, {self.dtype})"

    def __eq__(self, other):
        return type(other) is type(self) and repr(other) == repr(self)

    def __hash__(self):
        return hash(repr(self))


def _cache_root():
    base = os.environ.get("TRITON_CACHE_DIR") or os.path.join(
        Path.home(), ".triton", "cache"
    )
    return Path(base) / "npu_extern"


class objects:
    """An object file written by `generator(out_dir)` (which returns its
    path), named `name`; `key` is everything the generator's output depends
    on besides its own source (shapes, options, tool versions)."""

    def __init__(self, name, generator, key=()):
        self.name, self.generator, self.key = name, generator, key
        self._path = None
        self._fp = None

    def fingerprint(self):
        # (computed once: a launch hashes the kernel's constexpr globals, and
        # with them this, at every call)
        if self._fp is not None:
            return self._fp
        try:
            src = inspect.getsource(self.generator)
        except (OSError, TypeError):
            src = repr(self.generator)
        h = hashlib.sha256()
        for part in (self.name, src, repr(self.key)):
            h.update(part.encode())
            h.update(b"\0")
        self._fp = h.hexdigest()[:32]
        return self._fp

    def path(self):
        """The object's path, generating it on first use (and caching it,
        published only once complete)."""
        if self._path is not None and self._path.exists():
            return self._path
        with _LOCK:
            d = _cache_root() / self.fingerprint()
            done = d / "done"
            if not done.exists():
                d.mkdir(parents=True, exist_ok=True)
                tmp = d / f"tmp.{os.getpid()}.{threading.get_ident()}"
                tmp.mkdir(exist_ok=True)
                out = Path(self.generator(str(tmp)))
                if not out.is_file():
                    raise RuntimeError(
                        f"air.objects {self.name}: the generator returned {out}, "
                        "which is not a file"
                    )
                final = d / f"{self.name}.o"
                os.replace(out, final)
                # the marker appears whole: another process sharing the cache
                # reads it as soon as it exists
                mark = tmp / "done"
                mark.write_text(final.name)
                os.replace(mark, done)
                shutil.rmtree(tmp, ignore_errors=True)
            self._path = d / done.read_text()
        return self._path

    def __repr__(self):
        return f"air.objects({self.name}, {self.fingerprint()})"

    def __eq__(self, other):
        return type(other) is type(self) and repr(other) == repr(self)

    def __hash__(self):
        return hash(repr(self))


class extern:
    """A function `name` of object file `objs` (an `objects`), of
    parameters `params` (`buffer`s and int dtypes, in order), returning
    nothing; called from a herd's kernel with `call`.
    `no_lock_acquires`: the function acquires no lock itself
    (``aie.no_lock_acquires``). `spread_operands_across_banks`: it accesses
    its buffers together, so a call's L1 buffers go to different memory
    banks where they fit (``air.spread_operands_across_banks``)."""

    def __init__(
        self,
        name,
        objs,
        params,
        no_lock_acquires=False,
        spread_operands_across_banks=False,
    ):
        self.name, self.objs = name, objs
        self.params = list(params)
        self.no_lock_acquires = bool(no_lock_acquires)
        self.spread = bool(spread_operands_across_banks)
        for p in self.params:
            if not isinstance(p, buffer) and p not in (core.int32,):
                raise ValueError(
                    f"air.extern {name}: a parameter is an air.buffer or tl.int32, not {p}"
                )

    def __repr__(self):
        return (
            f"air.extern({self.name}, {self.objs!r}, {self.params}, "
            f"{self.no_lock_acquires}, {self.spread})"
        )

    def __eq__(self, other):
        return type(other) is type(self) and repr(other) == repr(self)

    def __hash__(self):
        return hash(repr(self))


@core.builtin
def call(fn, *args, _semantic=None, _generator=None):
    """Call extern `fn` (an `extern`, as a constexpr) on `args`: per buffer
    parameter an L1 buffer of the core's own (whole), per int one an int.
    Only in a herd's kernel."""
    from .superkernel import _in_herd

    fn = core._unwrap_if_constexpr(fn)
    if not isinstance(fn, extern):
        raise ValueError(f"air.call: calls an air.extern, not {fn!r}")
    if not _in_herd():
        raise ValueError(f"air.call {fn.name}: only in a herd's kernel")
    args = [core._unwrap_if_constexpr(a) for a in args]
    if len(args) != len(fn.params):
        raise ValueError(
            f"air.call {fn.name}: {len(args)} arguments, the function takes "
            f"{len(fn.params)}"
        )
    b = _semantic.builder
    operands = []
    for i, (p, a) in enumerate(zip(fn.params, args)):
        if isinstance(p, buffer):
            if not (isinstance(a, core.tensor) and a.type.is_ptr()):
                raise ValueError(
                    f"air.call {fn.name}: argument {i} is a buffer of the core's"
                )
            if a.type.element_ty != p.dtype:
                raise ValueError(
                    f"air.call {fn.name}: argument {i} is a buffer of "
                    f"{a.type.element_ty}; the function takes {p.dtype}"
                )
            operands.append(a)
        else:
            if isinstance(a, int):
                a = _semantic.to_tensor(a)
            operands.append(a.to(core.int32, _semantic=_semantic))
    module = _generator.module
    # (an int result, which the call does not use: the backend's stub body
    # folds the ints into it, so that no pass finds them unused and drops
    # their values; the declaration in AIR returns nothing)
    ftype = b.get_function_ty([o.type.to_ir(b) for o in operands], [b.get_int32_ty()])
    # (declared as air.extern.<name>, which no Triton function is named, and
    # which the backend's passes leave alone; named <name> in AIR)
    symbol = f"air.extern.{fn.name}"
    if not module.has_function(symbol):
        decl = ir.builder(_generator.context).get_or_insert_function(
            module, symbol, ftype, "private", None
        )
        module.push_back(decl)
        decl.set_attr(NAME, b.get_string_attr(fn.name))
        decl.set_attr(LINK, b.get_string_attr(str(fn.objs.path())))
        elems = [
            "x".join(map(str, p.shape)) for p in fn.params if isinstance(p, buffer)
        ]
        decl.set_attr(ELEMENTS, b.get_string_attr(",".join(elems)))
        decl.set_attr(NO_LOCKS, b.get_bool_attr(fn.no_lock_acquires))
        decl.set_attr(SPREAD, b.get_bool_attr(fn.spread))
    b.call(module.get_function(symbol), [o.handle for o in operands])
