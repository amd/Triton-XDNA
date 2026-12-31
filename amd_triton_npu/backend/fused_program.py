# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""Calling the ops of a fused device as Triton kernels.

A `FusedDevice` build holds several Triton kernels, each at one set of bound
arguments, as runtime sequences of one xclbin, and records how a call of each
kernel maps to its op (`<name>.ops.json`). `FusedProgram` loads such a build.
Inside `with program:` a call

    mm_g[grid](a, w, c, n, k, ...)

finds the op built for those bound arguments, binds each tensor argument's
buffer to the op's device buffer, puts the op's run-time arguments into its
instruction stream and starts it, without waiting. Its tensors are `Buffer`s
from `program.empty` / `program.zeros`.

The host and the device see a buffer through caches that do not snoop each
other, so a buffer tracks who wrote it last:
- a device run waits for the runs it depends on and first syncs to the device
  whatever the host wrote;
- before the host reads a buffer the device writes, it waits for the run and
  syncs the run's output back. Host Triton kernels do so on their own when
  launched under `driver_scope("cpu")`; other host code asks with
  `Buffer.host()`.
What each kernel writes comes from its TTIR (`arg_access`).

A program may instead run ops of devices built apart -- an xclbin whose
kernels each run some sequences, full ELFs -- as `<name>.ops.json` lists
them under "devices" (each op naming its device and sequence): one XRT
device holds every hw_context, so any buffer is any op's argument, and a
device is opened the first time one of its ops runs.
"""

import functools
import json
import time
from pathlib import Path

import numpy as np

from .arg_access import written_args
from .npu_runner import Device, ElfDevice, sub_bo, sync_from, sync_to

#: Arguments Triton passes a launcher ahead of the kernel's own; the grid
#: comes first.
_LAUNCH_PREFIX = 9
#: The host's cache line: the host and the device each write whole lines
#: back, so who touches a buffer is tracked at this granularity.
LINE = 64


def _add_ranges(ranges, spans):
    """Record byte ranges `spans` in `ranges`, merged with the ranges they
    overlap or touch (the same bytes as one range, so one sync), in one
    sorted pass."""
    out = []
    for a, b in sorted([*ranges, *spans]):
        if out and a <= out[-1][1]:
            if b > out[-1][1]:
                out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    ranges[:] = out


class _Storage:
    """One device buffer and what is pending on it."""

    def __init__(self, bo, nbytes):
        self.bo = bo
        self.nbytes = nbytes
        self.size = self.bo.size()
        self.addr = np.frombuffer(self.bo.map(), np.uint8).ctypes.data
        self.subs = {}  # offset -> sub-buffer starting there
        self.host_dirty = []  # byte ranges the host wrote since the last sync
        self.dev_dirty = []  # byte ranges a device run wrote since
        self.runs = []  # (run, writes, its spans) in flight on it

    def sub(self, offset):
        if offset == 0:
            return self.bo
        if offset not in self.subs:
            self.subs[offset] = sub_bo(self.bo, offset)
        return self.subs[offset]

    def wait(self, spans, writers_only):
        """Wait for the runs on byte ranges `spans` (sorted) of the buffer: the
        ones writing them, or all."""
        keep = []
        for r in self.runs:
            run, writes, sp = r
            if (writes or not writers_only) and _overlap(sp, spans):
                run.wait()
            elif not run.done:
                keep.append(r)
        self.runs = keep

    def add_run(self, run, writes, spans):
        self.runs.append((run, writes, spans))
        if len(self.runs) > 64:
            # a buffer the host never touches is never waited on itself;
            # its runs are done once waited for through other buffers
            self.runs = [r for r in self.runs if not r[0].done]


def _overlap(x, y):
    """Whether sorted, disjoint byte ranges x and y share a byte."""
    i = j = 0
    while i < len(x) and j < len(y):
        if x[i][1] <= y[j][0]:
            i += 1
        elif y[j][1] <= x[i][0]:
            j += 1
        else:
            return True
    return False


class Buffer:
    """A device buffer as a Triton argument: a contiguous array mapped on the
    host. Indexing the first dimension with a slice gives a view, which a
    kernel sees as a buffer starting at the view."""

    def __init__(self, storage, offset, shape, dtype):
        self.storage, self.offset = storage, offset
        self.shape, self.np_dtype = tuple(shape), _np_dtype(dtype)
        self.itemsize = self.np_dtype.itemsize
        strides, n = [], self.itemsize
        for d in reversed(self.shape):
            strides.append(n)
            n *= d
        self.strides = tuple(reversed(strides))
        self.nbytes = n
        self.size = n // self.itemsize
        # the lines the buffer's bytes lie on
        self.lo = offset // LINE * LINE
        self.hi = min(-(-(offset + n) // LINE) * LINE, storage.size)
        # the lines a use of it reads or writes (a region's: fewer)
        self.spans = [(self.lo, self.hi)]
        # what Triton specializes a pointer on
        self.dtype = self.np_dtype.name
        self._views = {}

    def data_ptr(self):
        return self.storage.addr + self.offset

    def region(self, spans):
        """The buffer as an argument that touches only bytes `spans` ([(start,
        end)] from its first byte): the same pointer, but the runs a use
        waits for, the bytes it syncs and the bytes it marks written are
        those (as a kernel told to read or write only part of a buffer, a
        chunk's columns or a block's rows, at the pointer to the whole)."""
        r = Buffer(self.storage, self.offset, self.shape, self.np_dtype)
        r.spans = []
        _add_ranges(
            r.spans,
            [
                (
                    (self.offset + a) // LINE * LINE,
                    min(-(-(self.offset + b) // LINE) * LINE, self.storage.size),
                )
                for a, b in spans
                if b > a
            ],
        )
        return r

    def __getitem__(self, rows):
        if not isinstance(rows, slice) or rows.step not in (None, 1):
            raise TypeError("a Buffer is sliced along its first dimension only")
        r0, r1, _ = rows.indices(self.shape[0])
        row = self.strides[0] if len(self.shape) > 1 else self.itemsize
        shape = (max(r1 - r0, 0), *self.shape[1:])
        return Buffer(self.storage, self.offset + r0 * row, shape, self.np_dtype)

    def view(self, dtype):
        """The same bytes as `dtype` (numpy's or torch's), the last
        dimension rescaled."""
        v = self._views.get(dtype)
        if v is None:
            dt = _np_dtype(dtype)
            last = self.shape[-1] * self.itemsize // dt.itemsize
            v = Buffer(self.storage, self.offset, (*self.shape[:-1], last), dt)
            self._views[dtype] = v
        return v

    def reshape(self, *shape):
        shape = shape[0] if len(shape) == 1 and isinstance(shape[0], tuple) else shape
        if -1 in shape:
            known = int(np.prod([d for d in shape if d != -1]))
            shape = tuple(self.size // known if d == -1 else d for d in shape)
        if int(np.prod(shape)) != self.size:
            raise ValueError(f"cannot reshape {self.shape} to {shape}")
        return Buffer(self.storage, self.offset, shape, self.np_dtype)

    def ready(self):
        """Whether every device run writing the buffer has ended, without
        waiting for one (as a device event's query)."""
        return all(
            run.query()
            for run, writes, sp in self.storage.runs
            if writes and _overlap(sp, self.spans)
        )

    def host(self, write=False):
        """The buffer as a numpy array the host can read, and write if
        `write`: waits for the device runs on it and syncs back what they
        wrote."""
        _acquire(self, write)
        a = np.frombuffer(
            self.storage.bo.map(), self.np_dtype, self.size, self.offset
        ).reshape(self.shape)
        if write:
            _add_ranges(self.storage.host_dirty, self.spans)
        return a


_DTYPES = {}


def _np_dtype(dtype):
    """numpy's dtype for a numpy or torch dtype."""
    dt = _DTYPES.get(dtype)
    if dt is None:
        try:
            dt = np.dtype(dtype)
        except TypeError:
            import ml_dtypes  # noqa: F401  registers bfloat16 with numpy

            dt = np.dtype(str(dtype).split(".")[-1])
        _DTYPES[dtype] = dt
    return dt


def _acquire(buf, write):
    """Make `buf` (its spans) safe for the host to read (and write, if
    `write`): the device runs on them waited for, the parts of them the
    device wrote synced back (the rest of a written range stays to sync)."""
    s = buf.storage
    if s.runs:
        s.wait(buf.spans, writers_only=not write)
    for lo, hi in buf.spans:
        if s.dev_dirty:
            keep = []
            for a, b in s.dev_dirty:
                if a < hi and lo < b:
                    c, d = max(a, lo), min(b, hi)
                    sync_from(s.bo, d - c, c)
                    keep += [r for r in ((a, c), (d, b)) if r[1] > r[0]]
                else:
                    keep.append((a, b))
            s.dev_dirty = keep


class _Run:
    """One start of an op's sequence."""

    def __init__(self, launch):
        self.launch, self.done = launch, False

    def wait(self):
        # polled: pyxrt's run.wait holds the GIL for the whole wait (which
        # would stop the host's other threads) and adds latency to each dispatch
        if not self.done:
            while not self.launch.poll():
                time.sleep(2e-5)
            self.launch.wait()  # (ended: returns at once, and checks its state)
            self.done = True

    def query(self):
        """Whether the run has ended, without waiting."""
        if not self.done and self.launch.poll():
            self.launch.wait()  # (ended: returns at once, and checks its state)
            self.done = True
        return self.done


class _Op:
    def __init__(self, name, sig):
        self.name = name
        # the device and sequence it runs (a program of devices built apart)
        self.device = sig.get("device")
        self.seq = sig.get("seq", name)
        self.slots = sig["slots"]
        self.runtime = sig["runtime"]
        self.written = sig["written"]
        self.idle = []  # launches whose last run has been waited for
        self.busy = []  # (launch, run)

    #: launches an op keeps, past which an idle one is given new run-time values
    LAUNCHES = 32

    def launch(self, program, rt):
        """A launch of this op whose last run has been waited for -- one that
        last ran with the run-time values `rt` first (its instruction stream
        as it is), else a new one with them, else any (its stream rewritten).
        Runs are known to be done only once waited for, which the host does
        before it reads their output, so the launches grow to as many as are
        in flight at once (and one a set of run-time values in use).

        The device comes first: an idle launch of a device closed since (past
        `FusedProgram.CONTEXTS`) runs only once the device is open again."""
        dv = program.device_of(self)
        if self.busy:
            still = []
            for la, run in self.busy:
                if run.done:
                    self.idle.append(la)
                else:
                    still.append((la, run))
            self.busy = still
        for i, la in enumerate(self.idle):
            if la.rt == tuple(rt):
                return self.idle.pop(i)
        if self.idle and len(self.idle) + len(self.busy) >= self.LAUNCHES:
            return self.idle.pop()
        return dv.launch(self.seq, {}, rt=rt)


class FusedProgram:
    """A `FusedDevice` build (`<dir>/<name>.xclbin`, `.txn.h`, `.ops.json`)
    on its own hardware context."""

    def __init__(self, build_dir, name):
        d = Path(build_dir)
        spec = json.loads((d / f"{name}.ops.json").read_text())
        self.dir = d
        self.devspecs = spec.get("devices")
        self.devices = {}  # device name -> Device / ElfDevice, as opened
        if self.devspecs is None:
            self.device = Device(
                d / f"{name}.xclbin", spec["nargs"], txn_h=d / f"{name}.txn.h"
            )
        else:
            self.device = None
            self.dev = _xrt_device()
        self.ops = {}  # kernel id -> [(op, its signature)]
        for op, sig in spec["ops"].items():
            self.ops.setdefault(sig["kernel"], []).append((_Op(op, sig), sig))
        self.driver = _driver(self)
        self._outer = []  # the drivers active when each scope was entered

    def empty(self, shape, dtype):
        shape = (shape,) if isinstance(shape, int) else tuple(shape)
        nbytes = int(np.prod(shape)) * _np_dtype(dtype).itemsize
        if self.device is not None:
            bo = self.device.bo(nbytes, 0)
        else:  # (on the shared XRT device: any hw_context's argument)
            import pyxrt

            bo = pyxrt.ext.bo(self.dev, max(nbytes, 4096))
        return Buffer(_Storage(bo, nbytes), 0, shape, dtype)

    def zeros(self, shape, dtype):
        b = self.empty(shape, dtype)
        b.host(write=True)[...] = 0
        return b

    def contexts(self):
        if self.device is not None:
            return [self.device]
        return list(self.devices.values())

    #: hw_contexts a program of devices keeps open (the most recently used)
    CONTEXTS = 10

    def device_of(self, op):
        """The device op `op` runs on, opened on first use; past CONTEXTS open,
        the least recently used is closed (its runs waited for first) and
        reopened when it is next used."""
        if self.device is not None:
            return self.device
        name = op.device
        dv = self.devices.pop(name, None)
        if dv is None:
            sp = self.devspecs[name]
            if "elf" in sp:
                dv = ElfDevice(
                    self.dir / sp["elf"],
                    sp["nargs"],
                    self.dir / sp["proj"],
                    dev=self.dev,
                )
            else:
                seqs = {
                    q: (v[0], self.dir / v[1], *v[2:]) for q, v in sp["seqs"].items()
                }
                dv = Device(
                    self.dir / sp["xclbin"], sp["nargs"], dev=self.dev, seqs=seqs
                )
        elif dv.ctx is None:
            dv.open()
        self.devices[name] = dv  # most recently used last
        open_ = [n for n, d in self.devices.items() if d.ctx is not None]
        for n in open_[: max(len(open_) - self.CONTEXTS, 0)]:
            for ops in self.ops.values():
                for o, _ in ops:
                    if o.device == n:
                        for _, run in o.busy:
                            run.wait()
            self.devices[n].close()
        return dv

    def __enter__(self):
        import triton

        cfg = triton.runtime.driver
        self._outer.append(getattr(cfg, "_active", None))
        cfg.set_active(self.driver)
        return self

    def __exit__(self, *exc):
        import triton

        triton.runtime.driver._active = self._outer.pop()

    def find(self, kernel, values, grid):
        """The op for a call of `kernel` with `values` ({name: value}) on
        `grid`: built for the same bound values, grid and pointer types."""
        from .fused_device import canonical, dtype_name, kernel_id

        ops = self.ops.get(kernel_id(kernel))
        if not ops:
            raise KeyError(f"{kernel_id(kernel)}: no op of this device runs it")
        for op, sig in ops:
            if (
                list(grid) == sig["grid"]
                and all(canonical(values[n]) == v for n, v in sig["bound"].items())
                and all(
                    dtype_name(values[n].dtype) == v for n, v in sig["types"].items()
                )
            ):
                return op
        sig = ops[0][1]
        raise KeyError(
            f"{kernel_id(kernel)}: no op of this device is built for grid "
            f"{tuple(grid)}, { {n: values[n] for n in sig['bound']} }, types "
            f"{ {n: dtype_name(values[n].dtype) for n in sig['types']} }"
        )

    def plan(self, kernel, args, grid):
        """How a call of `kernel` with `args` (all its parameters, in order)
        on `grid` runs: its op, then per device buffer the argument's index,
        the slot and whether the op writes it, then the run-time arguments'
        indices."""
        names = kernel.arg_names
        op = self.find(kernel, dict(zip(names, args)), grid)
        bufs = []
        for name, slot in op.slots.items():
            i = names.index(name)
            if not isinstance(args[i], Buffer):
                raise TypeError(f"{op.name}: {name} is not a Buffer of this program")
            bufs.append((i, slot, op.written is None or name in op.written))
        return op, bufs, [names.index(n) for n in op.runtime]

    def run(self, plan, args):
        """Start a planned call on its buffers and run-time values."""
        op, slots, rts = plan
        rt = tuple(int(args[i]) for i in rts)
        bufs = [args[i] for i, _, _ in slots]
        la = op.launch(self, rt)
        for buf, (_, slot, writes) in zip(bufs, slots):
            s = buf.storage
            if s.runs:
                s.wait(buf.spans, writers_only=not writes)
            if s.host_dirty:
                for lo, hi in s.host_dirty:
                    sync_to(s.bo, hi - lo, lo)
                s.host_dirty = []
            bo = s.sub(buf.offset) if buf.offset else s.bo
            if la.bos[slot] is not bo:
                la.set_bo(slot, bo)
        if rt:
            la.set_rt(*rt)
        la.start()
        run = _Run(la)
        op.busy.append((la, run))
        for buf, (_, _, writes) in zip(bufs, slots):
            s = buf.storage
            s.add_run(run, writes, buf.spans)
            if writes:
                _add_ranges(s.dev_dirty, buf.spans)
        return run


class _Launcher:
    def __init__(self, program, src, metadata):
        self.program, self.kernel = program, src.fn
        # constexprs are fixed per compiled kernel, so they need no matching
        self.plain = [i for i, p in enumerate(src.fn.params) if not p.is_constexpr]
        self.plans = {}  # the call's scalars -> its plan

    def __call__(self, *args):
        grid, args = args[:3], args[_LAUNCH_PREFIX:]
        key = (
            grid,
            *(a for a in (args[i] for i in self.plain) if type(a) is not Buffer),
        )
        plan = self.plans.get(key)
        if plan is None:
            plan = self.plans[key] = self.program.plan(self.kernel, args, grid)
        self.program.run(plan, args)


class _Utils:
    """The NPU driver's utils, with a module for each loaded kernel: Triton
    sets a kernel's launcher up again on every call while its module is None,
    and a launcher keeps the plans of the calls it has seen."""

    def __init__(self, utils):
        self._utils = utils

    def __getattr__(self, name):
        return getattr(self._utils, name)

    def load_binary(self, *args):
        _, *rest = self._utils.load_binary(*args)
        return (True, *rest)


def _driver(program):
    """The NPU driver, launching on `program`'s ops."""
    from .driver import NPUDriver

    d = NPUDriver()
    d.launcher_cls = functools.partial(_Launcher, program)
    d.utils = _Utils(d.utils)
    # Triton caches compiled kernels, and their launchers, per device; a
    # device of its own keeps a call from reaching another program's ops
    device = f"npu:fused:{id(program)}"
    d.get_current_device = lambda: device
    return d


def _xrt_device():
    import pyxrt

    return pyxrt.device(0)


# ---- host kernels ----------------------------------------------------------


def _host_written(metadata, names):
    """The arguments a host kernel writes, from its TTIR in Triton's cache."""
    from triton.runtime.cache import get_cache_manager

    path = get_cache_manager(metadata.hash).get_file(f"{metadata.name}.ttir")
    if path is None:
        return None
    return written_args(Path(path).read_text(), names)


def host_launcher(inner_cls):
    """A launcher class around a CPU backend's: a launch with `Buffer`
    arguments first makes them safe for the host (`Buffer.host`), and marks
    the ones the kernel writes as written by the host."""

    class _HostLauncher:
        def __init__(self, src, metadata):
            self.inner = inner_cls(src, metadata)
            plain = [p.name for p in src.fn.params if not p.is_constexpr]
            written = _host_written(metadata, plain)
            # where an argument can be a buffer, and whether the kernel
            # writes through it
            self.ptrs = [
                (_LAUNCH_PREFIX + i, written is None or p.name in written)
                for i, p in enumerate(src.fn.params)
                if not p.is_constexpr
            ]

        def __call__(self, *args):
            bufs = [(args[i], w) for i, w in self.ptrs if type(args[i]) is Buffer]
            for b, w in bufs:
                _acquire(b, w)
            self.inner(*args)
            for b, w in bufs:
                if w:
                    _add_ranges(b.storage.host_dirty, b.spans)

    return _HostLauncher
