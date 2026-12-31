# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""Dispatch of a device built as an xclbin with several runtime sequences,
or as a full ELF.

A `Device` holds one hw_context on the xclbin. Each runtime sequence is
dispatched as a `Launch`: its instruction stream, from the compiler's TXN
builder header, and the kernel's buffer arguments. A sequence's run-time
arguments are patched into its stream when they change. `FusedProgram` is
built on these.

An `ElfDevice` holds one hw_context on a full ELF, which carries the
sequences' instruction streams itself; an `ElfLaunch` writes a sequence's
run-time arguments into its run's scratchpad, as AIR's XRTBackend does.
Unlike two xclbins, two ELFs' hw_contexts take turns on the array without
a costly switch.
"""

import os

import numpy as np


def _xrt():
    import pyxrt

    return pyxrt


def sync_to(bo, nbytes=None, offset=0):
    x = _xrt()
    d = x.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE
    bo.sync(d) if nbytes is None else bo.sync(d, nbytes, offset)


def sync_from(bo, nbytes=None, offset=0):
    x = _xrt()
    d = x.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE
    bo.sync(d) if nbytes is None else bo.sync(d, nbytes, offset)


def view(bo, dtype, shape):
    return np.frombuffer(bo.map(), dtype, count=int(np.prod(shape))).reshape(shape)


class _Run:
    """What a sequence's dispatch on either device does the same: start its
    run, wait for it."""

    def start(self):
        self.run.start()

    def wait(self):
        st = self.run.wait()
        if "COMPLETED" not in str(st):
            raise RuntimeError(f"{self.seq}: {st}")

    def poll(self):
        """Whether the run has ended, without waiting (an error state raises)."""
        st = str(self.run.state())
        if "COMPLETED" in st:
            return True
        if any(k in st for k in ("ERROR", "ABORT", "TIMEOUT")):
            raise RuntimeError(f"{self.seq}: {st}")
        return False


class _Launches:
    """A device's dispatches: `launch` makes one of `LAUNCH` (its class),
    unset buffer arguments taking the device's dummies."""

    def launch(self, seq, bos, rt=()):
        """Sequence `seq` on `bos` ({arg: bo}; the others get dummies)."""
        args = list(self.dummy)
        for i, b in bos.items():
            args[i] = b
        la = self.LAUNCH(self, seq, args, rt)
        self.launches.append(la)
        return la


class Launch(_Run):
    """One runtime sequence of a device on a fixed set of buffers."""

    def __init__(self, device, seq, bos, rt=()):
        self.device, self.seq, self.bos = device, seq, list(bos)
        self.rt = None
        words = device.words(seq, *rt)
        x = _xrt()
        self.ib = x.bo(
            device.dev, words.nbytes, x.bo.cacheable, device.kernel(seq).group_id(1)
        )
        self.iv = view(self.ib, np.uint32, words.shape)
        self._set_words(words, tuple(rt))
        self.make()

    def _set_words(self, words, rt):
        if words.shape != self.iv.shape:
            raise ValueError(f"{self.seq}: the stream's length changed with {rt}")
        self.iv[:] = words
        sync_to(self.ib)
        self.rt = rt

    def make(self):
        x = _xrt()
        self.run = x.run(self.device.kernel(self.seq))
        for i, v in enumerate([3, self.ib, self.iv.size, *self.bos]):
            self.run.set_arg(i, v)

    def set_bo(self, arg, bo):
        self.bos[arg] = bo
        self.run.set_arg(3 + arg, bo)

    def set_rt(self, *rt):
        if tuple(rt) != self.rt:
            self._set_words(self.device.words(self.seq, *rt), tuple(rt))


class Device(_Launches):
    """An xclbin on its own hw_context, kernel MLIR_AIE with `nargs` buffer
    arguments. `txn_h` is the TXN builder header of its sequences.

    An xclbin of several kernels (as aircc appends them with
    --xclbin-input) gives `seqs`, {sequence: (kernel name, TXN builder
    header[, the header's function])}: each sequence runs on its kernel, its
    stream from its header's function (seg_<sequence> if not given); they
    share the one hw_context. `dev`: the XRT device to open it on --
    one device shared by several hw_contexts lets a buffer allocated on it
    be any of their arguments."""

    LAUNCH = Launch

    def __init__(self, xclbin, nargs, txn_h=None, dev=None, seqs=None):
        from air.backend.txn_builder import TxnBuilder

        x = _xrt()
        self.dev = dev if dev is not None else x.device(0)
        self.xb = x.xclbin(str(xclbin))
        self.dev.register_xclbin(self.xb)
        self.nargs = nargs
        # sequence -> (kernel name, TXN builder, its function); others are
        # MLIR_AIE's, in txn_h
        self.seqs = {
            q: (v[0], TxnBuilder(str(v[1])), v[2] if len(v) > 2 else f"seg_{q}")
            for q, v in (seqs or {}).items()
        }
        self.txn = TxnBuilder(str(txn_h)) if txn_h is not None else None
        self.launches = []
        self.ctx = self.kern = None
        self.kerns = {}
        self.open()
        self.dummy = [self.bo(4096, i) for i in range(nargs)]

    def open(self):
        x = _xrt()
        self.ctx = x.hw_context(self.dev, self.xb.get_uuid())
        self.kerns = {}
        self.kern = self._kernel("MLIR_AIE")
        for la in self.launches:
            la.make()

    def _kernel(self, name):
        if name not in self.kerns:
            self.kerns[name] = _xrt().kernel(self.ctx, name)
        return self.kerns[name]

    def kernel(self, seq):
        """The kernel sequence `seq` runs on."""
        return self._kernel(self.seqs[seq][0]) if seq in self.seqs else self.kern

    def close(self):
        for la in self.launches:
            la.run = None
        self.kern = self.ctx = None
        self.kerns = {}

    def bo(self, nbytes, arg):
        """A host-only buffer for kernel argument `arg`."""
        x = _xrt()
        return x.bo(
            self.dev,
            max(int(nbytes), 4096),
            x.bo.host_only,
            self.kern.group_id(3 + arg),
        )

    def words(self, seq, *rt):
        if seq in self.seqs:
            _, txn, fn = self.seqs[seq]
        else:
            txn, fn = self.txn, f"seg_{seq}"
        return np.asarray(txn(fn, *rt), np.uint32)


def sub_bo(bo, offset):
    """The part of `bo` from byte `offset` on, as a buffer of its own."""
    return _xrt().bo(bo, bo.size() - offset, offset)


def parse_params(path):
    """A full ELF's params.txt as ({name: (slot, kind, (min, max) or None)},
    {command: [the names it reads]}).

    A count line, then `<name> <slot> <type> <kind> <min> <max>` a parameter;
    of the sections after them, the commands' (`<device>:<sequence> <count>
    <names>`). (The DMA length bounds are not needed to write them.)"""
    with open(path) as f:
        lines = [ln.split() for ln in f if ln.strip()]
    n = int(lines[0][0])
    params = {}
    for name, slot, _type, kind, lo, hi in (ln[:6] for ln in lines[1 : 1 + n]):
        if kind not in ("core", "addr"):
            raise ValueError(f"{path}: {name} has kind {kind!r}")
        bounds = None if lo == "-" else (int(lo), int(hi))
        params[name] = (int(slot), kind, bounds)
    commands = {}
    for ln in lines[1 + n :]:
        if len(ln) >= 2 and ":" in ln[0] and ln[1].isdigit():
            commands[ln[0]] = ln[2 : 2 + int(ln[1])]
    return params, commands


class Scratchpad:
    """Named parameters in an XRT run's control scratchpad, written through
    pyxrt.

    The interface of mlir-aie's `ParameterScratchpad` -- `write(name,
    value)`, then `sync()` -- and its encoding: one uint32 a parameter at
    its slot in params.txt, a `core` parameter shifted left by 2 (the
    firmware masks the low bits and the core shifts back), an `addr` one as
    is, checked against the range params.txt gives it. mlir-aie's is a C++
    extension that links its own LLVM: imported after Triton, it aborts the
    process ("Option 'print-inst-addrs' registered more than once!").

    `command` (`<device>:<sequence>`) limits it to that command's parameters.
    """

    def __init__(self, run, params_path, command=None):
        self._bo = run.get_ctrl_scratchpad_bo()
        self._words = np.frombuffer(self._bo.map(), dtype=np.uint32)
        params, commands = parse_params(params_path)
        if command is not None:
            if command not in commands:
                raise ValueError(f"{params_path}: no command {command}")
            params = {k: params[k] for k in commands[command]}
        self._params = params
        for name, (slot, _, _) in params.items():
            if slot >= self._words.size:
                raise ValueError(
                    f"{params_path}: {name} is slot {slot}, past the "
                    f"{self._words.size}-word scratchpad"
                )

    def write(self, name, value):
        slot, kind, bounds = self._params[name]
        v = int(value)
        if bounds is not None and not bounds[0] <= v <= bounds[1]:
            raise ValueError(f"{name}={v} is outside [{bounds[0]}, {bounds[1]}]")
        bits = v & 0xFFFFFFFF
        if kind == "core":
            bits = (bits << 2) & 0xFFFFFFFF
        self._words[slot] = bits

    def sync(self):
        self._bo.sync(_xrt().xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)


class _Scalars(dict):
    """A sequence's run-time ints by argument index, any other index 0 (see
    ElfDevice.parameters)."""

    def __contains__(self, key):
        return True

    def __missing__(self, key):
        return 0


class ElfLaunch(_Run):
    """One runtime sequence of an `ElfDevice` on a fixed set of buffers; the
    same methods as `Launch`."""

    def __init__(self, device, seq, bos, rt=()):
        self.device, self.seq, self.bos = device, seq, list(bos)
        self.rt = None
        self.make()
        self.set_rt(*rt)

    def make(self):
        x = _xrt()
        d = self.device
        self.run = x.run(d.kernel(self.seq))
        for i, b in enumerate(self.bos + d.extra):
            self.run.set_arg(i, b)
        # a sequence that reads no parameters has no scratchpad
        command = f"main:{self.seq}"
        self.pad = Scratchpad(self.run, d.params, command) if d.reads(command) else None
        rt, self.rt = self.rt, None
        if rt is not None:
            self.set_rt(*rt)

    def set_bo(self, arg, bo):
        self.bos[arg] = bo
        self.run.set_arg(arg, bo)

    def set_rt(self, *rt):
        rt = tuple(rt)
        if rt == self.rt:
            return
        if self.pad is not None:
            for name, v in self.device.parameters(rt, f"main:{self.seq}"):
                self.pad.write(name, v)
            self.pad.sync()
        self.rt = rt


class ElfDevice(_Launches):
    """A full ELF on its own hw_context, kernel main:<sequence> with `nargs`
    buffer arguments; `proj` the directory aircc built it in, whose
    params.txt and air_project/host hold how the sequences' run-time
    arguments reach the device. The same methods as `Device`."""

    LAUNCH = ElfLaunch

    def __init__(self, elf, nargs, proj, dev=None):
        from air.backend.xrt import _HostSide

        x = _xrt()
        self.dev = dev if dev is not None else x.device(0)
        self.elf = x.elf(str(elf))
        self.nargs = nargs
        self.host = _HostSide(os.path.join(proj, "air_project", "host"))
        params = os.path.join(proj, "params.txt")
        self.params = params if os.path.isfile(params) else None
        self.commands = parse_params(params)[1] if self.params else {}
        self.launches = []
        self.ctx = None
        self.kerns = {}
        self.open()
        self.dummy = [self.bo(4096, i) for i in range(nargs)]
        # a sequence that patches descriptors at run time takes the table of
        # its control packets as its last buffer
        self.extra = []
        if self.host.table is not None:
            t = self.host.table.view(np.uint8)
            b = self.bo(t.nbytes, nargs)
            np.frombuffer(b.map(), np.uint8, t.nbytes)[:] = t
            sync_to(b)
            self.extra.append(b)

    def open(self):
        x = _xrt()
        self.ctx = x.hw_context(self.dev, self.elf)
        self.kerns = {}
        for la in self.launches:
            la.make()

    def close(self):
        for la in self.launches:
            la.run = la.pad = None
        self.kerns = {}
        self.ctx = None

    def kernel(self, seq):
        if seq not in self.kerns:
            self.kerns[seq] = _xrt().ext.kernel(self.ctx, f"main:{seq}")
        return self.kerns[seq]

    def bo(self, nbytes, arg):
        """A buffer for kernel argument `arg`."""
        x = _xrt()
        return x.ext.bo(self.dev, max(int(nbytes), 4096))

    def reads(self, command):
        """Whether `command` reads scratchpad parameters."""
        return bool(self.commands.get(command))

    def parameters(self, rt, command):
        """(name, value) of each scratchpad parameter `command` reads, the
        run-time arguments `rt` being its sequence's arguments after its
        buffers. mlir-air's _HostSide evaluates every parameter of
        params.txt, and another sequence's may be set from an argument this
        one does not have: those read as 0 and are dropped."""
        names = set(self.commands.get(command, ()))
        scalars = _Scalars({self.nargs + i: int(v) for i, v in enumerate(rt)})
        return [
            (n, v) for n, v in self.host.parameters(self.params, scalars) if n in names
        ]
