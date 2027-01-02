# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""The AIR module of a superkernel (see `tl.extra.air.spatial`): several
kernels in one NPU dispatch that loops over waves.

`superkernel_jit` reads a superkernel's TTIR into a `Superkernel`: its
buffers, and one call per kernel in the order its partitions list them. Each
call is compiled like a `FusedDevice` op, and the bodies of their segments are
merged into one segment that the runtime sequence launches once per wave:

    func @name(ddr buffers, scalars) {
      scf.for wave = 0 .. waves {
        air.launch { air.segment @seg { every call's body } }
      }
    }

The cores are configured once and stay resident; each wave only writes their
run-time parameters. An on-chip tensor has no DDR buffer. It is a single L2
buffer: where a call on its own would copy to or from DDR, its writers copy
into the L2 buffer and its readers copy out of it. DDR tensors are the func's
buffer arguments, read and written in place every wave.
"""

import math
import os
import re

from .arg_access import read_args, written_args
from .compiler import (
    _allow_fp_contraction,
    _optimize_ttsharedir,
    _ttir_to_ttsharedir,
)
from .config import config_context
from .driver import _aircc_compile, _ttshared_to_air, detect_npu_version
from .fused_device import (
    SEG,
    _drop_unused_scalars,
    _entry,
    _herd_width,
    _ops_named,
    _pin_l2,
)


class _Wave:
    """An int argument worth `a * wave + b` at wave `wave`."""

    def __init__(self, a=1, b=0):
        self.a, self.b = a, b

    def __repr__(self):
        return f"wave*{self.a}+{self.b}"


class _Table(_Wave):
    """An int argument worth `values[wave]`, for per-wave values that are not
    affine in the wave's index. Lowered as a chain of selects on the wave's
    index."""

    def __init__(self, values):
        super().__init__()
        self.table = tuple(int(v) for v in values)

    def __repr__(self):
        return f"table{self.table}"


class _Scalar:
    """An int argument of the func, set by the host at each dispatch."""

    def __init__(self, name):
        self.name = name

    def __repr__(self):
        return f"scalar({self.name})"


class Tensor:
    """A flat tensor of `n` elements of `dtype`, an MLIR element type such as
    "bf16"."""

    def __init__(self, name, n, dtype, onchip, space=1, col=None, shape=None):
        self.name, self.n, self.dtype, self.onchip = name, n, dtype, onchip
        self.space = space  # an on-chip tensor's memory space: 1 L2, 2 L1
        self.col = col  # an L2 tensor's memtile column, if pinned
        # an on-chip tensor's shape in AIR (air.alloc's), flat by default
        self.shape = tuple(shape) if shape else (n,)
        # an L1 buffer of the segment of which each core of the herds taking
        # it has a copy of its own (air.api's per_core scope)
        self.per_core = False

    @property
    def dims(self):
        """The shape as a memref type's dimensions: "19x8064"."""
        return "x".join(map(str, self.shape))

    def __repr__(self):
        return f"{'onchip' if self.onchip else 'ddr'}({self.name})"


class _TileId:
    """A herd id (`air.herd_id`) of a kernel that runs one program a core:
    the core's index in its herd along `axis`."""

    def __init__(self, axis):
        self.axis = axis

    def __repr__(self):
        return f"herd_id({self.axis})"


_TILE = {a: _TileId(a) for a in range(2)}


class _SegId:
    """A segment instance's index (`air.segment_id`) along `axis` of the
    segment's iteration space (`air.segment`)."""

    def __init__(self, axis):
        self.axis = axis

    def __repr__(self):
        return f"segment_id({self.axis})"


_SEG_ID = {a: _SegId(a) for a in range(2)}


class _Local:
    """An L1 buffer of each core of the herds whose kernel allocates it, of
    `n` elements of `dtype`. Stands as a placeholder buffer of the segment
    until the herds get buffers of their own."""

    def __init__(self, n, dtype, symbol, shape=None):
        self.n, self.dtype, self.space = n, dtype, 2
        self.symbol = symbol  # the function that stands for it in the TTIR
        # its shape in AIR (air.alloc's in the kernel), flat by default
        self.shape = tuple(shape) if shape else (n,)

    def __repr__(self):
        return f"local({self.n}x{self.dtype})"


class _Channel:
    """An AIR channel: a bundle of FIFOs of shape `size` between cores.
    `n` and `dtype` give the placeholder buffer that stands for it until the
    copies through it become puts and gets."""

    def __init__(
        self,
        name,
        size,
        broadcast_shape,
        channel_type,
        buffer_resources,
        tile_dma_channel=None,
    ):
        self.name, self.size = name, tuple(size)
        self.broadcast_shape, self.channel_type = broadcast_shape, channel_type
        self.buffer_resources = buffer_resources
        self.tile_dma_channel = tile_dma_channel
        self.n, self.dtype = 1, "i8"

    def __repr__(self):
        return f"channel({self.name})"


class _Segment:
    """Code of the segment between herds: the text of a func whose arguments
    are the values it uses from outside (`binds`, each an int, a _Wave, a
    _Scalar, an on-chip Tensor or the name of a buffer an earlier segment
    code exports) and whose results are the buffers it exports by name."""

    def __init__(self, text, binds, exports, where="segment"):
        self.text, self.binds, self.exports = text, binds, exports
        self.where = where  # "segment", or "launch" for the DDR transfers


class _Call:
    """One call: its kernel's name, its compiled AIR module and how the
    module's func arguments bind to the superkernel's tensors and ints."""

    def __init__(self, name, at, herd, air, binds, read, written, cores, spmd):
        self.name, self.at, self.herd, self.air = name, at, herd, air
        self.cores, self.spmd = cores, spmd
        self.binds = binds  # per func argument: a Tensor, _Wave or _Scalar
        self.read = read  # the tensors the call reads
        self.written = written  # the tensors the call writes


def _check_phase_order(calls, g):
    """Reject phases `g` that cannot all run where the first one is. The
    phase loop runs every phase at that point, ahead of the calls listed
    between the phases; a DDR buffer that such a call writes must not be
    used by a later phase, nor one it reads be written by a later phase."""
    at = [next(i for i, c in enumerate(calls) if c is x) for x in g]
    for k in range(1, len(g)):
        for c in calls[at[k - 1] + 1 : at[k]]:
            if any(c is x for x in g):
                continue
            for later in g[k:]:
                uses = later.read + later.written
                clash = [t for t in c.written if not t.onchip and t in uses]
                clash += [t for t in c.read if not t.onchip and t in later.written]
                if clash:
                    raise ValueError(
                        f"herd {g[0].herd}: a later phase uses {clash[0]}, "
                        f"which {c.name}, listed between the phases, also "
                        "accesses; the phase loop would run that phase "
                        "before it"
                    )


class Superkernel:
    """A dispatch named `name` that runs `waves` waves of its calls. Build
    artifacts go to `air_project_path`."""

    def __init__(self, name, air_project_path, waves, fp_fusion=False):
        self.name, self.proj, self.waves = (
            name,
            os.path.abspath(air_project_path),
            waves,
        )
        self.fp_fusion = fp_fusion  # enable_fp_fusion: compile with contraction
        self.tensors, self.calls = [], []
        self.scalars = []  # the func's int arguments after its buffers
        self.channels = []
        # the counting tokens, by name: (the L1 tensor, the initial count),
        # and the kernels' ops on them, by symbol (superkernel_jit._token_ops)
        self.tokens, self.token_ops = {}, {}
        self.items = []  # ("call", _Call) and ("segment", _Segment), in order
        self.backend = None  # air.backend's options, if given
        self.seg_size = None  # air.segment's iteration space, if given
        # the element count of each buffer argument, in order, when the
        # caller knows it (`_size_ddr_transfers`)
        self.numels = None

    def scalar(self, name):
        """A new int argument of the func, set by the host at each dispatch."""
        v = _Scalar(name)
        self.scalars.append(v)
        return v

    def channel(
        self,
        name,
        size,
        broadcast_shape=None,
        channel_type=None,
        buffer_resources=None,
        tile_dma_channel=None,
    ):
        """A new AIR channel named `name`."""
        if any(c.name == name for c in self.channels):
            raise ValueError(f"a channel named {name} exists")
        c = _Channel(
            name,
            size,
            broadcast_shape,
            channel_type,
            buffer_resources,
            tile_dma_channel,
        )
        self.channels.append(c)
        return c

    def token(self, name, tensor, init):
        """A counting token `name` on the on-chip L1 tensor `tensor`, with
        initial count `init`."""
        if name in self.tokens:
            raise ValueError(f"token {name} is declared twice")
        self.tokens[name] = (tensor, init)

    def ddr(self, name, n, dtype):
        """A new buffer argument of the func, in DDR."""
        return self._tensor(name, n, dtype, False)

    def onchip(self, name, n, dtype, space=1, col=None, shape=None, per_core=False):
        """A new tensor kept on chip in one buffer of the segment, in L2 (in
        the memtile of column `col`, if given) or, for neighbouring cores, L1
        (`space` 2)."""
        t = self._tensor(name, n, dtype, True, space, col, shape)
        t.per_core = per_core
        return t

    def _tensor(self, name, n, dtype, onchip, space=1, col=None, shape=None):
        if any(t.name == name for t in self.tensors):
            raise ValueError(f"a tensor named {name} exists")
        t = Tensor(name, n, dtype, onchip, space, col, shape)
        self.tensors.append(t)
        return t

    @property
    def buffers(self):
        """The func's buffer arguments, in order."""
        return [t for t in self.tensors if not t.onchip]

    def call(
        self,
        name,
        ttir,
        args,
        at,
        herd,
        schedule,
        cores,
        transfers=None,
        rounding_mode=None,
        token_ops=None,
    ):
        """Add a call to the wave: the kernel `name` with TTIR `ttir` (one
        public function), on `args` (per argument of that function: a Tensor,
        _Wave, _Scalar or number), on the herd `herd` with corner `at`, compiled
        with the transform script at path `schedule` into `cores` (columns,
        rows) cores; its bf16 results rounded by `rounding_mode` (an arith
        rounding mode name), if given. `token_ops`: the kernel's ops on
        counting tokens, by symbol."""
        externs = _extern_decls(ttir)
        ttshared = _ttir_to_ttsharedir(ttir)
        if self.fp_fusion:
            ttshared = _allow_fp_contraction(ttshared)
        ttshared = _optimize_ttsharedir(ttshared, {})
        # A per-core buffer is, in the kernel, a buffer of the core's own:
        # module_text gives it its segment allocation (_lower_per_core).
        own_args = [
            (
                _Local(a.n, a.dtype, _per_core_symbol(a), a.shape)
                if isinstance(a, Tensor) and a.per_core
                else a
            )
            for a in args
        ]
        ttshared = _allocate_locals(ttshared, own_args)
        ttshared = _mark_helpers(ttshared, skip=set(externs))
        ttshared = _forward_copies(ttshared, own_args)
        ttshared = _neighbour_buffers_in_l1(ttshared, own_args)
        ttshared = _mark_transfers(ttshared, {**(transfers or {}), **(token_ops or {})})
        self.token_ops.update(token_ops or {})
        with config_context(transform_tiling_script=schedule):
            m = _ttshared_to_air(ttshared, 1, 1, 1)
        _lower_externs(m, externs)
        _index_loops(m)
        _rank_helper_args(m)
        _type_helper_args(m)
        _core_vector_code(m)
        _lower_transfers(m, transfers or {}, own_args)
        _bare_token_calls(m, token_ops or {})
        if rounding_mode is not None:
            _round_bf16_results(m, rounding_mode)
        _write_through_buffers(m)
        # A kernel that reads its herd ids runs one program a core: its
        # schedule compiles one program. Any other is split over its cores
        # by its schedule.
        spmd = any(isinstance(a, _TileId) for a in args)
        want = (1, 1) if spmd else tuple(cores)
        for h in _ops_named(_entry(m), "air.herd"):
            shape = (_herd_width(h), _herd_height(h))
            if shape != want:
                raise ValueError(
                    f"{name}: its schedule makes a {shape[0]}x{shape[1]} herd "
                    f"for {want[0]}x{want[1]} cores"
                )
        _bind_constants(m, args)
        kept = _drop_unused_scalars(_entry(m))
        # The func's arguments are the kernel's, then the grid's ints, which
        # triton-shared adds; `kept` says which survived.
        named = list(args) + [None] * (len(kept) - len(args))
        binds = [a for a, k in zip(named, kept) if k]
        names = [f"a{i}" for i in range(len(args))]
        w = written_args(ttir, names)
        if w is None:
            raise ValueError(f"{name}: can't tell what it writes")
        r = read_args(ttir, names)
        if r is None:  # every pointer argument may be read
            r = set(names)
        tensors = [(n, a) for n, a in zip(names, args) if isinstance(a, Tensor)]
        for t in (transfers or {}).values():
            (r if t["put"] else w).add(names[t["arg"]])
        written = [a for n, a in tensors if n in w]
        read = [a for n, a in tensors if n in r]
        at = None if at is None else tuple(at)
        for c2 in self.calls:
            if c2.herd == herd and c2.at != at:
                raise ValueError(f"herd {herd} placed at {c2.at} and {at}")
        call = _Call(name, at, herd, str(m), binds, read, written, tuple(cores), spmd)
        self.calls.append(call)
        self.items.append(("call", call))

    def segment(self, seg):
        """Add segment code, a `_Segment`, to the wave after the calls so far."""
        self.items.append(("segment", seg))

    def _check_writers(self):
        """Every on-chip tensor a call reads is written by some call or by
        segment code."""
        segs = [g for k, g in self.items if k == "segment"]
        for c in self.calls:
            for t in c.read:
                if (
                    t.onchip
                    and not any(t in x.written for x in self.calls)
                    and not any(t in g.writes for g in segs)
                ):
                    raise ValueError(f"{c.name} reads {t}, which nothing writes")

    def _phases(self):
        """The calls grouped into phases. Calls of one kernel at one shape on
        the same herd become the trips of one loop over phases. Returns the
        groups, each a list of calls in order."""
        self._check_writers()
        groups = {}
        for c in self.calls:
            # Phases may differ in the numbers the segment computes with, such
            # as trip counts and strides; _phase_numbers checks that nothing
            # else differs. Numbers are masked here, and so are SSA names,
            # which the printer derives from constant values.
            body = re.sub(r"%[\w.]+", "%v", re.sub(r"\d+", "N", c.air))
            groups.setdefault((c.herd, body), []).append(c)
        for g in groups.values():
            _check_phase_order(self.calls, g)
            for i in range(len(g[0].binds)):
                vals = [c.binds[i] for c in g]
                if all(v is vals[0] for v in vals) or all(
                    isinstance(v, _Wave) for v in vals
                ):
                    continue
                if not all(isinstance(v, Tensor) and v.onchip for v in vals):
                    raise ValueError(
                        f"herd {g[0].herd}: its phases take {vals}; only on-chip "
                        "tensors and the wave may differ between phases"
                    )
        return list(groups.values())

    def module_text(self, stack_size=None):
        """The AIR module of the whole dispatch, as text. With `stack_size`,
        each herd carries it, so that it keeps that stack when linked with
        herds built for another."""
        from air.dialects import arith, memref
        from air.ir import (
            BoolAttr,
            Context,
            InsertionPoint,
            IntegerAttr,
            IntegerType,
            Location,
            Module,
        )
        from air.compiler.util import run_transform
        from air.passmanager import PassManager

        bufs = self.buffers
        onchip = [t for t in self.tensors if t.onchip]
        with Context(), Location.unknown():
            i32 = IntegerType.get_signless(32)
            owns = []  # the kernels' own L1 buffers
            for c in self.calls:
                owns += [b for b in c.binds if isinstance(b, _Local) and b not in owns]
            holders = onchip + self.channels + owns
            top = Module.parse(self._skeleton(bufs, holders))
            seg = _ops_named(_entry(top), "air.segment")[0]
            sblock = seg.regions[0].blocks[0]
            # The segment's arguments: the buffers, the wave, the scalars
            # (after an iteration space's ids and sizes).
            nu = len(self.seg_size or ())
            sids = list(sblock.arguments)[:nu]
            sargs = list(sblock.arguments)[2 * nu :]
            allocs = [
                o for o in sblock.operations if o.operation.name == "memref.alloc"
            ]
            end = next(
                o for o in sblock.operations if o.operation.name == "memref.dealloc"
            )
            value = {id(t): sargs[i] for i, t in enumerate(bufs)}
            for t, a in zip(holders, allocs):
                value[id(t)] = a.result
            for a in allocs:
                # Not shrunk to its current uses: the copies that read and
                # write it are only made later.
                a.attributes["air.shrinkage"] = BoolAttr.get(False)
            for t, a in zip(holders, allocs):
                if getattr(t, "col", None) is not None:
                    a.attributes["air.memtile_col"] = IntegerAttr.get(i32, t.col)
            wave = sargs[len(bufs)]
            for i, v in enumerate(self.scalars):
                value[id(v)] = sargs[len(bufs) + 1 + i]
            phased = {}  # on-chip tensor id -> (phase loop, "in" or "out", tensors)
            loops = {}  # phase loop key -> (loop, its yield)
            tiles = {}
            with InsertionPoint.at_block_begin(sblock):
                for a, v in enumerate(sids):
                    # the instance's index, as the i32 its code computes with
                    value[id(_SEG_ID[a])] = arith.IndexCastOp(i32, v).result
                for a, t in _TILE.items():
                    # Stand-ins for the herd ids until the herds are sized.
                    c = arith.ConstantOp(i32, IntegerAttr.get(i32, -1 - a))
                    tiles[a] = c.result
                    value[id(t)] = c.result
            groups = self._phases()
            first = {id(g[0]): g for g in groups}
            made = {}  # a segment's exported buffers, by name
            # The launch's arguments: the buffers, the wave, the scalars.
            launch = seg.operation.parent
            nargs = len(bufs) + 1 + len(self.scalars)
            largs = list(launch.regions[0].blocks[0].arguments)[-nargs:]
            lvalue = {id(t): largs[i] for i, t in enumerate(bufs)}
            for i, v in enumerate(self.scalars):
                lvalue[id(v)] = largs[len(bufs) + 1 + i]
            lwave = largs[len(bufs)]
            # The host's transfers go after the segment, as mlir-air's
            # designs put them: AIR arms the transfers cores start where their
            # herds are, and the host must arm them before it waits on any
            # transfer of its own.
            lend = list(launch.regions[0].blocks[0].operations)[-1]
            # With no herd passed a DDR buffer (no transfer a core starts on
            # one), the host's transfers stay where the program has them, in
            # the segment, as mlir-air's air.api writes a design.
            in_segment = not any(
                isinstance(b, Tensor) and not b.onchip
                for c in self.calls
                for b in c.binds
            )
            # Where a run of host transfers goes, by where it is in the
            # program: before the segment's first L2 code or herd, in the
            # launch before the segment; after its last herd, in the launch
            # after it (as air.api writes a launch's transfers around its
            # segment); among them, in the segment (or after it, as above).
            on_chip = [
                i
                for i, (k, it) in enumerate(self.items)
                if k == "call" or it.where == "segment"
            ]
            calls_at = [i for i, (k, _) in enumerate(self.items) if k == "call"]
            first_chip = min(on_chip, default=0)
            last_call = max(calls_at, default=len(self.items))
            for i, (kind, item) in enumerate(self.items):
                before = kind == "segment" and item.where == "launch" and i < first_chip
                after = kind == "segment" and item.where == "launch" and i > last_call
                if before and in_segment:
                    _emit_segment(top, item, seg, lvalue, lwave, {}, self.channels)
                elif (
                    kind == "segment"
                    and item.where == "launch"
                    and in_segment
                    and not after
                ):
                    _emit_segment(top, item, end, value, wave, made, self.channels)
                elif kind == "segment" and item.where == "launch":
                    _emit_segment(top, item, lend, lvalue, lwave, {}, self.channels)
                elif kind == "segment":
                    _emit_segment(top, item, end, value, wave, made, self.channels)
                elif id(item) in first:
                    self._add_phase_group(
                        top, first[id(item)], end, value, wave, phased, loops
                    )
            with InsertionPoint(end):
                for v in made.values():
                    memref.DeallocOp(v)
            _lower_tokens(top, seg, self.tokens, self.token_ops, value)
            spmd = {c.herd: c.cores for c in self.calls if c.spmd}
            _bind_tile_ids(seg, tiles, spmd)
            _lower_channels(top, seg, [(c, value[id(c)]) for c in self.channels])
            _lower_locals(seg, [(b, value[id(b)]) for b in owns])
            _lower_per_core(top, seg, [(t, value[id(t)]) for t in onchip if t.per_core])
            _hide_call_buffers(top.operation)
            run_transform(Module.parse(_HERDS), top)
            _unhide_call_buffers(top.operation)
            _hoist_ddr_reads(sblock, sargs[: len(bufs)], end)
            if not self.seg_size:  # (an iteration space's instances: AIR places)
                _place_herds(top, seg)
            else:
                _check_space_herd_ints(seg, self.seg_size)
            # A one-column herd's own L2 buffers go in its column's memtile.
            # On-chip tensors keep their placement, since herds in several
            # columns may read them. (An iteration space's herds: AIR places
            # them, and their buffers.)
            for h in _ops_named(seg, "air.herd"):
                if _herd_width(h) == 1 and not self.seg_size:
                    _pin_l2([h], keep=True)
            # (a per-core tensor's buffer is the herds', _lower_per_core)
            edge_buffers = [value[id(t)] for t in onchip if not t.per_core]
            _check_edge_loops(seg, edge_buffers)
            by_buffer = {}
            for t in self.tensors:
                if id(t) in phased:
                    loop, kind, per = phased[id(t)]
                    per = [value[id(x)] for x in per]
                    by_buffer[_edge_key(value[id(t)], edge_buffers)] = (loop, kind, per)
            _lower_edges(top, seg, edge_buffers, by_buffer)
            _drop_l1_casts(top)
            PassManager.parse(
                "builtin.module(func.func(air-renumber-dma{mode=segment}))"
            ).run(top.operation)
            _fold_constant_casts(top.operation, seg)
            _index_segment_ids(top)
            # (again, now that the herds' ids are their tiles: the core's
            # arithmetic on them as air.api writes it)
            _index_loops(top)
            _order_herd_operands(top)
            if stack_size:
                for h in _ops_named(seg, "air.herd"):
                    h.attributes["stack_size"] = IntegerAttr.get(i32, stack_size)
            if self.numels is not None:
                _size_ddr_transfers(top, len(bufs), self.numels)
            return str(top)

    def _add_phase_group(self, top, g, end, value, wave, phased, loops):
        """Move the segment body of the calls `g` (one call, or the phases of
        one herd) into the superkernel's segment before `end`. Phases go into
        a phase loop, shared with other herds whose phases read the same
        on-chip inputs; `loops` holds those loops and `phased` records the
        on-chip tensors that change with the phase."""
        from air.dialects import arith
        from air.dialects.scf import ForOp, yield_
        from air.ir import (
            IndexType,
            InsertionPoint,
            IntegerAttr,
            IntegerType,
            Module,
            StringAttr,
            UnitAttr,
        )

        i64 = IntegerType.get_signless(64)
        i32 = IntegerType.get_signless(32)
        idx = IndexType.get()
        const32 = lambda v: arith.ConstantOp(i32, IntegerAttr.get(i32, v)).result
        c = g[0]
        m = Module.parse(c.air)
        # Bring over the symbols the call's cores use.
        entry = _entry(m)
        have = {str(o.attributes["sym_name"]) for o in top.body.operations}
        for o in list(m.body.operations):
            sym = str(o.attributes["sym_name"])
            if sym != str(entry.attributes["sym_name"]) and sym not in have:
                top.body.append(o)
        cseg = _ops_named(entry, "air.segment")[0]
        cblock = cseg.regions[0].blocks[0]
        at, ph = end, None
        diffs = (
            _phase_numbers(cseg, [Module.parse(x.air) for x in g[1:]])
            if len(g) > 1
            else []
        )
        # Herds whose phases read the same on-chip inputs, phase by phase,
        # share one phase loop, so that each input is filled once per trip
        # for all of them.
        key = tuple(
            tuple(
                id(b)
                for b in x.binds
                if isinstance(b, Tensor) and b.onchip and b not in x.written
            )
            for x in g
        )
        if len(g) > 1 and key in loops:
            loop, at = loops[key]
            ph = loop.induction_variable
            for i, v in enumerate(c.binds):
                if (
                    isinstance(v, Tensor)
                    and v.onchip
                    and any(x.binds[i] is not v for x in g)
                    and v in c.written
                ):
                    phased[id(v)] = (loop, "out", [x.binds[i] for x in g])
        elif len(g) > 1:
            with InsertionPoint(end):
                c0 = arith.ConstantOp(idx, IntegerAttr.get(idx, 0)).result
                cn = arith.ConstantOp(idx, IntegerAttr.get(idx, len(g))).result
                c1 = arith.ConstantOp(idx, IntegerAttr.get(idx, 1)).result
                loop = ForOp(c0, cn, c1)
            # No ping-pong across phases: a core with two phased inputs would
            # receive both phases of one input before the other.
            loop.attributes["air.disable_ping_pong"] = UnitAttr.get()
            with InsertionPoint(loop.body):
                at = yield_([])
            ph = loop.induction_variable
            loops[key] = (loop, at)
            for i, v in enumerate(c.binds):
                if (
                    isinstance(v, Tensor)
                    and v.onchip
                    and any(x.binds[i] is not v for x in g)
                ):
                    if v not in c.written:
                        raise ValueError(
                            f"herd {c.herd}: its phases read different on-chip "
                            "tensors, which is not supported"
                        )
                    phased[id(v)] = (loop, "out", [x.binds[i] for x in g])
        # Per phase, the values the launch binds to the segment's arguments:
        # a call's plain int arguments may differ by phase.
        bound = None
        if ph is not None:
            pms = [Module.parse(x.air) for x in g]  # kept alive
            bound = [
                _func_args_of(_ops_named(_entry(pm), "air.segment")[0]) for pm in pms
            ]
        with InsertionPoint(at):
            for k, (a, src) in enumerate(zip(cblock.arguments, _func_args_of(cseg))):
                if not isinstance(src, int):
                    vals = bound and [_const(b[k]) for b in bound]
                    if vals and None not in vals and len(set(vals)) > 1:
                        a.replace_all_uses_with(_phase_value(vals, ph, a.type))
                    else:
                        a.replace_all_uses_with(src.owner.clone().result)
                    continue
                b = c.binds[src]
                if isinstance(b, _Wave):
                    per = [x.binds[src] for x in g]
                    a.replace_all_uses_with(_wave_value(per, wave, ph, const32))
                else:
                    if id(b) not in value:
                        raise ValueError(
                            f"herd {c.herd}: its argument {src} is bound to {b!r}, "
                            "which the segment has no value for"
                        )
                    a.replace_all_uses_with(value[id(b)])
        for op in list(cblock.operations)[:-1]:  # all but the terminator
            op.operation.move_before(at)
            herds = _ops_named(op.operation, "air.herd")
            if op.operation.name == "air.herd":
                herds = [op.operation] + herds
            for h in herds:
                h.attributes["sym_name"] = StringAttr.get(c.herd)
                if c.at is not None:
                    h.attributes["x_loc"] = IntegerAttr.get(i64, c.at[0])
                    h.attributes["y_loc"] = IntegerAttr.get(i64, c.at[1])
        if diffs:
            with InsertionPoint.at_block_begin(loop.body):
                _apply_phase_numbers(diffs, ph)

    def _skeleton(self, bufs, edges):
        """MLIR text of the func with its wave loop, launch and segment. The
        segment holds only the on-chip tensors' L2 buffers."""
        bt = [f"memref<*x{t.dtype}>" for t in bufs]
        ns = len(self.scalars)
        fargs = ", ".join(
            [f"%a{i}: {t}" for i, t in enumerate(bt)]
            + [f"%r{i}: i32" for i in range(ns)]
        )
        types = ", ".join(bt + ["i32"] * (1 + ns))
        # The wave index is passed as an i32: an index argument would be
        # folded to its first wave's value.
        largs = ", ".join(
            [f"%b{i}=%a{i}" for i in range(len(bufs))]
            + ["%bw=%wi"]
            + [f"%br{i}=%r{i}" for i in range(ns)]
        )
        # Do not set air.preserve_shim_dma_order on the launch. It awaits
        # each feed in channel order, and a phase that needs another call's
        # output would then wait for a feed issued only after it.
        sargs = ", ".join(
            [f"%s{i}=%b{i}" for i in range(len(bufs))]
            + ["%sw=%bw"]
            + [f"%sr{i}=%br{i}" for i in range(ns)]
        )
        l2 = [
            f"memref<{getattr(t, 'dims', t.n)}x{t.dtype}, {getattr(t, 'space', 1)} : i32>"
            for t in edges
        ]
        alloc = "".join(
            f"        %e{i} = memref.alloc() : {t}\n" for i, t in enumerate(l2)
        )
        free = "".join(
            f"        memref.dealloc %e{i} : {t}\n" for i, t in enumerate(l2)
        )
        # An iteration space (air.segment): its instances are placed by AIR.
        unroll, seg_attrs = "", " attributes {x_loc = 0 : i64, y_loc = 2 : i64}"
        if self.seg_size:
            k = len(self.seg_size)
            ids = ", ".join(f"%u{i}" for i in range(k))
            szs = ", ".join(f"%v{i}=%cu{i}" for i in range(k))
            unroll = f"unroll({ids}) in ({szs}) "
            seg_attrs = ""
        # The calls' bodies go before the first dealloc.
        if not edges:
            alloc = "        %e = memref.alloc() : memref<1xi32, 1 : i32>\n"
            free = "        memref.dealloc %e : memref<1xi32, 1 : i32>\n"
        seg_consts = "".join(
            f"        %cu{i} = arith.constant {n} : index\n"
            for i, n in enumerate(self.seg_size or ())
        )
        return f"""
module {{
  func.func @{self.name}({fargs}) {{
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cw = arith.constant {self.waves} : index
    scf.for %w = %c0 to %cw step %c1 {{
      %wi = arith.index_cast %w : index to i32
      air.launch (%l0, %l1, %l2) in (%l3=%c1, %l4=%c1, %l5=%c1) args({largs}) : {types} {{
{seg_consts}        air.segment @{SEG} {unroll}args({sargs}) : {types}{seg_attrs} {{
{alloc}{free}        }}
      }}
    }}
    return
  }}
}}
"""

    def compile(
        self,
        runtime_loop_tiling_sizes=(4, 4),
        bf16_emulation=None,
        extra_args=(),
        stack_size=2048,
        feed_args=("--unroll-feed-loops", "--merge-contiguous-feeds"),
        output_format="xclbin",
    ):
        """Compile with aircc. Returns the xclbin path and the path of the
        generated TXN header; for `output_format` "elf", the full ELF's path
        and None (the ELF carries the sequences)."""
        npu = detect_npu_version()
        os.makedirs(os.path.join(self.proj, "air_project"), exist_ok=True)
        path = os.path.join(self.proj, f"{self.name}.air.mlir")
        with open(path, "w") as f:
            f.write(self.module_text(stack_size))
        cwd = os.getcwd()
        os.chdir(self.proj)
        try:
            elf = output_format == "elf"
            out = _aircc_compile(
                path,
                output_format,
                npu,
                self.proj,
                bf16_emulation=bf16_emulation,
                stack_size=stack_size,
                # Unrolled feed loops keep each wave's feeds in their own
                # descriptors; merging contiguous feeds keeps the shim task
                # queue short.
                extra_args=[
                    *(() if elf else ("--emit-txn-cpp",)),
                    *feed_args,
                    *extra_args,
                ],
                runtime_loop_tiling_sizes=runtime_loop_tiling_sizes,
            )
        finally:
            os.chdir(cwd)
        if elf:
            if out["elf_kernel_name"] != f"main:{self.name}":
                raise RuntimeError(
                    f"{self.name}: the ELF's kernel is {out['elf_kernel_name']}"
                )
            return out["elf_path"], None
        header = os.path.join(self.proj, "air_project", f"npu.{self.name}.air.txn.h")
        return out["bin_path"], header


def _defined_by(v, name):
    """Whether value `v` is the result of an op named `name` (a block
    argument is not)."""
    op = getattr(v.owner, "operation", None)
    return op is not None and op.name == name


def _size_ddr_transfers(top, nbuf, numels):
    """Give the host's transfers of a run-time size their buffer's size: each
    air.channel.put / get of the launch (outside its segment) on one of the
    first `nbuf` kernel operands (the buffers, unranked) with a size that is
    not a constant reads the buffer through a memref.cast to
    memref<numels[i] x T>. AIR bounds the iterations of such a transfer by
    the buffer it steps through, so it needs the buffer's size; the other
    transfers keep the unranked buffer."""
    from air.dialects import memref
    from air.ir import InsertionPoint, MemRefType, UnrankedMemRefType

    if len(numels) != nbuf:
        raise ValueError(f"{nbuf} buffers, {len(numels)} element counts")
    # operand segments: async deps, indices, memref, offsets, sizes, strides
    for launch in _ops_named(top.operation, "air.launch"):
        segs = list(launch.attributes["operandSegmentSizes"])
        rank = segs[1]
        args = list(launch.regions[0].blocks[0].arguments)[2 * rank :][:nbuf]

        def walk(op):
            for region in op.regions:
                for block in region:
                    for o in block.operations:
                        o = o.operation
                        if o.name == "air.segment":
                            continue
                        if o.name in ("air.channel.put", "air.channel.get"):
                            yield o
                        yield from walk(o)

        for op in list(walk(launch)):
            seg = list(op.attributes["operandSegmentSizes"])
            at = seg[0] + seg[1]  # the memref
            first = at + 1 + seg[3]  # the sizes
            sizes = list(op.operands)[first : first + seg[4]]
            if all(_defined_by(v, "arith.constant") for v in sizes):
                continue
            buf = op.operands[at]
            i = next((k for k, a in enumerate(args) if a == buf), None)
            if i is None or not isinstance(buf.type, UnrankedMemRefType):
                continue
            elt = UnrankedMemRefType(buf.type).element_type
            with InsertionPoint(op):
                cast = memref.CastOp(MemRefType.get([numels[i]], elt), buf)
            op.operands[at] = cast.result


# In the herds, after merging: a vector a core writes to a buffer and reads
# back is used without the buffer, and buffers nothing reads go; block
# arguments and views take their buffers' types (an on-chip tensor's L2
# buffer where a kernel took a DDR buffer, a core's own L1 buffer where it
# took a placeholder); and size-1 vectors, such as a 0-d buffer's (a
# reduction's scalar result), become scalars. Each step rewrites the herds
# only: folding constants elsewhere would change how aircc reads the
# segment's loops.
_HERDS = """
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%m: !transform.any_op {transform.readonly}) {
    %h = transform.structured.match ops{["air.herd"]} in %m
        : (!transform.any_op) -> !transform.any_op
    transform.memref.erase_dead_alloc_and_stores %h : (!transform.any_op) -> ()
    %typed = transform.air.override_memref_memory_space %h <{memory_space = 2 : i32}>
        : (!transform.any_op) -> !transform.any_op
    %r = transform.air.convert_size1_vector_to_scalar %typed
        : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}
"""


# MLIR's transform.memref.erase_dead_alloc_and_stores reads an op that
# declares no memory effects as one that does not read its operands, so it
# erases a buffer only result-less calls read, with the calls (twice, for a
# call that takes it twice); and it forwards a vector write to a later read
# past every op it takes for effect free, a call reached only through a pure
# op among them. So while _HERDS runs, each buffer a herd's result-less call
# takes reaches the call through an op of no registered dialect, named
# `_CALL_BUFFER`: a use with a result, which keeps the buffer, and an op of
# unknown effects right before the call, which stops the forwarding there.
_CALL_BUFFER = "npu.call_buffer"


def _hide_call_buffers(top):
    """Pass each buffer operand of the result-less calls in `top`'s herds
    through a `_CALL_BUFFER` op (`top`'s context then allows ops of
    unregistered dialects, until `_unhide_call_buffers`)."""
    from air.ir import InsertionPoint, MemRefType, Operation, UnrankedMemRefType

    top.context.allow_unregistered_dialects = True
    for h in _ops_named(top, "air.herd"):
        for c in _ops_named(h, "func.call"):
            if len(c.results):
                continue
            for i, v in enumerate(c.operands):
                if not isinstance(v.type, (MemRefType, UnrankedMemRefType)):
                    continue
                with InsertionPoint(c):
                    op = Operation.create(_CALL_BUFFER, results=[v.type], operands=[v])
                c.operands[i] = op.result


def _unhide_call_buffers(top):
    """Undo `_hide_call_buffers`: each `_CALL_BUFFER` op is replaced by its
    operand."""
    for h in _ops_named(top, "air.herd"):
        for c in _ops_named(h, _CALL_BUFFER):
            c.results[0].replace_all_uses_with(c.operands[0])
            c.erase()
    top.context.allow_unregistered_dialects = False


#: the core array AIR places herds on, per NPU: columns, first core row,
#: core rows
_ARRAY = {"npu2": (8, 2, 4)}


def _place_herds(top, seg, npu=None):
    """Place the herds of segment `seg` that `at` does not, with AIR's
    placer, on the array of `npu` (by default, this machine's)."""
    from air.passmanager import PassManager

    if all("x_loc" in h.attributes for h in _ops_named(seg, "air.herd")):
        return
    npu = npu or detect_npu_version()
    if npu not in _ARRAY:
        raise ValueError(
            f"superkernels place herds on npu2 only; give `at` for every "
            f"herd on {npu}"
        )
    cols, row, rows = _ARRAY[npu]
    PassManager.parse(
        f"builtin.module(air-place-herds{{num-rows={rows} num-cols={cols} "
        f"row-anchor={row} col-anchor=0}})"
    ).run(top.operation)


def _emit_segment(top, sg, end, value, wave, made, channels):
    """Put segment code `sg` before `end`, its arguments bound."""
    from air.dialects import arith
    from air.ir import InsertionPoint, IntegerAttr, IntegerType, Module

    decls = "".join(
        f"air.channel @{c.name} [{', '.join(map(str, c.size))}]\n" for c in channels
    )
    m = Module.parse(decls + sg.text)
    f = next(o for o in m.body.operations if o.operation.name == "func.func")
    block = f.regions[0].blocks[0]
    i32 = IntegerType.get_signless(32)
    const32 = lambda v: arith.ConstantOp(
        i32, IntegerAttr.get(i32, v)
    ).result  # noqa: E731
    with InsertionPoint(end):
        for a, b in zip(block.arguments, sg.binds):
            if isinstance(b, str):
                v = made[b]
            elif isinstance(b, bool):
                v = arith.ConstantOp(a.type, IntegerAttr.get(a.type, int(b))).result
            elif isinstance(b, int):
                v = arith.ConstantOp(a.type, IntegerAttr.get(a.type, b)).result
            elif isinstance(b, _Wave):
                v = _wave_value([b], wave, None, const32)
                if str(a.type) == "i1":
                    v = arith.cmpi(arith.CmpIPredicate.ne, v, const32(0))
                elif str(a.type) != "i32":
                    v = arith.extsi(a.type, v)
            else:
                v = value[id(b)]
            a.replace_all_uses_with(v)
    ops = list(block.operations)
    ret = ops[-1]
    for name, v in zip(sg.exports, ret.operands):
        made[name] = v
    for o in ops[:-1]:
        o.operation.move_before(end)


def _herd_height(h):
    """The row count of herd `h`, a constant operand."""
    return _const(h.operands[1])


def _bind_constants(m, args):
    """Replace the func's arguments that `args` gives as numbers by
    constants."""
    from air.dialects import arith
    from air.ir import FloatAttr, InsertionPoint, IntegerAttr, Location

    block = _entry(m).regions[0].blocks[0]
    with m.context, Location.unknown(m.context):
        ip = InsertionPoint.at_block_begin(block)
        for a, v in zip(block.arguments, args):
            if isinstance(v, float):
                attr = FloatAttr.get(a.type, v)
            elif isinstance(v, int):
                attr = IntegerAttr.get(a.type, int(v))
            else:
                continue
            c = arith.ConstantOp(a.type, attr, ip=ip)
            a.replace_all_uses_with(c.result)


def _func_args_of(seg):
    """For each block argument of segment `seg`, the index of the func
    argument the launch binds it to, or the bound value if it is not a func
    argument."""
    from air.ir import BlockArgument

    launch = seg.parent
    while launch.name != "air.launch":
        launch = launch.parent
    deps, nsizes, _ = list(launch.attributes["operandSegmentSizes"])
    out = []
    for v in seg.operands:
        # A launch's block arguments are its ids, its sizes, then one per
        # operand after its async dependencies and sizes.
        k = BlockArgument(v).arg_number - 2 * nsizes
        o = launch.operands[deps + nsizes + k]
        try:
            out.append(BlockArgument(o).arg_number)
        except ValueError:
            out.append(o)
    return out


def _segment_dmas(op):
    """The DMAs under `op` that are not inside a herd."""
    out = []
    for region in op.regions:
        for block in region:
            for o in block.operations:
                if o.operation.name == "air.dma_memcpy_nd":
                    out.append(o.operation)
                elif o.operation.name != "air.herd":
                    out += _segment_dmas(o.operation)
    return out


def _space(v):
    """The memory space of `v`'s memref type: 0 (DDR) for anything else."""
    from air.ir import IntegerAttr, MemRefType

    if not isinstance(v.type, MemRefType):
        return 0
    s = MemRefType(v.type).memory_space
    return 0 if s is None else IntegerAttr(s).value


def _pattern(static, dynamic):
    """Merge a static index list with its dynamic values: ints where static,
    Values where dynamic."""
    from air.ir import ShapedType

    dyn = iter(dynamic)
    return [next(dyn) if v == ShapedType.get_dynamic_size() else v for v in static]


def _dma_pattern(d, side):
    """Offsets, sizes and strides of one side ("src" or "dst") of DMA `d`."""
    from air.ir import DenseI64ArrayAttr

    return [
        _pattern(
            list(DenseI64ArrayAttr(d.attributes[f"static_{side}_{k}"])),
            getattr(d.opview, f"dynamic_{side}_{k}"),
        )
        for k in ("offsets", "sizes", "strides")
    ]


def _is_whole(op, side, n):
    """Whether `side` of DMA `op` covers a whole buffer of `n` elements in
    order."""
    from air.ir import DenseI64ArrayAttr

    pat = [
        list(DenseI64ArrayAttr(op.attributes[f"static_{side}_{k}"]))
        for k in ("offsets", "sizes", "strides")
    ]
    dyn = [
        len(getattr(op.opview, f"dynamic_{side}_{k}"))
        for k in ("offsets", "sizes", "strides")
    ]
    if any(dyn):
        return False
    return pat == [[], [], []] or pat == [[0], [n], [1]]


def _lower_edges(module, seg, edges, phased=None):
    """Lower the L2-to-L2 copies to and from the on-chip tensors' buffers
    (`edges`). A reader's copy of a whole edge buffer is dropped, the reader
    using the edge buffer directly. Other copies stay, for aircc's
    air-dma-to-channel.

    `phased` maps an edge buffer id to (phase loop, "out", the buffer of each
    phase): a phase loop's output, sent by packet to the buffer its phase
    writes."""
    from air.ir import MemRefType

    phased = phased or {}
    n = 0

    def inside(op, loop):
        p = op.parent
        while p is not None and p.name != "air.segment":
            if p.operation == loop.operation:
                return True
            p = p.parent
        return False

    for d in _segment_dmas(seg):
        dst, src = d.opview.dst, d.opview.src
        if _space(dst) != 1 or _space(src) != 1:
            continue
        if (
            any(src == e for e in edges)
            and dst.owner.name == "memref.alloc"
            and dst.type == src.type
            and _is_whole(d, "src", MemRefType(src.type).shape[0])
            and _is_whole(d, "dst", MemRefType(dst.type).shape[0])
        ):
            alloc = dst.owner
            for u in list(dst.uses):
                if u.owner.name == "memref.dealloc":
                    u.owner.erase()
            d.erase()
            dst.replace_all_uses_with(src)
            alloc.erase()
            continue
        pdst = phased.get(_edge_key(dst, edges))
        if pdst and pdst[1] == "out" and inside(d, pdst[0]):
            # A phase's output goes by packet to its phase's buffer.
            loop, _, per = pdst
            pattern = _dma_pattern(d, "dst")
            if not _core_packet_out(module, loop, d, per, pattern, f"out{n}"):
                raise ValueError(f"unsupported phase output: {d}")
            n += 1
            continue
        src_outer = _placing_loops(d, "src")
        if src_outer:
            # The writer's end must stay in the loop it shares with the writes
            # into its buffer, or its locks pair with the wrong writes.
            raise ValueError(
                "a copy into an on-chip tensor reads its writer's buffer at a "
                f"place that moves with a loop around cores: {d}"
            )


_RADIX = 256  # as in tl.extra.air: a channel index's digits in its address

_CASTS = (
    "arith.index_cast",
    "arith.index_castui",
    "arith.extsi",
    "arith.extui",
    "arith.trunci",
)


def _linear(v):
    """`v` as a constant plus a sum of values times constants: (constant,
    [(value, factor)]), looking through additions, products with constants
    and casts."""
    from air.ir import IntegerAttr, OpResult

    if isinstance(v, int):
        return v, []
    if isinstance(v, OpResult):
        op, name = v.owner, v.owner.name
        if name == "arith.constant":
            return IntegerAttr(op.attributes["value"]).value, []
        if name in _CASTS:
            return _linear(op.operands[0])
        if name in ("arith.addi", "arith.subi"):
            c1, t1 = _linear(op.operands[0])
            c2, t2 = _linear(op.operands[1])
            sign = 1 if name == "arith.addi" else -1
            return c1 + sign * c2, t1 + [(x, sign * k) for x, k in t2]
        if name == "arith.muli":
            c1, t1 = _linear(op.operands[0])
            c2, t2 = _linear(op.operands[1])
            if not t1:
                return c1 * c2, [(x, c1 * k) for x, k in t2]
            if not t2:
                return c1 * c2, [(x, c2 * k) for x, k in t1]
    return 0, [(v, 1)]


def _channel_indices(c, off, n):
    """The indices into channel `c` that a copy of `n` elements at offset
    `off` of its placeholder stands for: the offset's digits of radix
    _RADIX, each digit's place a multiple of `n`; and a put's dest, the
    digit above them less one, or None. Emitted before the copy."""
    from air.dialects import arith
    from air.ir import IndexType, IntegerAttr

    idx = IndexType.get()
    rank = len(c.size) + 1
    places = [n * _RADIX ** (rank - 1 - k) for k in range(rank)]
    const, terms = _linear(off)
    per = [[] for _ in range(rank)]
    for x, k in terms:
        dim = next(
            (
                d
                for d, p in enumerate(places)
                if k % p == 0 and 0 < abs(k // p) < _RADIX
            ),
            None,
        )
        if dim is None:
            raise ValueError(f"{c}: an index the address does not encode: {off}")
        per[dim].append((x, k // places[dim]))
    if const % n:
        raise ValueError(f"{c}: an offset of {const}, not a whole block of {n}")
    # A digit with a run-time term is balanced (in (-_RADIX / 2, _RADIX / 2]),
    # so that an index such as `ty - 1` keeps its negative constant; a constant
    # digit is plain, in [0, _RADIX).
    q, digits = const // n, []
    for terms_ in reversed(per):
        if terms_:
            d = (q + _RADIX // 2 - 1) % _RADIX - (_RADIX // 2 - 1)
        else:
            d = q % _RADIX
        digits.insert(0, d)
        q = (q - d) // _RADIX
    if q:
        raise ValueError(f"{c}: more indices than its rank {rank - 1}")
    out = []
    for terms_, digit in zip(per, digits):
        v = None
        for x, m in terms_:
            if x.type != idx:
                x = arith.IndexCastOp(idx, x).result
            if m != 1:
                x = arith.MulIOp(
                    x, arith.ConstantOp(idx, IntegerAttr.get(idx, m)).result
                ).result
            v = x if v is None else arith.AddIOp(v, x).result
        if v is None or digit:
            d = arith.ConstantOp(idx, IntegerAttr.get(idx, digit)).result
            v = d if v is None else arith.AddIOp(v, d).result
        out.append(v)
    dest = None
    if per[0] or digits[0]:
        one = arith.ConstantOp(idx, IntegerAttr.get(idx, 1)).result
        dest = arith.SubIOp(out[0], one).result
    return out[1:], dest


def _channel_op(name, put, mem, offsets, sizes, strides, indices, dest=None):
    """A put (`put`) or get of channel `name` on `mem`: its `sizes` elements
    at `offsets` with `strides`, at the channel's `indices`; a put's packet
    destination `dest`."""
    from air.dialects.air import ChannelGet, ChannelPut

    kw = dict(offsets=offsets, sizes=sizes, strides=strides, indices=indices)
    if put:
        return ChannelPut(name, mem, dest=dest, **kw)
    if dest is not None:
        raise ValueError(f"{name}: a get with a dest")
    return ChannelGet(name, mem, **kw)


def _lower_channels(module, seg, chans):
    """Declare each channel and turn the herds' copies to and from its
    placeholder buffer into its puts and gets; drop the placeholders."""
    from air.dialects.air import channel as channel_decl
    from air.ir import ArrayAttr, InsertionPoint, IntegerAttr, IntegerType

    i64 = IntegerType.get_signless(64)
    for c, holder in chans:
        with InsertionPoint.at_block_begin(module.body):
            decl = channel_decl(c.name, size=list(c.size), channel_type=c.channel_type)
        if c.broadcast_shape is not None:
            decl.attributes["broadcast_shape"] = ArrayAttr.get(
                [IntegerAttr.get(i64, d) for d in c.broadcast_shape]
            )
        if c.buffer_resources is not None:
            decl.attributes["buffer_resources"] = IntegerAttr.get(
                i64, c.buffer_resources
            )
        if c.tile_dma_channel is not None:
            decl.attributes["air.tile_dma_channel"] = IntegerAttr.get(
                i64, c.tile_dma_channel
            )
        for h in _ops_named(seg, "air.herd"):
            body = h.regions[0].blocks[0]
            first = len(body.arguments) - len(h.operands)
            for i, v in enumerate(h.operands):
                if v != holder:
                    continue
                for u in list(body.arguments[first + i].uses):
                    d = u.owner
                    if d.name != "air.dma_memcpy_nd":
                        raise ValueError(f"{c}: used by {d.name}")
                    put = d.opview.dst == body.arguments[first + i]
                    side, other = ("dst", "src") if put else ("src", "dst")
                    offs, sizes, strides = _dma_pattern(d, side)
                    if len(offs) != 1 or strides[0] != 1:
                        raise ValueError(f"{c}: a block that is not contiguous: {d}")
                    o, sz, st = _dma_pattern(d, other)
                    mem = getattr(d.opview, other)
                    with InsertionPoint(d):
                        ends, dest = _channel_indices(c, offs[0], sizes[0])
                        _channel_op(c.name, put, mem, o, sz, st, ends, dest)
                    d.erase()
        for h in _ops_named(seg, "air.herd"):
            ops = list(h.operands)
            if any(v == holder for v in ops):
                _drop_operands(h, [i for i, v in enumerate(ops) if v == holder])
        for u in list(holder.uses):
            if u.owner.name != "memref.dealloc":
                raise ValueError(f"{c}: its placeholder is used by {u.owner.name}")
            u.owner.erase()
        holder.owner.erase()


def _sent(buf):
    """Whether a transfer reads core buffer `buf`, or a view of it: a channel
    put of it, or a copy from it."""
    from air.ir import OpResult

    views = [buf]
    for u in buf.uses:
        if u.owner.name == "memref.reinterpret_cast":
            views.append(OpResult(u.owner.results[0]))
    for v in views:
        for u in v.uses:
            o = u.owner
            if o.name == "air.channel.put":
                return True
            if o.name == "air.dma_memcpy_nd" and o.opview.src == v:
                return True
    return False


# arith::RoundingMode, by name, in its encoding (as mlir-air's air.api herd
# rounding_mode takes it)
ROUNDING_MODES = {
    "to_nearest_even": 0,
    "downward": 1,
    "upward": 2,
    "toward_zero": 3,
    "to_nearest_away": 4,
}


def _round_bf16_results(m, mode):
    """Give every vector arith op of kernel module `m` that rounds its result
    to bf16 (truncf, addf, subf, mulf, divf) the rounding mode named `mode`,
    as mlir-air's air.api does for a herd's rounding_mode: mlir-aie then runs
    the core in that mode (one a core). A herd standing in for a C++ kernel
    passes the mode that kernel runs in."""
    from air.ir import BF16Type, IntegerAttr, IntegerType, VectorType

    i32 = IntegerType.get_signless(32)
    attr = IntegerAttr.get(i32, ROUNDING_MODES[mode])
    rounding = ("arith.truncf", "arith.addf", "arith.subf", "arith.mulf", "arith.divf")

    def walk(op):
        for region in op.regions:
            for block in region.blocks:
                for o in block.operations:
                    o = o.operation
                    if o.name in rounding and len(o.results) == 1:
                        ty = o.results[0].type
                        if isinstance(ty, VectorType) and isinstance(
                            ty.element_type, BF16Type
                        ):
                            o.attributes["roundingmode"] = attr
                    walk(o)

    walk(m.operation)


def _write_through_buffers(m):
    """In each herd of kernel module `m`, make the vector writes into the
    core's own buffers through views of them (memref.reinterpret_cast of a
    1-D buffer, unit stride) write the buffers themselves, at the view's
    offset; only unmasked writes known in bounds, which the view would not
    clip, and only into buffers the core sends. AIR orders a buffer's writes
    before the transfers that read it by the buffer they name: through a
    view, which triton-shared hoists to the top of the herd, a write is not
    seen, and the core may write a buffer its DMA is still sending (for a
    packet, its header too). A buffer no transfer reads needs no order, and
    its writes stay on their views: written through the buffer, they cost
    program memory a full core does not have."""
    from air.dialects import arith, vector
    from air.ir import (
        ArrayAttr,
        BoolAttr,
        DenseI64ArrayAttr,
        IndexType,
        InsertionPoint,
        IntegerAttr,
        Location,
        MemRefType,
        OpResult,
        ShapedType,
    )

    f = _entry(m)
    with m.context, Location.unknown():
        idx = IndexType.get()
        for h in _ops_named(f, "air.herd"):
            for rc in _ops_named(h, "memref.reinterpret_cast"):
                src = rc.operands[0]
                try:
                    if OpResult(src).owner.name != "memref.alloc":
                        continue
                except ValueError:  # a block argument: a buffer passed in
                    continue
                if not _sent(src):
                    continue
                st, rt = MemRefType(src.type), MemRefType(rc.results[0].type)
                if st.rank != 1 or rt.rank != 1:
                    continue
                if list(DenseI64ArrayAttr(rc.attributes["static_strides"])) != [1]:
                    continue
                offs = list(DenseI64ArrayAttr(rc.attributes["static_offsets"]))
                dyn = list(rc.opview.offsets)
                for u in list(rc.results[0].uses):
                    w = u.owner
                    if w.name != "vector.transfer_write" or u.operand_number != 1:
                        continue
                    # only a write that stays inside the view: a masked one,
                    # or one not known in bounds, the view would clip
                    if len(w.operands) != 3 or not all(
                        BoolAttr(b).value for b in ArrayAttr(w.attributes["in_bounds"])
                    ):
                        continue
                    with InsertionPoint(w):
                        if offs[0] == ShapedType.get_dynamic_stride_or_offset():
                            base = dyn[0]
                        else:
                            base = arith.ConstantOp(
                                idx, IntegerAttr.get(idx, offs[0])
                            ).result
                        at = arith.AddIOp(base, w.operands[2]).result
                        vector.TransferWriteOp(
                            None,
                            w.operands[0],
                            src,
                            [at],
                            w.attributes["permutation_map"],
                            w.attributes["in_bounds"],
                        )
                    w.erase()


# The `link_with` of the functions standing for a kernel's transfers, which
# AIR copies onto the herd that calls them; `_lower_transfers` drops it.
TRANSFER_LINK = "air.transfer"
# the largest size a BD dimension holds (its wrap field)
BD_WRAP = 1023


def _mark_transfers(ttshared, transfers):
    """Kernel module `ttshared` with the functions standing for its
    transfers given the `link_with` AIR asks of a function a herd calls
    (triton-shared drops the one they had)."""
    from air.ir import Context, Location, Module, StringAttr

    if not transfers:
        return ttshared
    with Context() as ctx, Location.unknown():
        ctx.allow_unregistered_dialects = True
        m = Module.parse(ttshared)
        for o in m.body.operations:
            if (
                o.operation.name == "func.func"
                and StringAttr(o.attributes["sym_name"]).value in transfers
            ):
                o.attributes["link_with"] = StringAttr.get(TRANSFER_LINK)
        return str(m)


def _lower_transfers(m, transfers, args=()):
    """The calls standing for a kernel's transfers on buffers it is passed
    (`transfers`, by callee, from `superkernel_jit._transfers_as_scalars`)
    as AIR channel ops in its herd, on the herd's operand for the buffer:
    a DMA the core starts."""
    from air.dialects import arith, memref
    from air.ir import (
        FlatSymbolRefAttr,
        IndexType,
        InsertionPoint,
        Location,
        MemRefType,
        ShapedType,
        StringAttr,
        UnrankedMemRefType,
    )

    if not transfers:
        return
    f = _entry(m)
    fargs = f.regions[0].blocks[0].arguments
    with m.context, Location.unknown():
        idx = IndexType.get()

        def calls(h):
            return [
                o
                for o in _ops_named(h, "func.call")
                if FlatSymbolRefAttr(o.attributes["callee"]).value in transfers
            ]

        for h in _ops_named(f, "air.herd"):
            if not calls(h):
                continue
            bufs = {
                transfers[FlatSymbolRefAttr(o.attributes["callee"]).value]["arg"]
                for o in calls(h)
            }
            arg_of = {}
            ddr = [a for a in sorted(bufs) if not _is_local(args, a)]
            # passing a buffer down can rebuild the herd, leaving the block
            # arguments got before it on the old one: all are passed down
            # first, then each found on the last herd (a buffer already
            # passed down rebuilds nothing)
            for a in ddr:
                h, _ = _pass_down(h, fargs[a])
            for a in ddr:
                h, arg_of[a] = _pass_down(h, fargs[a])
            for a in sorted(bufs):
                if _is_local(args, a):
                    # a buffer of the core's own: the herd's allocation of it
                    arg_of[a] = next(
                        o.results[0]
                        for o in _ops_named(h, "memref.alloc")
                        if "air.local" in o.attributes
                        and StringAttr(o.attributes["air.local"]).value
                        == args[a].symbol
                    )
            # AIR splits a transfer whose offset the core computes only on a
            # ranked buffer
            body = h.regions[0].blocks[0]
            with InsertionPoint.at_block_begin(body):
                for a, v in list(arg_of.items()):
                    try:
                        t = UnrankedMemRefType(v.type).element_type
                    except ValueError:  # already ranked: a core's own buffer
                        continue
                    ranked = MemRefType.get([ShapedType.get_dynamic_size()], t)
                    arg_of[a] = memref.CastOp(ranked, v).result
            for o in calls(h):
                t = transfers[FlatSymbolRefAttr(o.attributes["callee"]).value]
                n, k = len(t["sizes"]), t["indices"]
                vals = list(o.operands)
                with InsertionPoint(o):
                    cast = lambda v: arith.IndexCastOp(idx, v).result  # noqa: E731
                    offsets = [cast(v) for v in vals[:n]]
                    sizes, strides = list(t["sizes"]), list(t["strides"])
                    buf = arg_of[t["arg"]]
                    if not _is_local(args, t["arg"]):
                        # AIR tiles a wrap too long for a BD only on a buffer
                        # of static size (it takes a dynamic one's volume
                        # for 0): a DDR buffer's is not known here
                        bits = int(
                            re.sub(r"\D", "", str(MemRefType(buf.type).element_type))
                        )
                        zero = arith.ConstantOp(idx, 0).result
                        offsets, sizes, strides = _bd_wraps(
                            offsets, sizes, strides, zero, max(1, 32 // bits)
                        )
                    dest = cast(vals[n + k]) if t["dest"] else None
                    ends = [cast(v) for v in vals[n : n + k]]
                    _channel_op(
                        t["channel"], t["put"], buf, offsets, sizes, strides, ends, dest
                    )
                o.erase()
            link = h.attributes["link_with"] if "link_with" in h.attributes else None
            if link is not None and StringAttr(link).value == TRANSFER_LINK:
                del h.attributes["link_with"]
            _drop_unused_operands(h)
    for o in list(m.body.operations):
        if (
            o.operation.name == "func.func"
            and o.attributes["sym_name"].value in transfers
        ):
            o.operation.erase()


def _bare_token_calls(m, ops):
    """The calls standing for a kernel's ops on counting tokens (`ops`, by
    callee) without the grid's ints triton-shared appends to them, which
    would otherwise keep those alive as the herd's operands."""
    from air.dialects import func
    from air.ir import FlatSymbolRefAttr, InsertionPoint, Location, Operation

    if not ops:
        return
    with m.context, Location.unknown():
        for h in _ops_named(_entry(m), "air.herd"):
            for o in _ops_named(h, "func.call"):
                callee = FlatSymbolRefAttr(o.attributes["callee"]).value
                if callee not in ops or not len(o.operands):
                    continue
                with InsertionPoint(o):
                    Operation.create(
                        "func.call",
                        operands=[],
                        attributes={"callee": FlatSymbolRefAttr.get(callee)},
                    )
                o.erase()
            _drop_unused_operands(h)
        # each function a declaration again, taking nothing
        for f in list(m.body.operations):
            if (
                f.operation.name != "func.func"
                or f.attributes["sym_name"].value not in ops
            ):
                continue
            with InsertionPoint(f):
                d = func.FuncOp(
                    f.attributes["sym_name"].value, ([], []), visibility="private"
                )
            if "link_with" in f.attributes:
                d.attributes["link_with"] = f.attributes["link_with"]
            f.erase()


def _lower_tokens(top, seg, tokens, ops, value):
    """The counting tokens (`tokens`, by name: the L1 tensor and the initial
    count) as `air.token.alloc`s on their buffers in segment `seg`, and the
    calls standing for the kernels' ops on them (`ops`, by callee, from
    `superkernel_jit._token_ops`) as `air.token.acquire` / `release` in their
    herds, on the herd's operand for the token."""
    from air.dialects.air import TokenAcquireOp, TokenAllocOp, TokenReleaseOp
    from air.ir import FlatSymbolRefAttr, InsertionPoint, StringAttr, Type

    if not tokens:
        return
    tok_ty = Type.parse("!air.token")
    made = {}
    for name, (t, init) in tokens.items():
        buf = value[id(t)]
        with InsertionPoint(buf.owner):
            op = TokenAllocOp(tok_ty, buf, init=init or None)
        # after the buffer's allocation
        op.operation.move_after(buf.owner)
        made[name] = op.result

    def calls(h):
        return [
            o
            for o in _ops_named(h, "func.call")
            if FlatSymbolRefAttr(o.attributes["callee"]).value in ops
        ]

    for h in _ops_named(seg, "air.herd"):
        if not calls(h):
            continue
        names = sorted(
            {
                ops[FlatSymbolRefAttr(o.attributes["callee"]).value]["token"]
                for o in calls(h)
            }
        )
        h, args = _with_operands(h, range(len(h.operands)), [made[n] for n in names])
        arg = dict(zip(names, args))
        for o in calls(h):
            t = ops[FlatSymbolRefAttr(o.attributes["callee"]).value]
            op = TokenAcquireOp if t["acquire"] else TokenReleaseOp
            with InsertionPoint(o):
                op(
                    None,
                    [],
                    arg[t["token"]],
                    amount=None if t["amount"] == 1 else t["amount"],
                )
            o.erase()
        link = h.attributes["link_with"] if "link_with" in h.attributes else None
        if link is not None and StringAttr(link).value == TRANSFER_LINK:
            del h.attributes["link_with"]
    for o in list(top.body.operations):
        if o.operation.name == "func.func" and o.attributes["sym_name"].value in ops:
            o.operation.erase()


def _bd_wraps(offsets, sizes, strides, zero, align, limit=BD_WRAP):
    """offsets, sizes, strides with each size over `limit` split, as aircc
    tiles a wrap a BD cannot hold: into the largest factor of it up to
    `limit` (a multiple of `align` elements for the contiguous dimension)
    and the rest, the rest split again while it is over `limit`; the new
    outer dimensions' offset `zero`. A size with no such factor is left
    whole, for aircc to report."""

    def split(n, st, step):
        # (size, stride) pieces of a dimension of n at stride st, outermost
        # first
        if n <= limit:
            return [(n, st)]
        # (a factor of 1 is no split)
        inner = next(
            (f for f in range(limit - limit % step, 1, -step) if n % f == 0), 0
        )
        if not inner:
            return [(n, st)]
        return split(n // inner, st * inner, 1) + [(inner, st)]

    out = ([], [], [])
    for o, n, st in zip(offsets, sizes, strides):
        pieces = split(n, st, align if st == 1 else 1)
        for k, (size, stride) in enumerate(pieces):
            for lst, v in zip(out, (o if k == len(pieces) - 1 else zero, size, stride)):
                lst.append(v)
    return out


def _is_local(args, a):
    """Whether the kernel's argument `a` is a buffer of the core's own."""
    return a < len(args) and isinstance(args[a], _Local)


def _region_ops(h):
    """The herd `h` and the segment and launch around it, outermost first."""
    chain, p = [], h
    while p.name != "func.func":
        if p.name in ("air.herd", "air.segment", "air.launch"):
            chain.insert(0, p)
        p = p.parent
    return chain


def _with_operands(op, keep, extra=(), shape=None, ordered=False):
    """Rebuild `op`, a herd, segment or launch, with its operands after its
    sizes at positions `keep` (those dropped have unused block arguments)
    and then `extra`; a herd as `shape` (columns, rows) if given. With
    `ordered`, the kept operands go in the order `keep` lists them. Returns
    the new op and its block arguments for `extra`."""
    from air.dialects import arith
    from air.ir import (
        DenseI32ArrayAttr,
        IndexType,
        InsertionPoint,
        IntegerAttr,
        Operation,
    )

    seg = list(DenseI32ArrayAttr(op.attributes["operandSegmentSizes"]))
    if seg[0]:
        raise ValueError(f"an async {op.name} at this stage")
    operands = list(op.operands)
    nsizes = seg[1]
    if ordered:
        keep = [i for i in keep if nsizes <= i < len(operands)]
    else:
        keep = [i for i in range(nsizes, len(operands)) if i in keep]
    sizes = operands[:nsizes]
    with InsertionPoint(op):
        if shape is not None:
            idx = IndexType.get()
            sizes = [
                arith.ConstantOp(idx, IntegerAttr.get(idx, n)).result for n in shape
            ]
    new_operands = sizes + [operands[i] for i in keep] + list(extra)
    seg[2] = len(new_operands) - nsizes
    attrs = {a: op.attributes[a] for a in _attr_names(op)}
    attrs["operandSegmentSizes"] = DenseI32ArrayAttr.get(seg)
    with InsertionPoint(op):
        new = Operation.create(
            op.name,
            results=[r.type for r in op.results],
            operands=new_operands,
            attributes=attrs,
            regions=1,
        )
    for a, b in zip(op.results, new.results):
        a.replace_all_uses_with(b)
    old = op.regions[0].blocks[0]
    first = len(old.arguments) - len(operands)
    kept = list(old.arguments[: first + nsizes]) + [
        old.arguments[first + i] for i in keep
    ]
    block = new.regions[0].blocks.append(
        *([a.type for a in kept] + [v.type for v in extra])
    )
    for a, b in zip(kept, block.arguments):
        a.replace_all_uses_with(b)
    for o in list(old.operations):
        o.operation.detach_from_parent()
        block.append(o.operation)
    op.erase()
    added = list(block.arguments)[len(kept) :]
    return new, added


def _drop_operands(op, drop, shape=None):
    """`op` (a herd, segment or launch) rebuilt without its operands at
    positions `drop`, whose block arguments must be unused (`_with_operands`)."""
    return _with_operands(
        op, [i for i in range(len(op.operands)) if i not in drop], shape=shape
    )[0]


def _pass_down(h, v):
    """Herd `h` with the value `v` of the func around it among its operands,
    passed down through the launch and segment around it as theirs. Returns
    the herd, which may be a new op, and its block argument for `v`."""
    chain = _region_ops(h)
    for i, op in enumerate(chain):
        body = op.regions[0].blocks[0]
        first = len(body.arguments) - len(op.operands)
        k = next((j for j, x in enumerate(op.operands) if x == v), None)
        if k is None:
            # the ops nested in it are moved, so the rest of the chain holds
            op, (v,) = _with_operands(op, range(len(op.operands)), [v])
            chain[i] = op
        else:
            v = body.arguments[first + k]
    return chain[-1], v


def _drop_unused_operands(h):
    """Drop the operands of herd `h`, and then of the segment and launch
    around it, whose block arguments nothing uses."""
    from air.ir import DenseI32ArrayAttr

    for op in reversed(_region_ops(h)):
        nsizes = list(DenseI32ArrayAttr(op.attributes["operandSegmentSizes"]))[1]
        body = op.regions[0].blocks[0]
        # arithmetic in its body that only computed the dropped operands
        dead = True
        while dead:
            dead = [
                o
                for o in body.operations
                if o.operation.name.startswith("arith.")
                and len(o.operation.results)
                and not any(list(r.uses) for r in o.operation.results)
            ]
            for o in dead:
                o.operation.erase()
        first = len(body.arguments) - len(op.operands)
        keep = [
            i
            for i in range(nsizes, len(op.operands))
            if list(body.arguments[first + i].uses)
        ]
        if len(keep) < len(op.operands) - nsizes:
            _with_operands(op, keep)


def _lower_locals(seg, owns):
    """Give each herd that takes a kernel's own L1 buffer (placeholders
    `owns`) a buffer of its own, in its body."""
    from air.dialects import memref
    from air.ir import InsertionPoint, IntegerAttr, IntegerType, MemRefType, Type

    i32 = IntegerType.get_signless(32)
    for b, holder in owns:
        t = MemRefType.get(
            [b.n], Type.parse(b.dtype), memory_space=IntegerAttr.get(i32, 2)
        )
        for h in _ops_named(seg, "air.herd"):
            ops = list(h.operands)
            drop = [i for i, v in enumerate(ops) if v == holder]
            if not drop:
                continue
            body = h.regions[0].blocks[0]
            first = len(body.arguments) - len(ops)
            for i in drop:
                with InsertionPoint.at_block_begin(body):
                    mine = memref.AllocOp(t, [], [])
                body.arguments[first + i].replace_all_uses_with(mine.result)
            _drop_operands(h, drop)
        for u in list(holder.uses):
            u.owner.erase()
        holder.owner.erase()


def _per_core_symbol(t):
    """The air.local tag of per-core tensor `t`'s buffer in its kernels."""
    return f"air.percore.{t.name}"


def _lower_per_core(top, seg, tensors):
    """Per-core tensors `tensors` ((Tensor, its segment buffer)), as air.api
    allocates a per_core buffer: one segment buffer, [columns][rows] of the
    herds taking it before the tensor's shape, passed to each herd, whose
    cores take their own slab (a subview at their tile) where their kernel
    had its own buffer. A function of an object file passed the slab takes
    it as a view at a run-time offset (its declaration retyped)."""
    from air.dialects import memref
    from air.ir import Attribute, DenseI64ArrayAttr, InsertionPoint, IntegerAttr
    from air.ir import IntegerType, MemRefType, ShapedType, StringAttr, Type

    i32 = IntegerType.get_signless(32)
    dyn = ShapedType.get_dynamic_stride_or_offset()
    for t, holder in tensors:
        tag = _per_core_symbol(t)
        herds = []
        for h in _ops_named(seg, "air.herd"):
            mine = [
                o
                for o in _walk_ops(h)
                if o.name == "memref.alloc"
                and "air.local" in o.attributes
                and StringAttr(o.attributes["air.local"]).value == tag
            ]
            if mine:
                herds.append((h, mine))
        if not herds:
            continue
        shapes = {(_herd_width(h), _herd_height(h)) for h, _ in herds}
        if len(shapes) > 1:
            raise ValueError(
                f"{t}: per-core, taken by herds of shapes {sorted(shapes)}"
            )
        cx, cy = shapes.pop()
        full = MemRefType.get(
            [cx, cy, *t.shape],
            Type.parse(t.dtype),
            memory_space=IntegerAttr.get(i32, 2),
        )
        with InsertionPoint(holder.owner):
            buf = memref.AllocOp(full, [], [])
        holder.replace_all_uses_with(buf.result)
        holder.owner.erase()
        n = len(t.shape)
        slab = MemRefType.get(
            list(t.shape),
            Type.parse(t.dtype),
            Attribute.parse(
                f"strided<[{', '.join(['1'] if n == 1 else [str(x) for x in _strides(t.shape)])}], offset: ?>"
            ),
            IntegerAttr.get(i32, 2),
        )
        for h, mine in herds:
            new, (arg,) = _with_operands(
                h, range(len(list(h.operands))), extra=[buf.result]
            )
            body = new.regions[0].blocks[0]
            tx, ty = body.arguments[0], body.arguments[1]
            with InsertionPoint.at_block_begin(body):
                view = memref.SubViewOp(
                    slab,
                    arg,
                    [tx, ty],
                    [],
                    [],
                    DenseI64ArrayAttr.get([dyn, dyn] + [0] * n),
                    DenseI64ArrayAttr.get([1, 1] + list(t.shape)),
                    DenseI64ArrayAttr.get([1] * (n + 2)),
                )
            for a in mine:
                for u in list(a.results[0].uses):
                    if u.owner.name == "memref.dealloc":
                        u.owner.erase()
                a.results[0].replace_all_uses_with(view.result)
                a.erase()
    _retype_extern_views(top)


def _strides(shape):
    """Row-major strides of `shape`."""
    out, s = [], 1
    for d in reversed(shape):
        out.append(s)
        s *= d
    return list(reversed(out))


def _retype_extern_views(top):
    """Each declaration of an object file's function (link_with) whose calls
    pass a view (a strided memref) where it takes a plain buffer: the
    parameter as the view's type, and calls passing a plain buffer there
    cast it to it, as air.api declares such a function."""
    from air.dialects import memref
    from air.ir import FunctionType, InsertionPoint, MemRefType, StringAttr, TypeAttr

    decls = {}
    for f in top.body.operations:
        if (
            f.operation.name == "func.func"
            and "link_with" in f.attributes
            and not len(f.regions[0].blocks)
        ):
            decls[StringAttr(f.attributes["sym_name"]).value] = f
    calls = [o for o in _walk_ops(top.operation) if o.name == "func.call"]
    for name, f in decls.items():
        ft = FunctionType(TypeAttr(f.attributes["function_type"]).value)
        ins = list(ft.inputs)
        mine = [
            c
            for c in calls
            if str(c.attributes["callee"]).lstrip("@").strip('"') == name
        ]
        changed = False
        for c in mine:
            for i, v in enumerate(c.operands):
                if (
                    v.type != ins[i]
                    and isinstance(v.type, MemRefType)
                    and "strided" in str(v.type)
                ):
                    ins[i] = v.type
                    changed = True
        if not changed:
            continue
        f.attributes["function_type"] = TypeAttr.get(
            FunctionType.get(ins, list(ft.results))
        )
        for c in mine:
            for i, v in enumerate(list(c.operands)):
                if v.type != ins[i]:
                    with InsertionPoint(c):
                        c.operands[i] = memref.CastOp(ins[i], v).result


def _mark_helpers(ttshared, skip=()):
    """Kernel module `ttshared` with the functions its kernel calls out of line
    (noinline Triton functions, kept by superkernel_jit) marked
    `air.core_helper`: core code on the core's own buffers, which the
    schedule vectorizes as the herd's body (and gives no DMAs). Their memref
    parameters, and the views of them, are L1's (memory space 2), as the
    buffers the kernel passes them (cast to it at each call)."""
    from air.dialects import memref
    from air.ir import Attribute, Context, FunctionType, InsertionPoint, Location
    from air.ir import MemRefType, Module, StringAttr, TypeAttr, UnitAttr
    from air.ir import UnrankedMemRefType

    with Context() as ctx, Location.unknown():
        ctx.allow_unregistered_dialects = True
        m = Module.parse(ttshared)
        funcs = [o for o in m.body.operations if o.operation.name == "func.func"]
        defined = [f for f in funcs if len(f.regions[0].blocks)]
        # (the air.* functions stand for transfers, channel ops, ...)
        helpers = {
            StringAttr(f.attributes["sym_name"]).value: f
            for f in defined[1:]
            if not StringAttr(f.attributes["sym_name"]).value.startswith("air.")
            and StringAttr(f.attributes["sym_name"]).value not in skip
        }
        if not helpers:
            return ttshared
        l1 = Attribute.parse("2 : i32")

        def in_l1(t):
            if isinstance(t, UnrankedMemRefType):
                return UnrankedMemRefType.get(UnrankedMemRefType(t).element_type, l1)
            if isinstance(t, MemRefType):
                mt = MemRefType(t)
                return MemRefType.get(mt.shape, mt.element_type, mt.layout, l1)
            return t

        def retype_views(v):
            for u in list(v.uses):
                op = u.owner
                if op.name in (
                    "memref.reinterpret_cast",
                    "memref.cast",
                    "memref.subview",
                    "memref.view",
                ):
                    for r in op.results:
                        if not str(r.type).endswith("2 : i32>"):
                            r.set_type(in_l1(r.type))
                            retype_views(r)

        for f in helpers.values():
            f.attributes["air.core_helper"] = UnitAttr.get()
            block = f.regions[0].blocks[0]
            for a in block.arguments:
                if isinstance(a.type, UnrankedMemRefType):
                    a.set_type(in_l1(a.type))
                    retype_views(a)
            ft = FunctionType(TypeAttr(f.attributes["function_type"]).value)
            f.attributes["function_type"] = TypeAttr.get(
                FunctionType.get([a.type for a in block.arguments], list(ft.results))
            )
        for f in defined:
            for op in _walk_ops(f):
                if op.name != "func.call":
                    continue
                callee = str(op.attributes["callee"]).lstrip("@").strip('"')
                if callee not in helpers:
                    continue
                for i, v in enumerate(list(op.operands)):
                    if isinstance(v.type, UnrankedMemRefType) and not str(
                        v.type
                    ).endswith("2 : i32>"):
                        with InsertionPoint(op):
                            c = memref.MemorySpaceCastOp(in_l1(v.type), v)
                        op.operands[i] = c.result
        return str(m)


def _extern_decls(ttir):
    """The functions of kernel TTIR `ttir` that `tl.extra.air.call` calls
    (language/air/extern.py; superkernel_jit._leaf_module gives each a stub
    body): symbol -> (object path, elements per buffer parameter,
    no_lock_acquires, spread_operands_across_banks, parameter count, the
    name the object defines it by)."""
    out = {}
    for line in ttir.splitlines():
        if "tt.func" not in line or "air.extern_link" not in line:
            continue
        sym = re.search(r'tt\.func \w+ @"?([\w.$-]+)"?', line)
        head = line.split(" attributes ", 1)[0]
        attrs = line.split(" attributes ", 1)[1] if " attributes " in line else ""
        link = re.search(r'air\.extern_link = "([^"]*)"', attrs)
        elems = re.search(r'air\.extern_elements = "([^"]*)"', attrs)
        real = re.search(r'air\.extern_name = "([^"]*)"', attrs)
        flag = lambda k: bool(re.search(rf"{re.escape(k)} = true", attrs))  # noqa: E731
        out[sym[1]] = (
            link[1],
            (
                [tuple(int(d) for d in x.split("x")) for x in elems[1].split(",") if x]
                if elems
                else []
            ),
            flag("air.extern_no_lock_acquires"),
            flag("air.extern_spread_operands_across_banks"),
            len(re.findall(r"%\w+\s*:", head)),
            real[1] if real else sym[1],
        )
    return out


def _view_of(v):
    """The core's L1 buffer behind call operand `v` (through casts and one
    reinterpret_cast), and the view's offset in elements: an int or an
    index value; (None, None) if `v` is not such a view."""
    from air.ir import DenseI64ArrayAttr, MemRefType, OpResult, ShapedType

    off = 0
    while True:
        if isinstance(v.type, MemRefType) and str(v.type).endswith("2 : i32>"):
            # a whole buffer of the core's (its allocation, or an argument)
            try:
                op = OpResult(v).owner
            except ValueError:
                return v, off
            views = (
                "memref.reinterpret_cast",
                "memref.cast",
                "memref.memory_space_cast",
            )
            if op.name not in views:
                return v, off
        try:
            op = OpResult(v).owner
        except ValueError:
            return None, None
        if op.name in ("memref.cast", "memref.memory_space_cast"):
            v = op.operands[0]
            continue
        if op.name == "memref.reinterpret_cast":
            st = DenseI64ArrayAttr(op.attributes["static_offsets"])[0]
            if st == ShapedType.get_dynamic_stride_or_offset():
                # the dynamic offset: the op's first operand after the source
                if off != 0:
                    return None, None
                off = op.operands[1]
            elif st != 0:
                if not isinstance(off, int):
                    return None, None
                off += st
            v = op.operands[0]
            continue
        return None, None


def _lower_externs(m, externs):
    """In AIR module `m`, the declarations of `externs` (`_extern_decls`) as
    mlir-air's air.api declares a function of an object file: buffer
    parameters memref<elements x T, 2 : i32> (with a dynamic offset where a
    call passes a view at an offset), link_with, aie.no_lock_acquires,
    air.spread_operands_across_banks, llvm.emit_c_interface; each call
    passes the core's buffer itself, or that view of it."""
    from air.dialects import arith, func, memref
    from air.ir import Attribute, DenseI64ArrayAttr, FlatSymbolRefAttr
    from air.ir import FunctionType, IndexType, InsertionPoint, Location, MemRefType
    from air.ir import ShapedType, StringAttr, TypeAttr, UnitAttr
    from air.ir import UnrankedMemRefType

    if not externs:
        return
    with m.context, Location.unknown():
        decls = {}
        for f in m.body.operations:
            if f.operation.name != "func.func":
                continue
            name = StringAttr(f.attributes["sym_name"]).value
            if name in externs:
                decls[name] = f
        missing = set(externs) - set(decls)
        calls = {}
        for op in _walk_ops(m.operation):
            if op.name == "func.call":
                callee = str(op.attributes["callee"]).lstrip("@").strip('"')
                if callee in externs:
                    calls.setdefault(callee, []).append(op)
        if missing & set(calls):
            raise ValueError(
                f"extern {sorted(missing & set(calls))}: not declared in AIR"
            )
        dyn = ShapedType.get_dynamic_stride_or_offset()
        l1 = Attribute.parse("2 : i32")
        idx = IndexType.get()
        for name, f in list(decls.items()):
            link, elems, no_locks, spread, nparams, real = externs[name]
            ft = FunctionType(TypeAttr(f.attributes["function_type"]).value)
            # (triton-shared appends the grid's ints to a function's
            # parameters, and its calls pass them: dropped)
            ins = list(ft.inputs)[:nparams]
            # each call of the object's name, on the function's own arguments
            new_calls = []
            for c in calls.get(name, []):
                with InsertionPoint(c):
                    new = func.CallOp(
                        [], FlatSymbolRefAttr.get(real), list(c.operands)[:nparams]
                    )
                new_calls.append(new.operation)
                for r in c.results:
                    if list(r.uses):
                        raise ValueError(f"extern {real}: its stub's result is used")
                c.erase()
            calls[name] = new_calls
            # a declaration, as air.api's (the stub body goes)
            with InsertionPoint(f):
                d = func.FuncOp(real, FunctionType.get(ins, []), visibility="private")
            f.erase()
            f = decls[name] = d
            # drop the grid ints the stub calls passed, once per herd: dropping
            # them rebuilds the herd, so a herd with two calls is handled once
            herds = []
            for c in new_calls:
                hh = _herd_of(c)
                if hh is not None and not any(
                    hh.operation == x.operation for x in herds
                ):
                    herds.append(hh)
            for h in herds:
                _drop_unused_operands(h)
            bufs = [
                i
                for i, t in enumerate(ins)
                if isinstance(t, (UnrankedMemRefType, MemRefType))
            ]
            if len(bufs) != len(elems):
                raise ValueError(
                    f"extern {name}: {len(bufs)} buffer parameters in AIR, {len(elems)} declared"
                )
            views = {i: [] for i in bufs}
            for c in calls.get(name, []):
                for i in bufs:
                    r, off = _view_of(c.operands[i])
                    if r is None:
                        raise ValueError(
                            f"extern {name}: argument {i} is not a buffer of the core's own"
                        )
                    views[i].append((c, r, off))
            want = {}
            for i, n in zip(bufs, elems):
                t = ins[i]
                elt = (
                    UnrankedMemRefType(t)
                    if isinstance(t, UnrankedMemRefType)
                    else MemRefType(t)
                ).element_type
                offset = any(
                    not (isinstance(o, int) and o == 0) for _, _, o in views[i]
                )
                st = ", ".join(map(str, _strides(n)))
                layout = (
                    Attribute.parse(f"strided<[{st}], offset: ?>") if offset else None
                )
                want[i] = MemRefType.get(list(n), elt, layout, l1)
                ins[i] = want[i]
            f.attributes["function_type"] = TypeAttr.get(FunctionType.get(ins, []))
            f.attributes["link_with"] = StringAttr.get(link)
            if no_locks:
                f.attributes["aie.no_lock_acquires"] = UnitAttr.get()
            if spread:
                f.attributes["air.spread_operands_across_banks"] = UnitAttr.get()
            f.attributes["llvm.emit_c_interface"] = UnitAttr.get()
            for i in bufs:
                for c, r, off in views[i]:
                    old = c.operands[i]
                    if old.type == want[i] and off == 0 and old == r:
                        continue
                    with InsertionPoint(c):
                        if str(want[i]).find("offset: ?") >= 0:
                            o = off
                            if isinstance(o, int):
                                o = arith.ConstantOp(idx, o).result
                            elif not isinstance(o.type, IndexType):
                                o = arith.IndexCastOp(idx, o).result
                            v = memref.ReinterpretCastOp(
                                want[i],
                                r,
                                [o],
                                [],
                                [],
                                DenseI64ArrayAttr.get([dyn]),
                                DenseI64ArrayAttr.get(list(want[i].shape)),
                                DenseI64ArrayAttr.get(_strides(want[i].shape)),
                            ).result
                        elif r.type == want[i]:
                            v = r
                        else:
                            v = memref.ReinterpretCastOp(
                                want[i],
                                r,
                                [],
                                [],
                                [],
                                DenseI64ArrayAttr.get([0]),
                                DenseI64ArrayAttr.get(list(want[i].shape)),
                                DenseI64ArrayAttr.get(_strides(want[i].shape)),
                            ).result
                    c.operands[i] = v
                    _erase_dead_casts(old)


def _index_loops(m):
    """In AIR module `m`, the herds' loops over i32 (as triton-shared writes
    a kernel's scalar loops) as mlir-air's air.api writes a core's loops: an
    index loop, its bounds affine.apply of the run-time ints they are
    computed from (sums, differences, products by a constant, floor
    divisions by a positive constant: a trip count is not negative), and a
    comparison of the loop's index with a constant done on the index. The
    loop's i32 index stays for its other uses, cast from the index."""
    from air.dialects import arith, scf
    from air.ir import AffineConstantExpr, AffineFloorDivExpr, AffineMap, AffineMapAttr
    from air.ir import AffineSymbolExpr, IndexType, InsertionPoint
    from air.ir import IntegerAttr, IntegerType, Location, OpResult, Operation

    idx = IndexType.get(m.context)

    def const_of(v):
        try:
            op = OpResult(v).owner
        except ValueError:
            return None
        if op.name == "arith.constant":
            try:
                return IntegerAttr(op.attributes["value"]).value
            except ValueError:
                return None
        if op.name in ("arith.index_cast", "arith.extsi", "arith.trunci"):
            return const_of(op.operands[0])
        return None

    def to_index(v, ivs, cache):
        """`v` (an int) as an index value built before the current
        insertion point."""
        if v in cache:
            return cache[v]
        r = None
        c = const_of(v)
        if v in ivs:
            r = ivs[v]
        elif c is not None:
            r = arith.ConstantOp(idx, IntegerAttr.get(idx, c)).result
        elif isinstance(v.type, IndexType):
            r = v
        else:
            try:
                op = OpResult(v).owner
            except ValueError:
                op = None
            if op is not None and op.name in (
                "arith.index_cast",
                "arith.extsi",
                "arith.trunci",
            ):
                r = to_index(op.operands[0], ivs, cache)
            elif op is not None and op.name in (
                "arith.addi",
                "arith.subi",
                "arith.muli",
                "arith.divsi",
            ):
                a, b = op.operands
                ca, cb = const_of(a), const_of(b)
                ok = not (op.name == "arith.muli" and ca is None and cb is None)
                ok &= not (op.name == "arith.divsi" and (cb is None or cb <= 0))
                if ok:
                    syms = []

                    def term(x, cx):
                        if cx is not None:
                            return AffineConstantExpr.get(cx)
                        syms.append(to_index(x, ivs, cache))
                        return AffineSymbolExpr.get(len(syms) - 1)

                    ea, eb = term(a, ca), term(b, cb)
                    e = {
                        "arith.addi": lambda: ea + eb,
                        "arith.subi": lambda: ea + eb * -1,
                        "arith.muli": lambda: ea * eb,
                        "arith.divsi": lambda: AffineFloorDivExpr.get(ea, eb),
                    }[op.name]()
                    if syms:
                        amap = AffineMap.get(0, len(syms), [e])
                        r = Operation.create(
                            "affine.apply",
                            results=[idx],
                            operands=syms,
                            attributes={"map": AffineMapAttr.get(amap)},
                        ).result
            if r is None:
                r = arith.IndexCastOp(idx, v).result
        cache[v] = r
        return r

    with m.context, Location.unknown():
        for h in _ops_named(m.operation, "air.herd"):
            ivs, casts = {}, []
            for loop in [o for o in _walk_ops(h) if o.name == "scf.for"]:
                lb, ub, st = loop.operands[:3]
                if not isinstance(lb.type, IntegerType) or len(loop.results):
                    continue
                with InsertionPoint(loop):
                    cache = {}
                    nb = [to_index(v, ivs, cache) for v in (lb, ub, st)]
                    new = scf.ForOp(*nb)
                old_body = loop.regions[0].blocks[0]
                body = new.body
                iv32 = old_body.arguments[0]
                ivs[iv32] = new.induction_variable
                with InsertionPoint(body):
                    cast = arith.IndexCastOp(iv32.type, new.induction_variable)
                casts.append(cast)
                # the body (its yield last) after the cast
                prev = cast.operation
                for o in list(old_body.operations):
                    o.operation.move_after(prev)
                    prev = o.operation
                iv32.replace_all_uses_with(cast.result)
                ivs[cast.result] = new.induction_variable
                loop.operation.erase()
            body = h.regions[0].blocks[0]
            tiles = list(body.arguments)[:2]

            def indexy(v, depth=0):
                # whether int `v` is computed from the core's tile ids or a
                # loop's index (through casts and affine arithmetic)
                if depth > 32:
                    return False
                if (
                    v in ivs
                    or isinstance(v.type, IndexType)
                    or any(v == t for t in tiles)
                ):
                    return True
                try:
                    op = OpResult(v).owner
                except ValueError:
                    return False
                if op.name in ("arith.index_cast", "arith.extsi", "arith.trunci"):
                    return indexy(op.operands[0], depth + 1)
                if op.name in ("arith.addi", "arith.subi", "arith.muli", "arith.divsi"):
                    return any(indexy(x, depth + 1) for x in op.operands)
                return False

            # A comparison of such a value: on index values, computed where
            # each use of it is (as air.api computes a condition where its
            # branch is).
            for c in [o for o in _walk_ops(h) if o.name == "arith.cmpi"]:
                a, b = c.operands
                if not (indexy(a) or indexy(b)):
                    continue
                pred = c.attributes["predicate"]
                for u in list(c.results[0].uses):
                    user = u.owner
                    with InsertionPoint(user):
                        cache = {}
                        na, nb_ = to_index(a, ivs, cache), to_index(b, ivs, cache)
                        n = arith.CmpIOp(pred, na, nb_)
                    user.operands[u.operand_number] = n.result
                c.erase()
            # such a value cast to an index (a channel's index): computed as
            # an index where it is cast
            for c in [o for o in _walk_ops(h) if o.name == "arith.index_cast"]:
                v = c.operands[0]
                if isinstance(v.type, IndexType) or not indexy(v):
                    continue
                with InsertionPoint(c):
                    r = to_index(v, ivs, {})
                c.results[0].replace_all_uses_with(r)
                c.erase()
            # the i32 indices nothing uses any more, and the arithmetic that
            # only computed them
            for cast in casts:
                if not list(cast.result.uses):
                    cast.operation.erase()
            dead = True
            while dead:
                dead = [
                    o
                    for o in _walk_ops(h)
                    if o.name.startswith("arith.")
                    and len(o.results)
                    and not any(list(r.uses) for r in o.results)
                ]
                for o in dead:
                    o.erase()


def _index_segment_ids(m):
    """A herd passed a segment instance's index (an iteration space's id,
    cast to the i32 the superkernel computes with) takes the index itself, as
    air.api passes it; the herd's i32 uses of it cast it inside."""
    from air.dialects import arith
    from air.ir import BlockArgument, DenseI32ArrayAttr, IndexType, InsertionPoint
    from air.ir import Location, OpResult

    with m.context, Location.unknown():
        idx = IndexType.get()
        for h in _ops_named(m.operation, "air.herd"):
            seg = list(DenseI32ArrayAttr(h.attributes["operandSegmentSizes"]))
            ops = list(h.operands)
            body = h.regions[0].blocks[0]
            first = len(body.arguments) - len(ops)
            for i in range(seg[1], len(ops)):
                v = ops[i]
                try:
                    c = OpResult(v).owner
                except ValueError:
                    continue
                if c.name != "arith.index_cast" or not isinstance(
                    c.operands[0].type, IndexType
                ):
                    continue
                try:
                    sid = BlockArgument(c.operands[0])
                except ValueError:
                    continue
                if sid.owner.owner.operation.name != "air.segment":
                    continue
                arg = body.arguments[first + i]
                t32 = arg.type
                h.operands[i] = c.operands[0]
                arg.set_type(idx)
                with InsertionPoint.at_block_begin(body):
                    as32 = arith.IndexCastOp(t32, arg)
                for u in list(arg.uses):
                    if u.owner == as32.operation:
                        continue
                    if u.owner.name == "arith.index_cast" and isinstance(
                        u.owner.results[0].type, IndexType
                    ):
                        u.owner.results[0].replace_all_uses_with(arg)
                        u.owner.erase()
                        continue
                    u.owner.operands[u.operand_number] = as32.result
                if not list(as32.result.uses):
                    as32.erase()


def _order_herd_operands(m):
    """In AIR module `m`, each herd's operands in the order of the func's
    arguments they are (through the segment and launch around it),
    as air.api orders a herd's parameters: its run-time parameters' slots
    follow the kernel's signature, not the order the body first uses them.
    Operands that are no kernel argument keep their place after those."""
    from air.ir import BlockArgument, DenseI32ArrayAttr

    def root(v, h):
        # v, an operand of hierarchy op `h`: the func argument it is, or None
        while True:
            try:
                a = BlockArgument(v)
            except ValueError:
                return None
            owner = a.owner.owner.operation  # (a func's OpView .name is its symbol)
            if owner.name == "func.func":
                return a.arg_number
            if owner.name not in ("air.segment", "air.launch"):
                return None
            nops = len(owner.operands)
            first = len(a.owner.arguments) - nops
            if a.arg_number < first:
                return None  # an id or a size
            v = owner.operands[a.arg_number - first]

    for h in _ops_named(m.operation, "air.herd"):
        seg = list(DenseI32ArrayAttr(h.attributes["operandSegmentSizes"]))
        nsizes = seg[1]
        ops = list(h.operands)
        keys = []
        for i in range(nsizes, len(ops)):
            r = root(ops[i], h)
            keys.append((r if r is not None else 1 << 30, i))
        order = [i for _, i in sorted(keys)]
        if order != list(range(nsizes, len(ops))):
            _with_operands(h, order, ordered=True)


# --------------------------------------------------------------------------
# A core's elementwise code (in a herd's body or a function it calls out of
# line) as mlir-air's air.api writes it: a loop of vector steps that reads the
# core's buffers where it computes and writes the result where it goes.
#
# Triton loads are values: tl.load is the buffer's contents at the load, and
# a later store to the buffer must not change it. The schedule keeps that by
# copying each load into a buffer of its own (raise_load_buffer_to_tensor) and
# each stored value through a buffer of its own (bufferization), so that a
# statement such as `store(up, max(load(up_c), load(up)))` becomes three
# loops and two buffers. When nothing writes the loaded buffer between the
# copy and the reads of it, the copy is the buffer itself; when the stored
# value's buffer is only copied to its destination, and nothing touches the
# destination in between, the value can go there directly. An elementwise
# loop that reads and writes one buffer at its own step's index reads each
# element before it writes it, as air.api's `up[:] = max(up_c[:], up[:])`.


def _const_index(v):
    from air.ir import IntegerAttr, OpResult

    try:
        op = OpResult(v).owner
    except ValueError:
        return None
    if op.name != "arith.constant":
        return None
    try:
        return IntegerAttr(op.attributes["value"]).value
    except ValueError:
        return None


def _ew_loop(op):
    """If `op` is an elementwise vector loop -- scf.for of constant bounds
    whose body reads and writes 1-D views [iv, step) of buffers with
    vector.transfer_read / transfer_write at 0, and otherwise only computes
    -- its {"reads": [(view, buffer)], "writes": [(view, buffer)], "copy":
    (src, dst) or None}; else None."""
    from air.ir import DenseI64ArrayAttr, OpResult

    if op.name != "scf.for" or len(op.results):
        return None
    lb, ub, st = (_const_index(v) for v in op.operands[:3])
    if None in (lb, ub, st):
        return None
    body = op.regions[0].blocks[0]
    iv = body.arguments[0]
    views, reads, writes = {}, [], []
    rd_vals, wr = [], []
    for o in body.operations:
        n = o.name
        if n == "memref.subview":
            offs = list(DenseI64ArrayAttr(o.attributes["static_offsets"]))
            sizes = list(DenseI64ArrayAttr(o.attributes["static_sizes"]))
            strides = list(DenseI64ArrayAttr(o.attributes["static_strides"]))
            dyn = list(o.operands)[1:]
            if len(offs) != 1 or sizes != [st] or strides != [1] or dyn != [iv]:
                return None
            views[o.results[0]] = (o, o.operands[0])
        elif n == "vector.transfer_read":
            src = o.operands[0]
            if (
                src not in views
                or _const_index(o.operands[1]) != 0
                or len(o.operands) != 3
            ):
                return None
            reads.append(views[src])
            rd_vals.append((o.results[0], views[src]))
        elif n == "vector.transfer_write":
            dst = o.operands[1]
            if (
                dst not in views
                or _const_index(o.operands[2]) != 0
                or len(o.operands) != 3
            ):
                return None
            writes.append(views[dst])
            wr.append((o.operands[0], views[dst]))
        elif n == "scf.yield":
            continue
        elif n.startswith(("arith.", "math.")) or n == "vector.broadcast":
            continue
        else:
            return None
    for v, (sv, _) in list(views.items()):
        uses = [u.owner for u in v.uses]
        if len(uses) != 1 or uses[0].name not in (
            "vector.transfer_read",
            "vector.transfer_write",
        ):
            return None
    copy = None
    if len(reads) == 1 and len(wr) == 1 and wr[0][0] == rd_vals[0][0]:
        copy = (reads[0][1], writes[0][1])
    return {"reads": reads, "writes": writes, "copy": copy}


# ops that make a view of (or cast) the buffer they are given
_VIEW_OPS = (
    "memref.reinterpret_cast",
    "memref.cast",
    "memref.subview",
    "memref.memory_space_cast",
)


def _root(v):
    """The buffer behind view or cast `v`."""
    from air.ir import OpResult

    while True:
        try:
            op = OpResult(v).owner
        except ValueError:
            return v
        if op.name in _VIEW_OPS:
            v = op.operands[0]
            continue
        return v


def _is_arg(v):
    from air.ir import BlockArgument

    try:
        BlockArgument(v)
        return True
    except ValueError:
        return False


def _origin(v):
    """The buffer behind view `v`, through the arguments of the herds,
    segments and launches around it to the operands they are given: a
    function's argument, or a buffer the function allocates."""
    from air.ir import BlockArgument

    while True:
        v = _root(v)
        try:
            a = BlockArgument(v)
        except ValueError:
            return v
        op = a.owner.owner
        if op.operation.name not in ("air.herd", "air.segment", "air.launch"):
            return v
        # (an op's last operands are its body's last arguments)
        back = len(a.owner.arguments) - a.arg_number
        if back > len(op.operands):
            return v
        v = op.operands[len(op.operands) - back]


def _may_alias(a, b, noalias_args):
    """Whether buffers `a` and `b` may overlap: one root, or two arguments of
    a function not known to take distinct buffers."""
    from air.ir import BlockArgument

    ra, rb = _root(a), _root(b)
    if ra == rb:
        return True
    try:
        BlockArgument(ra)
        BlockArgument(rb)
    except ValueError:
        return False
    return not noalias_args


def _is_token_op(op):
    """Whether op takes from or gives back to a counting token: the call
    standing for it in a kernel (`air.token_op.*`) or the AIR op."""
    from air.ir import FlatSymbolRefAttr

    if op.name in ("air.token.acquire", "air.token.release"):
        return True
    return op.name == "func.call" and FlatSymbolRefAttr(
        op.attributes["callee"]
    ).value.startswith("air.token_op.")


def _touches(op, buf, noalias_args):
    """How op (a top-level op of a block) uses buffer `buf`: None, "read",
    "write" (an elementwise loop's), or "other" (any other op whose operands,
    or whose nested ops' operands, may alias it). A take from or give back
    to a counting token is "other" for every buffer: no access moves across
    it."""
    if any(_is_token_op(o) for o in [op] + list(_walk_ops(op))):
        return "other"
    info = _ew_loop(op)
    if info is not None:
        if any(_may_alias(b, buf, noalias_args) for _, b in info["writes"]):
            return "write"
        if any(_may_alias(b, buf, noalias_args) for _, b in info["reads"]):
            return "read"
        return None
    for o in [op] + list(_walk_ops(op)):
        for v in o.operands:
            if hasattr(v.type, "element_type") and "memref" in str(v.type):
                if _may_alias(v, buf, noalias_args):
                    return "other"
    return None


def _span(loop):
    """The elements [lo, hi) an elementwise loop (`_ew_loop`) reads and
    writes of each buffer it accesses: every step a view of `step` lanes at
    the induction variable, the last one whole."""
    lb, ub, st = (_const_index(v) for v in loop.operands[:3])
    return lb, lb + max(0, -(-(ub - lb) // st)) * st


def _covers(outer, inner):
    return outer[0] <= inner[0] and inner[1] <= outer[1]


def _is_temp(v):
    from air.ir import OpResult

    try:
        return OpResult(v).owner.name == "memref.alloc"
    except ValueError:
        return False


def _forward_block(block, noalias_args):
    """One round of copy forwarding over `block`'s top-level ops; whether
    anything changed."""
    from air.ir import OpResult

    ops = list(block.operations)
    for i, c in enumerate(ops):
        info = _ew_loop(c)
        if info is None or info["copy"] is None:
            continue
        src, tmp = info["copy"]
        # A loaded value: reads of the copy read the source while nothing
        # writes the source. The first loop writing it may still read it, if
        # it writes no other view of the source's buffer: element i is read
        # before it is written only when both are the same view. (A copy out
        # of a view of the temporary itself forwards nothing: its reads would
        # still be of the temporary.)
        if _is_temp(tmp) and _root(tmp) == tmp and _root(src) != tmp:
            changed = False
            for x in ops[i + 1 :]:
                t_src = _touches(x, src, noalias_args)
                t_tmp = _touches(x, tmp, noalias_args)
                if t_tmp in ("write", "other") or t_src == "other":
                    break
                if t_tmp == "read":
                    xi = _ew_loop(x)
                    # elements the copy left alone hold the temporary's own
                    if not _covers(_span(c), _span(x)):
                        break
                    if t_src == "write" and any(
                        b != src and _may_alias(b, src, noalias_args)
                        for _, b in xi["writes"]
                    ):
                        break
                    for sv, b in xi["reads"]:
                        if b == tmp and sv.operands[0] != src:
                            sv.operands[0] = src
                            changed = True
                if t_src == "write":
                    break
            if changed:
                return True
        # A stored value: the loop that computed it into the temporary writes
        # the destination itself. (Bufferization may reuse one temporary for
        # several values: each producer -> copy pair is a live range of its.)
        if _is_temp(src):
            dst = tmp
            prod = None
            for x in reversed(ops[:i]):
                t = _touches(x, src, noalias_args)
                if t is None:
                    continue
                xi = _ew_loop(x)
                if (
                    t == "write"
                    and xi is not None
                    and not any(b == src for _, b in xi["reads"])
                ):
                    prod = x
                break
            if prod is None:
                continue
            # the producer writes the destination where, and only where, the
            # copy would: the same elements, through the temporary itself
            if _span(prod) != _span(c) or any(
                b != src and _may_alias(b, src, noalias_args)
                for _, b in _ew_loop(prod)["writes"]
            ):
                continue
            j = ops.index(prod)
            if any(
                _touches(x, dst, noalias_args) or _touches(x, src, noalias_args)
                for x in ops[j + 1 : i]
            ):
                continue
            # the producer writes the destination: an alloc made after the
            # producer moves before it (it takes no operands); a view made
            # after it forwards nothing
            if _defined_in(dst, ops[j:]):
                owner = OpResult(dst).owner
                if owner.name != "memref.alloc" or len(owner.operands):
                    continue
                owner.move_before(prod.operation)
            # dead after the copy: the next op touching it writes it whole
            dead = True
            for x in ops[i + 1 :]:
                t = _touches(x, src, noalias_args)
                if t is None:
                    continue
                xi = _ew_loop(x)
                dead = (
                    t == "write"
                    and xi is not None
                    and not any(b == src for _, b in xi["reads"])
                    and not any(
                        b != src and _may_alias(b, src, noalias_args)
                        for _, b in xi["writes"]
                    )
                    and _covers(_span(x), _span(prod))
                )
                break
            if not dead:
                continue
            pi = _ew_loop(prod)
            for sv, b in pi["writes"]:
                if b == src:
                    sv.operands[0] = dst
            _erase_loop(c)
            return True
    return False


def _defined_in(v, ops):
    """Whether view `v`, or a view or buffer it is made from, is the result of
    one of `ops`."""
    from air.ir import OpResult

    while True:
        try:
            owner = OpResult(v).owner
        except ValueError:
            return False
        if any(o.operation == owner for o in ops):
            return True
        if owner.name not in _VIEW_OPS:
            return False
        v = owner.operands[0]


def _erase_loop(loop):
    """Erase loop `loop` (nothing uses its results)."""
    loop.erase()


def _drop_dead_temps(block):
    """Buffers of `block` only written (or only allocated and freed)."""
    changed = True
    while changed:
        changed = False
        for o in list(block.operations):
            if o.name != "memref.alloc":
                continue
            v = o.results[0]
            users = [u.owner for u in v.uses]
            loops = []
            ok = True
            for u in users:
                if u.name == "memref.dealloc":
                    continue
                if u.name == "memref.subview":
                    parent = u.parent
                    info = _ew_loop(parent) if parent is not None else None
                    if info is None or any(b == v for _, b in info["reads"]):
                        ok = False
                        break
                    loops.append(parent)
                    continue
                ok = False
                break
            if not ok:
                continue
            # written only: the loops that write it and nothing else
            for lp in loops:
                info = _ew_loop(lp)
                if info and len(info["writes"]) == 1 and not info["reads"]:
                    continue
                if info and info["copy"] is not None and info["copy"][1] == v:
                    continue
                ok = False
            if not ok:
                continue
            for lp in {id(x): x for x in loops}.values():
                lp.erase()
            for u in [u.owner for u in v.uses]:
                u.erase()
            o.erase()
            changed = True


def _fold_views(block):
    """In `block`'s elementwise loops, reads and writes of a view [iv, step)
    as reads and writes of its buffer at iv (air.api's form)."""
    for lp in list(block.operations):
        info = _ew_loop(lp)
        if info is None:
            continue
        body = lp.regions[0].blocks[0]
        iv = body.arguments[0]
        for o in list(body.operations):
            if o.name == "vector.transfer_read":
                sv = o.operands[0].owner
                o.operands[0] = sv.operands[0]
                o.operands[1] = iv
            elif o.name == "vector.transfer_write":
                sv = o.operands[1].owner
                o.operands[1] = sv.operands[0]
                o.operands[2] = iv
        for o in list(body.operations):
            if o.name == "memref.subview" and not list(o.results[0].uses):
                o.erase()


def _narrow_bf16_minmax(block):
    """Max and min Triton computes in f32 on bf16 values (its promotion of
    bf16 arithmetic) as bf16 ops, as air.api writes them: exact, since a max
    or min picks one of its operands. `truncf(max(extf a, extf b))` is
    `max(a, b)`; `max(extf a, c)` with c a bf16 value is `extf(max(a, c))`."""
    import numpy as np
    from air.dialects import arith
    from air.ir import BF16Type, DenseElementsAttr, FloatAttr, InsertionPoint, OpResult
    from air.ir import Operation, VectorType

    kinds = ("arith.maximumf", "arith.minimumf", "arith.maxnumf", "arith.minnumf")

    def ext_src(v):
        try:
            o = OpResult(v).owner
        except ValueError:
            return None
        if o.name == "arith.extf" and "bf16" in str(o.operands[0].type):
            return o.operands[0]
        return None

    def bf16_const(v):
        try:
            o = OpResult(v).owner
        except ValueError:
            return None
        if o.name != "arith.constant":
            return None
        try:
            d = DenseElementsAttr(o.attributes["value"])
            if not d.is_splat:
                return None
            x = FloatAttr(d.get_splat_value()).value
        except (ValueError, TypeError):
            return None
        b = float(np.float32(x).astype(np.float32))
        import ml_dtypes

        if float(np.float32(ml_dtypes.bfloat16(b))) != b:
            return None
        return x

    for o in [x for x in _walk_ops(block.owner) if x.name in kinds]:
        if "f32" not in str(o.results[0].type) or "vector" not in str(
            o.results[0].type
        ):
            continue
        a, b = o.operands
        sa, sb = ext_src(a), ext_src(b)
        if sa is None:
            continue
        vt = VectorType(sa.type)
        with InsertionPoint(o):
            if sb is not None:
                other = sb
            else:
                c = bf16_const(b)
                if c is None:
                    continue
                other = arith.ConstantOp(
                    vt,
                    DenseElementsAttr.get_splat(vt, FloatAttr.get(BF16Type.get(), c)),
                ).result
            narrow = Operation.create(o.name, results=[vt], operands=[sa, other]).result
            wide = arith.ExtFOp(o.results[0].type, narrow).result
        o.results[0].replace_all_uses_with(wide)
        o.erase()
    # truncf(extf(x)) -> x
    for o in [x for x in _walk_ops(block.owner) if x.name == "arith.truncf"]:
        s = ext_src(o.operands[0])
        if s is not None and s.type == o.results[0].type:
            o.results[0].replace_all_uses_with(s)
            o.erase()
    for o in [x for x in _walk_ops(block.owner) if x.name == "arith.extf"]:
        if not list(o.results[0].uses):
            o.erase()


def _core_vector_code(m):
    """The herds' and their out-of-line functions' elementwise code in air.api's
    form (see above)."""
    from air.ir import Location

    with m.context, Location.unknown():
        _core_vector_code_in(m)


def _core_vector_code_in(m):
    funcs = [
        f
        for f in m.body.operations
        if f.operation.name == "func.func" and len(f.regions[0].blocks)
    ]
    for f in funcs:
        helper = "air.core_helper" in f.attributes
        noalias = helper and "air.noalias_args" in f.attributes

        def visit(b, nested):
            # a block, then the blocks of the ops it still has: a loop the
            # rewrites of this block erase takes its blocks with it
            _rewrite_core_block(b, noalias)
            if nested:
                for o in list(b.operations):
                    for r in o.regions:
                        for bb in r.blocks:
                            visit(bb, True)

        if helper:
            visit(f.regions[0].blocks[0], False)
        for h in _ops_named(f.operation, "air.herd"):
            for r in h.regions:
                for b in r.blocks:
                    visit(b, True)


def _rewrite_core_block(b, noalias):
    """_core_vector_code's rewrites of one block's top-level ops."""
    _narrow_bf16_minmax(b)
    # each round erases a loop or moves a read onto another buffer: more
    # rounds than that can make is a bug, not a slow block
    n = len(list(b.operations))
    rounds = 0
    while _forward_block(b, noalias):
        rounds += 1
        if rounds > 4 * n * n + 16:
            raise RuntimeError("core vector code: copy forwarding does not converge")
    _drop_dead_temps(b)
    _fold_views(b)


def _check_space_herd_ints(seg, size):
    """In an iteration space of more than one segment (air.segment with a size), a
    herd takes no run-time int: AIR writes no herd parameter (RTP) for any instance
    of such a space, so each core waits for its parameter forever. An int a herd is
    passed must come from constants and the segment's own index (air.segment_id).
    Drop this check once mlir-air#2882 is fixed."""
    from air.ir import Block, DenseI32ArrayAttr, IndexType, IntegerType

    if math.prod(size) <= 1:
        return
    body = seg.regions[0].blocks[0]
    nsizes = list(DenseI32ArrayAttr(seg.attributes["operandSegmentSizes"]))[1]
    # its block arguments: the instance's index and the extents (one each a
    # dimension), then its args (run-time)
    args = list(body.arguments)[2 * nsizes :]

    def runtime(v):
        if isinstance(v.owner, Block):
            return v.owner == body and any(v == a for a in args)
        op = v.owner
        if op.name == "arith.constant":
            return False
        if op.name.startswith(("arith.", "affine.")):
            return any(runtime(x) for x in op.operands)
        return True

    for h in _ops_named(seg, "air.herd"):
        for v in h.operands:
            if isinstance(v.type, (IntegerType, IndexType)) and runtime(v):
                raise ValueError(
                    f"herd {h.attributes['sym_name']}: in an iteration space of "
                    f"{math.prod(size)} segments (air.segment), a herd takes no "
                    "run-time int (AIR sets no herd parameter for such a space, "
                    "mlir-air#2882); pass it a constexpr, or air.segment_id"
                )


def _herd_of(op):
    """The air.herd around `op`, or None."""
    p = op.parent
    while p is not None:
        if p.name == "air.herd":
            return p
        p = p.parent
    return None


def _erase_dead_casts(v):
    """The cast ops behind `v` that nothing uses any more."""
    from air.ir import OpResult

    while True:
        try:
            c = OpResult(v).owner
        except ValueError:
            return
        if len(list(v.uses)) or c.name not in (
            "memref.cast",
            "memref.memory_space_cast",
            "memref.reinterpret_cast",
        ):
            return
        v = c.operands[0]
        c.erase()


def _type_helper_args(m):
    """The core's out-of-line functions (air.core_helper, after
    _rank_helper_args) as air.api's air.function(minsize=True) declares one:
    a buffer parameter every call passes a whole buffer of one static type to,
    and that the function reads only as that whole buffer, takes that type;
    when every call passes distinct buffers, the parameters are llvm.noalias
    (and the function is marked air.noalias_args); the function is kept out
    of line and compiled for size (internal, no_inline, minsize, optsize)."""
    from air.ir import ArrayAttr, Attribute, DenseI64ArrayAttr, DictAttr
    from air.ir import FunctionType, MemRefType, StringAttr, TypeAttr, UnitAttr

    helpers = {
        StringAttr(f.attributes["sym_name"]).value: f
        for f in m.body.operations
        if f.operation.name == "func.func" and "air.core_helper" in f.attributes
    }
    if not helpers:
        return
    calls = {}
    for op in _walk_ops(m.operation):
        if op.name == "func.call":
            callee = str(op.attributes["callee"]).lstrip("@").strip('"')
            if callee in helpers:
                calls.setdefault(callee, []).append(op)
    from air.ir import Location

    with m.context, Location.unknown():
        _type_helpers(helpers, calls)


def _type_helpers(helpers, calls):
    from air.ir import ArrayAttr, Attribute, DenseI64ArrayAttr, DictAttr
    from air.ir import FunctionType, MemRefType, StringAttr, TypeAttr, UnitAttr

    for name, f in helpers.items():
        cs = calls.get(name, [])
        block = f.regions[0].blocks[0]
        ft = FunctionType(TypeAttr(f.attributes["function_type"]).value)
        ins = list(ft.inputs)
        for i, a in enumerate(block.arguments):
            if not isinstance(a.type, MemRefType) or not cs:
                continue
            roots = [_root(c.operands[i]) for c in cs]
            types = {str(r.type) for r in roots}
            if len(types) != 1 or not isinstance(roots[0].type, MemRefType):
                continue
            t = MemRefType(roots[0].type)
            if not t.has_static_shape or "strided" in str(t):
                continue
            shape = list(t.shape)
            casts = [u.owner for u in a.uses]
            if not casts or any(
                c.name != "memref.reinterpret_cast"
                or list(DenseI64ArrayAttr(c.attributes["static_offsets"])) != [0]
                or list(DenseI64ArrayAttr(c.attributes["static_sizes"])) != shape
                or list(DenseI64ArrayAttr(c.attributes["static_strides"]))
                != _strides(shape)
                or len(c.operands) != 1
                for c in casts
            ):
                continue
            a.set_type(t)
            ins[i] = t
            for c in casts:
                c.results[0].replace_all_uses_with(a)
                c.erase()
            for c, r in zip(cs, roots):
                old = c.operands[i]
                c.operands[i] = r
                _erase_dead_casts(old)
        f.attributes["function_type"] = TypeAttr.get(
            FunctionType.get(ins, list(ft.results))
        )

        # distinct buffers at every call: no parameter aliases another. Two
        # parameters of the function making the call may be one buffer.
        def distinct_roots(c):
            rs = [_origin(v) for v in c.operands if isinstance(v.type, MemRefType)]
            return all(
                rs[x] != rs[y] and not (_is_arg(rs[x]) and _is_arg(rs[y]))
                for x in range(len(rs))
                for y in range(x + 1, len(rs))
            )

        distinct = all(distinct_roots(c) for c in cs)
        if cs and distinct:
            f.attributes["arg_attrs"] = ArrayAttr.get(
                [
                    (
                        DictAttr.get({"llvm.noalias": UnitAttr.get()})
                        if isinstance(t, MemRefType)
                        else DictAttr.get({})
                    )
                    for t in ins
                ]
            )
            f.attributes["air.noalias_args"] = UnitAttr.get()
        # named by its Python function, as air.api names an air.function
        # (unless another function has that name)
        short = re.search(
            r"([A-Za-z_][A-Za-z0-9_]*?)__(?=[^.]|$)", name.rsplit(".", 1)[-1]
        )
        short = short.group(1) if short else name.rsplit(".", 1)[-1]
        taken = {
            StringAttr(g.attributes["sym_name"]).value
            for g in f.parent.regions[0].blocks[0].operations
            if "sym_name" in g.attributes
        }
        if short != name and short not in taken:
            f.attributes["sym_name"] = StringAttr.get(short)
            for c in cs:
                c.attributes["callee"] = Attribute.parse(f"@{short}")
        f.attributes["llvm.linkage"] = Attribute.parse("#llvm.linkage<internal>")
        f.attributes["llvm.no_inline"] = UnitAttr.get()
        f.attributes["llvm.passthrough"] = ArrayAttr.get(
            [StringAttr.get("minsize"), StringAttr.get("optsize")]
        )


def _rank_helper_args(m):
    """In AIR module `m` (scheduled), the out-of-line functions' L1 buffer
    parameters made memref<1xT>s, and each call passes the core's buffer
    itself, as that view of its start: an unranked memref goes through a
    descriptor the caller allocates on the stack where the call is (inside
    its loop: the stack grows on each pass, and the callee's frame can
    overwrite it); a core's calls pass a static memref as its pointer
    alone. A parameter has only views, which its function's schedule made
    (memref.reinterpret_cast: from the pointer, whatever the size)."""
    from air.dialects import memref
    from air.ir import FunctionType, InsertionPoint, Location, MemRefType
    from air.ir import DenseI64ArrayAttr, OpResult, StringAttr, TypeAttr
    from air.ir import UnrankedMemRefType

    with m.context, Location.unknown():
        helpers = {}
        for f in m.body.operations:
            if f.operation.name != "func.func" or "air.core_helper" not in f.attributes:
                continue
            name = StringAttr(f.attributes["sym_name"]).value
            block = f.regions[0].blocks[0]
            for a in block.arguments:
                if not isinstance(a.type, UnrankedMemRefType):
                    continue
                for u in a.uses:
                    if u.owner.name != "memref.reinterpret_cast":
                        raise ValueError(
                            f"{name}: a buffer parameter used other than through views"
                        )
                ut = UnrankedMemRefType(a.type)
                a.set_type(MemRefType.get([1], ut.element_type, None, ut.memory_space))
            ft = FunctionType(TypeAttr(f.attributes["function_type"]).value)
            f.attributes["function_type"] = TypeAttr.get(
                FunctionType.get([a.type for a in block.arguments], list(ft.results))
            )
            helpers[name] = [a.type for a in block.arguments]
        if not helpers:
            return

        def root(v):
            # the core's buffer behind the casts
            while (
                not isinstance(v.type, MemRefType) or str(v.type).find("2 : i32>") < 0
            ):
                try:
                    op = OpResult(v).owner
                except ValueError:
                    return None
                if op.name not in ("memref.cast", "memref.memory_space_cast"):
                    return None
                v = op.operands[0]
            return v

        for op in _walk_ops(m.operation):
            if op.name != "func.call":
                continue
            callee = str(op.attributes["callee"]).lstrip("@").strip('"')
            if callee not in helpers:
                continue
            for i, v in enumerate(list(op.operands)):
                want = helpers[callee][i]
                if v.type == want:
                    continue
                r = root(v)
                if r is None:
                    raise ValueError(
                        f"{callee} is passed a buffer other than one of the core's own"
                    )
                with InsertionPoint(op):
                    op.operands[i] = memref.ReinterpretCastOp(
                        want,
                        r,
                        [],
                        [],
                        [],
                        DenseI64ArrayAttr.get([0]),
                        DenseI64ArrayAttr.get([1]),
                        DenseI64ArrayAttr.get([1]),
                    ).result
                # the casts no longer used
                while v != r:
                    try:
                        c = OpResult(v).owner
                    except ValueError:
                        break
                    if len(list(v.uses)) or c.name not in (
                        "memref.cast",
                        "memref.memory_space_cast",
                    ):
                        break
                    v = c.operands[0]
                    c.erase()


def _walk_ops(op):
    """The ops nested in `op` (air python), in order."""
    out = []
    for r in op.regions:
        for b in r.blocks:
            for o in b.operations:
                out.append(o.operation)
                out += _walk_ops(o.operation)
    return out


def _allocate_locals(ttshared, args):
    """Have kernel function `ttshared` allocate its own L1 buffers (the
    arguments `args` gives as _Local) in its body, so that its schedule
    places them with its other buffers. Each allocation is tagged with its
    buffer's symbol. A kernel may read an int8 buffer as another type
    (a pointer cast, which triton-shared leaves as an unrealized cast): that
    use becomes a `memref.view` of the bytes."""
    from air.dialects import arith, memref
    from air.ir import Context, IndexType, InsertionPoint, IntegerAttr, Location
    from air.ir import FlatSymbolRefAttr, FunctionType, MemRefType, Module, StringAttr
    from air.ir import Type, TypeAttr, UnrankedMemRefType

    own = [(i, a) for i, a in enumerate(args) if isinstance(a, _Local)]
    if not own:
        return ttshared
    with Context() as ctx, Location.unknown():
        ctx.allow_unregistered_dialects = True
        m = Module.parse(ttshared)
        f = next(
            o
            for o in m.body.operations
            if o.operation.name == "func.func" and len(o.regions[0].blocks)
        )
        block = f.regions[0].blocks[0]
        # where a buffer allocated in a loop was (superkernel_jit's
        # air.scope.<n> calls): allocated there, freed at the end of its block
        marks = {}
        for op in _walk_ops(f.operation):
            if op.name == "func.call":
                callee = FlatSymbolRefAttr(op.attributes["callee"]).value
                if callee.startswith("air.scope."):
                    marks[callee] = op
        frees = []  # (block, its allocations in order)
        # (the buffers at the function's start in the kernel's order: each
        # before the op that was first)
        first_op = list(block.operations)[0]
        tops = []
        for i, b in own:
            # (superkernel_jit._scope_symbol's name for it)
            mark = marks.pop("air.scope." + b.symbol.replace(".", "_"), None)
            if mark is None:
                with InsertionPoint(first_op):
                    a = memref.AllocOp(
                        MemRefType.get(list(b.shape), Type.parse(b.dtype)), [], []
                    )
                tops.append(a)
            else:
                with InsertionPoint(mark):
                    a = memref.AllocOp(
                        MemRefType.get(list(b.shape), Type.parse(b.dtype)), [], []
                    )
                # the block the allocation is in: a branch's own (an else
                # region's is not its op's first)
                at = mark.operation.block
                entry = next((e for e in frees if e[0] == at), None)
                if entry is None:
                    entry = (at, [])
                    frees.append(entry)
                entry[1].append(a)
                mark.erase()
            a.attributes["air.local"] = StringAttr.get(b.symbol)
            arg = block.arguments[i]
            for u in list(arg.uses):
                op = u.owner
                if op.name == "memref.reinterpret_cast":
                    continue
                if op.name == "func.call" and FlatSymbolRefAttr(
                    op.attributes["callee"]
                ).value.startswith("air.transfer."):
                    # a transfer of the core's own buffer, which keeps it as
                    # an operand (superkernel_jit._transfers_as_scalars): the
                    # allocation as the call's unranked type
                    # its address as an index: a use of the allocation that
                    # the memory-space rewrites leave typed alike, so that it
                    # is not erased as written only; the callee's parameter
                    # retyped to it
                    with InsertionPoint(op):
                        addr = memref.ExtractAlignedPointerAsIndexOp(a.result)
                    op.operands[u.operand_number] = addr.result
                    callee = FlatSymbolRefAttr(op.attributes["callee"]).value
                    fn = next(
                        o
                        for o in m.body.operations
                        if o.operation.name == "func.func"
                        and StringAttr(o.attributes["sym_name"]).value == callee
                    )
                    ft = FunctionType(TypeAttr(fn.attributes["function_type"]).value)
                    ins = list(ft.inputs)
                    ins[u.operand_number] = IndexType.get()
                    fn.attributes["function_type"] = TypeAttr.get(
                        FunctionType.get(ins, list(ft.results))
                    )
                    fn.regions[0].blocks[0].arguments[u.operand_number].set_type(
                        IndexType.get()
                    )
                    continue
                if op.name == "func.call":
                    # a function the kernel calls out of line (noinline) takes
                    # the buffer as its parameter's type (air-override-memref-
                    # memory-space casts away the L1 space it gets later)
                    with InsertionPoint(op):
                        cast = memref.CastOp(arg.type, a.result)
                    op.operands[u.operand_number] = cast.result
                    continue
                if op.name != "builtin.unrealized_conversion_cast":
                    raise ValueError(f"an L1 buffer of the kernel used by {op.name}")
                if b.dtype != "i8":
                    raise ValueError(
                        "a kernel reads an L1 buffer as another type only if the "
                        "buffer is int8"
                    )
                to = UnrankedMemRefType(op.results[0].type)
                width = to.element_type.width // 8
                with InsertionPoint(op):
                    zero = arith.ConstantOp(
                        IndexType.get(), IntegerAttr.get(IndexType.get(), 0)
                    )
                    view = memref.ViewOp(
                        MemRefType.get([b.n // width], to.element_type),
                        a.result,
                        zero,
                        [],
                    )
                    cast = memref.CastOp(op.results[0].type, view.result)
                op.results[0].replace_all_uses_with(cast.result)
                op.erase()
            arg.replace_all_uses_with(a.result)
        # the function's own buffers freed at its end, last first (as
        # air.api's herd body frees them: a buffer a core's code no longer
        # uses keeps its place)
        ret = list(block.operations)[-1]
        for a in reversed(tops):
            with InsertionPoint(ret):
                memref.DeallocOp(a.result)
        # freed last first, before the block's terminator (as air.api)
        for at, allocs in frees:
            term = list(at.operations)[-1]
            for a in reversed(allocs):
                with InsertionPoint(term):
                    memref.DeallocOp(a.result)
        for o in list(m.body.operations):
            if o.operation.name == "func.func" and StringAttr(
                o.attributes["sym_name"]
            ).value.startswith("air.scope."):
                o.operation.erase()
        return str(m)


# A block a kernel loads from a channel and stores into its own L1 buffer
# unchanged takes one copy, so that the channel's DMA writes the buffer: the
# load's buffer is raised as AIR's schedules do, then forwarded.
_FORWARD_COPIES = """
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%m: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["func.func"]} in %m
        : (!transform.any_op) -> !transform.any_op
    %raised = transform.air.raise_load_buffer_to_tensor %f
        : (!transform.any_op) -> !transform.any_op
    %folded = transform.air.fold_extract_slice_of_insert_slice %raised
        : (!transform.any_op) -> !transform.any_op
    %r = transform.air.forward_copy_into_destination %folded
        : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}
"""


def _neighbour_buffers_in_l1(ttshared, args):
    """Kernel function `ttshared` with the L1 tensors it is passed (on-chip
    Tensors of memory space 2, which neighbouring cores share) seen as L1
    memory: their views are of a memory-space cast of the argument, so that
    the schedule may read and write them in place, and the argument is
    marked `llvm.noalias` (no other argument is that buffer)."""
    from air.dialects import memref
    from air.ir import ArrayAttr, Context, DictAttr, InsertionPoint, IntegerAttr
    from air.ir import IntegerType, Location, MemRefType, Module, UnitAttr
    from air.ir import UnrankedMemRefType

    l1 = [
        i
        for i, a in enumerate(args)
        if isinstance(a, Tensor)
        and a.onchip
        and a.space == 2
        and sum(b is a for b in args) == 1
    ]
    if not l1:
        return ttshared
    with Context() as ctx, Location.unknown():
        ctx.allow_unregistered_dialects = True
        m = Module.parse(ttshared)
        f = _entry(m)
        block = f.regions[0].blocks[0]
        space = IntegerAttr.get(IntegerType.get_signless(32), 2)
        for i in l1:
            arg = block.arguments[i]
            uses = [u.owner for u in arg.uses]
            if any(o.name != "memref.reinterpret_cast" for o in uses):
                continue
            t = UnrankedMemRefType(arg.type)
            with InsertionPoint.at_block_begin(block):
                cast = memref.MemorySpaceCastOp(
                    UnrankedMemRefType.get(t.element_type, space), arg
                )
            for o in uses:
                o.operands[0] = cast.result
                r = MemRefType(o.results[0].type)
                o.results[0].set_type(
                    MemRefType.get(r.shape, r.element_type, r.layout, space)
                )
        n = len(block.arguments)
        had = "arg_attrs" in f.attributes
        old = (
            list(ArrayAttr(f.attributes["arg_attrs"])) if had else [DictAttr.get()] * n
        )
        attrs = []
        for i, d in enumerate(old):
            d = {a.name: a.attr for a in DictAttr(d)}
            if i in l1:
                d["llvm.noalias"] = UnitAttr.get()
            attrs.append(DictAttr.get(d))
        f.attributes["arg_attrs"] = ArrayAttr.get(attrs)
        return str(m)


def _drop_l1_casts(top):
    """The memory-space casts _neighbour_buffers_in_l1 put in kernels, once
    the herds are passed the segment's L1 buffers: casts within L1, which
    become plain casts to the views' unranked type."""
    from air.dialects import memref
    from air.ir import InsertionPoint, MemRefType, UnrankedMemRefType

    casts = []

    def visit(op):
        if op.operation.name == "memref.memory_space_cast":
            casts.append(op.operation)
        for r in op.regions:
            for b in r.blocks:
                for o in b.operations:
                    visit(o)

    visit(top.operation)
    for c in casts:
        src, res = c.operands[0], c.results[0]
        if not isinstance(src.type, MemRefType) or not isinstance(
            res.type, UnrankedMemRefType
        ):
            continue
        if src.type.memory_space != res.type.memory_space:
            continue
        with InsertionPoint(c):
            plain = memref.CastOp(res.type, src)
        res.replace_all_uses_with(plain.result)
        c.erase()


def _forward_copies(ttshared, args):
    """Kernel function `ttshared` with its loads stored unchanged into its own
    L1 buffers (the arguments `args` gives as _Local) made single copies."""
    from air.compiler.util import run_transform
    from air.ir import ArrayAttr, Context, DictAttr, Location, Module, UnitAttr

    if not any(isinstance(a, _Local) for a in args):
        return ttshared
    with Context() as ctx, Location.unknown():
        ctx.allow_unregistered_dialects = True
        m = Module.parse(ttshared)
        # A core's own buffer, and the placeholder that stands for a channel,
        # overlap no other argument, which forwarding a copy needs to know.
        # The mark goes again afterwards.
        f = _entry(m)
        n = len(f.regions[0].blocks[0].arguments)
        had = "arg_attrs" in f.attributes
        before = f.attributes["arg_attrs"] if had else None
        old = list(ArrayAttr(before)) if had else [DictAttr.get()] * n
        marked = []
        for i, d in enumerate(old):
            d = {a.name: a.attr for a in DictAttr(d)}
            if i < len(args) and isinstance(args[i], (_Local, _Channel)):
                d["llvm.noalias"] = UnitAttr.get()
            marked.append(DictAttr.get(d))
        f.attributes["arg_attrs"] = ArrayAttr.get(marked)
        run_transform(Module.parse(_FORWARD_COPIES), m)
        if had:
            f.attributes["arg_attrs"] = before
        else:
            del f.attributes["arg_attrs"]
        return str(m)


def _fold_constant_casts(op, seg):
    """Index casts of integer constants in `op`, as index constants, and
    unused casts in segment `seg` dropped: AIR reads loop bounds and offsets
    as constants only when they are, and a loop of the segment that only
    re-sends a buffer as one re-sent buffer only when its body holds nothing
    else that reads the loop's index. (The host's loops keep theirs: a
    transfer of the host is not re-sent.)"""
    from air.dialects import arith
    from air.ir import IndexType, InsertionPoint, IntegerAttr

    idx = IndexType.get()
    for c in _ops_named(seg, "arith.index_cast"):
        if not list(c.results[0].uses):
            c.erase()
    for c in _ops_named(op, "arith.index_cast"):
        src = c.operands[0]
        d = getattr(src.owner, "name", None)
        if d != "arith.constant" or not isinstance(c.results[0].type, IndexType):
            continue
        v = IntegerAttr(src.owner.attributes["value"]).value
        with InsertionPoint(c):
            k = arith.ConstantOp(idx, IntegerAttr.get(idx, v)).result
        c.results[0].replace_all_uses_with(k)
        c.erase()


def _bind_tile_ids(seg, tiles, shapes):
    """Give the herds that run one program a core the shape `shapes` names
    for them, and their herd ids, stand-ins `tiles` by axis, the core's
    index in the herd. The stand-ins are then erased."""
    from air.dialects import arith
    from air.ir import InsertionPoint, IntegerType

    i32 = IntegerType.get_signless(32)
    for h in _ops_named(seg, "air.herd"):
        ops = list(h.operands)
        body = h.regions[0].blocks[0]
        first = len(body.arguments) - len(ops)
        drop = []
        for i, v in enumerate(ops):
            a = next((ax for ax, t in tiles.items() if t == v), None)
            if a is None:
                continue
            with InsertionPoint.at_block_begin(body):
                c = arith.IndexCastOp(i32, body.arguments[a])
            body.arguments[first + i].replace_all_uses_with(c.result)
            drop.append(i)
        name = str(h.attributes["sym_name"]).strip('"')
        if name in shapes:
            _drop_operands(h, drop, shapes[name])
        elif drop:
            raise ValueError(f"herd {name} reads herd ids but runs one program")
    for t in tiles.values():
        if list(t.uses):
            raise ValueError("a herd id is used outside a herd")
        t.owner.erase()


# Offset of the payload in a core's packet buffer; the packet header is
# written just before the payload.
_HDR = 32


def _core_packet_out(module, loop, d, per, dst_pattern, name):
    """Lower phase output copy `d` of a one-core herd whose phases write
    different on-chip tensors (`per`, one per phase). The core sends each
    phase's output as a packet whose destination is the phase's tensor, so
    no memtile program depends on the phase.

    Returns False without changing anything when the writer is not a single
    core or the copy is not a contiguous range of its buffer."""
    from air.dialects import arith, linalg, memref
    from air.dialects.air import Channel, ChannelGet, ChannelPut
    from air.ir import (
        DenseI64ArrayAttr,
        IndexType,
        InsertionPoint,
        IntegerAttr,
        IntegerType,
        MemRefType,
        StringAttr,
    )

    staging = d.opview.src
    herds = [
        h for h in _ops_named(loop, "air.herd") if any(o == staging for o in h.operands)
    ]
    if len(herds) != 1 or _herd_width(herds[0]) != 1:
        return False
    h = herds[0]
    sizes = [_const(v) for v in list(h.operands)[:2]]
    if sizes != [1, 1]:
        return False
    so = list(DenseI64ArrayAttr(d.attributes["static_src_offsets"]))
    ss = list(DenseI64ArrayAttr(d.attributes["static_src_sizes"]))
    st = list(DenseI64ArrayAttr(d.attributes["static_src_strides"]))
    if len(ss) != 1 or st != [1] or so[0] < 0 or ss[0] < 0:
        return False
    off, n = so[0], ss[0]
    k = next(i for i, o in enumerate(list(h.operands)[2:]) if o == staging)
    arg = h.regions[0].blocks[0].arguments[4 + k]
    writes = [
        o for o, _ in _walk(h) if o.name == "air.dma_memcpy_nd" and o.opview.dst == arg
    ]
    if len(writes) != 1:
        return False
    w = writes[0]
    l1 = w.opview.src
    if _space(l1) != 2 or w.attributes["static_src_sizes"] != DenseI64ArrayAttr.get([]):
        return False
    # The 32-bit packet header takes the two elements before the payload.
    if str(MemRefType(l1.type).element_type) not in ("bf16", "f16", "i16"):
        return False
    bufs = []
    for b in per:
        if not any(b == x for x in bufs):
            bufs.append(b)
    dests = [next(i for i, x in enumerate(bufs) if x == b) for b in per]
    # The core sends every phase's packet to one buffer in its column's
    # memtile, which forwards it, header included, to the tensor the header
    # names.
    hop, fan = name + "_hop", name
    with InsertionPoint.at_block_begin(module.body):
        hc = Channel(hop, size=[1, 1])
        hc.operation.attributes["channel_type"] = StringAttr.get("npu_dma_packet")
        ch = Channel(fan, size=[1, 1], broadcast_shape=[1, len(bufs)])
        ch.operation.attributes["channel_type"] = StringAttr.get("npu_dma_packet")
    idx = IndexType.get()
    et = MemRefType(l1.type).element_type
    i32t = IntegerType.get_signless(32)
    col = IntegerAttr(h.attributes["x_loc"]).value
    h, (ph,) = _with_operands(h, range(len(h.operands)), [loop.induction_variable])
    h = h.operation
    w = next(
        o
        for o, _ in _walk(h)
        if o.name == "air.dma_memcpy_nd"
        and o.opview.src == l1
        and _space(o.opview.dst) == 1
    )
    with InsertionPoint(w):
        pk = memref.AllocOp(
            MemRefType.get([_HDR + n], et, memory_space=l1.type.memory_space), [], []
        ).result
        c = lambda v: arith.ConstantOp(idx, IntegerAttr.get(idx, v)).result
        # A linalg.copy rather than a view, so that AIR sees the core write
        # the packet buffer and makes it wait until the DMA has sent the
        # previous packet.
        src_v = memref.subview(l1, [off], [n], [1])
        dst_v = memref.subview(pk, [_HDR], [n], [1])
        linalg.copy(src_v, outs=[dst_v])
        dsel = _phase_value(dests, ph, idx) if len(set(dests)) > 1 else c(dests[0])
        ChannelPut(
            hop,
            pk,
            offsets=[_HDR - 2],
            sizes=[n + 2],
            strides=[1],
            indices=[0, 0],
            dest=dsel,
        )
        memref.DeallocOp(pk)
    w.erase()
    with InsertionPoint(_after(h)):
        hub = memref.AllocOp(
            MemRefType.get([n + 2], et, memory_space=IntegerAttr.get(i32t, 1)),
            [],
            [],
        ).result
        hub.owner.attributes["air.memtile_col"] = IntegerAttr.get(i32t, col)
        ChannelGet(hop, hub, offsets=[0], sizes=[n + 2], strides=[1], indices=[0, 0])
        ChannelPut(fan, hub, offsets=[0], sizes=[n + 2], strides=[1], indices=[0, 0])
        memref.DeallocOp(hub)
    do, ds, dt = dst_pattern
    with InsertionPoint(_after(loop)):
        for j, b in enumerate(bufs):
            ChannelGet(fan, b, offsets=do, sizes=ds, strides=dt, indices=[0, j])
    d.erase()
    return True


def _edge_key(v, edges):
    """The key of edge buffer `v` in `phased`, or None if `v` is not one."""
    for e in edges:
        if v == e:
            return id(e)
    return None


def _check_edge_loops(seg, edges):
    """Reject copies to or from on-chip tensors whose offsets move with a
    loop that contains no herd. A memtile DMA program is fixed, so such a
    copy would get one buffer descriptor, at the first trip's offsets. Loops
    around herds are handled by _lower_edges."""
    for d in _segment_dmas(seg):
        dst, src = d.opview.dst, d.opview.src
        if _space(dst) != 1 or _space(src) != 1:
            continue
        if not any(dst == e or src == e for e in edges):
            continue
        view = d.opview
        values = [
            v
            for side in ("src", "dst")
            for k in ("offsets", "sizes", "strides")
            for v in getattr(view, f"dynamic_{side}_{k}")
        ]
        p = d.parent
        while p.name != "air.segment":
            if p.name == "scf.for" and not _ops_named(p, "air.herd"):
                iv = p.regions[0].blocks[0].arguments[0]
                if any(_depends_on(v, iv) for v in values):
                    raise ValueError(
                        "a copy to or from an on-chip tensor moves with a loop "
                        f"outside the cores: {d}"
                    )
            p = p.parent


def _depends_on(v, iv, seen=None):
    """Whether `v` depends on `iv`."""
    from air.ir import OpResult

    if v == iv:
        return True
    if not isinstance(v, OpResult):
        return False
    seen = [] if seen is None else seen
    op = v.owner.operation
    if any(op == x for x in seen):
        return False
    seen.append(op)
    return any(_depends_on(o, iv, seen) for o in op.operands)


def _const(v):
    """The value of `v` if it is an arith.constant, else None."""
    from air.ir import IntegerAttr, OpResult

    if isinstance(v, OpResult) and v.owner.name == "arith.constant":
        return IntegerAttr(v.owner.attributes["value"]).value
    return None


def _placing_loops(d, side):
    """The scf.for loops around DMA `d`, outermost first, starting from the
    outermost one whose index `side` of `d` depends on. Empty if none."""
    view = d.opview
    values = [
        v
        for k in ("offsets", "sizes", "strides")
        for v in getattr(view, f"dynamic_{side}_{k}")
    ]
    loops, p = [], d.parent
    while p.name != "air.segment":
        if p.name == "scf.for":
            loops.append(p)
        p = p.parent
    loops.reverse()
    for i, loop in enumerate(loops):
        iv = loop.regions[0].blocks[0].arguments[0]
        if any(_depends_on(v, iv) for v in values):
            return loops[i:]
    return []


def _after(op):
    """The operation after `op` in its block."""
    block_ops = op.operation.block.operations
    found = False
    for o in block_ops:
        if found:
            return o
        if o.operation == op.operation:
            found = True
    raise ValueError("no operation after the loop")


def _wave_value(per_phase, wave, ph, const32):
    """The i32 value of a call's wave argument at wave `wave`. With a phase
    loop (index `ph`), `per_phase` holds each phase's argument."""
    from air.dialects import arith
    from air.ir import IndexType, IntegerAttr

    def pick(vals):
        if ph is None or len(set(vals)) == 1:
            return const32(vals[-1])
        step = vals[1] - vals[0]
        if all(v == vals[0] + step * k for k, v in enumerate(vals)):
            # Linear in the phase, so that DMA patterns stay affine.
            k = arith.index_cast(const32(0).type, ph)
            return arith.addi(const32(vals[0]), arith.muli(k, const32(step)))
        out = const32(vals[-1])
        idx = IndexType.get()
        for k in reversed(range(len(vals) - 1)):
            if vals[k] == vals[-1]:
                continue
            is_k = arith.cmpi(
                arith.CmpIPredicate.eq,
                ph,
                arith.ConstantOp(idx, IntegerAttr.get(idx, k)).result,
            )
            out = arith.select(is_k, const32(vals[k]), out)
        return out

    if any(isinstance(w, _Table) for w in per_phase):
        n = max(len(w.table) for w in per_phase if isinstance(w, _Table))

        def chain(w):
            vals = (
                w.table if isinstance(w, _Table) else [w.a * i + w.b for i in range(n)]
            )
            out = const32(vals[-1])
            for i in reversed(range(len(vals) - 1)):
                if vals[i] != vals[-1]:
                    is_i = arith.cmpi(arith.CmpIPredicate.eq, wave, const32(i))
                    out = arith.select(is_i, const32(vals[i]), out)
            return out

        per = [chain(w) for w in per_phase]
        if ph is None or len(per) == 1:
            return per[-1]
        out = per[-1]
        idx = IndexType.get()
        for k in reversed(range(len(per) - 1)):
            is_k = arith.cmpi(
                arith.CmpIPredicate.eq,
                ph,
                arith.ConstantOp(idx, IntegerAttr.get(idx, k)).result,
            )
            out = arith.select(is_k, per[k], out)
        return out
    a = [w.a for w in per_phase]
    b = [w.b for w in per_phase]
    if a == [1] * len(a) and b == [0] * len(b):
        return wave
    return arith.addi(arith.muli(pick(a), wave), pick(b))


def _trip_value(env, iv):
    """The value of loop index `iv` in trip `env`."""
    return next(v for k, v in env if k == iv)


def _hoist_ddr_reads(block, ddr_args, end):
    """Move the reads from DDR at the top level of `block` to its start,
    after the edge buffers' allocs, keeping their order.

    The runtime sequence issues a wave's DDR transfers in segment order and
    waits on some before issuing the next. A call that runs between two
    phases of another herd would otherwise have its inputs issued after the
    later phase's transfers, which wait for that call: a deadlock. A read of
    a DDR buffer that an earlier copy in the wave writes stays in place."""
    ops = list(block.operations)
    written = []  # DDR args written so far, in program order
    moves = []
    for op in ops:
        if op.operation == end.operation:
            break
        if op.name != "air.dma_memcpy_nd":
            # DDR buffers written inside a nested op count from here on.
            for d in _segment_dmas(op):
                if any(d.opview.dst == a for a in ddr_args):
                    written.append(d.opview.dst)
            continue
        src, dst = op.opview.src, op.opview.dst
        if any(dst == a for a in ddr_args):
            written.append(dst)
            continue
        if any(src == a for a in ddr_args) and not any(src == w for w in written):
            moves.append(op)
    # Insert after the leading allocs, in order.
    prev = None
    for o in ops:
        if o.name != "memref.alloc":
            break
        prev = o
    placed = []  # ops already moved along with an earlier read
    for op in moves:
        for o in _defining_ops(op, block) + [op]:
            if any(o.operation == x for x in placed):
                continue
            if prev is None:
                o.operation.move_before(ops[0])
            elif o.operation != prev.operation:
                o.operation.move_after(prev)
            placed.append(o.operation)
            prev = o


def _defining_ops(op, block):
    """The ops of `block` that compute `op`'s operands, transitively, in
    program order."""
    from air.ir import OpResult

    found = []  # operations

    def visit(v):
        if not isinstance(v, OpResult):
            return
        d = v.owner.operation
        if d.block != block or any(d == x for x in found):
            return
        found.append(d)
        for o in d.operands:
            visit(o)

    for v in op.operands:
        visit(v)
    return [o for o in block.operations if any(o.operation == x for x in found)]


def _walk(op):
    """All ops nested under `op` in order, each with whether it is inside a
    herd."""
    out = []

    def go(o, herd):
        for r in o.regions:
            for b in r:
                for x in b.operations:
                    out.append((x, herd))
                    go(x, herd or x.name == "air.herd")

    go(op, False)
    return out


def _phase_numbers(seg, others):
    """How the segments of a herd's phases differ from the first phase's
    `seg`: the integer constants and static DMA patterns of the `others`.
    Raises ValueError if anything else differs, or anything inside a herd
    body, since the phases share the cores' code."""
    from air.ir import DenseI64ArrayAttr, IntegerAttr

    mine = _walk(seg)
    theirs = [_walk(_ops_named(_entry(m), "air.segment")[0]) for m in others]
    wiring = _wiring(mine)
    if any(len(t) != len(mine) or _wiring(t) != wiring for t in theirs):
        raise ValueError("the phases of a herd differ in their structure")
    diffs = []
    for k, (op, in_herd) in enumerate(mine):
        peers = [t[k][0] for t in theirs]
        if any(p.name != op.name for p in peers):
            raise ValueError("the phases of a herd differ in their structure")
        if op.name == "arith.constant":
            vals = [str(x.attributes["value"]) for x in [op] + peers]
            if len(set(vals)) > 1:
                if in_herd:
                    raise ValueError("the phases of a herd differ in its code")
                diffs.append(
                    (
                        "const",
                        op,
                        [
                            IntegerAttr(x.attributes["value"]).value
                            for x in [op] + peers
                        ],
                    )
                )
            continue
        if op.name == "air.dma_memcpy_nd":
            for side in ("dst", "src"):
                for kind in ("offsets", "sizes", "strides"):
                    key = f"static_{side}_{kind}"
                    arrs = [
                        list(DenseI64ArrayAttr(x.attributes[key])) for x in [op] + peers
                    ]
                    if any(a != arrs[0] for a in arrs):
                        if in_herd:
                            raise ValueError("the phases of a herd differ in its code")
                        diffs.append(("dma", op, (side, kind), arrs))
            continue
        attrs = [
            sorted((k, str(x.attributes[k])) for k in _attr_names(x) if k != "id")
            for x in [op] + peers
        ]
        if any(a != attrs[0] for a in attrs) or any(
            [str(r.type) for r in x.results] != [str(r.type) for r in op.results]
            for x in peers
        ):
            raise ValueError(f"the phases of a herd differ in {op.name}")
    return diffs


def _wiring(ops):
    """For each op of `ops` (as _walk lists them), where each operand comes
    from: the position of its defining op and the result number, or the
    position of the op owning its block and the argument number (-1 for ops
    outside `ops`)."""
    from air.ir import BlockArgument, OpResult

    pos = {op.operation: k for k, (op, _) in enumerate(ops)}
    out = []
    for op, _ in ops:
        keys = []
        for v in op.operands:
            if isinstance(v, OpResult):
                keys.append(("r", pos.get(v.owner.operation, -1), v.result_number))
            elif isinstance(v, BlockArgument):
                keys.append(("a", pos.get(v.owner.owner.operation, -1), v.arg_number))
            else:
                keys.append(("?", -1, -1))
        out.append(keys)
    return out


def _phase_value(vals, ph, type_):
    """A value of type `type_` that is vals[ph] at phase `ph`: affine when
    `vals` is linear, otherwise a chain of selects."""
    from air.dialects import arith
    from air.ir import IndexType, IntegerAttr

    idx = IndexType.get()
    c = lambda v: arith.ConstantOp(type_, IntegerAttr.get(type_, v)).result
    step = vals[1] - vals[0]
    if all(v == vals[0] + step * k for k, v in enumerate(vals)):
        k = ph if type_ == idx else arith.index_cast(type_, ph)
        return arith.addi(c(vals[0]), arith.muli(k, c(step)))
    out = c(vals[-1])
    for k in reversed(range(len(vals) - 1)):
        is_k = arith.cmpi(
            arith.CmpIPredicate.eq,
            ph,
            arith.ConstantOp(idx, IntegerAttr.get(idx, k)).result,
        )
        out = arith.select(is_k, c(vals[k]), out)
    return out


def _apply_phase_numbers(diffs, ph):
    """Rewrite the first phase's segment to compute each phase's numbers
    (`diffs`, from _phase_numbers) from phase index `ph`."""
    from air.ir import (
        DenseI32ArrayAttr,
        DenseI64ArrayAttr,
        IndexType,
        InsertionPoint,
        Operation,
        ShapedType,
    )

    for d in diffs:
        if d[0] == "const":
            _, op, vals = d
            v = _phase_value(vals, ph, op.results[0].type)
            op.results[0].replace_all_uses_with(v)
            op.operation.erase()
    by_dma = {}
    for d in diffs:
        if d[0] == "dma":
            by_dma.setdefault(id(d[1]), (d[1], []))[1].append(d[2:])
    dyn = ShapedType.get_dynamic_size()
    idx = IndexType.get()
    for op, changes in by_dma.values():
        # Operand groups: deps, dst, dst offsets/sizes/strides, src, src
        # offsets/sizes/strides.
        seg_sizes = list(DenseI32ArrayAttr(op.attributes["operandSegmentSizes"]))
        operands = list(op.operands)
        groups, i = [], 0
        for n in seg_sizes:
            groups.append(operands[i : i + n])
            i += n
        names = [
            "deps",
            "dst",
            "dst_offsets",
            "dst_sizes",
            "dst_strides",
            "src",
            "src_offsets",
            "src_sizes",
            "src_strides",
        ]
        attrs = {k: op.attributes[k] for k in _attr_names(op)}
        for (side, kind), arrs in changes:
            key = f"static_{side}_{kind}"
            static = list(DenseI64ArrayAttr(attrs[key]))
            g = names.index(f"{side}_{kind}")
            dynamic = list(groups[g])
            new_static, new_dyn, j = [], [], 0
            for e, v in enumerate(static):
                if v == dyn:
                    new_static.append(dyn)
                    new_dyn.append(dynamic[j])
                    j += 1
                elif any(a[e] != v for a in arrs):
                    new_static.append(dyn)
                    new_dyn.append(_phase_value([a[e] for a in arrs], ph, idx))
                else:
                    new_static.append(v)
            attrs[key] = DenseI64ArrayAttr.get(new_static)
            groups[g] = new_dyn
        attrs["operandSegmentSizes"] = DenseI32ArrayAttr.get([len(x) for x in groups])
        with InsertionPoint(op):
            new = Operation.create(
                "air.dma_memcpy_nd",
                results=[r.type for r in op.results],
                operands=[v for x in groups for v in x],
                attributes=attrs,
            )
        for a, b in zip(op.results, new.results):
            a.replace_all_uses_with(b)
        op.operation.erase()


def _attr_names(op):
    """The names of an op's attributes."""
    out = []
    for a in op.attributes:
        out.append(a if isinstance(a, str) else a.name)
    return out
