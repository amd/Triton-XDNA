# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""Superkernels: one `@triton.jit` function that runs kernels as AIR herds,
side by side, wave after wave, as a single dispatch.

    @triton.jit
    def layer(X, W, NW: tl.constexpr, D: tl.constexpr, DP: tl.constexpr):
        h = air.alloc([DP], tl.bfloat16, memory_space=air.L2)
        for wave in range(NW):
            air.herd(scale, (X, W, h, wave, D, DP), [1, 1], SCHEDULE)
            air.herd(add, (X, h, X, D, DP), [1, 1], SCHEDULE)

    layer[(1,)](x, w, NW=4, D=1536, DP=2048)

The function's body is AIR's segment, looped over the waves. `herd` runs a
kernel on its own cores; the herds of a wave all run at the same time, as in
a segment, and their program order is the order of the DDR writes they see
and of the transfers the dispatch issues. A herd's function is a kernel and
its arguments, or a `@triton.jit` function that calls kernels in turn on the
same cores; calls of one kernel that differ only in their numbers and in the
L2 buffers they write become one loop over phases. Herds of one name run in
turn on the same cores.

Herds exchange data through L2 buffers from `alloc` (a buffer read in a wave
must be written by some herd in that wave, which the cores wait for) and
through channels (`Channel`, `ChannelPut`, `ChannelGet`, as AIR's). DDR
buffers, the pointer arguments, are updated in place. Neighbouring herds
may also share an L1 buffer from `alloc`; its kernels hand it over with
counting tokens (`CountingToken`, `TokenAcquire`, `TokenRelease`, AIR's
`air.token`).

A herd's `size` is its core count, an int or (columns, rows). A kernel that
reads `herd_id` runs one program a core, `herd_id(0)` and `herd_id(1)` the
core's column and row in the herd, as AIR's `air.herd tile (%x, %y)`.
`tl.program_id` stays the superkernel's, of its launch grid, so a herd's
kernel may not read it. Any other kernel is split over its cores by its
`schedule`: the path of a transform script whose `@__transform_main` takes,
after the payload, one `!transform.param<i64>` per core dimension, for use
as `num_threads`. `at` gives the (column, row) of a herd's corner; AIR's
placer places the herds without it. `rounding_mode`, an arith rounding mode
name ("downward", "to_nearest_even", ...), is how the herd's vector results
round to bf16, as mlir-air's air.api herd takes it: a herd standing in for a
C++ kernel passes the mode that kernel runs in (one a core). Absent, the
compiler chooses.

The loop over the waves must have a constexpr trip count. Ints computed from
the wave index, such as `wave * 2 + 1` or `air.table(values, wave)`, are
evaluated per wave when the dispatch is built; int arguments of the function
are set by the host at each launch (mark them `do_not_specialize` so that a
new value does not recompile the dispatch).
"""

import contextvars

from triton._C.libtriton import ir
from triton.language import core

__all__ = [
    "backend",
    "Channel",
    "ChannelGet",
    "ChannelPut",
    "CountingToken",
    "L1",
    "L2",
    "alloc",
    "herd",
    "table",
    "TokenAcquire",
    "TokenRelease",
]

#: AIR's memory spaces
L1 = core.constexpr(2)
L2 = core.constexpr(1)


class _PartitionContext:
    """Compiles a herd's function apart from the caller's, under a name of
    its own, and marks it with the herd's settings. The functions it
    calls stay out of line as well, so that the backend finds the kernels."""

    def __init__(self, step, index, cores, schedule, at, name, ddr=(), rounding=None):
        self.step, self.index = step, index
        self.cores, self.schedule, self.at, self.name = cores, schedule, at, name
        self.rounding = rounding
        self.marked = False
        # the positions of the herd's function's arguments that are DDR
        # buffers, and once it is compiled, their values
        self.ddr, self.ddr_values = ddr, set()

    def mangle(self):
        return f"_H{self.step}"

    def initialize_callee(self, fn, builder):
        # out of line until the backend has found the kernels; air.inline
        # marks the functions it then inlines (those not noinline)
        # (the function in generic form: its attributes last)
        attrs = fn.str_nodebug().rstrip().rsplit("{", 1)[-1]
        if "noinline = true" not in attrs:
            fn.set_attr("air.inline", builder.get_bool_attr(True))
        fn.set_attr("noinline", builder.get_bool_attr(True))
        if self.marked:
            return
        self.marked = True
        self.ddr_values = {fn.args(i).id() for i in self.ddr}
        i32 = builder.get_int32_attr
        fn.set_attr("air.step", i32(self.step))
        fn.set_attr("air.herd", i32(self.index))
        fn.set_attr("air.cores_x", i32(self.cores[0]))
        fn.set_attr("air.cores_y", i32(self.cores[1]))
        fn.set_attr("air.schedule", builder.get_string_attr(self.schedule))
        fn.set_attr("air.name", builder.get_string_attr(self.name))
        if self.rounding is not None:
            fn.set_attr("air.rounding_mode", builder.get_string_attr(self.rounding))
        if self.at is not None:
            fn.set_attr("air.at_col", i32(self.at[0]))
            fn.set_attr("air.at_row", i32(self.at[1]))


# the arith rounding modes a herd's rounding_mode may name (mlir-air's air.api
# herd takes the same)
_ROUNDING_MODES = (
    "to_nearest_even",
    "downward",
    "upward",
    "toward_zero",
    "to_nearest_away",
)


def _values(seq):
    seq = core._unwrap_if_constexpr(seq)
    return [core._unwrap_if_constexpr(v) for v in seq]


def _shape(size):
    size = core._unwrap_if_constexpr(size)
    if isinstance(size, int):
        return (size, 1)
    size = tuple(_values(size))
    if len(size) != 2 or not all(isinstance(c, int) and c > 0 for c in size):
        raise ValueError(f"a herd's size is an int or (columns, rows), not {size}")
    return size


def _next_id(generator, counter):
    n = getattr(generator, counter, 0)
    setattr(generator, counter, n + 1)
    return n


def _fresh_symbol(module, prefix):
    """`prefix` and the first number no function of `module` is named with:
    each herd's function has a code generator of its own."""
    n = 0
    while module.has_function(f"{prefix}{n}"):
        n += 1
    return f"{prefix}{n}"


# How deep code generation is in herds: their code is the cores'; code
# outside them, in the superkernel or a function it calls, the segment's.
# Per thread of compilation.
_HERD = contextvars.ContextVar("air_herd_depth", default=0)


def _in_herd():
    return _HERD.get() > 0


@core.builtin
def herd(
    fn,
    args,
    size,
    schedule,
    name=None,
    at=None,
    rounding_mode=None,
    _semantic=None,
    _generator=None,
):
    """Run `fn` on `args` as a herd of `size` cores; see the module's
    documentation."""
    fn = core._unwrap_if_constexpr(fn)
    rounding_mode = core._unwrap_if_constexpr(rounding_mode)
    if rounding_mode is not None and rounding_mode not in _ROUNDING_MODES:
        raise ValueError(
            f"herd {fn.__name__}: rounding_mode={rounding_mode!r} is not an "
            f"arith rounding mode; use one of {sorted(_ROUNDING_MODES)}"
        )
    schedule = core._unwrap_if_constexpr(schedule)
    if not isinstance(schedule, str):
        raise ValueError(f"herd {fn.__name__}: the schedule must be a path")
    step = _next_id(_generator, "_air_herds")
    at = core._unwrap_if_constexpr(at)
    corner = None if at is None else tuple(_values(at))
    name = core._unwrap_if_constexpr(name) or f"{fn.__name__}_{step}"
    # the function's arguments (its tensors; numbers are constexprs) that
    # are DDR buffers: pointers the superkernel did not allocate
    values = [a for a in _values(args) if isinstance(a, core.tensor)]
    ddr = [
        i
        for i, a in enumerate(values)
        if a.type.is_ptr() and a.handle.id() not in _onchip(_generator)
    ]
    ctx = _PartitionContext(
        step, 0, _shape(size), schedule, corner, name, ddr, rounding_mode
    )
    token = _HERD.set(_HERD.get() + 1)
    try:
        _generator.call_JitFunction(
            fn, list(_values(args)), kwargs={}, caller_context=ctx
        )
    finally:
        _HERD.reset(token)


@core.builtin
def herd_id(axis, _semantic=None, _generator=None):
    """The index of the core running this code in its herd, along `axis`: 0
    for the column, 1 for the row. Only in a herd's kernel."""
    axis = core._unwrap_if_constexpr(axis)
    if axis not in (0, 1):
        raise ValueError(f"herd_id: a herd's axes are 0 and 1, not {axis}")
    if not _in_herd():
        raise ValueError("herd_id: only in a herd's kernel")
    b = _semantic.builder
    module = _generator.module
    name = f"air.herd_id.{axis}"
    if not module.has_function(name):
        decl = ir.builder(_generator.context).get_or_insert_function(
            module, name, b.get_function_ty([], [b.get_int32_ty()]), "private", None
        )
        module.push_back(decl)
    call = b.call(module.get_function(name), [])
    return core.tensor(call.get_result(0), core.int32)


@core.builtin
def segment(size, _semantic=None, _generator=None):
    """The superkernel's segment as an iteration space of `size` instances
    (AIR's `air.segment` with an unroll space; ints, of any rank up to two):
    every instance runs the superkernel's segment code and herds, each in its
    own columns. `segment_id` is the instance's index. Given once, in the
    superkernel, outside the loop over the waves."""
    size = _ints(size)
    if not 1 <= len(size) <= 2 or not all(d > 0 for d in size):
        raise ValueError(f"segment: a size of one or two positive extents, not {size}")
    if _in_herd():
        raise ValueError("segment: in the superkernel, not in a herd's kernel")
    b = _semantic.builder
    module = _generator.module
    if module.has_function("air.segment"):
        raise ValueError("segment: given twice")
    decl = ir.builder(_generator.context).get_or_insert_function(
        module, "air.segment", b.get_function_ty([], []), "private", None
    )
    module.push_back(decl)
    decl.set_attr("air.segment_size", b.get_string_attr(",".join(map(str, size))))
    b.call(module.get_function("air.segment"), [])


@core.builtin
def segment_id(axis, _semantic=None, _generator=None):
    """The index of the segment instance running this code along `axis` of
    the iteration space `segment` gives: in the superkernel's segment code;
    a herd's kernel is passed it as an argument."""
    axis = core._unwrap_if_constexpr(axis)
    if axis not in (0, 1):
        raise ValueError(f"segment_id: a segment's axes are 0 and 1, not {axis}")
    if _in_herd():
        raise ValueError("segment_id: in the superkernel; pass it to a herd's kernel")
    b = _semantic.builder
    module = _generator.module
    name = f"air.segment_id.{axis}"
    if not module.has_function(name):
        decl = ir.builder(_generator.context).get_or_insert_function(
            module, name, b.get_function_ty([], [b.get_int32_ty()]), "private", None
        )
        module.push_back(decl)
    call = b.call(module.get_function(name), [])
    return core.tensor(call.get_result(0), core.int32)


@core.builtin
def alloc(
    shape,
    dtype,
    memory_space=L2,
    memtile_col=None,
    per_core=False,
    _semantic=None,
    _generator=None,
):
    """A new buffer of `shape` elements of `dtype` in `memory_space`, as a
    pointer to its first element. A buffer of the superkernel of more than
    one dimension is that shape in AIR (as air.api's), which transfers'
    offsets, sizes and strides may walk dimension by dimension.

    In the superkernel, a buffer of the segment, which only its herds and
    segment code access. An L2 buffer is in a memtile, which `memtile_col`
    picks (AIR's `air.memtile_col`). An L1 buffer is in one core's memory,
    which the cores next to it access as their own: herds passed it must be
    neighbours.

    In a herd's kernel, an L1 buffer of each core's own, for blocks it gets
    from channels and reads in parts.

    `per_core` (an L1 buffer of the superkernel): each core of the herds
    passed it has a copy of `shape` of its own, which lives as long as the
    segment (air.api's per_core scope): in AIR one segment buffer with the
    herd's columns and rows before `shape`, a core's kernel seeing its own
    slab as a buffer of its own."""
    memory_space = core._unwrap_if_constexpr(memory_space)
    if memory_space not in (L1.value, L2.value):
        raise ValueError("alloc: memory_space is air.L1 or air.L2")
    if _in_herd() and memory_space != L1.value:
        raise ValueError("alloc: a kernel's own buffers are in L1")
    shape = core._unwrap_if_constexpr(shape)
    n = 1
    for d in [shape] if isinstance(shape, int) else _values(shape):
        n *= d
    dtype = core._unwrap_if_constexpr(dtype)
    b = _semantic.builder
    ptr = core.pointer_type(dtype)
    # A call of a function declared for this buffer alone: the backend finds
    # the buffer's size there, and no two buffers fold into one value.
    kind = "local" if _in_herd() else "alloc"
    name = _fresh_symbol(_generator.module, f"air.{kind}.")
    module = _generator.module
    decl = ir.builder(_generator.context).get_or_insert_function(
        module, name, b.get_function_ty([], [ptr.to_ir(b)]), "private", None
    )
    module.push_back(decl)
    decl.set_attr("air.alloc_elements", b.get_int32_attr(n))
    decl.set_attr("air.memory_space", b.get_int32_attr(memory_space))
    memtile_col = core._unwrap_if_constexpr(memtile_col)
    if memtile_col is not None:
        decl.set_attr("air.memtile_col", b.get_int32_attr(memtile_col))
    per_core = core._unwrap_if_constexpr(per_core)
    if per_core:
        if _in_herd() or memory_space != L1.value:
            raise ValueError("alloc: per_core is an L1 buffer of the superkernel")
        decl.set_attr("air.per_core", b.get_bool_attr(True))
    dims = [shape] if isinstance(shape, int) else _values(shape)
    if len(dims) > 1:
        # the buffer's shape, as its memref's (the pointer still walks it
        # flat): AIR's passes see the dimensions air.api would give it
        decl.set_attr("air.alloc_shape", b.get_string_attr(",".join(map(str, dims))))
    call = b.call(module.get_function(name), [])
    if not _in_herd():
        _onchip(_generator).add(call.get_result(0).id())
    return core.tensor(call.get_result(0), ptr)


def _onchip(generator):
    """The values of the buffers the function `generator` compiles has
    allocated, outside herds."""
    if not hasattr(generator, "_air_onchip"):
        generator._air_onchip = set()
    return generator._air_onchip


def _is_ddr(buf, generator):
    """Whether `buf`, in a herd's kernel, is a DDR buffer the herd is
    passed."""
    ctx = generator.caller_context
    return isinstance(ctx, _PartitionContext) and buf.handle.id() in ctx.ddr_values


def _backend_text(key, value):
    """`air.backend`'s option `key` as its attribute's text: a list joined
    by commas, but a tool's arguments, which may hold commas as pass
    pipelines do, one a line. None for an option not given."""
    value = core._unwrap_if_constexpr(value)
    if value is None:
        return None
    if isinstance(value, (list, tuple, core.tuple)):
        sep = "\n" if key in ("opt_args", "llc_args") else ","
        value = sep.join(str(core._unwrap_if_constexpr(x)) for x in value)
    return str(value)


@core.builtin
def backend(
    omit_pingpong=None,
    channel_multiplexing=None,
    use_lock_race_condition_fix=None,
    use_lock_race_condition_fix_v2=None,
    unroll_feed_loops=None,
    merge_contiguous_feeds=None,
    stack_size=None,
    allow_deadlock_prone_routing=None,
    trace_size=None,
    trace_offset=None,
    trace_tiles=None,
    opt_args=None,
    llc_args=None,
    _semantic=None,
    _generator=None,
):
    """How aircc builds the superkernel, as AIR's `XRTBackend` takes it:
    `omit_pingpong` ("L1", "L2" or "all"), `channel_multiplexing` (memory
    levels, such as ["L1"]), the lock race fixes, `stack_size`,
    `allow_deadlock_prone_routing` (route flows aiecc's static check cannot
    prove drain, where the order of the transfers rules the cycle out); and
    whether the host's feed loops are unrolled and contiguous feeds merged; and
    `trace_size` bytes of the cores' and memtiles' event traces, which AIR
    writes into the third pointer argument from byte `trace_offset`, only of
    the core tiles `trace_tiles` if given (each "col:row", aircc's
    --trace-tiles); and
    `opt_args` and `llc_args`, arguments for the Peano opt and llc that compile
    the cores (aircc's -Xopt and -Xllc, one each). Called
    once, in the superkernel; without it, the defaults suit superkernels
    whose herds only exchange L2 buffers."""
    b = _semantic.builder
    module = _generator.module
    if module.has_function("air.backend"):
        raise ValueError("air.backend is called once")
    decl = ir.builder(_generator.context).get_or_insert_function(
        module, "air.backend", b.get_function_ty([], []), "private", None
    )
    module.push_back(decl)
    opts = dict(
        omit_pingpong=omit_pingpong,
        channel_multiplexing=channel_multiplexing,
        use_lock_race_condition_fix=use_lock_race_condition_fix,
        use_lock_race_condition_fix_v2=use_lock_race_condition_fix_v2,
        unroll_feed_loops=unroll_feed_loops,
        allow_deadlock_prone_routing=allow_deadlock_prone_routing,
        merge_contiguous_feeds=merge_contiguous_feeds,
        stack_size=stack_size,
        trace_size=trace_size,
        trace_offset=trace_offset,
        trace_tiles=trace_tiles,
        opt_args=opt_args,
        llc_args=llc_args,
    )
    for k, v in opts.items():
        v = _backend_text(k, v)
        if v is not None:
            decl.set_attr(f"air.backend.{k}", b.get_string_attr(v))
    b.call(module.get_function("air.backend"), [])


@core.builtin
def table(values, index, _semantic=None, _generator=None):
    """`values[index]`, for a list of constant ints and an int index."""
    values = _values(values)
    index = _semantic.to_tensor(index)
    out = _semantic.to_tensor(values[-1])
    for i in range(len(values) - 2, -1, -1):
        hit = _semantic.equal(index, _semantic.to_tensor(i))
        out = _semantic.where(hit, _semantic.to_tensor(values[i]), out)
    return out


#: the radix of a channel index's digits in the address that encodes it
_RADIX = 256
# Each declared channel's rank, by module and name.
_RANKS = {}


def _ints(v):
    v = core._unwrap_if_constexpr(v)
    return [v] if isinstance(v, int) else _values(v)


@core.builtin
def Channel(
    sym_name,
    size=(1,),
    broadcast_shape=None,
    channel_type=None,
    buffer_resources=None,
    tile_dma_channel=None,
    _semantic=None,
    _generator=None,
):
    """Declare the channel `sym_name`, as AIR's `Channel`: a bundle of FIFOs
    of shape `size`, of any rank, that carry blocks between cores with no
    buffer of their own in between. `broadcast_shape`, of the bundle's rank,
    is the shape of cores that get each block put at one index;
    `channel_type` is AIR's ("npu_dma_packet", "npu_cascade", ...);
    `buffer_resources` the FIFO's depth; `tile_dma_channel` the DMA channel
    of the cores' tiles it takes (AIR's `air.tile_dma_channel`). Declared in the superkernel, outside
    the loop over the waves; its kernels use it by name."""
    name = core._unwrap_if_constexpr(sym_name)
    size = _ints(size)
    if any(d >= _RADIX for d in size):
        raise ValueError(f"channel {name}: each extent of {size} below {_RADIX}")
    b = _semantic.builder
    module = _generator.module
    symbol = f"air.channel.{name}"
    if module.has_function(symbol):
        raise ValueError(f"channel {name} is declared twice")
    decl = ir.builder(_generator.context).get_or_insert_function(
        module,
        symbol,
        b.get_function_ty([], [b.get_ptr_ty(b.get_int8_ty(), "global")]),
        "private",
        None,
    )
    module.push_back(decl)
    text = lambda v: b.get_string_attr(",".join(map(str, v)))  # noqa: E731
    decl.set_attr("air.channel_size", text(size))
    _RANKS[(id(module), name)] = len(size)
    broadcast_shape = core._unwrap_if_constexpr(broadcast_shape)
    if broadcast_shape is not None:
        broadcast_shape = _ints(broadcast_shape)
        if len(broadcast_shape) != len(size):
            raise ValueError(f"channel {name}: broadcast_shape is not of size's rank")
        decl.set_attr("air.channel_broadcast_shape", text(broadcast_shape))
    channel_type = core._unwrap_if_constexpr(channel_type)
    if channel_type is not None:
        decl.set_attr("air.channel_type", b.get_string_attr(channel_type))
    tile_dma_channel = core._unwrap_if_constexpr(tile_dma_channel)
    if tile_dma_channel is not None:
        decl.set_attr("air.channel_tile_dma", b.get_int32_attr(tile_dma_channel))
    buffer_resources = core._unwrap_if_constexpr(buffer_resources)
    if buffer_resources is not None:
        decl.set_attr(
            "air.channel_buffer_resources", b.get_int32_attr(buffer_resources)
        )
    # A call where it is declared keeps the declaration, which transfers on
    # buffers only name, from being dropped as unused.
    b.call(module.get_function(symbol), [])


def _fifo(chan_name, n, dtype, indices, _semantic, _generator, lanes=None, dest=None):
    """The addresses of a block of `n` elements of `dtype` at `indices` of
    channel `chan_name`, as a block of `lanes` (`n` if not given) addresses.
    The indices go into the address as digits of radix _RADIX, each digit's
    place a multiple of the block, in 64 bits; a put's `dest`, plus one, as
    one more digit above them."""
    name = core._unwrap_if_constexpr(chan_name)
    module = _generator.module
    symbol = f"air.channel.{name}"
    if not module.has_function(symbol):
        raise ValueError(f"channel {name} is not declared")
    b = _semantic.builder
    call = b.call(module.get_function(symbol), [])
    ptr = core.tensor(call.get_result(0), core.pointer_type(core.int8))
    ptr = ptr.to(core.pointer_type(dtype), bitcast=True, _semantic=_semantic)
    indices = core._unwrap_if_constexpr(indices)
    indices = (
        list(indices) if isinstance(indices, (tuple, list, core.tuple)) else [indices]
    )
    if dest is not None:
        # the indices the put leaves out are the leading ones, 0
        rank = _RANKS[(id(module), name)]
        indices = [0] * (rank - len(indices)) + indices
        dest = core._unwrap_if_constexpr(dest)
        indices = [
            dest + 1 if isinstance(dest, int) else dest.__add__(1, _semantic=_semantic)
        ] + indices
    const, off = 0, None
    for k, v in enumerate(indices):
        v = core._unwrap_if_constexpr(v)
        place = n * _RADIX ** (len(indices) - 1 - k)
        if isinstance(v, int):
            if not 0 <= v < _RADIX:
                raise ValueError(f"channel {name}: index {v} not in [0, {_RADIX})")
            const += v * place
            continue
        term = v.to(core.int64, _semantic=_semantic).__mul__(place, _semantic=_semantic)
        off = term if off is None else off.__add__(term, _semantic=_semantic)
    if off is not None:
        ptr = ptr.__add__(off, _semantic=_semantic)
    if const:
        ptr = ptr.__add__(const, _semantic=_semantic)
    return ptr.__add__(
        core.arange(0, lanes or n, _semantic=_semantic), _semantic=_semantic
    )


def _dma(
    kind,
    chan_name,
    buf,
    offsets,
    sizes,
    strides,
    indices,
    _semantic,
    _generator,
    dest=None,
):
    """A channel op on a buffer, as AIR's: `sizes` elements of the buffer
    `buf` points to, at `offsets` with `strides`. In the superkernel,
    recorded as a call of a function declared for it, whose attributes hold
    the static parts. In a kernel, see `_core_dma`."""
    name = core._unwrap_if_constexpr(chan_name)
    if not _generator.module.has_function(f"air.channel.{name}"):
        raise ValueError(f"channel {name} is not declared")
    sizes, strides = _ints(sizes), _ints(
        strides if strides is not None else [1] * len(_ints(sizes))
    )
    offsets = [0] * len(sizes) if offsets is None else _values(offsets)
    indices = core._unwrap_if_constexpr(indices)
    indices = (
        list(indices) if isinstance(indices, (tuple, list, core.tuple)) else [indices]
    )
    if not (len(offsets) == len(sizes) == len(strides)):
        raise ValueError(f"{kind} {name}: offsets, sizes and strides of one rank")
    i32 = lambda v: _i32(v, _semantic)  # noqa: E731
    # a DDR buffer, or a pattern a core's own loads and stores cannot follow:
    # a transfer the core starts, which takes any pattern
    if _in_herd() and (_is_ddr(buf, _generator) or len(sizes) != 1 or strides != [1]):
        return _core_transfer(
            kind,
            name,
            buf,
            offsets,
            sizes,
            strides,
            indices,
            _semantic,
            _generator,
            dest,
            own=not _is_ddr(buf, _generator),
        )
    if _in_herd():
        return _core_dma(
            kind,
            name,
            buf,
            offsets,
            sizes,
            strides,
            indices,
            _semantic,
            _generator,
            dest,
        )
    if dest is not None:
        raise ValueError(f"{kind} {name}: dest on a put of the segment or the host")
    # a size known at run time: an operand, "?" in the attribute
    dyn = [v for v in sizes if not isinstance(v, int)]
    sizes = [v if isinstance(v, int) else "?" for v in sizes]
    operands = (
        [buf]
        + [i32(v) for v in offsets]
        + [i32(v) for v in dyn]
        + [i32(v) for v in indices]
    )
    _record_transfer(
        "air.dma.", operands, kind, name, sizes, strides, indices, _semantic, _generator
    )


def _i32(v, _semantic):
    """`v`, an int or a tensor, as an int32 tensor."""
    return (_semantic.to_tensor(v) if isinstance(v, int) else v).to(
        core.int32, _semantic=_semantic
    )


def _record_transfer(prefix, operands, kind, name, sizes, strides, indices, _semantic, _generator, **flags,):  # fmt: skip
    """A channel transfer recorded as a call, on `operands`, of a function
    declared for it (its symbol from `prefix`), whose attributes hold the
    channel `name`, whether it is a put (`kind`), the `sizes` and `strides`,
    the count of `indices`, and `flags` (attribute name -> bool)."""
    b = _semantic.builder
    module = _generator.module
    symbol = _fresh_symbol(module, prefix)
    decl = ir.builder(_generator.context).get_or_insert_function(
        module,
        symbol,
        b.get_function_ty([o.type.to_ir(b) for o in operands], []),
        "private",
        None,
    )
    module.push_back(decl)
    text = lambda v: b.get_string_attr(",".join(map(str, v)))  # noqa: E731
    decl.set_attr("air.dma_channel", b.get_string_attr(name))
    decl.set_attr("air.dma_put", b.get_bool_attr(kind == "ChannelPut"))
    decl.set_attr("air.dma_sizes", text(sizes))
    decl.set_attr("air.dma_strides", text(strides))
    decl.set_attr("air.dma_indices", b.get_int32_attr(len(indices)))
    for k, v in flags.items():
        decl.set_attr(k, b.get_bool_attr(v))
    b.call(module.get_function(symbol), [o.handle for o in operands])


def _core_transfer(kind, name, buf, offsets, sizes, strides, indices, _semantic, _generator, dest, own=False,):  # fmt: skip
    """A kernel's transfer between a channel and a DDR buffer its herd is
    passed, or a buffer of the core's own in a pattern of more than one
    dimension: the core starts a DMA of the buffer's `sizes` elements at
    `offsets` with `strides`, which may be computed on the core. Recorded as
    a call of a function declared for it, taking the channel, the buffer,
    the offsets, the indices and the dest; the declaration holds the rest.
    `own`: the buffer is the core's own, which the call keeps as its last
    operand (see superkernel_jit._transfers_as_scalars)."""
    b = _semantic.builder
    module = _generator.module
    if any(not isinstance(v, int) for v in sizes):
        raise ValueError(f"{kind} {name}: a kernel's transfer has constant sizes")
    call = b.call(module.get_function(f"air.channel.{name}"), [])
    chan = core.tensor(call.get_result(0), core.pointer_type(core.int8))
    chan = chan.to(buf.dtype, bitcast=True, _semantic=_semantic)
    operands = [chan, buf] + [_i32(v, _semantic) for v in [*offsets, *indices]]
    if dest is not None:
        operands.append(_i32(dest, _semantic))
    _record_transfer(
        "air.transfer.", operands, kind, name, sizes, strides, indices, _semantic,
        _generator, **{"air.dma_dest": dest is not None, "air.dma_own": own},
    )  # fmt: skip


def _core_dma(
    kind, name, buf, offsets, sizes, strides, indices, _semantic, _generator, dest=None
):
    """A kernel's transfer between a channel and its own buffer `buf`: a
    masked copy through a block of the next power of two, so that a block
    of any size moves as one transfer."""
    if len(sizes) != 1 or strides != [1]:
        raise ValueError(f"{kind} {name}: a kernel moves a contiguous 1-D block")
    n = sizes[0]
    p = 1 << (n - 1).bit_length()
    off = offsets[0]
    at = (
        buf.__add__(off, _semantic=_semantic)
        if not (isinstance(off, int) and off == 0)
        else buf
    )
    lanes = core.arange(0, p, _semantic=_semantic)
    mask = lanes.__lt__(n, _semantic=_semantic)
    mine = at.__add__(lanes, _semantic=_semantic)
    fifo = _fifo(
        name, n, buf.dtype.element_ty, indices, _semantic, _generator, p, dest=dest
    )
    if kind == "ChannelPut":
        block = core.load(mine, mask=mask, _semantic=_semantic)
        core.store(fifo, block, mask=mask, _semantic=_semantic)
    else:
        block = core.load(fifo, mask=mask, volatile=True, _semantic=_semantic)
        core.store(mine, block, mask=mask, _semantic=_semantic)


@core.builtin
def ChannelPut(
    chan_name,
    src,
    indices=(),
    offsets=None,
    sizes=None,
    strides=None,
    dest=None,
    _semantic=None,
    _generator=None,
):
    """Put into channel `chan_name` at `indices`, as AIR's `ChannelPut`.
    In a kernel, `src` is a 1-D block of the core's. With `sizes`, `src`
    points to a buffer and the put sends `sizes` elements of it at `offsets`
    with `strides`: in the superkernel a buffer of DDR or L2 and a transfer
    of the host or the segment; in a kernel a buffer of the core's own, or a
    DDR buffer the herd is passed, a transfer the core starts at offsets it
    may compute (any rank, as the segment's).
    `dest`, in a kernel, makes the put start a packet for a packet channel's
    demux: the index along the broadcast dimension of the get it is for, at
    the end of the packet's hops. Waits while the FIFO is full."""
    dest = core._unwrap_if_constexpr(dest)
    if sizes is not None:
        return _dma(
            "ChannelPut",
            chan_name,
            src,
            offsets,
            sizes,
            strides,
            indices,
            _semantic,
            _generator,
            dest=dest,
        )
    addr = _fifo(
        chan_name, src.shape[0], src.dtype, indices, _semantic, _generator, dest=dest
    )
    core.store(addr, src, _semantic=_semantic)


@core.builtin
def ChannelGet(
    chan_name,
    dst,
    dtype=None,
    indices=(),
    offsets=None,
    sizes=None,
    strides=None,
    _semantic=None,
    _generator=None,
):
    """Get from channel `chan_name` at `indices`, as AIR's `ChannelGet`. In
    a kernel, `dst` is the shape of a 1-D block of `dtype`, which the get
    returns. With `sizes`, `dst` points to a buffer that the get fills,
    `sizes` elements at `offsets` with `strides`: of DDR or L2 in the
    superkernel; in a kernel, of the core's own, or a DDR buffer the herd is
    passed, as ChannelPut's. Waits for the data."""
    if sizes is not None:
        return _dma(
            "ChannelGet",
            chan_name,
            dst,
            offsets,
            sizes,
            strides,
            indices,
            _semantic,
            _generator,
        )
    n = _ints(dst)
    if len(n) != 1:
        raise ValueError("ChannelGet: a 1-D block")
    dtype = core._unwrap_if_constexpr(dtype)
    addr = _fifo(chan_name, n[0], dtype, indices, _semantic, _generator)
    return core.load(addr, volatile=True, _semantic=_semantic)


# each module's tokens' initial counts, by name (see CountingToken)
_TOKEN_INITS = {}


@core.builtin
def CountingToken(sym_name, buf, init=0, _semantic=None, _generator=None):
    """Declare the counting token `sym_name` on `buf`, an L1 buffer of the
    superkernel's from `alloc`, as AIR's `air.token.alloc`: a count, `init`
    at the start, that kernels take from (`TokenAcquire`, which waits while
    the count is short) and give back to (`TokenRelease`). Two herds that
    share the buffer hand it over with a pair: the writer takes "empty"
    (init 1) and gives "full" (init 0) around its write, the reader takes
    "full" and gives "empty" around its read. Declared in the superkernel,
    once, after its buffer's alloc; its kernels use it by name."""
    name = core._unwrap_if_constexpr(sym_name)
    init = core._unwrap_if_constexpr(init)
    if _in_herd():
        raise ValueError(f"token {name}: declared in the superkernel, not a kernel")
    if not isinstance(init, int) or init < 0:
        raise ValueError(f"token {name}: its initial count is an int >= 0, not {init}")
    if buf.handle.id() not in _onchip(_generator):
        raise ValueError(f"token {name}: on a buffer from alloc")
    b = _semantic.builder
    module = _generator.module
    symbol = f"air.token.{name}"
    # Triton traces a loop's body twice, so a token declared in the loop over
    # the waves comes here twice; a second declaration of a name in the
    # superkernel is caught when the backend reads it (superkernel_jit.read).
    if not module.has_function(symbol):
        decl = ir.builder(_generator.context).get_or_insert_function(
            module, symbol, b.get_function_ty([buf.type.to_ir(b)], []), "private", None
        )
        module.push_back(decl)
        decl.set_attr("air.token_init", b.get_int32_attr(init))
    elif _TOKEN_INITS.get((id(module), name)) != init:
        raise ValueError(f"token {name} is declared with two initial counts")
    _TOKEN_INITS[(id(module), name)] = init
    # The call binds the token to the buffer, and keeps the declaration.
    b.call(module.get_function(symbol), [buf.handle])


def _token_op(kind, sym_name, amount, _semantic, _generator):
    """A kernel's take from or give back to the token `sym_name`, recorded
    as a call of a function declared for it, whose attributes hold the
    token, the kind and the amount."""
    name = core._unwrap_if_constexpr(sym_name)
    amount = core._unwrap_if_constexpr(amount)
    if not _in_herd():
        raise ValueError(f"{kind} {name}: only in a herd's kernel")
    if not isinstance(amount, int) or amount < 1:
        raise ValueError(f"{kind} {name}: an amount of 1 or more, not {amount}")
    module = _generator.module
    if not module.has_function(f"air.token.{name}"):
        raise ValueError(f"token {name} is not declared")
    b = _semantic.builder
    symbol = _fresh_symbol(module, "air.token_op.")
    decl = ir.builder(_generator.context).get_or_insert_function(
        module, symbol, b.get_function_ty([], []), "private", None
    )
    module.push_back(decl)
    decl.set_attr("air.token_name", b.get_string_attr(name))
    decl.set_attr("air.token_acquire", b.get_bool_attr(kind == "TokenAcquire"))
    decl.set_attr("air.token_amount", b.get_int32_attr(amount))
    b.call(module.get_function(symbol), [])


@core.builtin
def TokenAcquire(sym_name, amount=1, _semantic=None, _generator=None):
    """Take `amount` from the counting token `sym_name`, as AIR's
    `air.token.acquire`: waits while its count is below `amount`. In a
    kernel; the accesses to the token's buffer that it guards follow it."""
    _token_op("TokenAcquire", sym_name, amount, _semantic, _generator)


@core.builtin
def TokenRelease(sym_name, amount=1, _semantic=None, _generator=None):
    """Give `amount` back to the counting token `sym_name`, as AIR's
    `air.token.release`. In a kernel, after the accesses to the token's
    buffer that it publishes."""
    _token_op("TokenRelease", sym_name, amount, _semantic, _generator)
