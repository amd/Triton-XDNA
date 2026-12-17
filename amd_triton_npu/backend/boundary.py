# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""Rewrite the boundary tiles of a specialized matmul kernel into the form
the NPU's padding path takes.

A Triton kernel whose shape is not a multiple of its block loads a boundary
tile through a mask or a wrapped index (`offs % M`), and stores only the part
of its output tile inside the matrix. On the NPU the data movement pads
boundary tiles instead: given the matrix's actual sizes,
air-split-launch-for-padding pads the transfers of the boundary programs.
`normalize` rewrites the output of `specialize` so that

1. the program ids are the tile coordinates: a 1-D grid that the kernel maps
   to output tiles (for example in grouped order) becomes the 2-D grid of
   their coordinates. Programs are independent, so renumbering them is safe;
2. masked or wrapped loads load the whole tile, when the elements that
   change only reach output elements the kernel does not store;
3. the output tile is stored whole, and the matrix's extents are returned as
   the actual sizes, so that the boundary programs store only their part;
4. a K loop whose last step is partial (K not a multiple of the block) has
   that step peeled off, its tiles being the in-bounds part padded with
   zeros.

Each step is checked by evaluating the kernel's scalar computation over every
program and loop iteration (`specialize.each_point`). If a step cannot be
shown to hold, the kernel is returned unchanged.
"""

import itertools
import os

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

from . import specialize
from .specialize import _Eval, _Unknown, each_point, grid_programs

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
    if any(
        str(t) != "#linalg.iterator_type<parallel>"
        for t in op.attributes["iterator_types"]
    ):
        return False
    return all(
        str(m).replace(" ", "") in ("affine_map<(d0,d1)->(d0,d1)>",)
        for m in op.attributes["indexing_maps"]
    )


def _tiles(tile):
    """The tile buffers the stored output tile `tile` is computed from: {alloc
    op: dims}, where dims gives, for each dim of the buffer, the dim of the
    output tile it is indexed with (None for a reduction)."""
    found = {}
    seen = set()
    todo = [(tile, (0, 1))]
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
        if name in ("linalg.fill", "tensor.empty", "arith.constant"):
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
            offs = _ints(ev, p[3], OFFSETS) if p[3] is not None else [0, 0]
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

    each_point(
        st, func.operation, grid_env, programs, [specialize.EVAL_BUDGET], at_store
    )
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
        ds = [d for d in range(2) if step == tile[d] * strides[d]]
        if len(ds) != 1 or ds[0] in dim_of.values():
            raise _Decline("a store offset that is not the tile coordinates")
        dim_of[l] = ds[0]
    for key, (_, off) in stored.items():
        if off != base + sum(key[l] * tile[d] * strides[d] for l, d in dim_of.items()):
            raise _Decline("a store offset that is not affine in the grid")
    return stored, dim_of, tile


def normalize(asm_src, grid, pack_k=8):
    """`asm_src` (specialized) with its boundary tiles in the form the padding
    path takes (see the module's doc): (the source, the grid it is then
    compiled for, the actual sizes and tile sizes along the launch's dims or
    None for whole tiles, the K tail's extent in bounds (its tiles are padded
    to a multiple of `pack_k`) or None for none). None when it has no
    boundary tile or is not of that form."""
    with Context() as ctx, Location.unknown():
        m = Module.parse(asm_src.decode("utf-8"))
        func = specialize._kernel_func(m)
        if func is None or len(func.regions[0].blocks[0].arguments) < 6:
            return None
        pm = air.passmanager.PassManager.parse(specialize._PIPELINE, context=ctx)
        new_grid, actual, tile = tuple(grid), None, None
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
                new_grid = _tile_grid(func, grid, pm, m)
                func = specialize._kernel_func(m)
                st, part, dest, view = _store(func)
                actual, tile = _normalize_tiles(func, new_grid, st, part, dest, view)
                pm.run(m.operation)
                func = specialize._kernel_func(m)
            k_tail = _peel_k_tail(m, func, new_grid, pm, pack_k)
            if whole and k_tail is None:
                return None  # whole tiles everywhere
        except (_Decline, _Unknown) as e:
            _log(e)
            return None
        pm.run(m.operation)
        return str(m).encode("utf-8"), new_grid, actual, tile, k_tail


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
        func = specialize._kernel_func(m)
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
        around = specialize._enclosing_loops(load.first[0], func.operation)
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
            [specialize.EVAL_BUDGET],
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
    lb, ub, inc = (loop.operands[i] for i in range(3))
    ev = _Eval({}, [specialize.EVAL_BUDGET])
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
    # Mark A's and B's staging buffers for the transform script, which gives
    # the loop and the tail one buffer each (`L2_MARKS`).
    for alloc, dims in loads.items():
        alloc.attributes[L2_MARKS[tuple(dims)]] = UnitAttr.get()
    run_transform(Module.parse(_PEEL), m)
    pm.run(m.operation)
    func = specialize._kernel_func(m)
    if specialize.fold_uniform(func, grid):
        pm.run(m.operation)
    func = specialize._kernel_func(m)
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
    ev = _Eval({}, [specialize.EVAL_BUDGET])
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
    for d in range(2):
        extent.append(
            max(key[d] * tile[d] + ext[d] for key, (ext, _) in stored.items())
        )
        for key, (ext, _) in stored.items():
            if ext[d] != max(0, min(extent[d] - key[d] * tile[d], tile[d])):
                raise _Decline("a stored part that is not the matrix's")

    # For each tile buffer, the first piece must cover every element the
    # stored part reaches, and the other pieces none of them.
    grid_env, programs = grid_programs(func, grid)
    pids = list(func.regions[0].blocks[0].arguments)[-3:]
    loads = [(_Load(alloc), dims) for alloc, dims in _tiles(part.operands[0]).items()]
    # The padding path takes A as the first argument, padded along its rows,
    # and B as the second, padded along its columns.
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
            [specialize.EVAL_BUDGET],
            visit,
        )

    for load, dims in loads:
        load.rewrite(dims)
    _set_sizes(part, SIZES, tile)
    _set_sizes(dest, SIZES, tile)
    # 0: a dim without a boundary
    return [e if e != g * t else 0 for e, g, t in zip(extent, grid, tile)], tile
