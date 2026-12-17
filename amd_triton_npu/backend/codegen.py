# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""Shared code-generation helpers for the NPU launchers.

These primitives are used by both the XRT launchers (``driver.py``) and the
HSA launcher (``hsa_launcher.py``). They live in their own module so the two
drivers depend on a common surface instead of reaching into each other's
internals.
"""

import itertools
import textwrap

import air.passmanager
from air.ir import (
    AffineMapAttr,
    BlockArgument,
    Context,
    IndexType,
    InsertionPoint,
    IntegerAttr,
    IntegerType,
    Location,
    MemRefType,
    Module,
    OpResult,
    ShapedType,
)


def ty_to_cpp(ty: str) -> str:
    """Map a Triton signature type to the C++ type used in the launcher."""
    if ty[0] == "*":
        return "void*"
    if ty == "constexpr":
        return "PyObject*"
    return {
        "i1": "int32_t",
        "i8": "int8_t",
        "i16": "int16_t",
        "i32": "int32_t",
        "i64": "int64_t",
        "u1": "uint32_t",
        "u8": "uint8_t",
        "u16": "uint16_t",
        "u32": "uint32_t",
        "u64": "uint64_t",
        "fp16": "float",
        "bf16": "bfloat16",
        "fp32": "float",
        "f32": "float",
        "fp64": "double",
    }[ty]


def extracted_type(ty: str) -> str:
    """C++ type used to receive an argument from ``PyArg_ParseTuple``."""
    if ty[0] == "*" or ty == "constexpr":
        return "PyObject*"
    return ty_to_cpp(ty)


def format_of(ty: str) -> str:
    """``PyArg_ParseTuple`` format character for a C++ type from ``extracted_type``."""
    return {
        "PyObject*": "O",
        "constexpr": "O",
        "float": "f",
        "double": "d",
        "long": "l",
        "int8_t": "b",
        "int16_t": "h",
        "int32_t": "i",
        "int64_t": "l",
        "uint8_t": "B",
        "uint16_t": "H",
        "uint32_t": "I",
        "uint64_t": "K",
    }[ty]


def extract_signature_and_constants(src) -> tuple[dict, dict]:
    """Return ``(constants, signature)`` keyed by positional arg index."""
    constants = src.constants if hasattr(src, "constants") else dict()
    cst_key = lambda i: src.fn.arg_names.index(i) if isinstance(i, str) else i
    constants = {cst_key(key): value for key, value in constants.items()}
    signature = {cst_key(key): value for key, value in src.signature.items()}
    return constants, signature


def extract_actual_sizes(src) -> "str | None":
    """Extract actual (non-padded) problem sizes from constexpr args.

    When the kernel has constexpr args named "M" and "N", their values are the
    actual problem dimensions. These are passed to air-wrap-func-with-parallel
    as actual-sizes to enable DMA padding via air-split-launch-for-padding on
    boundary tiles. Only set actual-sizes when dimensions are NOT tile-aligned
    (M % BLOCK_SIZE_M != 0 or N % BLOCK_SIZE_N != 0), to avoid triggering the
    padding split path when it's not needed.

    Returns a "M,N,1" string, or None.
    """
    if not (hasattr(src, "fn") and hasattr(src.fn, "arg_names")):
        return None
    arg_names = src.fn.arg_names
    raw_constants = src.constants if hasattr(src, "constants") else {}

    def _get_constexpr(name):
        """Look up a constexpr value by arg name, trying multiple key forms."""
        if name not in arg_names:
            return None
        idx = arg_names.index(name)
        # src.constants uses tuple keys (idx,) per ASTSource.__init__,
        # but check multiple forms for robustness across versions.
        for key in [(idx,), idx, name]:
            if key in raw_constants:
                return raw_constants[key]
        return None

    m_val = _get_constexpr("M")
    n_val = _get_constexpr("N")
    if m_val is not None and n_val is not None:
        bsm = _get_constexpr("BLOCK_SIZE_M")
        bsn = _get_constexpr("BLOCK_SIZE_N")
        needs_padding = True
        if bsm is not None and bsn is not None:
            needs_padding = (m_val % bsm != 0) or (n_val % bsn != 0)
        if needs_padding:
            return f"{m_val},{n_val},1"
    return None


def written_pointer_args(src) -> "set[int] | None":
    """Positional indices of the pointer arguments a kernel stores to.

    Returns ``None`` when that cannot be established, which callers must read
    as "assume every argument is written". Everything here fails in that
    direction: the cost of a false positive is one copy, and the cost of a
    false negative is a silently discarded result.

    Derived from the kernel's own source rather than from argument order.
    There is no rule in Triton that the output comes last -- ``add_kernel(x, y,
    out, n)`` and ``kernel(out, x, n)`` are both ordinary -- and a kernel may
    have several outputs.

    Recognised: a call to ``tl.store`` or ``tl.atomic_*``, through whatever
    name the kernel imported ``triton.language`` under, whose pointer
    expression names exactly one parameter. Anything else gives up for the
    whole kernel -- a store through a local (``p = C + offs; tl.store(p, v)``),
    a call to another ``@triton.jit`` function, a pointer chosen by control
    flow. Resolving those needs dataflow, and guessing at them is how outputs
    go missing.
    """
    import ast

    fn = getattr(src, "fn", None)
    inner = getattr(fn, "fn", None)
    source = getattr(fn, "src", None)
    names = getattr(fn, "arg_names", None)
    if not source or not names:
        return None
    try:
        tree = ast.parse(textwrap.dedent(source))
    except SyntaxError:
        return None

    # The names this kernel can reach triton.language by. A store is only an
    # intrinsic if it is qualified by one of them: a @triton.jit helper the
    # user happens to have called `store` is a call into code we cannot see,
    # and treating it as an intrinsic would read its *first* argument as the
    # output when the helper may write through any of them.
    tl_aliases = {"tl", "triton.language"}
    for name, value in getattr(inner, "__globals__", {}).items():
        if getattr(value, "__name__", None) == "triton.language":
            tl_aliases.add(name)

    def qualifier(node):
        """Dotted name of a call's qualifier, or None if it is not a name."""
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):
            base = qualifier(node.value)
            return f"{base}.{node.attr}" if base else None
        return None

    # Only pointer arguments, because only they can be the target of a store.
    # A scalar's name turning up in the pointer expression -- `C + tl.arange(0,
    # N)` -- would otherwise read as a second candidate and make every such
    # store look ambiguous.
    _, signature = extract_signature_and_constants(src)
    index = {
        name: i
        for i, name in enumerate(names)
        if isinstance(signature.get(i), str) and signature[i].startswith("*")
    }
    written: set[int] = set()

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue

        if isinstance(node.func, ast.Attribute):
            attr, base = node.func.attr, qualifier(node.func.value)
            is_store = (attr == "store" or attr.startswith("atomic_")) and (
                base in tl_aliases
            )
            opaque = base not in tl_aliases
        else:
            # A bare name: a helper, or an intrinsic imported directly. Either
            # way it is not something this can read, so it is only safe if it
            # cannot store at all.
            is_store = False
            opaque = qualifier(node.func) not in _CANNOT_STORE

        if is_store:
            if not node.args:
                return None
            referenced = {
                index[n.id]
                for n in ast.walk(node.args[0])
                if isinstance(n, ast.Name) and n.id in index
            }
            if len(referenced) != 1:
                return None  # unresolvable, or ambiguous between two arguments
            written |= referenced
        elif opaque:
            return None

    return written


# Bare-name calls that cannot store, so they do not defeat the analysis above.
# Anything else called by bare name is assumed to be able to write anything.
_CANNOT_STORE = frozenset({"range", "len", "min", "max", "abs", "float", "int"})


# -- launch-time specialization of a kernel's linalg module -------------------
#
# The NPU module is compiled for one launch: its host-memory transfers, the
# runtime sequence that issues them and its loops are static. Before lowering
# to AIR, `specialize`
#
# 1. replaces with constants the grid size (triton-shared's three
#    `num_programs` arguments) and the integer arguments whose values reach an
#    operand that must be static (`STATIC_SEGMENTS`);
# 2. simplifies with the integer range analysis, which removes, for example,
#    a mask on a loop's induction variable that always holds;
# 3. evaluates each operand that must be static but is still computed, for
#    every program id of the grid and every iteration of the loops around it,
#    and replaces it with a constant if it takes a single value. Otherwise it
#    stays computed (`driver.normalize_boundary` may handle it).
#
# An argument used only in the cores' arithmetic stays an argument, so new
# values of it do not cause a recompile.


# The operands the compiled module needs static: the offsets, sizes and strides
# of host-memory accesses (memref.reinterpret_cast of an argument), the sizes
# and strides of other views and buffers, and loop bounds. Given as operand
# segment indices for ops with segment sizes, as operand positions for those
# without.
STATIC_SEGMENTS = {
    "memref.reinterpret_cast": (1, 2, 3),  # source, offsets, sizes, strides
    "memref.subview": (2, 3),
    "tensor.extract_slice": (2, 3),
    "tensor.insert_slice": (3, 4),  # source, dest, offsets, sizes, strides
    "memref.alloc": (0,),  # dynamic sizes, symbols
}
STATIC_OPERANDS = {"scf.for": (0, 1, 2)}  # lower bound, upper bound, step
STATIC_ALL_OPERANDS = ("tensor.empty",)

# The operands `fold_uniform` tries to fold: sizes, strides, loop bounds and
# conditions. Offsets are left out: they vary per program and are resolved
# per program when the launch is lowered.
UNIFORM_SEGMENTS = {
    "memref.reinterpret_cast": (2, 3),
    "memref.subview": (2, 3),
    "tensor.extract_slice": (2, 3),
    "tensor.insert_slice": (3, 4),
    "memref.alloc": (0,),
}
UNIFORM_OPERANDS = {"scf.for": (0, 1, 2), "scf.if": (0,)}

#: triton-shared appends these to a kernel function's arguments, in this order
GRID_ARGS = 6  # num_programs x, y, z, then program_id x, y, z

#: upper bound on the op evaluations `fold_uniform` spends on one operand
EVAL_BUDGET = 1 << 20


def _segment_of(op, n):
    seg = [int(x) for x in op.attributes["operandSegmentSizes"]]
    start = 0
    for i, size in enumerate(seg):
        if start <= n < start + size:
            return i
        start += size
    return None


def _in(op, n, segments, operands, all_operands=()):
    name = op.name
    if name in all_operands:
        return True
    if name in operands:
        return n in operands[name]
    if name in segments:
        return _segment_of(op, n) in segments[name]
    return False


def _is_static_use(use):
    """Whether operand `use` of its owner must be static (STATIC_SEGMENTS)."""
    return _in(
        use.owner.operation,
        use.operand_number,
        STATIC_SEGMENTS,
        STATIC_OPERANDS,
        STATIC_ALL_OPERANDS,
    )


def _reaches_static(value):
    """Whether `value` reaches an operand that must be static, directly or
    through arith ops and the iteration arguments of scf.for loops."""
    todo, seen = [value], set()
    while todo:
        v = todo.pop()
        if v in seen:
            continue
        seen.add(v)
        for use in v.uses:
            if _is_static_use(use):
                return True
            owner = use.owner.operation
            n = use.operand_number
            if owner.name.startswith("arith."):
                todo.extend(owner.results)
            elif owner.name == "scf.for" and n >= 3:
                # An iteration argument's start: the argument and the result.
                todo.append(owner.regions[0].blocks[0].arguments[n - 2])
                todo.append(owner.results[n - 3])
            elif owner.name == "scf.yield" and owner.parent.name == "scf.for":
                loop = owner.parent
                todo.append(loop.regions[0].blocks[0].arguments[n + 1])
                todo.append(loop.results[n])
    return False


def _kernel_func(module):
    """The kernel function of `module`, or None."""
    from .fused_device import _entry

    try:
        return _entry(module)
    except StopIteration:
        return None


def static_params(func):
    """The positions of the integer arguments of `func` that reach an operand
    that must be static."""
    args = func.regions[0].blocks[0].arguments
    return [
        i
        for i, a in enumerate(args)
        if isinstance(a.type, IntegerType) and _reaches_static(a)
    ]


def _computed_uniform_operands(func):
    """The operands in UNIFORM_SEGMENTS / UNIFORM_OPERANDS of `func` that are
    not constants, with their ops and operand numbers."""
    out = []

    def visit(op):
        op = op.operation
        for n, v in enumerate(op.operands):
            if not _in(op, n, UNIFORM_SEGMENTS, UNIFORM_OPERANDS):
                continue
            if isinstance(v, OpResult) and v.owner.operation.name == "arith.constant":
                continue
            out.append((v, op, n))
        for region in op.regions:
            for b in region.blocks:
                for inner in b.operations:
                    visit(inner)

    for op in func.regions[0].blocks[0].operations:
        visit(op)
    return out


_static_params_cache = {}


def kernel_static_params(asm_src):
    """`static_params` of the kernel function in `asm_src`, and whether it has
    a size, stride or condition that must be static but is computed. Cached.
    A kernel with neither needs no specialization."""
    if asm_src not in _static_params_cache:
        with Context():
            m = Module.parse(asm_src.decode("utf-8"))
            func = _kernel_func(m)
            if func is None:
                _static_params_cache[asm_src] = ([], False)
            else:
                _static_params_cache[asm_src] = (
                    static_params(func),
                    bool(_computed_uniform_operands(func)),
                )
    return _static_params_cache[asm_src]


# -- evaluating the scalar computation of a program -------------------------


class _Unknown(Exception):
    """A value `_Eval` does not compute: an op it does not know, a value read
    from memory, a non-scalar loop-carried value, the budget spent."""


def _width(t):
    if isinstance(t, IndexType):
        return 64
    if isinstance(t, IntegerType):
        return t.width
    raise _Unknown(f"type {t}")


def _wrap(v, w):
    """`v` as a signed integer of `w` bits."""
    v &= (1 << w) - 1
    return v - (1 << w) if w > 1 and v >> (w - 1) else v


def _unsigned(v, w):
    return v & ((1 << w) - 1)


def _tdiv(a, b):
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b >= 0) else -q


_CMP = {
    0: lambda a, b, w: a == b,  # eq
    1: lambda a, b, w: a != b,  # ne
    2: lambda a, b, w: a < b,  # slt
    3: lambda a, b, w: a <= b,  # sle
    4: lambda a, b, w: a > b,  # sgt
    5: lambda a, b, w: a >= b,  # sge
    6: lambda a, b, w: _unsigned(a, w) < _unsigned(b, w),  # ult
    7: lambda a, b, w: _unsigned(a, w) <= _unsigned(b, w),  # ule
    8: lambda a, b, w: _unsigned(a, w) > _unsigned(b, w),  # ugt
    9: lambda a, b, w: _unsigned(a, w) >= _unsigned(b, w),  # uge
}


class _Eval:
    """The integer value of an SSA value of the kernel function, given the
    values of its arguments, loop induction variables and scalar loop-carried
    values in `env` ({Value: int})."""

    def __init__(self, env, budget):
        self.env = env
        self.budget = budget

    def __call__(self, v):
        if v in self.env:
            return self.env[v]
        if not isinstance(v, OpResult):
            raise _Unknown("an argument without a value")
        self.budget[0] -= 1
        if self.budget[0] < 0:
            raise _Unknown("budget")
        op = v.owner.operation
        x = self._op(op, v)
        self.env[v] = x
        return x

    def _op(self, op, v):
        name = op.name
        if name == "arith.constant":
            attr = op.attributes["value"]
            if not isinstance(attr, IntegerAttr):
                raise _Unknown("a non-integer constant")
            return attr.value
        if name == "memref.dim":
            return self._dim(op.operands[0], self(op.operands[1]))
        if name == "affine.apply":
            amap = AffineMapAttr(op.attributes["map"]).value
            xs = [self(x) for x in op.operands]
            return _affine(amap.results[0], xs[: amap.n_dims], xs[amap.n_dims :])
        w = _width(v.type)
        if name in ("arith.index_cast", "arith.extsi", "arith.trunci"):
            return _wrap(self(op.operands[0]), w)
        if name in ("arith.index_castui", "arith.extui"):
            src = op.operands[0]
            return _wrap(_unsigned(self(src), _width(src.type)), w)
        if name == "arith.select":
            return (
                self(op.operands[1]) if self(op.operands[0]) else self(op.operands[2])
            )
        if name == "arith.cmpi":
            a, b = (self(x) for x in op.operands)
            pred = op.attributes["predicate"].value
            return int(_CMP[pred](a, b, _width(op.operands[0].type)))
        a, b = (self(x) for x in op.operands) if len(op.operands) == 2 else (0, 0)
        if name == "arith.addi":
            return _wrap(a + b, w)
        if name == "arith.subi":
            return _wrap(a - b, w)
        if name == "arith.muli":
            return _wrap(a * b, w)
        if name in ("arith.divsi", "arith.remsi", "arith.ceildivsi"):
            if b == 0:
                raise _Unknown("division by zero")
            q = _tdiv(a, b)
            if name == "arith.divsi":
                return _wrap(q, w)
            if name == "arith.remsi":
                return _wrap(a - q * b, w)
            return _wrap(q + (1 if q * b != a and (a > 0) == (b > 0) else 0), w)
        if name == "arith.floordivsi":
            if b == 0:
                raise _Unknown("division by zero")
            return _wrap(a // b, w)
        if name in ("arith.divui", "arith.remui"):
            ua, ub = _unsigned(a, w), _unsigned(b, w)
            if ub == 0:
                raise _Unknown("division by zero")
            return _wrap(ua // ub if name == "arith.divui" else ua % ub, w)
        if name == "arith.minsi":
            return min(a, b)
        if name == "arith.maxsi":
            return max(a, b)
        if name == "arith.minui":
            return a if _unsigned(a, w) <= _unsigned(b, w) else b
        if name == "arith.maxui":
            return a if _unsigned(a, w) >= _unsigned(b, w) else b
        if name == "arith.andi":
            return _wrap(a & b, w)
        if name == "arith.ori":
            return _wrap(a | b, w)
        if name == "arith.xori":
            return _wrap(a ^ b, w)
        if name in ("arith.shli", "arith.shrsi", "arith.shrui"):
            if not 0 <= b < w:
                raise _Unknown("a shift by the width or more")
            if name == "arith.shli":
                return _wrap(a << b, w)
            if name == "arith.shrsi":
                return _wrap(a >> b, w)
            return _wrap(_unsigned(a, w) >> b, w)
        raise _Unknown(name)

    def _dim(self, view, i):
        """Size `i` of memref `view`: from its type, or if dynamic, from the
        sizes of the reinterpret_cast or subview that made it."""
        if not isinstance(view.type, MemRefType):
            raise _Unknown("a size of an unranked buffer")
        shape = MemRefType(view.type).shape
        if shape[i] != ShapedType.get_dynamic_size():
            return shape[i]
        op = view.owner.operation if isinstance(view, OpResult) else None
        if op is None or op.name not in ("memref.reinterpret_cast", "memref.subview"):
            raise _Unknown("a size of a buffer")
        if len(op.attributes["static_sizes"]) != len(shape):
            raise _Unknown("a size of a rank-reducing view")
        dyn = _segment_operands(op, 2)
        n = sum(
            1
            for s in list(op.attributes["static_sizes"])[:i]
            if s == ShapedType.get_dynamic_size()
        )
        return self(op.operands[dyn[n]])


def _segment_operands(op, seg):
    """The operand positions of segment `seg` of `op`."""
    sizes = [int(x) for x in op.attributes["operandSegmentSizes"]]
    start = sum(sizes[:seg])
    return list(range(start, start + sizes[seg]))


def _enclosing_loops(op, func_op):
    """The scf.for ops around `op` inside `func_op`, outermost first."""
    loops = []
    p = op.parent
    while p is not None and p != func_op:
        if p.name == "scf.for":
            loops.append(p)
        elif p.name not in ("scf.if",):
            # (a region the evaluation does not step through)
            raise _Unknown(f"inside {p.name}")
        p = p.parent
    return loops[::-1]


def each_point(use_op, func_op, grid_env, programs, budget, visit):
    """Call `visit(ev)` with an `_Eval` for every program in `programs` and
    every iteration of the loops around `use_op`, until it returns True."""
    loops = _enclosing_loops(use_op, func_op)

    def run(depth, env):
        if depth == len(loops):
            return visit(_Eval(env, budget))
        loop = loops[depth]
        ev = _Eval(env, budget)
        lb, ub, step = (ev(loop.operands[i]) for i in range(3))
        if step <= 0:
            raise _Unknown("a loop step that is not positive")
        body = loop.regions[0].blocks[0]
        iv, carried = body.arguments[0], list(body.arguments)[1:]
        inits = list(loop.operands)[3:]
        state = []
        for init, arg in zip(inits, carried):
            state.append(
                ev(init) if isinstance(arg.type, (IntegerType, IndexType)) else None
            )
        yield_op = list(body.operations)[-1].operation
        for i in range(lb, ub, step):
            inner = dict(env)
            inner[iv] = i
            for arg, s in zip(carried, state):
                if s is not None:
                    inner[arg] = s
            if run(depth + 1, inner):
                return True
            nxt = _Eval(dict(inner), budget)
            state = [
                nxt(y) if s is not None else None
                for y, s in zip(yield_op.operands, state)
            ]
        return False

    for pid in programs:
        env = dict(grid_env)
        env.update(pid)
        if run(0, env):
            return


def grid_programs(func, grid):
    """For triton-shared's grid arguments of `func` and grid `grid`: the
    `num_programs` values ({argument: int}), and the program ids of every
    program ([{argument: int}])."""
    args = list(func.regions[0].blocks[0].arguments)
    num_args = args[-GRID_ARGS : -GRID_ARGS // 2]
    pid_args = args[-GRID_ARGS // 2 :]
    grid_env = {a: g for a, g in zip(num_args, grid)}
    programs = [
        {a: p for a, p in zip(pid_args, pids)}
        for pids in itertools.product(*(range(g) for g in grid))
    ]
    return grid_env, programs


def _values(v, use_op, func_op, grid_env, programs, budget):
    """The set of values `v` takes at `use_op`: for every program and every
    iteration of the loops around `use_op`."""
    seen = set()

    def visit(ev):
        seen.add(ev(v))
        return len(seen) > 1

    each_point(use_op, func_op, grid_env, programs, budget, visit)
    return seen


def fold_uniform(func, grid):
    """Replace each operand of `func` in UNIFORM_SEGMENTS / UNIFORM_OPERANDS
    that is not constant but takes one value over every program of `grid` and
    every iteration of its loops by that constant. Returns how many it
    replaced."""
    block = func.regions[0].blocks[0]
    if len(block.arguments) < GRID_ARGS:
        return 0
    grid_env, programs = grid_programs(func, grid)
    func_op = func.operation
    # A value is uniform at a use, where its values are taken: the same value
    # can take others at another use (one in a loop some iterations skip).
    folded = []
    for v, op, n in _computed_uniform_operands(func):
        try:
            vals = _values(v, op, func_op, grid_env, programs, [EVAL_BUDGET])
        except _Unknown:
            continue
        if len(vals) == 1:
            folded.append((op, n, v.type, vals.pop()))

    with InsertionPoint.at_block_begin(block), Location.unknown():
        from air.dialects import arith

        for op, n, t, x in folded:
            op.operands[n] = arith.ConstantOp(t, IntegerAttr.get(t, x)).result
    return len(folded)


def _affine(e, dims, syms):
    from air.ir import (
        AffineAddExpr,
        AffineCeilDivExpr,
        AffineConstantExpr,
        AffineDimExpr,
        AffineFloorDivExpr,
        AffineModExpr,
        AffineMulExpr,
        AffineSymbolExpr,
    )

    if isinstance(e, AffineConstantExpr):
        return e.value
    if isinstance(e, AffineDimExpr):
        return dims[e.position]
    if isinstance(e, AffineSymbolExpr):
        return syms[e.position]
    for cls, f in (
        (AffineAddExpr, lambda x, y: x + y),
        (AffineMulExpr, lambda x, y: x * y),
        (AffineModExpr, lambda x, y: x % y),
        (AffineFloorDivExpr, lambda x, y: x // y),
        (AffineCeilDivExpr, lambda x, y: -(-x // y)),
    ):
        if isinstance(e, cls):
            return f(_affine(e.lhs, dims, syms), _affine(e.rhs, dims, syms))
    raise ValueError(f"can't evaluate {e}")


_PIPELINE = (
    "builtin.module(canonicalize,cse,func.func(int-range-optimizations),"
    "canonicalize,cse)"
)


def specialize(asm_src, values, grid):
    """`asm_src` with the kernel function's arguments in `values` ({position:
    int}) and its `num_programs` arguments replaced by constants, simplified,
    and its operands that take one value over grid `grid` replaced by that
    value (see the module's doc). The function keeps its signature."""
    with Context() as ctx:
        m = Module.parse(asm_src.decode("utf-8"))
        func = _kernel_func(m)
        if func is None:
            return asm_src
        from .superkernel import _bind_constants

        n = len(func.regions[0].blocks[0].arguments)
        consts = dict(values)
        if n >= GRID_ARGS:
            for k, g in enumerate(grid):
                consts[n - GRID_ARGS + k] = g
        _bind_constants(m, [consts.get(i) for i in range(n)])
        pm = air.passmanager.PassManager.parse(_PIPELINE, context=ctx)
        pm.run(m.operation)
        if fold_uniform(_kernel_func(m), grid):
            pm.run(m.operation)
        return str(m).encode("utf-8")
