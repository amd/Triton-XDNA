# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""f16 conversions for AIE cores, which have no f16 arithmetic: conversions
between f16 and wider floats become integer operations on the bits.

The core compiler does not lower an f16 `arith.truncf` / `arith.extf`
correctly (it gives wrong values without an error), so none may reach it.
The conversions are emitted as scalar code. After the schedule,
`emulate_f16`

- retypes an f16 tile in a core's memory to bf16 and converts it in place
  right after each DMA that fills it, when the core reads it only into a
  contraction (`vector.contract` of its `arith.extf` to f32), so that the
  product runs on the bf16 MAC;
- converts the remaining `truncf f32 -> f16` and `extf f16 -> f32` element by
  element.

f32 -> f16 rounds to nearest even; values past the f16 range become inf, those
below its normal range 0, NaN becomes inf. f16 -> bf16 rounds to nearest even.
f16 -> f32 is exact for normal values. f16 subnormals read as 0.
"""

from air.ir import (
    BF16Type,
    F16Type,
    F32Type,
    IndexType,
    InsertionPoint,
    IntegerAttr,
    IntegerType,
    MemRefType,
    VectorType,
)


def _elem(t):
    return t.element_type if isinstance(t, (VectorType, MemRefType)) else t


class _Ops:
    """Scalar integer operations, built at the current insertion point."""

    def __init__(self):
        from air.dialects import arith

        self.a = arith
        self.i16 = IntegerType.get_signless(16)
        self.i32 = IntegerType.get_signless(32)

    def c(self, value, t=None):
        t = t or self.i32
        return self.a.ConstantOp(t, IntegerAttr.get(t, value)).result

    def __getattr__(self, name):
        a = self.a

        def binop(cls):
            return lambda x, y: cls(
                x, y if not isinstance(y, int) else self.c(y)
            ).result

        table = {
            "and_": a.AndIOp,
            "or_": a.OrIOp,
            "add": a.AddIOp,
            "sub": a.SubIOp,
            "shl": a.ShLIOp,
            "shru": a.ShRUIOp,
            "shrs": a.ShRSIOp,
            "min": a.MinSIOp,
            "max": a.MaxSIOp,
        }
        if name in table:
            return binop(table[name])
        raise AttributeError(name)


def _f16_bits_to_bf16_bits(o, h):
    """bf16 bits (i32, low 16) of f16 bits `h` (i32, low 16): nearest even,
    f16 subnormals to 0, inf and NaN kept."""
    em = o.and_(h, 0x7FFF)
    sign = o.and_(h, 0x8000)
    exp = o.shru(em, 10)
    # round the 10-bit mantissa to 7: + 3 + the lowest kept bit, >> 3
    r = o.shru(o.add(o.add(em, 3), o.and_(o.shru(em, 3), 1)), 3)
    # (a NaN's payload must not carry past its exponent; no finite value
    # rounds above 0xf80)
    r = o.min(r, 0xFFF)
    # exponent bias 15 -> 127: + 112 << 7
    r = o.add(r, 112 << 7)
    # 0 for f16 exponent 0 (zero, subnormals)
    r = o.and_(r, o.sub(o.c(0), o.min(exp, 1)))
    # inf / NaN (exponent 31): another 112 << 7 makes the exponent 255
    top = o.max(o.sub(exp, 30), 0)
    r = o.add(r, o.and_(o.c(112 << 7), o.sub(o.c(0), top)))
    # a NaN keeps a mantissa bit (its payload may round away): the quiet bit
    nan = o.and_(top, o.min(o.and_(em, 0x3FF), 1))
    r = o.or_(r, o.and_(o.c(0x40), o.sub(o.c(0), nan)))
    return o.or_(r, sign)


def _f16_bits_to_f32_bits(o, h):
    """f32 bits (i32) of f16 bits `h` (i32, low 16): exact for normal values,
    f16 subnormals to 0, inf and NaN kept."""
    em = o.and_(h, 0x7FFF)
    exp = o.shru(em, 10)
    r = o.add(o.shl(em, 13), 112 << 23)
    r = o.and_(r, o.sub(o.c(0), o.min(exp, 1)))
    r = o.add(r, o.and_(o.c(112 << 23), o.sub(o.c(0), o.max(o.sub(exp, 30), 0))))
    return o.or_(r, o.shl(o.and_(h, 0x8000), 16))


def _f32_bits_to_f16_bits(o, f):
    """f16 bits (i32, low 16) of f32 bits `f` (i32): nearest even, out of
    range to inf, below the normal range to 0."""
    sign = o.and_(o.shru(f, 16), 0x8000)
    mag = o.and_(f, 0x7FFFFFFF)
    # rebias 127 -> 15 (- 112 << 23), round 23 mantissa bits to 10
    h = o.add(o.add(o.sub(mag, 112 << 23), 0xFFF), o.and_(o.shru(mag, 13), 1))
    h = o.min(o.max(o.shrs(h, 13), 0), 0x7C00)
    # below the normal range (exponent field 0 after rounding): 0
    h = o.and_(h, o.sub(o.c(0), o.min(o.shru(h, 10), 1)))
    return o.or_(h, sign)


def _convert_scalar(o, x, kind):
    """`x` converted as `kind`: "f32>f16", "f16>f32" or "f16>bf16" (f16 bits
    held in a bf16-typed value, to bf16)."""
    a = o.a
    if kind == "f32>f16":
        bits = a.BitcastOp(o.i32, x).result
        h = a.TruncIOp(o.i16, _f32_bits_to_f16_bits(o, bits)).result
        return a.BitcastOp(F16Type.get(), h).result
    h = a.ExtUIOp(o.i32, a.BitcastOp(o.i16, x).result).result
    if kind == "f16>f32":
        return a.BitcastOp(F32Type.get(), _f16_bits_to_f32_bits(o, h)).result
    b = a.TruncIOp(o.i16, _f16_bits_to_bf16_bits(o, h)).result
    return a.BitcastOp(BF16Type.get(), b).result


def _convert_elementwise(op, kind):
    """Replace `op` (a truncf / extf) by the conversion of each element."""
    from air.dialects import vector

    x, res = op.operands[0], op.results[0]
    with InsertionPoint(op), op.location:
        o = _Ops()
        t = x.type
        if not isinstance(t, VectorType):
            out = _convert_scalar(o, x, kind)
        else:
            n = 1
            for d in t.shape:
                n *= d
            flat = vector.ShapeCastOp(VectorType.get([n], t.element_type), x).result
            elems = [
                _convert_scalar(o, vector.ExtractOp(flat, [], [i]).result, kind)
                for i in range(n)
            ]
            dst = _elem(res.type)
            out = vector.FromElementsOp(VectorType.get([n], dst), elems).result
            out = vector.ShapeCastOp(res.type, out).result
    res.replace_all_uses_with(out)
    op.erase()


_VIEWS = ("memref.collapse_shape", "memref.expand_shape", "memref.subview")


def _contract_tile(buf):
    """For L1 buffer `buf` (a value in a herd): its DMA writes, the values to
    retype and the reads, if it is filled whole by each of its DMAs and read
    only into contractions (through views, vector.transfer_read and
    vector.shape_cast into an arith.extf that only vector.contract reads).
    None otherwise: a DMA that fills part of it would have the rest
    converted again."""
    dmas, retype, reads, todo = [], [], [], [buf]
    while todo:
        v = todo.pop()
        for use in v.uses:
            op = use.owner.operation
            name = op.name
            if name in _VIEWS:
                retype.extend(op.results)
                todo.extend(op.results)
            elif name == "air.dma_memcpy_nd":
                if v != buf or not _fills_whole(op, use):
                    return None
                dmas.append(op)
            elif name == "memref.dealloc":
                continue
            elif name == "vector.transfer_read" and use.operand_number == 0:
                reads.append(op)
                vals = list(op.results)
                retype.extend(vals)
                while vals:
                    w = vals.pop()
                    for u in w.uses:
                        uo = u.owner.operation
                        if uo.name == "vector.shape_cast":
                            retype.extend(uo.results)
                            vals.extend(uo.results)
                        elif uo.name != "arith.extf" or not all(
                            c.owner.operation.name == "vector.contract"
                            for c in uo.results[0].uses
                        ):
                            return None
            else:
                return None
    return (dmas, retype, reads) if dmas and reads else None


def _fills_whole(dma, use):
    """Whether `use` is the destination of synchronous DMA `dma`, which
    writes the whole of it (no destination pattern)."""
    seg = [int(x) for x in dma.attributes["operandSegmentSizes"]]
    if seg[0] or len(dma.results) or use.operand_number != 0 or any(seg[2:5]):
        return False
    return all(
        len(dma.attributes[a]) == 0
        for a in ("static_dst_offsets", "static_dst_sizes", "static_dst_strides")
        if a in dma.attributes
    )


def _memory_space(t):
    """The integer memory space of memref type `t` (0 without one, -1 if it
    is not an integer)."""
    ms = t.memory_space
    if ms is None:
        return 0
    return IntegerAttr(ms).value if isinstance(ms, IntegerAttr) else -1


def _retype_bf16(v):
    t = v.type
    if isinstance(t, MemRefType):
        v.set_type(MemRefType.get(t.shape, BF16Type.get(), t.layout, t.memory_space))
    elif isinstance(t, VectorType):
        v.set_type(VectorType.get(t.shape, BF16Type.get()))


def _herd_arg(herd, n):
    """The block argument of `herd` for its operand `n`."""
    seg = [int(x) for x in herd.attributes["operandSegmentSizes"]]
    first_kernel = seg[0] + seg[1]
    body = herd.regions[0].blocks[0]
    return body.arguments[2 * seg[1] + (n - first_kernel)]


def _contract_tiles(module):
    """f16 L1 allocations read only into contractions, in every herd they are
    passed to: [(alloc result, [(herd block argument, tile)])]."""
    out = []

    def visit(op):
        op = op.operation
        if op.name == "memref.alloc":
            t = op.results[0].type
            if (
                isinstance(t, MemRefType)
                and isinstance(t.element_type, F16Type)
                and _memory_space(t) == 2
            ):
                alloc, herds, ok = op.results[0], [], True
                for use in alloc.uses:
                    uo = use.owner.operation
                    if uo.name == "memref.dealloc":
                        continue
                    if uo.name != "air.herd":
                        ok = False
                        break
                    arg = _herd_arg(uo, use.operand_number)
                    tile = _contract_tile(arg)
                    if tile is None:
                        ok = False
                        break
                    herds.append((arg, tile))
                if ok and herds:
                    out.append((alloc, herds))
        for region in op.regions:
            for blk in region.blocks:
                for inner in blk.operations:
                    visit(inner)

    for op in module.body.operations:
        visit(op)
    return out


def _new_padding(read):
    """A bf16 constant for the padding operand of `read` (it reads a tile
    holding bf16 bits after the conversion)."""
    from air.dialects import arith
    from air.ir import FloatAttr

    seg = [int(x) for x in read.attributes["operandSegmentSizes"]]
    k = seg[0] + seg[1]
    old = read.operands[k]
    value = 0.0
    owner = old.owner
    if hasattr(owner, "operation") and owner.operation.name == "arith.constant":
        attr = owner.operation.attributes["value"]
        value = FloatAttr(attr).value
    with InsertionPoint(read), read.location:
        c = arith.ConstantOp(BF16Type.get(), FloatAttr.get(BF16Type.get(), value))
    read.operands[k] = c.result


def _convert_buffer_in_place(dma, buf):
    """After `dma`, convert every element of L1 buffer `buf` (bf16-typed,
    holding f16 bits) to bf16, with a loop nest of scalar loads and stores."""
    from air.dialects import arith, memref, scf

    index = IndexType.get()
    ops = [o.operation for o in dma.block.operations]
    at = next(k for k, o in enumerate(ops) if o == dma)
    ip = InsertionPoint(ops[at + 1]) if at + 1 < len(ops) else InsertionPoint(dma.block)

    def const(v):
        return arith.ConstantOp(index, IntegerAttr.get(index, v)).result

    with ip, dma.location:
        c0, c1 = const(0), const(1)

        def nest(dims, ivs):
            if not dims:
                x = memref.LoadOp(buf, ivs).result
                memref.StoreOp(_convert_scalar(_Ops(), x, "f16>bf16"), buf, ivs)
                return
            loop = scf.ForOp(c0, const(dims[0]), c1)
            with InsertionPoint(loop.body):
                nest(dims[1:], ivs + [loop.induction_variable])
                scf.YieldOp([])

        nest(list(MemRefType(buf.type).shape), [])


def emulate_f16(module):
    """Replace the f16 conversions of `module` (see the module doc). Must run
    before air-dependency: the in-place conversions follow their DMAs in
    program order. Returns the number of tiles retyped plus the number of
    conversions rewritten element by element."""
    count = 0
    # Contraction-only tiles: retyped to bf16, converted in place after each
    # DMA that fills them.
    for alloc, herds in _contract_tiles(module):
        _retype_bf16(alloc)
        for arg, (dmas, retype, reads) in herds:
            _retype_bf16(arg)
            for v in retype:
                _retype_bf16(v)
            for read in reads:
                _new_padding(read)
            for dma in dmas:
                _convert_buffer_in_place(dma, arg)
            count += 1

    convs = []

    def visit(op):
        op = op.operation
        name = op.name
        if name in ("arith.truncf", "arith.extf"):
            src, dst = _elem(op.operands[0].type), _elem(op.results[0].type)
            if (
                name == "arith.truncf"
                and isinstance(src, F32Type)
                and isinstance(dst, F16Type)
            ):
                convs.append((op, "f32>f16"))
            if (
                name == "arith.extf"
                and isinstance(src, F16Type)
                and isinstance(dst, F32Type)
            ):
                convs.append((op, "f16>f32"))
        for region in op.regions:
            for blk in region.blocks:
                for inner in blk.operations:
                    visit(inner)

    for op in module.body.operations:
        visit(op)
    for op, kind in convs:
        _convert_elementwise(op, kind)
        count += 1
    return count
