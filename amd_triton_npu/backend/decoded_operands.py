# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""Matmul operands the kernel computes from what it loads, such as
``tl.dot_scaled``'s: triton-shared decodes each operand (an e2m1 value of a
byte, or an fp8 value, times the scale of its block along K) with one
``linalg.generic`` over the operand's elements, which the matmul reads.

The cores compute that decode, per K step, into the tile the matmul reads.
Here, before the matmul schedule, each such generic is rewritten to write the
operand in the order of the schedule's packs, followed by an unpack:

  A (M x K):  D[K/8][M/8][8][8],  A[m, k] = D[k / 8, m / 8, m % 8, k % 8]
  B (K x N):  D[N/8][K/8][8][8],  B[k, n] = D[n / 8, k / 8, k % 8, n % 8]
              (D[n / 8, k / 8, n % 8, k % 8] when B's K is contiguous)

The schedule's pack of the unpack folds away, so the decode is what produces
the packed operand: the schedule tiles it with the packed matmul and runs it on
the cores, with its inputs copied to L1.

A decode input that the kernel reshaped and transposed after loading it (the
scales of tutorial 10, reshaped to 7-D, permuted and reshaped back) is read
where it was loaded, through the composed index map, so the shuffle costs
nothing on the cores. The maps hold `floordiv` and `mod` by constants; a tile
of the decode reads the right elements as long as its offsets are multiples of
those constants, as the schedule's tiles of whole 8x8 blocks, a scale block
along K at a time, are.
"""

PACK = 8

# The attribute marking a decode, by matmul operand.
DECODED = ("decoded_lhs", "decoded_rhs")


def _name(op):
    return op.operation.name


def _producer(value):
    from air.ir import OpResult

    return value.owner if isinstance(value, OpResult) else None


def _static_shape(value):
    from air.ir import RankedTensorType

    return list(RankedTensorType(value.type).shape)


def _ints(attr):
    from air.ir import ArrayAttr

    return [int(str(a).split(":")[0]) for a in ArrayAttr(attr)]


def _reassociation(op):
    from air.ir import ArrayAttr

    return [_ints(g) for g in ArrayAttr(op.attributes["reassociation"])]


class _Bits:
    """An index as bit fields of the packed operand's indices: the sum of
    ((d >> lo) & (2^n - 1)) << shift over fields (d, lo, n, shift), the fields'
    bits disjoint. Every size the views and maps here divide or multiply by
    is a power of two, so these are exact; `expr` writes a field in the only
    forms the tiling of a linalg op accepts on a tiled dim, a dim floordiv or
    mod a constant."""

    def __init__(self, fields):
        self.fields = [f for f in fields if f[2] > 0]

    @staticmethod
    def dim(d, size):
        return _Bits([(d, 0, _log2(size), 0)])

    def __add__(self, other):
        return _Bits(self.fields + other.fields)

    def shl(self, s):
        return _Bits([(d, lo, n, sh + s) for d, lo, n, sh in self.fields])

    def shr(self, s):
        out = []
        for d, lo, n, sh in self.fields:
            if sh >= s:
                out.append((d, lo, n, sh - s))
            elif sh + n > s:
                out.append((d, lo + s - sh, n - (s - sh), 0))
        return _Bits(out)

    def low(self, s):
        return _Bits(
            [(d, lo, min(n, s - sh), sh) for d, lo, n, sh in self.fields if sh < s]
        )

    def expr(self, sizes):
        from air.ir import AffineConstantExpr, AffineDimExpr, AffineExpr

        e = AffineConstantExpr.get(0)
        for d, lo, n, sh in self.fields:
            x = AffineDimExpr.get(d)
            whole = _log2(sizes[d])
            if lo == 0 and n >= whole:
                f = x
            elif lo == 0:
                f = AffineExpr.get_mod(x, AffineConstantExpr.get(1 << n))
            elif lo + n >= whole:
                f = AffineExpr.get_floor_div(x, AffineConstantExpr.get(1 << lo))
            else:
                f = AffineExpr.get_floor_div(
                    x, AffineConstantExpr.get(1 << lo)
                ) - AffineExpr.get_floor_div(
                    x, AffineConstantExpr.get(1 << (lo + n))
                ) * (
                    1 << n
                )
            e = e + f * (1 << sh)
        return e


def _log2(x):
    if x <= 0 or x & (x - 1):
        raise _NotPow2(x)
    return x.bit_length() - 1


class _NotPow2(Exception):
    pass


def _bits_of(expr, dims):
    """`expr`, an AffineExpr of the operand's (row, col) indices, as _Bits of
    the packed indices (`dims`, the _Bits of row and col)."""
    from air.ir import (
        AffineAddExpr,
        AffineConstantExpr,
        AffineDimExpr,
        AffineFloorDivExpr,
        AffineModExpr,
        AffineMulExpr,
    )

    expr = expr.maybe_downcast()
    if isinstance(expr, AffineDimExpr):
        return dims[expr.position]
    if isinstance(expr, AffineAddExpr):
        return _bits_of(expr.lhs, dims) + _bits_of(expr.rhs, dims)
    for kind, op in (
        (AffineMulExpr, "mul"),
        (AffineFloorDivExpr, "div"),
        (AffineModExpr, "mod"),
    ):
        if isinstance(expr, kind):
            rhs = expr.rhs.maybe_downcast()
            if not isinstance(rhs, AffineConstantExpr):
                raise _NotPow2(0)
            k = _log2(rhs.value)
            x = _bits_of(expr.lhs, dims)
            return x.shl(k) if op == "mul" else x.shr(k) if op == "div" else x.low(k)
    if isinstance(expr, AffineConstantExpr) and expr.value == 0:
        return _Bits([])
    raise _NotPow2(0)


def _bits_through_views(value, idx):
    """As `_read_through_views`, on _Bits."""
    from air.ir import DenseI64ArrayAttr

    while True:
        op = _producer(value)
        if op is None:
            return value, idx
        name = _name(op)
        if name == "tensor.collapse_shape":
            src = op.operands[0]
            shape = _static_shape(src)
            out = [None] * len(shape)
            for x, group in zip(idx, _reassociation(op)):
                stride = 0
                for j in reversed(group):
                    out[j] = x.shr(stride).low(_log2(shape[j]))
                    stride += _log2(shape[j])
            value, idx = src, out
        elif name == "tensor.expand_shape":
            out_shape = _static_shape(op.results[0])
            out = []
            for group in _reassociation(op):
                x, stride = _Bits([]), 0
                for j in reversed(group):
                    x = x + idx[j].shl(stride)
                    stride += _log2(out_shape[j])
                out.append(x)
            value, idx = op.operands[0], out
        elif name == "linalg.transpose":
            perm = list(DenseI64ArrayAttr(op.attributes["permutation"]))
            out = [None] * len(perm)
            for i, p in enumerate(perm):
                out[p] = idx[i]
            value, idx = op.operands[0], out
        else:
            return value, idx


def _read_through_views(value, exprs):
    """(value, exprs) with each expand_shape, collapse_shape and transpose
    that produced `value` undone: the tensor they were made from, and the
    index into it of the element `exprs` index."""
    from air.ir import AffineConstantExpr, AffineExpr, DenseI64ArrayAttr

    def const(c):
        return AffineConstantExpr.get(c)

    while True:
        op = _producer(value)
        if op is None:
            return value, exprs
        name = _name(op)
        if name == "tensor.collapse_shape":
            # An index of the collapsed dim, delinearized over its group.
            src = op.operands[0]
            shape = _static_shape(src)
            out = [None] * len(shape)
            for e, group in zip(exprs, _reassociation(op)):
                stride = 1
                for k in reversed(range(len(group))):
                    j = group[k]
                    x = e if stride == 1 else AffineExpr.get_floor_div(e, const(stride))
                    out[j] = x if k == 0 else AffineExpr.get_mod(x, const(shape[j]))
                    stride *= shape[j]
            value, exprs = src, out
        elif name == "tensor.expand_shape":
            # The group's indices, linearized.
            out_shape = _static_shape(op.results[0])
            out = []
            for group in _reassociation(op):
                e, stride = const(0), 1
                for j in reversed(group):
                    e = e + exprs[j] * stride
                    stride *= out_shape[j]
                out.append(e)
            value, exprs = op.operands[0], out
        elif name == "linalg.transpose":
            # result[i] is input[perm[i]].
            perm = list(DenseI64ArrayAttr(op.attributes["permutation"]))
            out = [None] * len(perm)
            for i, p in enumerate(perm):
                out[p] = exprs[i]
            value, exprs = op.operands[0], out
        else:
            return value, exprs


def _is_decode(op):
    from air.ir import AffineMap, AffineMapAttr, ArrayAttr, RankedTensorType

    if op is None or _name(op) != "linalg.generic" or len(op.results) != 1:
        return False
    # (the rewrite replaces the decode's one use, the matmul's operand)
    if len(list(op.results[0].uses)) != 1:
        return False
    out = RankedTensorType(op.results[0].type)
    if out.rank != 2 or str(out.element_type) != "bf16":
        return False
    if any(
        "parallel" not in str(t) for t in ArrayAttr(op.attributes["iterator_types"])
    ):
        return False
    maps = [AffineMapAttr(m).value for m in ArrayAttr(op.attributes["indexing_maps"])]
    if maps[-1] != AffineMap.get_identity(2):
        return False
    # It reads what the kernel loaded through other maps than the identity:
    # a byte for two values, a scale for a block. (An operand only converted
    # elementwise, as `a.to(tl.bfloat16)` gives, is not a decode.)
    return any(m != AffineMap.get_identity(2) for m in maps[:-1])


def decoded_operands(module):
    """The matmul's operands whose decode `rewrite` puts in packed order: for
    A and B, the element types of the tensors the decode reads (empty: not
    decoded); None for a module without such a matmul."""
    from air.ir import RankedTensorType

    found = None
    for op in _walk(module.operation):
        if _name(op) == "linalg.matmul":
            if found is not None:
                return None
            found = tuple(
                (
                    tuple(
                        str(RankedTensorType(v.type).element_type)
                        for v in p.operands[: len(p.operands) - 1]
                    )
                    if _is_decode(p)
                    else ()
                )
                for p in (_producer(op.operands[i]) for i in (0, 1))
            )
    return found if found and any(found) else None


def _walk(op):
    for region in op.regions:
        for block in region.blocks:
            for o in block.operations:
                yield o
                yield from _walk(o)


def rewrite(module, b_k_contiguous=False):
    """Rewrite the decodes feeding the module's matmul into the packed order of
    its operands (see the module's doc). Returns, for A and B, the tile sizes
    a core decodes the operand by (empty: not decoded), and for each of the
    decode's inputs whether it is a view of what the kernel loaded, or for an
    input whose conversion moved into a generic of its own, (that generic's
    tile sizes, whether its input is such a view); None for a module without
    such a matmul."""
    from air.dialects import linalg, tensor
    from air.ir import (
        AffineConstantExpr,
        AffineDimExpr,
        AffineMap,
        AffineMapAttr,
        ArrayAttr,
        Attribute,
        BF16Type,
        DenseI64ArrayAttr,
        InsertionPoint,
        IntegerAttr,
        IndexType,
        Operation,
        RankedTensorType,
        UnitAttr,
    )

    flags = decoded_operands(module)
    if flags is None:
        return None
    matmul = next(o for o in _walk(module.operation) if _name(o) == "linalg.matmul")
    tiles, views = [(), ()], [(), ()]
    for idx in (0, 1):
        if not flags[idx]:
            continue
        old = _producer(matmul.operands[idx])
        rows, cols = _static_shape(old.results[0])
        assert rows % PACK == 0 and cols % PACK == 0, (rows, cols)
        d = [AffineDimExpr.get(i) for i in range(4)]
        if idx == 0:
            # A: [K/8][M/8][8][8]
            r, c = d[1] * PACK + d[2], d[0] * PACK + d[3]
            inner = [0, 1]
            inner_r, inner_c = (2, PACK), (3, PACK)
        elif b_k_contiguous:
            # B, K contiguous: [N/8][K/8][8 (n)][8 (k)]
            r, c = d[1] * PACK + d[3], d[0] * PACK + d[2]
            inner = [1, 0]
            inner_r, inner_c = (3, PACK), (2, PACK)
        else:
            # B: [N/8][K/8][8 (k)][8 (n)]
            r, c = d[1] * PACK + d[2], d[0] * PACK + d[3]
            inner = [0, 1]
            inner_r, inner_c = (2, PACK), (3, PACK)
        to_logical = AffineMap.get(4, 0, [r, c])
        shape = [cols // PACK, rows // PACK, PACK, PACK]

        maps = [
            AffineMapAttr(m).value for m in ArrayAttr(old.attributes["indexing_maps"])
        ]
        ins, in_maps, in_bits = [], [], []
        for v, m in zip(old.operands[: len(maps) - 1], maps[:-1]):
            try:
                # (row, col) of the operand from the packed indices
                logical = [
                    _Bits.dim(1, rows // PACK).shl(3) + _Bits.dim(*inner_r),
                    _Bits.dim(0, cols // PACK).shl(3) + _Bits.dim(*inner_c),
                ]
                base, fields = _bits_through_views(
                    v, [_bits_of(e, logical) for e in m.results]
                )
                exprs = [x.expr(shape) for x in fields]
                for x in _static_shape(base):
                    _log2(x)
            except _NotPow2:
                exprs = [e.compose(to_logical) for e in m.results]
                base, exprs = _read_through_views(v, exprs)
                fields = None
            # (a tile whose memory holds it column by column, as B's bytes
            # under a transposed view: filled in that order, a buffer of the
            # transposed shape, so that its DMAs move runs of bytes and not
            # single ones, which they cannot; read transposed)
            if len(exprs) == 2:
                from .driver import _column_major_tile, _transpose_b

                chain = _column_major_tile(base)
                if chain is not None:
                    with old.location:
                        _transpose_b(chain)
                    exprs = [exprs[1], exprs[0]]
                    if fields is not None:
                        fields = [fields[1], fields[0]]
            ins.append(base)
            in_maps.append(AffineMap.get(4, 0, exprs))
            in_bits.append(fields)

        # Where every input is read through bit fields of the packed indices,
        # the decode's dims within a block are split at the fields' bounds,
        # and each input is viewed with a dim per field within a block. A
        # core decodes a block at a time: with the dims of blocks tiled to one
        # and dropped, every input is read through a projected permutation,
        # which the cores' vectorization needs.
        dims = [[(d, 0, _log2(shape[d]))] for d in range(4)]
        if all(f is not None for f in in_bits):
            for d in (2, 3):
                cuts = {0, _log2(shape[d])}
                for fields in in_bits:
                    for x in fields:
                        for fd, lo, n, _ in x.fields:
                            if fd == d:
                                cuts |= {lo, lo + n}
                cuts = sorted(cuts, reverse=True)
                dims[d] = [(d, lo, hi - lo) for hi, lo in zip(cuts, cuts[1:])]
        split = [seg for segs in dims for seg in segs]
        sizes = [1 << n for _, _, n in split]
        split_shape = sizes if len(split) > 4 else None
        # (a block's first dim halved: a tile of 32 elements, the cores'
        # vectors of 16-bit ones)
        outer_segs = dims[0] + dims[1]
        block_segs = [seg for segs in dims[2:] for seg in segs]
        tiles[idx] = (1,) * len(outer_segs) + (max(1, (1 << block_segs[0][2]) // 2),)
        if split_shape:

            def on_split(bits):
                out = []
                for d, lo, n, sh in bits.fields:
                    for k, (sd, slo, sn) in enumerate(split):
                        a, b = max(lo, slo), min(lo + n, slo + sn)
                        if sd == d and a < b:
                            out.append((k, a - slo, b - a, sh + a - lo))
                return _Bits(out)

            in_block = [k for k, (d, _, _) in enumerate(split) if d >= 2]
            for j, fields in enumerate(in_bits):
                fields = [on_split(x) for x in fields]
                view, groups, exprs = [], [], []
                for size, x in zip(_static_shape(ins[j]), fields):
                    if size == 1:
                        # (a unit dim, as a scale's along a K of 32, stays)
                        groups.append([len(view)])
                        view.append(1)
                        exprs.append(AffineConstantExpr.get(0))
                        continue
                    cuts = {0, _log2(size)}
                    for k, _, n, sh in x.fields:
                        if k in in_block:
                            cuts |= {sh, sh + n}
                    cuts = sorted(c for c in cuts if c <= _log2(size))[::-1]
                    groups.append(list(range(len(view), len(view) + len(cuts) - 1)))
                    for hi, lo in zip(cuts, cuts[1:]):
                        view.append(1 << (hi - lo))
                        exprs.append(x.shr(lo).low(hi - lo).expr(sizes))
                if len(view) != len(fields):
                    with InsertionPoint(old), old.location:
                        ins[j] = tensor.ExpandShapeOp(
                            RankedTensorType.get(
                                view, RankedTensorType(ins[j].type).element_type
                            ),
                            ins[j],
                            groups,
                            [],
                            view,
                        ).result
                in_maps[j] = AffineMap.get(len(split), 0, exprs)

        # The inputs in the order they are filled (the kernel's loads): a
        # core takes its copies of them in this order, and a channel that
        # carries several of them in turn delivers them in the order they
        # were filled.
        order = sorted(range(len(ins)), key=lambda j: _fill_position(module, ins[j]))
        ins = [ins[j] for j in order]
        views[idx] = tuple(
            _producer(v) is not None and _name(_producer(v)) == "tensor.expand_shape"
            for v in ins
        )
        in_maps = [in_maps[j] for j in order]

        rank = len(split)
        out_shape = split_shape or shape
        with InsertionPoint(old), old.location:
            bf16 = BF16Type.get()
            empty = tensor.EmptyOp(out_shape, bf16)
            parallel = Attribute.parse("#linalg.iterator_type<parallel>")
            new = linalg.GenericOp(
                [RankedTensorType.get(out_shape, bf16)],
                ins,
                [empty.result],
                ArrayAttr.get(
                    [AffineMapAttr.get(m) for m in in_maps]
                    + [AffineMapAttr.get(AffineMap.get_identity(rank))]
                ),
                ArrayAttr.get([parallel] * rank),
            )
            new.attributes[DECODED[idx]] = UnitAttr.get()
            packed_operand = new.results[0]
            if split_shape:
                groups, k = [], 0
                for segs in dims:
                    groups.append(list(range(k, k + len(segs))))
                    k += len(segs)
                packed_operand = tensor.CollapseShapeOp(
                    RankedTensorType.get(shape, bf16), packed_operand, groups
                ).result
            dest = tensor.EmptyOp([rows, cols], bf16)
            unpack = Operation.create(
                "linalg.unpack",
                results=[RankedTensorType.get([rows, cols], bf16)],
                operands=[packed_operand, dest.result],
                attributes={
                    "outer_dims_perm": DenseI64ArrayAttr.get([1, 0]),
                    "inner_dims_pos": DenseI64ArrayAttr.get(inner),
                    "static_inner_tiles": DenseI64ArrayAttr.get([PACK, PACK]),
                },
            )
        block = old.regions[0].blocks[0]
        block.append_to(new.regions[0])
        if order != sorted(order):
            # (the body's arguments in the inputs' new order, then the output)
            first = list(block.arguments)
            for j in order + [len(order)]:
                block.add_argument(first[j].type, first[j].location)
            later = list(block.arguments)[len(first) :]
            for k, j in enumerate(order + [len(order)]):
                first[j].replace_all_uses_with(later[k])
            for _ in first:
                block.erase_argument(0)
        # The body's indices of the operand, from the packed ones.
        index_ops = [o for o in block.operations if _name(o) == "linalg.index"]
        if index_ops:
            with InsertionPoint.at_block_begin(block), old.location:
                packed = [
                    Operation.create(
                        "linalg.index",
                        results=[IndexType.get()],
                        attributes={"dim": IntegerAttr.get(_i64(), i)},
                    ).results[0]
                    for i in range(rank)
                ]
                # (the packed indices from the split ones)
                joined = [AffineConstantExpr.get(0)] * 4
                for k, (d, lo, _) in enumerate(split):
                    joined[d] = joined[d] + AffineDimExpr.get(k) * (1 << lo)
                from_split = AffineMap.get(rank, 0, joined)
                logical = [
                    Operation.create(
                        "affine.apply",
                        results=[IndexType.get()],
                        operands=packed,
                        attributes={
                            "map": AffineMapAttr.get(
                                AffineMap.get(rank, 0, [e.compose(from_split)])
                            )
                        },
                    ).results[0]
                    for e in (r, c)
                ]
            for o in index_ops:
                dim = int(str(o.attributes["dim"]).split(":")[0])
                o.results[0].replace_all_uses_with(logical[dim])
                o.erase()
            if split_shape:
                # (row, col) as bit fields of the split indices
                def packed_bits(d):
                    return _Bits(
                        [
                            (k, 0, n, lo)
                            for k, (sd, lo, n) in enumerate(split)
                            if sd == d
                        ]
                    )

                fields = [
                    packed_bits(1).shl(3) + packed_bits(inner_r[0]),
                    packed_bits(0).shl(3) + packed_bits(inner_c[0]),
                ]
                for value, bits in zip(logical, fields):
                    _fold_index_bits(value, bits, sizes, rank)
        _widen_early(block)
        if split_shape:
            in_block = [k for k, (d, _, _) in enumerate(split) if d >= 2]
            kinds = list(views[idx])
            for j in range(len(ins)):
                hoisted = _hoist_broadcast_input(new, j, in_block, sizes, idx)
                if hoisted is not None:
                    kinds[j] = hoisted
            views[idx] = tuple(kinds)

        matmul.operands[idx] = unpack.results[0]
        old.erase()
    return tiles, views


def _hoist_broadcast_input(decode, j, in_block, sizes, idx):
    """Move what the decode computes from its input `j` alone (and constants)
    into an elementwise generic over that input, when each of its elements
    is read for several elements of a block (a scale, one per row of a
    block): computed once per element of the input instead of once per
    element read, and the decode reads the result where it read the input.
    Returns the input's new kind, (the new generic's tile sizes, whether its
    input is a view), or None if not moved."""
    from air.dialects import linalg, tensor
    from air.ir import (
        AffineMap,
        AffineMapAttr,
        ArrayAttr,
        Attribute,
        InsertionPoint,
        RankedTensorType,
        UnitAttr,
    )

    maps = [
        AffineMapAttr(m).value for m in ArrayAttr(decode.attributes["indexing_maps"])
    ]
    used = set().union(*[_dims_of(e) for e in maps[j].results])
    shared = 1
    for k in in_block:
        if k not in used:
            shared *= sizes[k]
    # (fewer than 4 elements to an input value: little to save)
    if shared < 4:
        return None
    block = decode.regions[0].blocks[0]
    arg = block.arguments[j]
    chain, values = [], {arg}
    for op in block.operations:
        if _name(op) in ("linalg.yield", "arith.constant", "linalg.index"):
            continue
        operands = list(op.operands)
        if (
            operands
            and all(v in values or _is_constant(v) for v in operands)
            and any(v in values for v in operands)
        ):
            chain.append(op)
            values.update(op.results)
    outside = [
        r
        for op in chain
        for r in op.results
        if any(u.owner not in chain for u in r.uses)
    ]
    if not chain or len(outside) != 1:
        return None
    result = outside[0]
    source = decode.operands[j]
    shape = _static_shape(source)
    rank = len(shape)
    with InsertionPoint(decode), decode.location:
        empty = tensor.EmptyOp(shape, result.type)
        parallel = Attribute.parse("#linalg.iterator_type<parallel>")
        prep = linalg.GenericOp(
            [RankedTensorType.get(shape, result.type)],
            [source],
            [empty.result],
            ArrayAttr.get([AffineMapAttr.get(AffineMap.get_identity(rank))] * 2),
            ArrayAttr.get([parallel] * rank),
        )
        prep.attributes[DECODED[idx] + "_input"] = UnitAttr.get()
        body = prep.regions[0].blocks.append(arg.type, result.type)
        with InsertionPoint(body):
            mapping = {arg: body.arguments[0]}
            for op in chain:
                for v in op.operands:
                    if v not in mapping:
                        mapping[v] = _producer(v).clone().results[0]
                copy = op.clone()
                for i, v in enumerate(op.operands):
                    copy.operands[i] = mapping[v]
                for r, cr in zip(op.results, copy.results):
                    mapping[r] = cr
            linalg.YieldOp([mapping[result]])
    decode.operands[j] = prep.results[0]
    arg.set_type(result.type)
    result.replace_all_uses_with(arg)
    for op in reversed(chain):
        op.erase()
    # (its innermost dims whole, up to 32 elements: the cores' vectors)
    inner, n = 0, 1
    for size in reversed(shape):
        if n * size > 32:
            break
        n *= size
        inner += 1
    return ((1,) * (rank - inner), _name(_producer(source)) == "tensor.expand_shape")


def _dims_of(expr):
    """The dims the affine expression `expr` reads."""
    from air.ir import AffineBinaryExpr, AffineDimExpr

    expr = expr.maybe_downcast()
    if isinstance(expr, AffineDimExpr):
        return {expr.position}
    if isinstance(expr, AffineBinaryExpr):
        return _dims_of(expr.lhs) | _dims_of(expr.rhs)
    return set()


def _is_constant(value):
    op = _producer(value)
    return op is not None and _name(op) == "arith.constant"


def _fold_index_bits(value, bits, sizes, rank):
    """Rewrite each remainder or quotient by a power of two of `value` (an
    index made of the bit fields `bits` of the decode's dims) as the fields it
    keeps. Where that is a single dim (which half of its byte an element is),
    it vectorizes to a constant."""
    from air.ir import (
        AffineMap,
        AffineMapAttr,
        IndexType,
        InsertionPoint,
        IntegerAttr,
        Operation,
    )

    for use in list(value.uses):
        op = use.owner
        if _name(op) not in ("arith.remui", "arith.divui") or use.operand_number:
            continue
        k = _constant_int(op.operands[1])
        if k is None or k <= 0 or k & (k - 1):
            continue
        n = k.bit_length() - 1
        kept = bits.low(n) if _name(op) == "arith.remui" else bits.shr(n)
        with InsertionPoint(op), op.location:
            idx = [
                Operation.create(
                    "linalg.index",
                    results=[IndexType.get()],
                    attributes={"dim": IntegerAttr.get(_i64(), i)},
                ).results[0]
                for i in range(rank)
            ]
            new = Operation.create(
                "affine.apply",
                results=[IndexType.get()],
                operands=idx,
                attributes={
                    "map": AffineMapAttr.get(AffineMap.get(rank, 0, [kept.expr(sizes)]))
                },
            )
        op.results[0].replace_all_uses_with(new.results[0])
        op.erase()


def _constant_int(value):
    """The integer `value` is a constant of, or None."""
    from air.ir import IntegerAttr

    op = _producer(value)
    if op is None or _name(op) != "arith.constant":
        return None
    try:
        return IntegerAttr(op.attributes["value"]).value
    except ValueError:
        return None


def _widen_early(block):
    """Move each zero extension in a decode's body above the unsigned shifts,
    masks and choices it extends, so that they compute in the wider type: a
    nibble taken from a byte becomes `(extui(byte) >> s) & 15`, the form the
    cores' vectorization unpacks the nibbles of bytes from."""
    from air.ir import InsertionPoint, IntegerAttr, IntegerType, Operation

    moved = True
    while moved:
        moved = False
        for ext in list(block.operations):
            if _name(ext) != "arith.extui":
                continue
            src = _producer(ext.operands[0])
            if src is None or _name(src) not in (
                "arith.shrui",
                "arith.andi",
                "arith.select",
            ):
                continue
            wide = ext.results[0].type
            operands = (
                list(src.operands)[1:] if _name(src) == "arith.select" else src.operands
            )
            if any(
                IntegerType(v.type).width > IntegerType(wide).width for v in operands
            ):
                continue
            with InsertionPoint(ext), ext.location:
                new_operands = []
                for j, v in enumerate(src.operands):
                    if _name(src) == "arith.select" and j == 0:
                        new_operands.append(v)
                        continue
                    c = _constant_int(v)
                    if c is not None:
                        width = IntegerType(v.type).width
                        new_operands.append(
                            Operation.create(
                                "arith.constant",
                                results=[wide],
                                attributes={
                                    "value": IntegerAttr.get(
                                        wide, c & ((1 << width) - 1)
                                    )
                                },
                            ).results[0]
                        )
                    else:
                        new_operands.append(
                            Operation.create(
                                "arith.extui", results=[wide], operands=[v]
                            ).results[0]
                        )
                new = Operation.create(
                    _name(src), results=[wide], operands=new_operands
                )
            ext.results[0].replace_all_uses_with(new.results[0])
            ext.erase()
            if not list(src.results[0].uses):
                src.erase()
            moved = True


def _fill_position(module, value):
    """Where `value`, a tensor a decode reads, is made in `module`'s walk
    order: its loads' order."""
    op = _producer(value)
    if op is None:
        return -1
    for i, o in enumerate(_walk(module.operation)):
        if o == op:
            return i
    return -1


def _i64():
    from air.ir import IntegerType

    return IntegerType.get_signless(64)


def plain(text):
    """(decoded, text): the module with its matmul's decoded operands replaced
    by empty bf16 tensors, for the matmul detection to see a plain matmul, and
    `decoded_operands`; (None, text) without such operands."""
    from air.ir import Context, InsertionPoint, Location, Module
    from air.dialects import tensor

    with Context() as ctx, Location.unknown():
        ctx.allow_unregistered_dialects = True
        try:
            module = Module.parse(text)
        except Exception:
            return None, text
        flags = decoded_operands(module)
        if flags is None:
            return None, text
        matmul = next(o for o in _walk(module.operation) if _name(o) == "linalg.matmul")
        for idx in (0, 1):
            if flags[idx]:
                old = _producer(matmul.operands[idx])
                with InsertionPoint(old):
                    empty = tensor.EmptyOp(
                        _static_shape(old.results[0]),
                        old.results[0].type.element_type,
                    )
                matmul.operands[idx] = empty.result
                old.erase()
        return flags, str(module)
