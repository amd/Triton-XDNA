# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""Loads from kernel arguments marked ``tl.extra.air.bfp16`` become a copy of
their bfp16ebs8 blocks and a decode, after triton-shared; "air_tiles" stores
become an encode into the blocks.

triton-shared lowers such a load of the tile [m0:m0+TM, k0:k0+TK] (row stride
S elements) to a reinterpret_cast of the argument, a copy into a new buffer and
a to_tensor of it. Here the reinterpret_cast instead views the tile's blocks
(bytes), and the tensor is their decode: a linalg.generic {bfp16_decode} that
writes D in the K-major tile order the matmul schedules pack A into, and an
unpack of D, which those packs fold with:

  D[kt, mt, r, c] = sitofp(man[r, c]) * bitcast<f32>((zext(exp[r]) - 6) << 23)
  A = unpack D (outer_dims_perm [1, 0], tiles [8, 8])        [TM, TK]

rounded to bf16 for bf16 loads. For "air_tiles" the blocks keep their order in
memory, [TM/32][TK/128][2][16][2]; the decode writes D as
[TK/128][16][TM/32][2][2][8][8] and a collapse makes it [TK/8][TM/8][8][8].
"air_b_packets" has tiles of 64 rows, two 5120-byte packets of [4][8][2]
blocks and padding each, copied whole; its decode writes [TM/64][4][2][8]
rows by [TK/128][2][8][8] columns and a collapse makes that [TM, TK], with no
unpack.

A store to an "air_tiles" argument takes one whole 32x128 tile, or a 16-row
one (of a tensor of 16-row tiles, as loads take them), or one K half or quarter
of either (64 or 32 columns), at a static offset on the tiles. The stored
tensor is transposed into a scratch buffer in a packed accumulator's order,
[TK/8][TM/8][8][8], so that a computation writing it needs no other view of its
operands; per row block pair, aievec.encode_bfp16_blocks then converts the
8x8 tiles and writes their blocks in the layout's order. The function keeps one
scratch buffer per shape, at its entry, shared by its stores.
"""

import re

# The argument attribute tl.extra.air.bfp16 sets, valued by layout: 1 "rows",
# 2 "air_tiles", 3 "air_b_packets".
MARK = "npu.bfp16"


def rewrite(text):
    if MARK not in text:
        return text
    from air.ir import Context, Location, Module

    with Context() as ctx, Location.unknown():
        ctx.allow_unregistered_dialects = True
        m = Module.parse(text)
        for f in m.body.operations:
            if f.operation.name != "func.func":
                continue
            _rewrite_func(f.operation)
        return str(m)


def _check(ok, what):
    if not ok:
        raise ValueError(f"air.bfp16: {what}")


def _users(v):
    return [u.owner for u in v.uses]


def _rewrite_func(f):
    args = f.regions[0].blocks[0].arguments
    attrs = f.attributes["arg_attrs"] if "arg_attrs" in f.attributes else None
    for i, a in enumerate(args):
        if attrs is None or MARK not in str(attrs[i]):
            continue
        layout = int(re.search(MARK + r" = (\d+)", str(attrs[i])).group(1))
        for cast in _users(a):
            # The buffer's bytes as they are, such as a channel's DMA
            # filling a core's buffer
            if cast.name == "memref.reinterpret_cast":
                _check(
                    re.match(r"memref<[0-9x?]*[iu]\d+", str(cast.results[0].type)),
                    f"the argument is read as {cast.results[0].type} without a cast "
                    "from its bytes",
                )
                continue
            _check(
                cast.name == "builtin.unrealized_conversion_cast",
                f"the argument is used other than by tile loads and stores ({cast.name})",
            )
            # (a view of the bytes as integers, such as a core reading a
            # buffer that also holds packets of other formats: no blocks)
            if re.match(r"memref<\*x[iu]\d+", str(cast.results[0].type)):
                continue
            for rc in list(_users(cast.results[0])):
                _check(
                    rc.name == "memref.reinterpret_cast",
                    f"the argument is used other than by tile loads and stores ({rc.name})",
                )
                # A store: triton-shared materializes the stored tensor into
                # the view, or into a memref.cast of it.
                views = [rc] + [
                    u for u in _users(rc.results[0]) if u.name == "memref.cast"
                ]
                mids = [
                    u
                    for v in views
                    for u in _users(v.results[0])
                    if u.name == "bufferization.materialize_in_destination"
                ]
                if mids:
                    for mid in mids:
                        _rewrite_store(f, a, rc, layout, mid)
                    for v in reversed(views[1:]):
                        _check(
                            not list(v.results[0].uses),
                            "the argument is used other than by tile loads and stores",
                        )
                        v.erase()
                    if not list(rc.results[0].uses):
                        rc.erase()
                        continue
                    # An in-place update: the tile's load shares the view
                    # (CSE merges identical views).
                _rewrite_load(a, rc, layout)
            _check(
                not list(cast.results[0].uses),
                "the argument is used other than by tile loads and stores",
            )
            cast.erase()


def _static(attr):
    """The values of a DenseI64ArrayAttr (array<i64: ...>)."""
    body = str(attr).split(":", 1)[1].rstrip(">")
    return [int(x) for x in re.findall(r"-?\d+", body)]


DYN = -9223372036854775808


def _decode_body(et="bf16"):
    tail = (
        "    %t = arith.truncf %v : f32 to bf16\n    linalg.yield %t : bf16"
        if et == "bf16"
        else "    linalg.yield %v : f32"
    )
    return (
        """  ^bb0(%x: i8, %q: i8, %o: """
        + et
        + """):
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %xe = arith.extui %x : i8 to i32
    %xs = arith.subi %xe, %c6 : i32
    %xb = arith.shli %xs, %c23 : i32
    %sc = arith.bitcast %xb : i32 to f32
    %qf = arith.sitofp %q : i8 to f32
    %v = arith.mulf %qf, %sc : f32
"""
        + tail
        + """
  }"""
    )


def _snippet_rows(tm, tk, s, et):
    mb, kb = tm // 8, tk // 8
    bt = f"tensor<{mb}x{kb}x8x9xi8>"
    st = f"strided<[{s // 8 * 72}, 72, 9, 1], offset: ?>"
    return f"""
func.func @snip(%arg: memref<*xi8>, %off: index) -> tensor<{tm}x{tk}x{et}> {{
  %rc = memref.reinterpret_cast %arg to offset: [%off], sizes: [{mb}, {kb}, 8, 9], strides: [{s // 8 * 72}, 72, 9, 1] : memref<*xi8> to memref<{mb}x{kb}x8x9xi8, {st}>
  %buf = memref.alloc() : memref<{mb}x{kb}x8x9xi8>
  memref.copy %rc, %buf : memref<{mb}x{kb}x8x9xi8, {st}> to memref<{mb}x{kb}x8x9xi8>
  %bytes = bufferization.to_tensor %buf restrict writable : memref<{mb}x{kb}x8x9xi8> to {bt}
  %exp = tensor.extract_slice %bytes[0, 0, 0, 0] [{mb}, {kb}, 8, 1] [1, 1, 1, 1] : {bt} to tensor<{mb}x{kb}x8x1xi8>
  %man = tensor.extract_slice %bytes[0, 0, 0, 1] [{mb}, {kb}, 8, 8] [1, 1, 1, 1] : {bt} to tensor<{mb}x{kb}x8x8xi8>
  %e = tensor.empty() : tensor<{kb}x{mb}x8x8x{et}>
  %d = linalg.generic {{indexing_maps = [affine_map<(kt, mt, r, c) -> (mt, kt, r, 0)>, affine_map<(kt, mt, r, c) -> (mt, kt, r, c)>, affine_map<(kt, mt, r, c) -> (kt, mt, r, c)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]}} ins(%exp, %man : tensor<{mb}x{kb}x8x1xi8>, tensor<{mb}x{kb}x8x8xi8>) outs(%e : tensor<{kb}x{mb}x8x8x{et}>) attrs = {{bfp16_decode}} {{
{_decode_body(et)} -> tensor<{kb}x{mb}x8x8x{et}>
  %ue = tensor.empty() : tensor<{tm}x{tk}x{et}>
  %a = linalg.unpack %d outer_dims_perm = [1, 0] inner_dims_pos = [0, 1] inner_tiles = [8, 8] into %ue : tensor<{kb}x{mb}x8x8x{et}> -> tensor<{tm}x{tk}x{et}>
  return %a : tensor<{tm}x{tk}x{et}>
}}"""


def _tiles_snippet(
    tm, tk, s, et, live, tile_rows, tile_bytes, blocks, dims, in_map, collapse, st=None
):
    """A load of `live` of the `tm` rows of a tiled layout: tiles of
    `tile_rows` rows by 128 columns, `tile_bytes` bytes, row-major; in a
    tile, blocks of shape `blocks` with the given byte strides. The rest of
    the rows decode from zero bytes, to zeros. The decode iterates `dims` and
    reads the blocks at `in_map`; `collapse` makes its result [TK/8][TM/8]
    blocks, unpacked to [TM, TK]."""
    ty, lt = tm // tile_rows, live // tile_rows
    st = tk // 128 if st is None else st
    sizes = [ty, st] + [b for b, _ in blocks] + [8, 9]
    strides = [s // 128 * tile_bytes, tile_bytes] + [b for _, b in blocks] + [9, 1]
    n = len(sizes)
    shp = "x".join(map(str, sizes[:-1]))
    mt = f"memref<{shp}x9xi8, strided<{strides}, offset: ?>>"
    bt = f"tensor<{shp}x9xi8>"
    dt = "tensor<" + "x".join(map(str, dims)) + f"x8x8x{et}>"
    zeros, ones = ", ".join(["0"] * n), ", ".join(["1"] * n)
    if live < tm:
        contig, acc = [], 1
        for d in reversed(sizes):
            contig.insert(0, acc)
            acc *= d
        lsz = ", ".join(map(str, [lt] + sizes[1:]))
        lshp = "x".join(map(str, [lt] + sizes[1:])) + "xi8"
        copy = f"""  %z = arith.constant 0 : i8
  linalg.fill ins(%z : i8) outs(%buf : memref<{shp}x9xi8>)
  %rl = memref.subview %rc[{zeros}] [{lsz}] [{ones}] : {mt} to memref<{lshp}, strided<{strides}, offset: ?>>
  %bl = memref.subview %buf[{zeros}] [{lsz}] [{ones}] : memref<{shp}x9xi8> to memref<{lshp}, strided<{contig}>>
  memref.copy %rl, %bl : memref<{lshp}, strided<{strides}, offset: ?>> to memref<{lshp}, strided<{contig}>>"""
    else:
        copy = f"  memref.copy %rc, %buf : {mt} to memref<{shp}x9xi8>"
    m = len(dims) + 2
    it = ", ".join(['"parallel"'] * m)
    vs = ", ".join(f"d{q}" for q in range(m))
    ex_sizes = ", ".join(map(str, sizes[:-1] + [1]))
    man_sizes = ", ".join(map(str, sizes[:-1] + [8]))
    man_offs = ", ".join(["0"] * (n - 1) + ["1"])
    reassoc = ", ".join("[" + ", ".join(map(str, g)) + "]" for g in collapse)
    tail = f"""  %dc = tensor.collapse_shape %d [{reassoc}] : {dt} into tensor<{tk // 8}x{tm // 8}x8x8x{et}>
  %ue = tensor.empty() : tensor<{tm}x{tk}x{et}>
  %a = linalg.unpack %dc outer_dims_perm = [1, 0] inner_dims_pos = [0, 1] inner_tiles = [8, 8] into %ue : tensor<{tk // 8}x{tm // 8}x8x8x{et}> -> tensor<{tm}x{tk}x{et}>
  return %a : tensor<{tm}x{tk}x{et}>"""
    return f"""
func.func @snip(%arg: memref<*xi8>, %bo: index) -> tensor<{tm}x{tk}x{et}> {{
  %rc = memref.reinterpret_cast %arg to offset: [%bo], sizes: [{", ".join(map(str, sizes))}], strides: {strides} : memref<*xi8> to {mt}
  %buf = memref.alloc() : memref<{shp}x9xi8>
{copy}
  %bytes = bufferization.to_tensor %buf restrict writable : memref<{shp}x9xi8> to {bt}
  %exp = tensor.extract_slice %bytes[{zeros}] [{ex_sizes}] [{ones}] : {bt} to tensor<{shp}x1xi8>
  %man = tensor.extract_slice %bytes[{man_offs}] [{man_sizes}] [{ones}] : {bt} to tensor<{shp}x8xi8>
  %e = tensor.empty() : {dt}
  %d = linalg.generic {{indexing_maps = [affine_map<({vs}) -> ({in_map}, 0)>, affine_map<({vs}) -> ({in_map}, d{m - 1})>, affine_map<({vs}) -> ({vs})>], iterator_types = [{it}]}} ins(%exp, %man : tensor<{shp}x1xi8>, tensor<{shp}x8xi8>) outs(%e : {dt}) attrs = {{bfp16_decode}} {{
{_decode_body(et)} -> {dt}
{tail}
}}"""


def _snippet_air_tiles(tm, tk, s, et, live):
    _check(
        tm % 16 == 0
        and (tk % 128 == 0 or tk == 64)
        and s % 128 == 0
        and live % 16 == 0,
        f'an "air_tiles" load takes whole 32x128 tiles, their 16-row halves, '
        f"or their K halves (tile {tm}x{tk}, row stride {s})",
    )
    # blocks [pair 2][column block 16][the pair's two]; the decode iterates
    # (s, kb, t, p, w) and reads block (t, s, p, kb, w). A K half (64
    # columns) is 8 of a tile's column blocks. A 16-row half of a tile is one
    # pair: rows in 16s are tiles of one pair, 2304 bytes, which lay out
    # memory as the 32-row tiles do.
    kb = 8 if tk == 64 else 16
    rows, pairs = (32, 2) if tm % 32 == 0 and live % 32 == 0 else (16, 1)
    return _tiles_snippet(
        tm,
        tk,
        s,
        et,
        live,
        rows,
        2304 * pairs,
        [(pairs, 2304), (kb, 144), (2, 72)],
        [max(tk // 128, 1), kb, tm // rows, pairs, 2],
        "d2, d0, d3, d1, d4, d5",
        [[0, 1], [2, 3, 4], [5], [6]],
        st=max(tk // 128, 1),
    )


def _snippet_air_b_packets(tn, tk, s, et, live):
    _check(
        tn % 64 == 0
        and (tk % 128 == 0 or tk == 64)
        and s % 128 == 0
        and live % 64 == 0,
        f'an "air_b_packets" load takes whole 64x128 tiles or their K halves '
        f"(tile {tn}x{tk}, row stride {s})",
    )
    # Whole packets (5120 bytes: the blocks, then padding) of the live tiles
    # are copied; the decode reads the blocks, [pair
    # 4][column block 8][the pair's two], from each packet's start, by byte.
    # It writes rows, then columns: it iterates (t, p, i, r, s, h, kb, c) and
    # reads row r of block (t, s, h, p, kb, i): the exponent, then mantissa
    # c. (No unpack: what reads the weights transposes them, and slices of
    # rows pass the collapse.) Masked rows are zeros around the decode. (A K
    # half is one packet of each tile.)
    ty, st, hp = live // 64, max(tk // 128, 1), 1 if tk == 64 else 2
    rs = s // 128 * 10240
    pk = f"{ty}x{st}x{hp}x5120xi8"
    mt = f"memref<{pk}, strided<[{rs}, 10240, 5120, 1], offset: ?>>"
    dt = f"tensor<{ty}x4x2x8x{st}x{hp}x8x8x{et}>"
    it = ", ".join(['"parallel"'] * 8)
    vs = "d0, d1, d2, d3, d4, d5, d6, d7"
    # the byte of row r of block (p, kb, i) in packet (t, s, h)
    row = "d0, d4, d5, d1 * 1152 + d6 * 144 + d2 * 72 + d3 * 9"
    if live < tn:
        tail = f"""  %z = arith.constant 0.0 : {et}
  %ze = tensor.empty() : tensor<{tn}x{tk}x{et}>
  %zf = linalg.fill ins(%z : {et}) outs(%ze : tensor<{tn}x{tk}x{et}>) -> tensor<{tn}x{tk}x{et}>
  %a = tensor.insert_slice %l into %zf[0, 0] [{live}, {tk}] [1, 1] : tensor<{live}x{tk}x{et}> into tensor<{tn}x{tk}x{et}>"""
    else:
        tail = ""
    return f"""
func.func @snip(%arg: memref<*xi8>, %bo: index) -> tensor<{tn}x{tk}x{et}> {{
  %rc = memref.reinterpret_cast %arg to offset: [%bo], sizes: [{ty}, {st}, {hp}, 5120], strides: [{rs}, 10240, 5120, 1] : memref<*xi8> to {mt}
  %buf = memref.alloc() : memref<{pk}>
  memref.copy %rc, %buf : {mt} to memref<{pk}>
  %pkts = bufferization.to_tensor %buf restrict writable : memref<{pk}> to tensor<{pk}>
  %e = tensor.empty() : {dt}
  %d = linalg.generic {{indexing_maps = [affine_map<({vs}) -> ({row})>, affine_map<({vs}) -> ({row} + d7 + 1)>, affine_map<({vs}) -> ({vs})>], iterator_types = [{it}]}} ins(%pkts, %pkts : tensor<{pk}>, tensor<{pk}>) outs(%e : {dt}) attrs = {{bfp16_decode}} {{
{_decode_body(et)} -> {dt}
  %l = tensor.collapse_shape %d [[0, 1, 2, 3], [4, 5, 6, 7]] : {dt} into tensor<{live}x{tk}x{et}>
{tail}
  return {"%a" if live < tn else "%l"} : tensor<{tn}x{tk}x{et}>
}}"""


def _is_zero(v):
    """Whether v is an arith.constant 0 (integer or float)."""
    from air.ir import FloatAttr, IntegerAttr, OpResult

    if not isinstance(v, OpResult) or v.owner.name != "arith.constant":
        return False
    a = v.owner.attributes["value"]
    for kind in (FloatAttr, IntegerAttr):
        try:
            return kind(a).value == 0
        except ValueError:
            pass
    return False


def _term_max(v, k):
    """The largest value of v * k when k > 0 and v is a loop's induction
    variable (or its index cast) with constant bounds, else None."""
    from air.ir import BlockArgument

    if k <= 0:
        return None
    while getattr(v.owner, "name", None) in ("arith.index_cast", "arith.index_castui"):
        v = v.owner.operands[0]
    if not isinstance(v, BlockArgument) or v.arg_number != 0:
        return None
    loop = v.owner.owner
    if getattr(loop, "name", None) != "scf.for":
        return None
    (lt, lb), (ut, ub), (st, step) = (_linear(x) for x in loop.operands[:3])
    if lt or ut or st or step <= 0 or ub <= lb or lb < 0:
        return None
    return (lb + (ub - 1 - lb) // step * step) * k


def _in_row(col_terms, c0, width, s):
    """Whether a load `width` columns wide at column c0 plus the column terms
    [(v, k)] stays in its row (row stride s) for every value they take."""
    most = [_term_max(v, k) for v, k in col_terms]
    return None not in most and c0 + sum(most) + width <= s


def _linear(v):
    """v as sum(coeff * value) + const over index_cast, muli by a constant
    and addi: ([(value, coeff)], const)."""
    from air.ir import IntegerAttr

    op = v.owner
    name = getattr(op, "name", None)
    if name == "arith.constant":
        return [], IntegerAttr(op.attributes["value"]).value
    if name in ("arith.index_cast", "arith.index_castui"):
        return _linear(op.operands[0])
    if name == "arith.addi":
        (ta, ca), (tb, cb) = _linear(op.operands[0]), _linear(op.operands[1])
        return ta + tb, ca + cb
    if name == "arith.muli":
        for x, y in (
            (op.operands[0], op.operands[1]),
            (op.operands[1], op.operands[0]),
        ):
            ty, cy = _linear(y)
            if not ty:
                tx, cx = _linear(x)
                return [(t, c * cy) for t, c in tx], cx * cy
    return [(v, 1)], 0


def _rows_byte_offset(off, s, at, width):
    """The byte offset of the 8x8 block at element offset `off` (row stride
    s) of a "rows" buffer, blocks row-major and 72 bytes each: 9 s bytes a
    block row, 72 a block along it. A dynamic offset must be linear, each
    term moving whole block rows (a multiple of 8 s) or whole blocks along a
    row (a multiple of 8 below s), and the load (`width` columns) must stay in
    its row."""
    from air.dialects import arith
    from air.ir import IndexType, InsertionPoint

    idx = IndexType.get()
    terms, c = _linear(off) if not isinstance(off, int) else ([], off)
    m0, k0 = divmod(c, s)
    _check(m0 % 8 == 0 and k0 % 8 == 0, f"tile at ({m0}, {k0}) is not on 8x8 blocks")

    def nbytes(k):
        return k * 9 // 8 if k % (8 * s) == 0 else k * 9

    for _, k in terms:
        _check(
            k % (8 * s) == 0 or (k % 8 == 0 and k < s),
            'a "rows" load\'s offset must move by whole 8x8 blocks',
        )
    _check(
        _in_row([(v, k) for v, k in terms if k % (8 * s)], k0, width, s),
        'a "rows" load\'s columns must stay in its rows',
    )
    with InsertionPoint(at):
        total = arith.ConstantOp(idx, nbytes(m0 * s) + nbytes(k0)).result
        for v, k in terms:
            v = v if v.type == idx else arith.IndexCastOp(idx, v).result
            k = arith.ConstantOp(idx, nbytes(k)).result
            total = arith.AddIOp(total, arith.MulIOp(v, k).result).result
        return total


def _tiles_byte_offset(off, s, at, rows, tile_bytes, width, half_bytes=None):
    """The byte offset of the tile (`rows` x 128 elements, `tile_bytes`
    bytes, tiles row-major) at element offset `off` (row stride s), which
    must be on a tile: rows and columns taken apart term by term,
    so that it stays linear in what `off` is computed from (a term whose
    coefficient is a multiple of 128 but less than s moves along the row,
    which it must stay in). With
    `half_bytes`, the load is a K half (64 columns), which may start 64
    columns into a tile, `half_bytes` bytes into it."""
    from air.dialects import arith
    from air.ir import IndexType, InsertionPoint

    rs = s // 128 * tile_bytes
    idx = IndexType.get()
    with InsertionPoint(at):

        def cst(c):
            return arith.ConstantOp(idx, c).result

        def as_index(v):
            return v if v.type == idx else arith.IndexCastOp(idx, v).result

        step = 64 if half_bytes else 128
        if isinstance(off, int):
            m0, k0 = divmod(off, s)
            _check(
                m0 % rows == 0 and k0 % step == 0,
                f"tile at ({m0}, {k0}) is not on {rows}x{step} tiles",
            )
        terms, c = _linear(off) if not isinstance(off, int) else ([], off)
        byte_terms = []
        ok = True
        for v, k in terms:
            if k % (rows * s) == 0:
                byte_terms.append((v, k // (rows * s) * rs))
            elif k % 128 == 0 and k < s:
                byte_terms.append((v, k // 128 * tile_bytes))
            else:
                ok = False
        m0, k0 = divmod(c, s)
        ok &= m0 % rows == 0 and k0 % step == 0
        ok = ok and _in_row([(v, k) for v, k in terms if k % (rows * s)], k0, width, s)
        if ok:
            half = (k0 % 128) // 64 * half_bytes if half_bytes else 0
            total = cst(m0 // rows * rs + k0 // 128 * tile_bytes + half)
            for v, k in byte_terms:
                total = arith.AddIOp(
                    total, arith.MulIOp(as_index(v), cst(k)).result
                ).result
            return total
        _check(
            False,
            f"the load's offset must move by whole {rows}x{step} tiles "
            "within their rows",
        )


def _rewrite_load(arg, rc, layout):
    """Rewrites the loads through view `rc`: each copy of it (a tile loaded
    more than once shares one view) becomes its own decode."""
    copies = [u for u in _users(rc.results[0]) if u.name == "memref.copy"]
    for cp in copies[1:]:
        _rewrite_copy(arg, rc, layout, cp)
    _rewrite_copy(arg, rc, layout, copies[0] if copies else None)


def _rewrite_copy(arg, rc, layout, cp):
    from air.ir import InsertionPoint, Module

    offs = _static(rc.attributes["static_offsets"])
    sizes = _static(rc.attributes["static_sizes"])
    _check(
        len(sizes) == 2,
        f"the argument is used other than by tile loads (a {len(sizes)}-D access)",
    )
    tm, tk = sizes
    s, one = _static(rc.attributes["static_strides"])
    _check(DYN not in (tm, tk, s, one), "loads need static sizes and strides")
    _check(
        one == 1 and tm % 8 == 0 and tk % 8 == 0 and s % 8 == 0,
        f"load of {tm}x{tk} (strides {s}, {one}) is not of whole 8x8 blocks",
    )
    dyn_off = None
    if offs[0] == DYN:
        dyn_off = rc.operands[1]
        off = None
    else:
        off = offs[0]
    # The tile is copied whole, or (a load masked to its first rows) only
    # those rows, into a buffer filled with the masked lanes' value first.
    extra, live = [], tm
    copies = [cp] if cp is not None else []
    if not copies:
        svs = [u for u in _users(rc.results[0]) if u.name == "memref.subview"]
        _check(
            len(svs) == 1,
            "the argument is used other than by tile loads (no copy of the tile)",
        )
        sv = svs[0]
        copies = [u for u in _users(sv.results[0]) if u.name == "memref.copy"]
        _check(
            len(copies) == 1,
            "the argument is used other than by tile loads (no copy of the tile)",
        )
        dst = copies[0].operands[1].owner
        _check(
            dst.name == "memref.subview"
            and _static(sv.attributes["static_offsets"]) == [0, 0]
            and _static(dst.attributes["static_offsets"]) == [0, 0],
            "a masked load must keep the first rows of the tile",
        )
        live, cols = _static(sv.attributes["static_sizes"])
        _check(
            cols == tk and _static(dst.attributes["static_sizes"]) == [live, tk],
            "a masked load must keep whole rows of the tile",
        )
        alloc = dst.operands[0].owner
        fills = [u for u in _users(alloc.results[0]) if u.name == "linalg.fill"]
        _check(
            len(fills) == 1 and _is_zero(fills[0].operands[0]),
            "masked lanes of a bfp16 load must be 0",
        )
        extra = [fills[0], dst, sv]
    cp = copies[0]
    if not extra:
        alloc = cp.operands[1].owner
    tensors = [
        u for u in _users(alloc.results[0]) if u.name == "bufferization.to_tensor"
    ]
    _check(
        len(tensors) == 1,
        "the argument is used other than by tile loads (no tensor of the tile)",
    )
    old = tensors[0]
    et = str(rc.results[0].type).split("x")[-1].split(",")[0].rstrip(">")
    _check(et in ("bf16", "f32"), f"loads give bf16 or f32, not {et}")
    if layout == 1:
        _check(live == tm, 'a "rows" load cannot be masked')
        snippet = _snippet_rows(tm, tk, s, et)
    elif layout == 2:
        snippet = _snippet_air_tiles(tm, tk, s, et, live)
    elif layout == 3:
        snippet = _snippet_air_b_packets(tm, tk, s, et, live)
    else:
        raise ValueError(f"air.bfp16: unknown layout {layout}")
    sm = Module.parse(snippet)
    body = sm.body.operations[0].operation.regions[0].blocks[0]
    sarg, soff = body.arguments[0], body.arguments[1]
    ops = list(body.operations)
    ret = ops[-1]
    if layout == 1:
        dyn_off = _rows_byte_offset(dyn_off if dyn_off is not None else off, s, old, tk)
    elif layout in (2, 3):
        if layout == 2:
            # (the tile height _snippet_air_tiles decodes: a tensor of 16-row
            # tiles, one row block pair each, where the load is not of whole
            # 32-row tiles; a K half is 1152 bytes into a pair either way)
            rows = 32 if tm % 32 == 0 and live % 32 == 0 else 16
            tile_bytes, half = rows * 144, 1152
        else:
            rows, tile_bytes, half = 64, 10240, 5120
        dyn_off = _tiles_byte_offset(
            dyn_off if dyn_off is not None else off,
            s,
            old,
            rows,
            tile_bytes,
            tk,
            half if tk == 64 else None,
        )
    for o in ops[:-1]:
        o.operation.move_before(old)
    sarg.replace_all_uses_with(arg)
    soff.replace_all_uses_with(dyn_off)
    old.results[0].replace_all_uses_with(ret.operands[0])
    for o in [old, cp] + extra + [alloc]:
        o.erase()
    if not list(rc.results[0].uses):
        rc.erase()


def _snippet_store_air_tiles(tm, tk, et, bo, part):
    """MLIR that stores `x`, [tm, tk], as "air_tiles" blocks at byte `bo` of
    the argument: tm 32, a tile, or 16, one row block pair of one (a 16-row
    tile); tk 128 all its columns, or 64 or 32, its K part `part` of that
    many.

    `x` is first transposed into a buffer in a packed accumulator's order,
    [tk/8][tm/8][8][8], so that the computation producing it needs no other
    view of its operands. Then, for each of the row block pairs,
    aievec.encode_bfp16_blocks encodes the pair's 8x8 tiles and writes their
    blocks in the layout's order: for each column block, the pair's two row
    blocks. A row block pair takes 2304 bytes, 144 a column block; K part
    `part` starts `part` tk / 8 column blocks in."""
    cbn, rbn = tk // 8, tm // 8
    bt = f"{cbn}x{rbn}x8x8x{et}"
    et_e = f"{rbn}x8x{cbn}x8x{et}"
    n_all = tm * tk
    runs = [(p * 2 * 64, bo + p * 2304 + part * cbn * 144) for p in range(tm // 16)]
    end = max(o + cbn * 2 * 72 for _, o in runs)
    calls = []
    for i, (f0, o) in enumerate(runs):
        calls.append(
            f"""  %o{i} = arith.constant {o} : index
  %f{i} = arith.constant {f0} : index
  aievec.encode_bfp16_blocks %flat[%f{i}], %dst[%o{i}] {{blocks = {cbn} : i64, inner = 2 : i64, stride = {rbn * 64} : i64}} : memref<{n_all}x{et}>, memref<{end}xi8>"""
        )
    return f"""
func.func @snip(%arg: memref<*xi8>, %x: tensor<{tm}x{tk}x{et}>) {{
  %buf = memref.alloc() : memref<{bt}>
  %e = tensor.expand_shape %x [[0, 1], [2, 3]] output_shape [{rbn}, 8, {cbn}, 8] : tensor<{tm}x{tk}x{et}> into tensor<{et_e}>
  %ini = tensor.empty() : tensor<{bt}>
  %t = linalg.transpose ins(%e : tensor<{et_e}>) outs(%ini : tensor<{bt}>) permutation = [2, 0, 1, 3]
  bufferization.materialize_in_destination %t in restrict writable %buf : (tensor<{bt}>, memref<{bt}>) -> ()
  %flat = memref.collapse_shape %buf [[0, 1, 2, 3]] : memref<{bt}> into memref<{n_all}x{et}>
  %dst = memref.reinterpret_cast %arg to offset: [0], sizes: [{end}], strides: [1] : memref<*xi8> to memref<{end}xi8>
{chr(10).join(calls)}
  return
}}"""


def _rewrite_store(f, arg, rc, layout, mid):
    """Rewrites a store through view `rc` of the argument, which triton-shared
    lowers to a materialize_in_destination into the view. Only "air_tiles"
    stores of one whole 32x128 or 16-row tile, or of one K half or quarter of
    it, at a static offset on the tiles are supported."""
    from air.ir import Module, UnitAttr

    _check(layout == 2, 'stores take the "air_tiles" layout only')
    offs = _static(rc.attributes["static_offsets"])
    sizes = _static(rc.attributes["static_sizes"])
    _check(len(sizes) == 2, f"a store of a {len(sizes)}-D tile")
    tm, tk = sizes
    s, one = _static(rc.attributes["static_strides"])
    _check(
        DYN not in (tm, tk, s, one) and offs[0] != DYN,
        "stores need static sizes, strides and offset",
    )
    _check(
        one == 1 and tm in (16, 32) and s % 128 == 0 and tk in (32, 64, 128),
        f'an "air_tiles" store takes one 32x128 tile or 16-row tile, or a K '
        f"half or quarter of one (tile {tm}x{tk}, row stride {s})",
    )
    m0, k0 = divmod(offs[0], s)
    _check(
        m0 % tm == 0 and k0 % tk == 0,
        f"store at ({m0}, {k0}) is not on its tiles",
    )
    # (16-row stores: the tensor's tiles are 16-row tiles, as for loads)
    tb = tm * 144
    bo = m0 // tm * (s // 128 * tb) + k0 // 128 * tb
    x = mid.operands[0]
    et = str(x.type).split("x")[-1].rstrip(">")
    sm = Module.parse(_snippet_store_air_tiles(tm, tk, et, bo, (k0 % 128) // tk))
    body = list(sm.body.operations)[0].operation.regions[0].blocks[0]
    sarg, sx = body.arguments
    sops = list(body.operations)[:-1]
    # The function's stores of one shape share one scratch buffer, allocated
    # at its entry: each store has encoded its blocks before the next store
    # writes the buffer, and core memory is small.
    buf = sops[0]
    entry = f.regions[0].blocks[0]
    same = [
        o
        for o in entry.operations
        if o.operation.name == "memref.alloc"
        and "bfp16_scratch" in o.operation.attributes
        and o.operation.results[0].type == buf.operation.results[0].type
    ]
    if same:
        buf.operation.results[0].replace_all_uses_with(same[0].operation.results[0])
        buf.operation.erase()
    else:
        buf.operation.attributes["bfp16_scratch"] = UnitAttr.get()
        buf.operation.move_before(list(entry.operations)[0])
    for o in sops[1:]:
        o.operation.move_before(mid)
    sarg.replace_all_uses_with(arg)
    sx.replace_all_uses_with(x)
    mid.erase()


# -- f16 ------------------------------------------------------------------------
#
# f16 conversions for AIE cores, which have no f16 arithmetic: conversions
# between f16 and wider floats become integer operations on the bits.
#
# The core compiler does not lower an f16 `arith.truncf` / `arith.extf`
# correctly (it gives wrong values without an error), so none may reach it.
# The conversions are emitted as scalar code. After the schedule,
# `emulate_f16`
#
# - retypes an f16 tile in a core's memory to bf16 and converts it in place
#   right after each DMA that fills it, when the core reads it only into a
#   contraction (`vector.contract` of its `arith.extf` to f32), so that the
#   product runs on the bf16 MAC;
# - converts the remaining `truncf f32 -> f16` and `extf f16 -> f32` element by
#   element.
#
# f32 -> f16 rounds to nearest even; values past the f16 range become inf, NaN
# a quiet NaN. f16 -> f32 is exact. f16 -> bf16 rounds to nearest even, f16
# subnormals to 0.


def _elem(t):
    from air.ir import MemRefType, VectorType

    return t.element_type if isinstance(t, (VectorType, MemRefType)) else t


class _Ops:
    """Scalar integer operations, built at the current insertion point."""

    def __init__(self):
        from air.ir import IntegerType
        from air.dialects import arith

        self.a = arith
        self.i16 = IntegerType.get_signless(16)
        self.i32 = IntegerType.get_signless(32)

    def c(self, value, t=None):
        from air.ir import IntegerAttr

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
    """f32 bits (i32) of f16 bits `h` (i32, low 16): exact, inf and NaN
    kept."""
    em = o.and_(h, 0x7FFF)
    exp = o.shru(em, 10)
    r = o.add(o.shl(em, 13), 112 << 23)
    r = o.and_(r, o.sub(o.c(0), o.min(exp, 1)))
    r = o.add(r, o.and_(o.c(112 << 23), o.sub(o.c(0), o.max(o.sub(exp, 30), 0))))
    # A subnormal m * 2^-24 (exponent 0, m > 0) is 1.x * 2^(p - 24), p the
    # position of m's top bit.
    m = o.and_(h, 0x3FF)
    p = o.c(0)
    for k in range(1, 10):
        p = o.add(p, o.min(o.shru(m, k), 1))
    sub = o.or_(o.shl(o.add(p, 103), 23), o.and_(o.shl(m, o.sub(o.c(23), p)), 0x7FFFFF))
    is_sub = o.max(o.sub(o.min(m, 1), o.min(exp, 1)), 0)
    r = o.or_(r, o.and_(sub, o.sub(o.c(0), is_sub)))
    return o.or_(r, o.shl(o.and_(h, 0x8000), 16))


def _f32_bits_to_f16_bits(o, f):
    """f16 bits (i32, low 16) of f32 bits `f` (i32): nearest even, out of
    range to inf, NaN to a quiet NaN of its sign."""
    sign = o.and_(o.shru(f, 16), 0x8000)
    mag = o.and_(f, 0x7FFFFFFF)
    # rebias 127 -> 15 (- 112 << 23), round 23 mantissa bits to 10
    h = o.add(o.add(o.sub(mag, 112 << 23), 0xFFF), o.and_(o.shru(mag, 13), 1))
    h = o.min(o.max(o.shrs(h, 13), 0), 0x7C00)
    # Below the normal range (f32 exponent e <= 112): a subnormal, the
    # significand M (24 bits) times 2^(e - 150) in units of 2^-24, M >> r
    # rounded to nearest even with r = 126 - e (at most 31: 0 by then; at
    # least 1 so that no shift is out of range where the result is unused).
    e = o.shru(mag, 23)
    big = o.or_(o.and_(mag, 0x7FFFFF), 1 << 23)
    r = o.max(o.min(o.sub(o.c(126), e), 31), 1)
    half = o.shl(o.c(1), o.sub(r, 1))
    sub = o.shru(o.add(o.add(big, o.sub(half, 1)), o.and_(o.shru(big, r), 1)), r)
    is_sub = o.sub(o.c(0), o.min(o.max(o.sub(o.c(113), e), 0), 1))
    h = o.or_(o.and_(h, o.sub(o.c(-1), is_sub)), o.and_(sub, is_sub))
    # A NaN (exponent all ones, a mantissa) has become inf above: make it a
    # quiet NaN.
    is_nan = o.min(o.max(o.sub(mag, 0x7F800000), 0), 1)
    h = o.or_(h, o.and_(o.c(0x200), o.sub(o.c(0), is_nan)))
    return o.or_(h, sign)


def _convert_scalar(o, x, kind):
    """`x` converted as `kind`: "f32>f16", "f16>f32" or "f16>bf16" (f16 bits
    held in a bf16-typed value, to bf16)."""
    from air.ir import BF16Type, F16Type, F32Type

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


def _convert_bits(o, bits, kind):
    """The bits of `bits` (the bits of the source, i32 for f32, i16 for f16)
    converted as `kind` (see _convert_scalar): i16 for f16 and bf16, i32 for
    f32."""
    a = o.a
    if kind == "f32>f16":
        return a.TruncIOp(o.i16, _f32_bits_to_f16_bits(o, bits)).result
    h = a.ExtUIOp(o.i32, bits).result
    if kind == "f16>f32":
        return _f16_bits_to_f32_bits(o, h)
    return a.TruncIOp(o.i16, _f16_bits_to_bf16_bits(o, h)).result


def _convert_elementwise(op, kind):
    """Replace `op` (a truncf / extf) by the conversion of each element."""
    from air.ir import (
        IndexType,
        InsertionPoint,
        IntegerAttr,
        IntegerType,
        MemRefType,
        VectorType,
    )
    from air.dialects import arith, memref, scf, vector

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
            dst = _elem(res.type)
            # One element per iteration of a loop rather than each in turn:
            # the conversion is some sixty scalar ops, which a vector's worth
            # of copies makes too large for a core's program memory.
            # The loop moves the elements' bits as integers, through a
            # buffer: the core compiler mishandles elements taken out of or
            # put into a vector at a variable position.
            src_bits = o.i32 if kind == "f32>f16" else o.i16
            dst_bits = o.i32 if kind == "f16>f32" else o.i16
            bits = vector.BitCastOp(VectorType.get([n], src_bits), flat).result
            idx = IndexType.get()

            def c(v):
                return arith.ConstantOp(idx, IntegerAttr.get(idx, v)).result

            # (in the core's memory, where the herd's buffers are)
            l1 = IntegerAttr.get(IntegerType.get_signless(32), 2)
            src_buf = memref.AllocOp(
                MemRefType.get([n], src_bits, memory_space=l1), [], []
            ).result
            dst_buf = memref.AllocOp(
                MemRefType.get([n], dst_bits, memory_space=l1), [], []
            ).result
            zero = c(0)
            vector.StoreOp(bits, src_buf, [zero])
            loop = scf.ForOp(zero, c(n), c(1))
            with InsertionPoint(loop.body):
                lane = loop.induction_variable
                e = memref.LoadOp(src_buf, [lane]).result
                memref.StoreOp(_convert_bits(o, e, kind), dst_buf, [lane])
                scf.YieldOp([])
            out = vector.LoadOp(VectorType.get([n], dst_bits), dst_buf, [zero]).result
            out = vector.BitCastOp(VectorType.get([n], dst), out).result
            out = vector.ShapeCastOp(res.type, out).result
    res.replace_all_uses_with(out)
    op.erase()


_VIEWS = ("memref.collapse_shape", "memref.expand_shape", "memref.subview")


def _contract_tile(buf):
    """For L1 buffer `buf` (a value in a herd): its DMA writes, the values to
    retype and the reads, if it is filled whole by each of its DMAs and read
    only into contractions (through views, vector.transfer_read and
    vector.shape_cast into an arith.extf that only vector.contract reads).
    None otherwise. A DMA filling part of it (a block in a corner, a tile
    past a boundary) is converted on that part alone (`_dst_block`)."""
    dmas, retype, reads, zeros, todo = [], [], [], [], [buf]
    while todo:
        v = todo.pop()
        for use in v.uses:
            op = use.owner.operation
            name = op.name
            if _writes_zero(op, use):
                # (a part of the tile zeroed, a K tail's window: zero is
                # zero in either type, written as bf16)
                zeros.append(op)
            elif name in _VIEWS:
                retype.extend(op.results)
                todo.extend(op.results)
            elif name == "air.dma_memcpy_nd":
                if v != buf or not (
                    _fills_whole(op, use)
                    or (use.operand_number == 0 and _dst_block(op) is not None)
                ):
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
    return (dmas, retype, reads, zeros) if dmas and reads else None


def _writes_zero(op, use):
    """Whether `op` writes a float zero into the buffer it uses at `use`: a
    linalg.fill of it, or a vector.transfer_write or memref.store of a
    constant zero."""
    from air.ir import DenseElementsAttr, FloatAttr, OpResult

    if op.name == "linalg.fill":
        return use.operand_number == 1 and _is_zero(op.operands[0])
    if op.name not in ("vector.transfer_write", "memref.store"):
        return False
    if use.operand_number != 1:
        return False
    v = op.operands[0]
    if not isinstance(v, OpResult) or v.owner.name != "arith.constant":
        return False
    a = v.owner.attributes["value"]
    if isinstance(a, DenseElementsAttr):
        return a.is_splat and FloatAttr(a.get_splat_value()).value == 0
    return _is_zero(v)


def _zero_as_bf16(op):
    """Make `op` (`_writes_zero`) write a bf16 zero."""
    from air.ir import (
        BF16Type,
        DenseElementsAttr,
        FloatAttr,
        InsertionPoint,
        VectorType,
    )
    from air.dialects import arith

    v = op.operands[0]
    with InsertionPoint(op), op.location:
        if isinstance(v.type, VectorType):
            t = VectorType.get(VectorType(v.type).shape, BF16Type.get())
            zero = arith.ConstantOp(
                t, DenseElementsAttr.get_splat(t, FloatAttr.get(BF16Type.get(), 0.0))
            ).result
        else:
            zero = arith.ConstantOp(
                BF16Type.get(), FloatAttr.get(BF16Type.get(), 0.0)
            ).result
        if op.name == "linalg.fill":
            # (its body yields the value's type: a new fill)
            from air.dialects import linalg

            linalg.fill(zero, outs=[op.operands[1]])
            op.erase()
            return
    op.operands[0] = zero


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


def _dst_block(dma):
    """When synchronous DMA `dma` writes a block of its destination (static
    offsets and sizes along its dims, its strides the buffer's own):
    (offsets, sizes), else None."""
    from air.ir import MemRefType

    seg = [int(x) for x in dma.attributes["operandSegmentSizes"]]
    if seg[0] or len(dma.results) or any(seg[2:5]):
        return None
    t = MemRefType(dma.operands[0].type)
    vals = [
        list(dma.attributes[a]) if a in dma.attributes else []
        for a in ("static_dst_offsets", "static_dst_sizes", "static_dst_strides")
    ]
    offs, sizes, strides = vals
    shape = list(t.shape)
    if not (len(offs) == len(sizes) == len(strides) == len(shape)):
        return None
    own = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        own[i] = own[i + 1] * shape[i + 1]
    if strides != own or any(
        o < 0 or z < 1 or o + z > d for o, z, d in zip(offs, sizes, shape)
    ):
        return None
    return offs, sizes


def _memory_space(t):
    """The integer memory space of memref type `t` (0 without one, -1 if it
    is not an integer)."""
    from air.ir import IntegerAttr

    ms = t.memory_space
    if ms is None:
        return 0
    return IntegerAttr(ms).value if isinstance(ms, IntegerAttr) else -1


def _retype_bf16(v):
    from air.ir import BF16Type, MemRefType, VectorType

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


def _in_herd(op):
    """Whether `op` is nested in an air.herd."""
    p = op.parent
    while p is not None:
        if p.name == "air.herd":
            return True
        p = p.parent
    return False


def _contract_tiles(module):
    """f16 L1 allocations read only into contractions, in every herd they are
    passed to: [(alloc result, [(herd block argument, tile)])]."""
    from air.ir import F16Type, MemRefType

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
                if _in_herd(op):
                    # allocated in the herd it is used in (a tile program's
                    # buffers): the tile is the allocation itself
                    tile = _contract_tile(alloc)
                    if tile is not None:
                        out.append((alloc, [(alloc, tile)]))
                    return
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
    from air.ir import BF16Type, InsertionPoint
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
    """After `dma`, convert the elements of L1 buffer `buf` (bf16-typed,
    holding f16 bits) it writes to bf16, with a loop nest of scalar loads and
    stores: all of them, or its block (`_dst_block`)."""
    from air.ir import IndexType, InsertionPoint, IntegerAttr, MemRefType
    from air.dialects import arith, memref, scf

    index = IndexType.get()
    ops = [o.operation for o in dma.block.operations]
    at = next(k for k, o in enumerate(ops) if o == dma)
    ip = InsertionPoint(ops[at + 1]) if at + 1 < len(ops) else InsertionPoint(dma.block)

    def const(v):
        return arith.ConstantOp(index, IntegerAttr.get(index, v)).result

    with ip, dma.location:
        c1 = const(1)
        shape = list(MemRefType(buf.type).shape)
        offs, sizes = _dst_block(dma) or ([0] * len(shape), shape)

        def nest(dims, ivs):
            if not dims:
                x = memref.LoadOp(buf, ivs).result
                memref.StoreOp(_convert_scalar(_Ops(), x, "f16>bf16"), buf, ivs)
                return
            lo, n = dims[0]
            loop = scf.ForOp(const(lo), const(lo + n), c1)
            with InsertionPoint(loop.body):
                nest(dims[1:], ivs + [loop.induction_variable])
                scf.YieldOp([])

        nest(list(zip(offs, sizes)), [])


def emulate_f16(module):
    """Replace the f16 conversions of `module` (see the module doc). Must run
    before air-dependency: the in-place conversions follow their DMAs in
    program order. Returns the number of tiles retyped plus the number of
    conversions rewritten element by element."""
    from air.ir import F16Type, F32Type

    count = 0
    # Contraction-only tiles: retyped to bf16, converted in place after each
    # DMA that fills them.
    for alloc, herds in _contract_tiles(module):
        _retype_bf16(alloc)
        for arg, (dmas, retype, reads, zeros) in herds:
            _retype_bf16(arg)
            for v in retype:
                _retype_bf16(v)
            for read in reads:
                _new_padding(read)
            for op in zeros:
                _zero_as_bf16(op)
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
