# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""``tl.extra.air.bfp16``: a kernel's byte pointer argument, or an L1
buffer of bytes a herd's kernel allocates, whose data is stored as bfp16ebs8
blocks.

A block holds 8x8 values in 72 bytes: per row a shared exponent byte, then 8
int8 mantissas. The kernel loads the tensor by its logical [rows, cols]
indices, as if it were ``dtype``; after triton-shared the backend turns each
such load into a copy of the blocks and a decode (``bfp16_rewrite.py``), which
the cores' compiler reads as bfp16 blocks directly. An "air_tiles" tensor can
also be stored, a whole tile (32 rows, or 16: a tensor of 16-row tiles) or a
K half or quarter of one at a time: the backend encodes the bf16 or f32 values
into the tile's blocks.

Layouts (``blocks``):

    "rows"       blocks row-major over [rows/8][cols/8]
    "air_tiles"  tiles of 32 rows by 128 columns, 4608 bytes, row-major over
                 [rows/32][cols/128]; in a tile, blocks [2][16][2] (row block
                 pair, column block, the pair's two)
    "air_b_packets"  tiles of 64 rows by 128 columns, row-major over
                 [rows/64][cols/128]; a tile is two packets of 5120 bytes,
                 one per half of its columns, each holding blocks [4][8][2]
                 (row block pair, column block, the pair's two) and then
                 padding. Read transposed, as weights: rows are output
                 columns.

A block's shared exponent is 0 (all its mantissas 0) or at least 8, as a
bf16 block packs: the decode, the form the cores' compiler recognizes, scales
by 2^(exponent - 133) and is not defined for exponents 1 to 5.
"""

from triton.language import core

LAYOUTS = {"rows": 1, "air_tiles": 2, "air_b_packets": 3}

# The function argument attribute the backend's rewrite looks for.
MARK = "npu.bfp16"


@core.builtin
def bfp16(ptr, blocks="rows", dtype=core.bfloat16, _semantic=None, _generator=None):
    """Marks kernel argument ``ptr``, or an L1 buffer a herd's kernel
    allocates (``air.alloc``), as bfp16 blocks laid out as ``blocks`` and
    returns it as a pointer to ``dtype`` (bf16 or f32, both of which hold
    every bfp16 value exactly)."""
    blocks = core._unwrap_if_constexpr(blocks)
    dtype = core._unwrap_if_constexpr(dtype)
    if blocks not in LAYOUTS:
        raise ValueError(
            f"air.bfp16: blocks must be one of {sorted(LAYOUTS)}, not {blocks!r}"
        )
    if dtype not in (core.bfloat16, core.float32):
        raise ValueError(f"air.bfp16: dtype must be bf16 or f32, not {dtype}")
    if not ptr.type.is_ptr() or ptr.type.element_ty not in (core.int8, core.uint8):
        raise ValueError(
            f"air.bfp16: takes a pointer to the blocks' bytes (int8 or uint8), not {ptr.type}"
        )
    from .superkernel import _in_herd

    fn = _generator.fn
    idx = [i for i in range(fn.get_num_args()) if fn.args(i).id() == ptr.handle.id()]
    if idx:
        # (a function the kernel calls is inlined, which drops its arguments'
        # attributes; in a herd the superkernel reports it)
        if not _generator.is_kernel and not _in_herd():
            raise ValueError(
                "air.bfp16: marks an argument of a function the kernel calls; "
                "mark the kernel's argument"
            )
        fn.set_arg_attr(idx[0], MARK, LAYOUTS[blocks])
    else:
        if not _in_herd():
            raise ValueError("air.bfp16: takes a pointer argument of the kernel")
        # In a herd's kernel, a buffer of the core's own (air.alloc): its
        # allocation is marked and becomes a marked argument of the kernel,
        # which checks that it is one.
        ptr.handle.set_attr(MARK, _semantic.builder.get_int32_attr(LAYOUTS[blocks]))
    return _semantic.bitcast(ptr, core.pointer_type(dtype))
