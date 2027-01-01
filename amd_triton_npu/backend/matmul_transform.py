# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""
Parameterized matmul transform dialect script generator.

Generates MLIR Transform dialect scripts for matmul tiling on AIE hardware.
All matmul variants (standard BF16, padded F32 with BF16 emulation, AIE2/AIE2P)
are produced from a single template with numeric parameters.

Parameter names align with mlir-air's programming_examples/matrix_multiplication
conventions (l1_m, l1_n, l2_k) for cross-project consistency.

Usage:
    from amd_triton_npu.backend.matmul_transform import generate_matmul_transform

    # Standard BF16 matmul on AIE2P (Strix)
    mlir = generate_matmul_transform(l1_m=64, l1_n=64, l2_k=64)

    # Padded F32 matmul with BF16 emulation on AIE2P
    mlir = generate_matmul_transform(
        l1_m=64, l1_n=32, l2_k=16, bf16_emulation=True,
    )

    # Standard BF16 matmul on AIE2 (Phoenix)
    mlir = generate_matmul_transform(
        l1_m=64, l1_n=64, l2_k=64, pack_sizes=(4, 4, 8),
    )

    # Integer matmul (i8 -> i32 accumulation, inputs left as-is)
    mlir = generate_matmul_transform(
        l1_m=64, l1_n=128, l2_k=256,
        pack_sizes=(8, 8, 8), accum_type="i32",
    )
"""

from typing import Optional


def generate_matmul_transform(
    l1_m: int = 64,
    l1_n: int = 64,
    l2_k: int = 64,
    l1_k: int = None,
    pack_sizes: tuple = (8, 8, 8),
    accum_type: str = "f32",
    contract_input_type: str = None,
    bf16_emulation: bool = False,
    k_loop: bool = False,
    epilogue: bool = False,
    k_tail: Optional[int] = None,
    b_k_contiguous: bool = False,
    decoded: tuple = ((), ()),
    decoded_tiles: tuple = ((), ()),
    decoded_views: tuple = ((), ()),
) -> str:
    """Generate a matmul transform dialect MLIR script.

    Args:
        l1_m: Per-core L1 tile size in raw M elements. Must be divisible
            by pack_sizes[0]. Each AIE core processes a l1_m x l1_n output
            block.
        l1_n: Per-core L1 tile size in raw N elements. Must be divisible
            by pack_sizes[1].
        l2_k: L3-to-L2 copy tile size along K dimension, and the outer
            K-reduction tile in packed space (l2_k // pack_sizes[2]).
        l1_k: Per-core K tile, mlir-air's `tile_k_l1` against its `tile_k_l2`.
            Defaults to `l2_k`, which emits exactly the single-level schedule.
            Splitting needs K tiled TWICE, in order: tile at `l2_k`, fuse the
            packs into that loop, then tile the remainder at `l1_k` and fuse
            the packs down again. Tiling once at `l1_k` leaves the packs a
            level from their loop ("operations cannot be fused"). Needs
            mlir-air #2029, which the pin includes.
        pack_sizes: Pack sizes for (M, N, K) dimensions matching the
            hardware MAC shape. Note the orderings differ: a MAC shape is
            written (M, K, N), so (4, 4, 8) here is a 4x8 x 8x4 -> 4x4 MAC.
            AIE2P is (8, 8, 8) for every type. AIE2 has one shape per input
            type: (4, 4, 8) for bf16 and (4, 8, 8) for i8.
        accum_type: Element type for the accumulator in vector.contract.
            The vector_type_cast in Phase 11 casts input[2] and output[0]
            to this type. Use "f32" for bf16 matmul, "i32" for i8/i16 matmul.
        contract_input_type: Element type for vector.contract inputs 0,1.
            If set, adds a vector_type_cast to cast the inputs to this type.
            Use "bf16" for f32 data with bf16 emulation. If None, inputs are
            left as-is after vectorization.
            Leave this None for integer matmul: the AIEVec lowering recovers
            each operand's signedness from the arith.extsi/extui it peels off
            the contraction, and casting the inputs first discards that. An
            i8 matmul with a cast here lowers with the wrong MAC signedness.
        bf16_emulation: Shorthand for contract_input_type="bf16". If True
            and contract_input_type is None, sets contract_input_type="bf16".
        k_loop: The matmul sits in the kernel's own K loop (an ``scf.for``
            carrying the accumulator, as ``acc = tl.dot(a, b, acc)`` in a
            ``for k`` loop gives). The loop then carries the packed L1
            accumulator, its pointer offsets are computed from the induction
            variable, and the L2 staging buffers are allocated once outside
            it. Each step of the loop is one L2 tile, so the kernel's K step
            must equal ``l2_k``.
        epilogue: The kernel has an elementwise tail after the matmul, such
            as ``tl.dot(a, b) * s``, an activation or ``.to(tl.bfloat16)``.
            The tail runs on the epilogue herd, on the packed accumulator in
            L1, before the unpack writes the tile back to L2. It may only read
            the accumulator, scalars and constants. A tail that reads another
            tensor (a bias, a residual) is not supported, since that tensor
            would need its own path from DDR into the core tiles.

        k_tail: K extent of the kernel K loop's last step, peeled off into a
            second contraction when K is not a multiple of the step. Its
            operands are the in-bounds part, zero-padded to a multiple of the
            pack size (by its packs). It accumulates onto the loop's result
            and is packed, tiled and mapped like the loop's contraction, with
            its own K tiling. Requires k_loop.
        b_k_contiguous: B lies in memory column by column (its K dim
            contiguous, as a transposed view gives). Its blocks are then kept
            in that order, K innermost, so that the DMAs filling them move
            runs of elements; the contraction reads them transposed.
        decoded: For A and B, the element types of the tensors the cores
            decode the operand from (empty: the operand is loaded as it is). A decoded
            operand's generic writes it in packed order, followed by an unpack
            (decoded_operands.py); the unpack folds with the schedule's pack,
            and the decode takes the pack's place: it is tiled with the packed
            matmul and runs on the cores, after its inputs are copied to L1.
            Requires k_loop and no k_tail.
        decoded_tiles: For A and B, the tile sizes a core decodes the
            operand by (decoded_operands.py): a part of one block at a time.
        decoded_views: For A and B, whether each input of the decode is a
            view (an expand_shape) of a tensor the kernel loaded: the cores
            take a copy of that tensor's tile, and the decode reads the view
            of the copy. An input the core computes first, from a tensor of
            its own (a generic marked `<decode mark>_input`), is (its tile
            sizes, whether its input is such a view).

    Returns:
        Complete MLIR module string with transform.with_named_sequence.
    """
    pack_m, pack_n, pack_k = pack_sizes
    b_inner_perm = "" if b_k_contiguous else " inner_perm = [1, 0]"
    assert not any(decoded) or (k_loop and not k_tail), decoded

    # bf16_emulation is shorthand for contract_input_type="bf16"
    if bf16_emulation and contract_input_type is None:
        contract_input_type = "bf16"

    assert l1_m % pack_m == 0, f"l1_m={l1_m} must be divisible by pack_m={pack_m}"
    assert l1_n % pack_n == 0, f"l1_n={l1_n} must be divisible by pack_n={pack_n}"
    assert l2_k % pack_k == 0, f"l2_k={l2_k} must be divisible by pack_k={pack_k}"

    # Derived parameters
    forall_l1_m = l1_m // pack_m
    forall_l1_n = l1_n // pack_n
    packed_k_tile = l2_k // pack_k
    if l1_k is None:
        l1_k = l2_k
    assert l2_k % l1_k == 0 and l1_k % pack_k == 0, (l2_k, l1_k, pack_k)
    packed_k_tile_l1 = l1_k // pack_k
    l1_k_param = f"l1_k={l1_k}, " if l1_k != l2_k else ""
    # A pack fuses down ONE level at a time, so a second K level needs a second
    # fuse before Phase 5 can pull the packs into the herd forall. Emitted only
    # when the levels differ, so l1_k == l2_k keeps the IR byte-identical.
    lhs_pack, rhs_pack, k_l1_tiling = "%fused_lhs_l1_pack", "%fused_rhs_l1_pack", ""
    if packed_k_tile_l1 != packed_k_tile:
        lhs_pack, rhs_pack = "%fused_lhs_l1_pack_l1", "%fused_rhs_l1_pack_l1"
        k_l1_tiling = f"""
        // Inner K tile: {l1_k} raw K elements per core reduction step, inside
        // the {l2_k}-deep L2 reduction the packs were just fused into.
        %tiled_reduction_l1, %inner_k_loop =
          transform.structured.tile_using_for %tiled_reduction tile_sizes [0, 0, {packed_k_tile_l1}]
          : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
        transform.annotate %inner_k_loop "k_l1_loop" : !transform.any_op

        {lhs_pack}, %4 = transform.structured.fuse_into_containing_op %fused_lhs_l1_pack into %inner_k_loop : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op)
        {rhs_pack}, %5 = transform.structured.fuse_into_containing_op %fused_rhs_l1_pack into %inner_k_loop : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op)
"""

    # The peeled last K step (k_tail): packed and tiled like the loop's
    # contraction. A partial last block is peeled so that every pack reads a
    # static part of the tile.
    tail_split, tail_pack, tail_k_tiling, tail_forall, tail_l1 = "", "", "", "", ""
    tail_share, tail_share_after_hoist = "", ""
    if k_tail:
        if not k_loop:
            raise ValueError("k_tail needs k_loop")
        tail_kb = -(-k_tail // pack_k)
        # whether the last block is partly past the matrix, and padded
        tail_partial = k_tail % pack_k != 0
        tail_l1_kb = min(packed_k_tile_l1, tail_kb)
        tail_split = """        %matmul_to_pack, %matmul_tail = transform.split_handle %matmul_all : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
"""
        tail_pack = f"""
        // Pack the tail like the loop. Its accumulator pack folds with the
        // loop's unpack, and the zero padding of A and B folds into their
        // packs.
        %packed_t = transform.structured.pack %matmul_tail packed_sizes = [{pack_m}, {pack_n}, {pack_k}]
          : (!transform.any_op) -> (!transform.any_op)
        %pack_producer_a_t = transform.get_producer_of_operand %packed_t[0]
          : (!transform.any_op) -> (!transform.any_op)
        %packed_a_t, %pack_a_t, %empty_unpack_a_t =
          transform.structured.pack_transpose %pack_producer_a_t with_compute_op(%packed_t)
          outer_perm = [1, 0] : (!transform.any_op, !transform.any_op)
          -> (!transform.any_op, !transform.any_op, !transform.any_op)
        %pack_producer_b_t = transform.get_producer_of_operand %packed_a_t[1]
          : (!transform.any_op) -> (!transform.any_op)
        %packed_b_t, %pack_b_t, %empty_unpack_b_t =
          transform.structured.pack_transpose %pack_producer_b_t with_compute_op(%packed_a_t)
          outer_perm = [1, 0]{b_inner_perm} : (!transform.any_op, !transform.any_op)
          -> (!transform.any_op, !transform.any_op, !transform.any_op)
        %unpack_t = transform.get_consumers_of_result %packed_b_t[0]
          : (!transform.any_op) -> (!transform.any_op)
        %packed_c_t, %pack_c_t, %unpack_c_t =
          transform.structured.pack_transpose %unpack_t with_compute_op(%packed_b_t)
          outer_perm = [1, 0] : (!transform.any_op, !transform.any_op)
          -> (!transform.any_op, !transform.any_op, !transform.any_op)
        transform.annotate %packed_c_t "packed_matmul_tail" : !transform.any_op
        %func_tail_pack = transform.structured.match ops{{["func.func"]}} in %arg1 : (!transform.any_op) -> !transform.any_op
        transform.apply_patterns to %func_tail_pack {{
            transform.apply_patterns.tensor.fold_into_pack_and_unpack
            transform.apply_patterns.canonicalization
        }} : !transform.any_op
"""
        tail_k_tiling = f"""
        // Tile the tail's K into its whole blocks and its last block (peeled,
        // so that the packs read a static part of the tile), then into L1
        // steps of {tail_l1_kb} block(s), as the loop's.
        %tail_mm = transform.structured.match ops{{["linalg.generic"]}} attributes{{packed_matmul_tail}} in %arg1 : (!transform.any_op) -> !transform.any_op
        // The padding made new pack ops: take them from the operands.
        %tail_pack_a = transform.get_producer_of_operand %tail_mm[0] : (!transform.any_op) -> (!transform.any_op)
        %tail_pack_b = transform.get_producer_of_operand %tail_mm[1] : (!transform.any_op) -> (!transform.any_op)
        %tiled_reduction_t, %outer_for_loop_t =
          transform.structured.tile_using_for %tail_mm tile_sizes [0, 0, {max(tail_kb - 1, 1) if tail_partial else tail_kb}]
          : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
        %fused_a_t, %fa_t = transform.structured.fuse_into_containing_op %tail_pack_a into %outer_for_loop_t : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op)
        %fused_b_t, %fb_t = transform.structured.fuse_into_containing_op %tail_pack_b into %outer_for_loop_t : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op)
"""
        if tail_partial and tail_kb > 1:
            # Two blocks tile evenly into two steps, and loop.peel only peels
            # a partial last step, so the first step is peeled instead
            # (peel_front, set in the op's generic form).
            peel = (
                '"transform.loop.peel"(%outer_for_loop_t_for) <{peel_front = true}>'
                if tail_kb == 2
                else "transform.loop.peel %outer_for_loop_t_for"
            )
            tail_k_tiling += f"""        %outer_for_loop_t_for = transform.cast %outer_for_loop_t : !transform.any_op to !transform.op<"scf.for">
        %tail_blocks, %tail_last_block = {peel} : (!transform.op<"scf.for">) -> (!transform.any_op, !transform.any_op)
"""
        tail_k_tiling += f"""        %tail_parts = transform.structured.match ops{{["linalg.generic"]}} attributes{{packed_matmul_tail}} in %arg1 : (!transform.any_op) -> !transform.any_op
        transform.foreach %tail_parts : !transform.any_op {{
        ^bb0(%tail_part: !transform.any_op):
          %tail_part_a = transform.get_producer_of_operand %tail_part[0] : (!transform.any_op) -> (!transform.any_op)
          %tail_part_b = transform.get_producer_of_operand %tail_part[1] : (!transform.any_op) -> (!transform.any_op)
          %tail_l1_mm, %tail_l1_loop =
            transform.structured.tile_using_for %tail_part tile_sizes [0, 0, {tail_l1_kb}]
            : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
          %tail_l1_a, %tail_l1_fa = transform.structured.fuse_into_containing_op %tail_part_a into %tail_l1_loop : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op)
          %tail_l1_b, %tail_l1_fb = transform.structured.fuse_into_containing_op %tail_part_b into %tail_l1_loop : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op)
        }}
"""
        tail_forall = f"""
        // The tail's contraction(s) (a peeled L1 step makes two) on the herd,
        // their packs fused in.
        %tail_mms = transform.structured.match ops{{["linalg.generic"]}} attributes{{packed_matmul_tail}} in %arg1 : (!transform.any_op) -> !transform.any_op
        transform.foreach %tail_mms : !transform.any_op {{
        ^bb0(%tail_one: !transform.any_op):
          %tail_in_a = transform.get_producer_of_operand %tail_one[0] : (!transform.any_op) -> (!transform.any_op)
          %tail_in_b = transform.get_producer_of_operand %tail_one[1] : (!transform.any_op) -> (!transform.any_op)
          %tail_tiled, %tail_forall_one =
            transform.structured.tile_using_forall %tail_one tile_sizes [{forall_l1_m}, {forall_l1_n}, 0] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
          transform.annotate %tail_forall_one "compute_forall" : !transform.any_op
          transform.annotate %tail_tiled "matmul_compute" : !transform.any_op
          %tail_fa, %tail_fa_c = transform.structured.fuse_into_containing_op %tail_in_a into %tail_forall_one : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op)
          %tail_fb, %tail_fb_c = transform.structured.fuse_into_containing_op %tail_in_b into %tail_forall_one : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op)
          transform.annotate %tail_fa "tail_l1_pack_a" : !transform.any_op
          transform.annotate %tail_fb "tail_l1_pack_b" : !transform.any_op
        }}
"""
        tail_l1 = """
        // Promote the tail's packs to L1, in buffers marked l1_a / l1_b to be
        // shared with the loop's below.
        %tail_l1_packs_a = transform.structured.match ops{["linalg.pack"]} attributes{tail_l1_pack_a} in %arg1 : (!transform.any_op) -> !transform.any_op
        transform.foreach %tail_l1_packs_a : !transform.any_op {
        ^bb0(%tail_l1_one: !transform.any_op):
          %tail_buf, %tail_new = transform.structured.bufferize_to_allocation %tail_l1_one
            <{memory_space = 2, bufferize_destination_only, emit_dealloc}> : !transform.any_op
          %tail_alloc = transform.get_defining_op %tail_buf : (!transform.any_value) -> !transform.any_op
          transform.annotate %tail_alloc "l1_a" : !transform.any_op
        }
        %tail_l1_packs_b = transform.structured.match ops{["linalg.pack"]} attributes{tail_l1_pack_b} in %arg1 : (!transform.any_op) -> !transform.any_op
        transform.foreach %tail_l1_packs_b : !transform.any_op {
        ^bb0(%tail_l1_one: !transform.any_op):
          %tail_buf, %tail_new = transform.structured.bufferize_to_allocation %tail_l1_one
            <{memory_space = 2, bufferize_destination_only, emit_dealloc}> : !transform.any_op
          %tail_alloc = transform.get_defining_op %tail_buf : (!transform.any_value) -> !transform.any_op
          transform.annotate %tail_alloc "l1_b" : !transform.any_op
        }
"""
        # The loop's steps and the tail's run one after another, each in a
        # herd, sharing one L1 buffer for A's tiles and one for B's, so that
        # their transfers can share a channel each.
        tail_share = """
        %alloc_l1_a = transform.get_defining_op %buffer_a : (!transform.any_value) -> !transform.any_op
        transform.annotate %alloc_l1_a "l1_a" : !transform.any_op
        %alloc_l1_b = transform.get_defining_op %buffer_b : (!transform.any_value) -> !transform.any_op
        transform.annotate %alloc_l1_b "l1_b" : !transform.any_op
"""
        tail_share_after_hoist = """
        // Likewise the L2 staging buffers, marked k_stage_a / k_stage_b by
        // driver._peel_k_tail. The tail's are no larger than the loop's.
        %l2_a_allocs = transform.structured.match ops{["memref.alloc"]} attributes{k_stage_a} in %arg1 : (!transform.any_op) -> !transform.any_op
        %l2_a_shared = transform.air.share_alloc %l2_a_allocs : (!transform.any_op) -> !transform.any_op
        %l2_b_allocs = transform.structured.match ops{["memref.alloc"]} attributes{k_stage_b} in %arg1 : (!transform.any_op) -> !transform.any_op
        %l2_b_shared = transform.air.share_alloc %l2_b_allocs : (!transform.any_op) -> !transform.any_op
        %l1_a_allocs = transform.structured.match ops{["memref.alloc"]} attributes{l1_a} in %arg1 : (!transform.any_op) -> !transform.any_op
        %l1_a_shared = transform.air.share_alloc %l1_a_allocs : (!transform.any_op) -> !transform.any_op
        %l1_b_allocs = transform.structured.match ops{["memref.alloc"]} attributes{l1_b} in %arg1 : (!transform.any_op) -> !transform.any_op
        %l1_b_shared = transform.air.share_alloc %l1_b_allocs : (!transform.any_op) -> !transform.any_op
"""

    unpack_match = (
        '        %unpack_op = transform.structured.match ops{["linalg.unpack"]}'
        " in %arg1 : (!transform.any_op) -> !transform.any_op\n"
    )
    unpack_target = "%unpack_op"
    # Contract input type cast: cast vector.contract inputs 0,1 to the
    # target type. This matches the hardware MAC unit's native input type.
    # - bf16 matmul: inputs stay bf16 (no cast needed)
    # - bf16 emulation (f32 data): cast inputs f32->bf16
    # - integer matmul: no cast. The AIEVec lowering takes each operand's
    #   signedness from the arith.extsi/extui it peels off the contraction,
    #   so casting here would drop it and pick the wrong MAC signedness.
    input_cast = ""
    if contract_input_type is not None:
        input_cast = f"""
        // Cast vector.contract inputs 0,1 to {contract_input_type}
        // (matches hardware MAC unit native input type)
        %vector_contracts_2 = transform.structured.match ops{{["vector.contract"]}} in %arg1 : (!transform.any_op) -> !transform.any_op
        %result11b = transform.air.vector_type_cast %vector_contracts_2 <{{target_element_type = {contract_input_type}, input_indices = [0, 1], output_indices = []}}> : (!transform.any_op) -> !transform.any_op
"""

    # The compute herd's inner loop: 2x2 register blocking over the packed
    # contraction, then both loops unrolled, so four `vector.contract` share
    # their operand loads. Built here, after `input_cast`, because it
    # interpolates it.
    matmul_vector_tiling = """\
        %generic2 = transform.structured.match ops{["linalg.generic"]} attributes{matmul_compute} in %arg1 : (!transform.any_op) -> !transform.any_op
        %inner_most_generics, %vec_loops:3 =
          transform.structured.tile_using_for %generic2 tile_sizes [2, 2, 1, 0, 0, 0]
          : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op, !transform.any_op)

        %inner_most_matmul_to_unroll, %vec_loops_to_unroll:2 =
          transform.structured.tile_using_for %inner_most_generics tile_sizes [1, 1, 0, 0, 0, 0]
          : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op)
        transform.loop.unroll %vec_loops_to_unroll#1 factor = 2 : !transform.any_op
        transform.loop.unroll %vec_loops_to_unroll#0 factor = 2 : !transform.any_op

"""
    # The kernel's own K loop: computed offsets, a packed accumulator carried
    # through it, L2 staging allocated once.
    k_loop_offsets, acc_pack, hoist_allocs = "", "%pack_c", ""
    if k_loop:
        k_loop_offsets = """
        %k_loops_in = transform.structured.match ops{["scf.for"]} in %arg1 : (!transform.any_op) -> !transform.any_op
        %k_loops_iv = transform.air.fold_iter_args_into_induction_var %k_loops_in : (!transform.any_op) -> !transform.any_op
        %func_k_loop = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
        transform.apply_patterns to %func_k_loop {
            transform.apply_patterns.canonicalization
        } : !transform.any_op
        %k_loops = transform.structured.match ops{["scf.for"]} in %arg1 : (!transform.any_op) -> !transform.any_op
        transform.annotate %k_loops "kernel_k_loop" : !transform.any_op
"""
        acc_pack = "%acc_pack"
        # Only the L2 staging: a core's L1 tiles stay in its herd. With a
        # K tail the L1 tiles are hoisted too, to be shared with the tail's
        # herd; the driver then gives each core its slice of them.
        hoist_space = "" if k_tail else " <{memory_space = 1 : i32}>"
        hoist_allocs = f"""
        %func_hoist = transform.structured.match ops{{["func.func"]}} in %arg1 : (!transform.any_op) -> !transform.any_op
        transform.air.hoist_static_alloc %func_hoist{hoist_space} : (!transform.any_op) -> ()
"""

    # In a kernel K loop each step is one L2 tile: its copies need no tiling
    # of their own, and the loop already holds them with the compute.
    copy_tiling = (
        ""
        if k_loop
        else f"""\
        %copies = transform.structured.match ops{{["linalg.copy"]}} in %arg1  : (!transform.any_op) -> !transform.any_op
        %copy1, %copy2 = transform.split_handle %copies : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
        %tiled_copy1, %tile_copy_loop1 =
          transform.structured.tile_using_for %copy1 tile_sizes [0, {l2_k}]
          : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
        transform.annotate %tile_copy_loop1 "copy_a_loop" : !transform.any_op
        %tiled_copy2, %tile_copy_loop2 =
          transform.structured.tile_using_for %copy2 tile_sizes [{l2_k}]
          : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
        transform.annotate %tile_copy_loop2 "copy_b_loop" : !transform.any_op
"""
    )
    phase_8 = (
        ""
        if k_loop
        else f"""\
    //==========================================================================
    // PHASE 8: FUSE LOOPS FOR L2 PINGPONG BUFFERING
    //==========================================================================

        %for_loop_copy_1 = transform.structured.match ops{{["scf.for"]}} attributes{{copy_a_loop}} in %arg1 : (!transform.any_op) -> !transform.any_op
        %for_loop_copy_2 = transform.structured.match ops{{["scf.for"]}} attributes{{copy_b_loop}} in %arg1 : (!transform.any_op) -> !transform.any_op
        %main_for_loop = transform.structured.match ops{{["scf.for"]}} attributes{{k_reduction_loop}} in %arg1 : (!transform.any_op) -> !transform.any_op
        %main_for_loop_norm = transform.air.normalize_for_bounds %main_for_loop : (!transform.any_op) -> !transform.any_op
        transform.apply_cse to %func_op_updated_1 : !transform.any_op
        %fused_for_loop_2 = transform.loop.fuse_sibling %for_loop_copy_2 into %main_for_loop_norm
          : (!transform.any_op, !transform.any_op) -> !transform.any_op
        %fused_for_loop_1 = transform.loop.fuse_sibling %for_loop_copy_1 into %fused_for_loop_2
          : (!transform.any_op, !transform.any_op) -> !transform.any_op

"""
    )

    # The elementwise tail after the matmul, run on the epilogue herd. The
    # steps that take no parameters are in transform_library/epilogue.mlir.
    ep_prefuse = ep_dlp = ep_fuse = ep_vector_tiling = ep_herd_cast = ""
    if epilogue:
        # Rows per vector op, so each op in the tail is 16 lanes wide.
        ep_rows = 16 // pack_n
        assert 1 <= ep_rows <= pack_m and 16 % pack_n == 0, (pack_m, pack_n)
        ep_prefuse = """
        transform.include @epilogue_fuse_tail failures(propagate) (%arg1)
          : (!transform.any_op) -> ()
"""
        ep_dlp = """
        transform.include @epilogue_unpack_after_tail failures(propagate) (%arg1)
          : (!transform.any_op) -> ()
"""
        unpack_to_l2 = """        transform.include @epilogue_unpack_to_l2 failures(propagate) (%arg1)
          : (!transform.any_op) -> ()
"""
        unpack_match = unpack_to_l2 + unpack_match
        # Run the tail pack_m rows at a time so its L1 output is a strip, not
        # a second core tile. It is fused once per loop level. The row loop is
        # normalized to unit step to keep `floordiv` out of the accumulator
        # index, which AIR's per-core L1 partitioning needs.
        ep_fuse = f"""        %ep_rows_unpack, %ep_rows_loop =
          transform.structured.tile_using_for %epilogue_tiled_unpack tile_sizes [{pack_m}, 0]
            : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
        %ep_op = transform.structured.match ops{{["linalg.generic"]}} attributes{{epilogue_op}} in %arg1 : (!transform.any_op) -> !transform.any_op
        %ep_fused0, %ep_loop0 = transform.structured.fuse_into_containing_op %ep_op into %epilogue_forall : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op)
        %ep_fused, %ep_loop = transform.structured.fuse_into_containing_op %ep_fused0 into %ep_rows_loop : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op)
        %ep_rows_unit = transform.air.normalize_loop_to_unit_step %ep_loop : (!transform.any_op) -> !transform.any_op
        %ep_norm_func = transform.structured.match ops{{["func.func"]}} in %arg1 : (!transform.any_op) -> !transform.any_op
        transform.apply_patterns to %ep_norm_func {{
            transform.apply_patterns.canonicalization
        }} : !transform.any_op
        %ep_l1_buf, %ep_l1 = transform.structured.bufferize_to_allocation %ep_fused
            <{{memory_space = 2, bufferize_destination_only, emit_dealloc}}> : !transform.any_op
"""
        ep_vector_tiling = f"""\
        %ep_v = transform.structured.match ops{{["linalg.generic"]}} attributes{{epilogue_op}} in %arg1 : (!transform.any_op) -> !transform.any_op
        %ep_v_tiled, %ep_v_loops:3 =
          transform.structured.tile_using_for %ep_v tile_sizes [1, 1, {ep_rows}, 0]
          : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op, !transform.any_op)
"""
        ep_herd_cast = """        transform.include @epilogue_vectorize failures(propagate) (%arg1)
          : (!transform.any_op) -> ()
"""

    # Phase 10 takes every herd; there is no herd to leave alone.
    herd_vectorize_filter = ""
    # The accumulator hoisting and pointer optimizations of the innermost
    # loop expect it to be the K loop inside per-core M / N loops: they are
    # emitted only with at least 4 packs per core along M and N, and not
    # with a K tail, whose core steps are one K block each (no K loop in the
    # herd).
    loop_opts = ""
    if l1_m // pack_m >= 4 and l1_n // pack_n >= 4 and not k_tail:
        loop_opts = """
        %scf_fors_1 = transform.structured.match ops{["scf.for"]} in %herd2_1 : (!transform.any_op) -> !transform.any_op
        %innermost_for, %outer_fors = transform.split_handle %scf_fors_1 overflow_result = 1 : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
        %innermost_for_updated_3 = transform.air.hoist_loop_invariant_transfers %herd2_1, %innermost_for : (!transform.any_op, !transform.any_op) -> !transform.any_op

    //==========================================================================
    // PHASE 12: FINAL LOOP OPTIMIZATIONS
    //==========================================================================

        %innermost_for_updated_4 = transform.air.flatten_for_iter_args %innermost_for_updated_3 : (!transform.any_op) -> !transform.any_op
        %innermost_for_updated_5 = transform.air.hoist_vector_transfer_pointers %innermost_for_updated_4 : (!transform.any_op) -> !transform.any_op
"""

    # Decoded operands: the decodes write the packed operands; after their
    # unpacks fold with the packs they take the packs' place, and their
    # inputs are copied to L1 before them.
    decode_fold = promote_decoded = decoded_dmas = ""
    bubble_up = decode_vector_tiling = decode_transfers = fuse_preps = ""
    packed_c, pack_c, src_a, src_b = "%packed_c", "%pack_c", "%pack_a", "%pack_b"
    if any(decoded):
        packed_c, pack_c = "%packed_c_d", "%pack_c_d"
        rematch = ""
        for i, src in enumerate("ab"):
            if not decoded[i]:
                rematch += f"""        transform.annotate %pack_{src} "pack_{src}" : !transform.any_op
"""
        rematch_after = ""
        for i, (src, mark) in enumerate((("a", "decoded_lhs"), ("b", "decoded_rhs"))):
            op, attr = (
                ("linalg.generic", mark)
                if decoded[i]
                else ("linalg.pack", f"pack_{src}")
            )
            rematch_after += f"""        %src_{src}_d = transform.structured.match ops{{["{op}"]}} attributes{{{attr}}} in %arg1 : (!transform.any_op) -> !transform.any_op
"""
        src_a, src_b = "%src_a_d", "%src_b_d"
        # (a decode split within its blocks writes them through a collapse:
        # the slices the tiling takes of it move above the collapse, onto the
        # decode, which can then be fused)
        bubble_up = """        %func_bubble = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
        transform.apply_patterns to %func_bubble {
            transform.apply_patterns.tensor.bubble_up_extract_slice
        } : !transform.any_op
"""
        # What a decode computes from an input alone, computed before it on
        # the core (decoded_operands.py): fused with it, and run a part of a
        # block at a time like it.
        for i, mark in enumerate(("decoded_lhs", "decoded_rhs")):
            preps = [v for v in decoded_views[i] if isinstance(v, tuple)]
            if not preps:
                continue
            fuse_preps += f"""        %{mark}_inputs_TAG = transform.structured.match ops{{["linalg.generic"]}} attributes{{{mark}_input}} in %arg1 : (!transform.any_op) -> !transform.any_op
        %{mark}_inputs_TAG_fused, %{mark}_inputs_TAG_loop = transform.structured.fuse_into_containing_op %{mark}_inputs_TAG into LOOP : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op)
"""
            # (one match takes them all: they are tiled alike)
            assert len({p[0] for p in preps}) == 1, preps
            ptiles = preps[0][0]
            if ptiles:
                n = len(ptiles)
                decode_vector_tiling += f"""        %{mark}_in0_v = transform.structured.match ops{{["linalg.generic"]}} attributes{{{mark}_input}} in %arg1 : (!transform.any_op) -> !transform.any_op
        %{mark}_in0_block, %{mark}_in0_loops:{n} = transform.structured.tile_using_for %{mark}_in0_v tile_sizes [{", ".join(map(str, ptiles))}]
          : (!transform.any_op) -> (!transform.any_op{", !transform.any_op" * n})
        transform.annotate %{mark}_in0_loops#0 "decode_loop" : !transform.any_op
"""
        # A decode runs a block at a time: tiled to one along the blocks'
        # dims, which then drop out, its inputs are read through projected
        # permutations (decoded_operands.py) and it vectorizes.
        for i, mark in enumerate(("decoded_lhs", "decoded_rhs")):
            nb = len(decoded_tiles[i])
            ones = ", ".join(str(t) for t in decoded_tiles[i])
            if decoded[i] and nb:
                decode_vector_tiling += f"""        %{mark}_v = transform.structured.match ops{{["linalg.generic"]}} attributes{{{mark}}} in %arg1 : (!transform.any_op) -> !transform.any_op
        %{mark}_block, %{mark}_loops:{nb} = transform.structured.tile_using_for %{mark}_v tile_sizes [{ones}]
          : (!transform.any_op) -> (!transform.any_op{", !transform.any_op" * nb})
        transform.annotate %{mark}_loops#0 "decode_loop" : !transform.any_op
"""
                # (four parts of blocks a trip, independent of one another:
                # the core's schedule overlaps their multiplies' latencies;
                # eight spill)
                for loop, factor in ((nb - 1, 2), (nb - 2, 2)):
                    if loop >= 0:
                        decode_vector_tiling += f"""        transform.loop.unroll %{mark}_loops#{loop} factor = {factor} : !transform.any_op
"""
        # A decode reads its inputs through broadcasts and transposes: as
        # reads in memory order, then shuffles of the vectors read.
        decode_transfers = """        %func_decode_transfers = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
        transform.apply_patterns to %func_decode_transfers {
            transform.apply_patterns.vector.transfer_permutation_patterns
        } : !transform.any_op
        // (the decodes' vectors made rank 1, the matmul's left as they are)
        %decode_loops = transform.structured.match ops{["scf.for"]} attributes{decode_loop} in %arg1 : (!transform.any_op) -> !transform.any_op
        %decode_loops_1 = transform.air.linearize_vectors %decode_loops arch = "aie2p" : (!transform.any_op) -> !transform.any_op
        transform.apply_patterns to %func_decode_transfers {
            transform.apply_patterns.canonicalization
        } : !transform.any_op
        // (again, on the shift amounts the canonicalization folded to
        // constants: a nibble's shift unpacks the bytes)
        %decode_loops_2 = transform.structured.match ops{["scf.for"]} attributes{decode_loop} in %arg1 : (!transform.any_op) -> !transform.any_op
        %decode_loops_3 = transform.air.linearize_vectors %decode_loops_2 arch = "aie2p" : (!transform.any_op) -> !transform.any_op
        transform.apply_patterns to %func_decode_transfers {
            transform.apply_patterns.canonicalization
        } : !transform.any_op
"""
        # (before the matmul's tiling for vectorization makes unit dims of
        # its own)
        decode_vector_tiling += """        %func_decoded_blocks = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
        %func_decoded_blocks_1 = transform.air.fold_unit_extent_dims %func_decoded_blocks : (!transform.any_op) -> !transform.any_op
"""
        decoded_dmas = """        // The copies of the decodes' inputs into L1 are DMAs (vectorizing
        // would make them the cores' reads of L2)
        %decoded_herds = transform.structured.match ops{["air.herd"]} attributes{compute_herd} in %arg1 : (!transform.any_op) -> !transform.any_op
        %decoded_copies = transform.structured.match ops{["memref.copy"]} in %decoded_herds : (!transform.any_op) -> !transform.any_op
        %decoded_dmas = transform.air.copy_to_dma %decoded_copies : (!transform.any_op) -> !transform.any_op

"""
        decode_fold = f"""
        // The decodes write the packed operands (decoded_operands.py): their
        // unpacks fold with the packs, and the decodes take the packs' place.
        transform.annotate %packed_c "packed_matmul" : !transform.any_op
        transform.annotate %pack_c "acc_pack" : !transform.any_op
{rematch}        %func_decoded = transform.structured.match ops{{["func.func"]}} in %arg1 : (!transform.any_op) -> !transform.any_op
        transform.apply_patterns to %func_decoded {{
            transform.apply_patterns.canonicalization
        }} : !transform.any_op
        %packed_c_d = transform.structured.match ops{{["linalg.generic"]}} attributes{{packed_matmul}} in %arg1 : (!transform.any_op) -> !transform.any_op
        // (the accumulator's pack, or, with the K loop of one step folded
        // away, the fill of the packed accumulator it folds into)
        %pack_c_d = transform.get_producer_of_operand %packed_c_d[2] : (!transform.any_op) -> !transform.any_op
{rematch_after}"""
        if any(any(v) for v in decoded_views):
            # (the tiles of the tensors the decodes read, under the views)
            promote_decoded += bubble_up.replace("%func_bubble", "%func_bubble_l1")
        for i, side in enumerate("ab"):
            if not decoded[i]:
                continue
            handle = ("%fused_lhs_l1_pack2", "%fused_rhs_l1_pack2")[i]
            views = decoded_views[i] or (False,) * len(decoded[i])
            promote_decoded += f"""
        // The tensors {side.upper()}'s decode reads, copied to L1
"""
            for j, view in enumerate(views):
                value = f"%decoded_{side}_in{j}"
                if isinstance(view, tuple):
                    # (computed on the core from a tensor of its own: in L1,
                    # and that tensor copied to L1 in its turn)
                    prep = f"%decoded_{side}_prep{j}"
                    promote_decoded += f"""        {prep} = transform.get_producer_of_operand {handle}[{j}]
          : (!transform.any_op) -> !transform.any_op
        {prep}_buf, {prep}_l1 = transform.structured.bufferize_to_allocation {prep}
          <{{memory_space = 2, bufferize_destination_only, emit_dealloc}}> : !transform.any_op
        {value} = transform.get_operand {prep}[0]
          : (!transform.any_op) -> !transform.any_value
"""
                    view = view[1]
                else:
                    promote_decoded += f"""        {value} = transform.get_operand {handle}[{j}]
          : (!transform.any_op) -> !transform.any_value
"""
                if view:
                    promote_decoded += f"""        {value}_view = transform.get_defining_op {value} : (!transform.any_value) -> !transform.any_op
        {value}_tile = transform.get_operand {value}_view[0]
          : (!transform.any_op) -> !transform.any_value
"""
                    value += "_tile"
                promote_decoded += f"""        {value}_l1 = transform.structured.promote_tensor to 2 {value}
          : !transform.any_value
"""

    phase_11_12 = f"""\
    //==========================================================================
    // PHASE 11: HOIST LOOP-INVARIANT VECTOR TRANSFERS
    //==========================================================================

        %herd2_1 = transform.structured.match ops{{["air.herd"]}} attributes{{compute_herd}} in %arg1 : (!transform.any_op) -> !transform.any_op

        // Cast accumulator (input[2]) and output[0] to {accum_type}
        %vector_contracts = transform.structured.match ops{{["vector.contract"]}} in %arg1 : (!transform.any_op) -> !transform.any_op
        %result11 = transform.air.vector_type_cast %vector_contracts <{{target_element_type = {accum_type}, input_indices = [2], output_indices = [0]}}> : (!transform.any_op) -> !transform.any_op
{input_cast}\

{loop_opts}
"""

    return f"""\
// Auto-generated by matmul_transform.py — do not edit manually.
// Parameters: l1_m={l1_m}, l1_n={l1_n}, l2_k={l2_k}, {l1_k_param}\
pack=[{pack_m},{pack_n},{pack_k}], accum={accum_type}, contract_in={contract_input_type}{", k_loop" if k_loop else ""}{", epilogue" if epilogue else ""}
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT

module attributes {{transform.with_named_sequence}} {{
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {{transform.readonly}}) {{

    //==========================================================================
    // PHASE 0: FOLD A TRAILING ADD INTO THE CONTRACTION'S ACCUMULATOR
    // A `tt.dot` that carries a live accumulator arrives as a contraction into
    // a zero fill plus a separate add; every phase below assumes the folded
    // form. A no-op otherwise. See transform_library/fold_add.mlir.
    //==========================================================================

        transform.include @fold_add_into_matmul_init failures(propagate) (%arg1)
          : (!transform.any_op) -> ()
{ep_prefuse}
    //==========================================================================
    // PHASE 1: TILE L3->L2 MEMORY COPIES
    // Tile memref copies for streaming data from DDR (L3) to MemTile (L2).
    //==========================================================================

{k_loop_offsets}        %func10 = transform.structured.match ops{{["func.func"]}} in %arg1  : (!transform.any_op) -> !transform.any_op
        %func10_updated = transform.air.convert_memref_copy_to_linalg_copy %func10 : (!transform.any_op) -> !transform.any_op
{copy_tiling}
    //==========================================================================
    // PHASE 2: PROMOTE OUTPUT TO L2
    // Allocate output buffer (C) in L2 for accumulation.
    //==========================================================================

        %result_l2 = transform.structured.match ops{{["linalg.fill"]}} in %arg1 : (!transform.any_op) -> !transform.any_op
        %result_l2_buffer, %result_t2_new = transform.structured.bufferize_to_allocation %result_l2
            <{{memory_space = 1, bufferize_destination_only, emit_dealloc}}> : !transform.any_op

    //==========================================================================
    // PHASE 3: PACK MATMUL FOR VECTORIZED COMPUTATION
    // Pack [{pack_m}, {pack_n}, {pack_k}], transpose A/B/C, promote C pack to L1.
    //==========================================================================

        %{"matmul_all" if k_tail else "matmul_to_pack"} = transform.structured.match ops{{["linalg.matmul"]}} in %arg1 : (!transform.any_op) -> !transform.any_op
{tail_split}        %packed = transform.structured.pack %matmul_to_pack packed_sizes = [{pack_m}, {pack_n}, {pack_k}]
          : (!transform.any_op) -> (!transform.any_op)

        // Transpose A: outer_perm [1,0]
        %pack_producer_a = transform.get_producer_of_operand %packed[0]
          : (!transform.any_op) -> (!transform.any_op)
        %packed_a, %pack_a, %empty_unpack_a =
          transform.structured.pack_transpose %pack_producer_a with_compute_op(%packed)
          outer_perm = [1, 0] : (!transform.any_op, !transform.any_op)
          -> (!transform.any_op, !transform.any_op, !transform.any_op)

        // Transpose B: outer_perm [1,0], and inner_perm [1,0] unless its K is
        // contiguous
        %pack_producer_b = transform.get_producer_of_operand %packed_a[1]
          : (!transform.any_op) -> (!transform.any_op)
        %packed_b, %pack_b, %empty_unpack_b =
          transform.structured.pack_transpose %pack_producer_b with_compute_op(%packed_a)
          outer_perm = [1, 0]{b_inner_perm} : (!transform.any_op, !transform.any_op)
          -> (!transform.any_op, !transform.any_op, !transform.any_op)

        // Transpose C: outer_perm [1,0]
        %unpack = transform.get_consumers_of_result %packed_b[0]
          : (!transform.any_op) -> (!transform.any_op)
        %packed_c, %pack_c, %unpack_c =
          transform.structured.pack_transpose %unpack with_compute_op(%packed_b)
          outer_perm = [1, 0] : (!transform.any_op, !transform.any_op)
          -> (!transform.any_op, !transform.any_op, !transform.any_op)
{decode_fold}
{"" if not k_loop else """        // The K loop carries the packed accumulator: pack once before it and
        // unpack once after. A loop of one step has been folded away, and then
        // the pack is already outside any loop (or is a fill, above).
        transform.annotate PACK_C "acc_pack" : !transform.any_op
        %k_loop = transform.structured.match ops{["scf.for"]} attributes{kernel_k_loop} in %arg1 : (!transform.any_op) -> !transform.any_op
        transform.foreach %k_loop : !transform.any_op {
        ^bb0(%loop: !transform.any_op):
          %k_loop_packed, %hoisted_pack = transform.air.hoist_loop_carried_pack %loop : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
        }
        %acc_pack = transform.structured.match ops{["linalg.pack", "linalg.fill"]} attributes{acc_pack} in %arg1 : (!transform.any_op) -> !transform.any_op

""".replace("PACK_C", pack_c)}        // Promote C pack to L1
        %output_l1_pack_op_source_buffer, %output_l1_pack_op_new = transform.structured.bufferize_to_allocation {acc_pack}
            <{{memory_space = 2, bufferize_destination_only, memcpy_op = "linalg.copy", emit_dealloc}}> : !transform.any_op

        // Annotate for robust matching after K-tiling
        transform.annotate {packed_c} "packed_matmul" : !transform.any_op
{tail_pack}{ep_dlp}
    //==========================================================================
    // PHASE 4: TILE K REDUCTION AND FUSE PACK OPERATIONS
    // Tile packed K dim by {packed_k_tile} (= {l2_k} raw K elements).
    //==========================================================================

        %tiled_reduction, %outer_for_loop =
          transform.structured.tile_using_for {packed_c} tile_sizes [0, 0, {packed_k_tile}]
          : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
        transform.annotate %outer_for_loop "k_reduction_loop" : !transform.any_op

{bubble_up.replace("%func_bubble", "%func_bubble_k")}        %fused_lhs_l1_pack, %2 = transform.structured.fuse_into_containing_op {src_a} into %outer_for_loop : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op)
        %fused_rhs_l1_pack, %3 = transform.structured.fuse_into_containing_op {src_b} into %outer_for_loop : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op)
{fuse_preps.replace("LOOP", "%outer_for_loop").replace("TAG", "k")}{k_l1_tiling}{tail_k_tiling}
    //==========================================================================
    // PHASE 5: TILE FOR MULTI-CORE PARALLELISM
    // Tile [{forall_l1_m}, {forall_l1_n}, 0] for herd distribution.
    //==========================================================================

        %matmul_1 = transform.structured.match ops{{["linalg.generic"]}} attributes{{packed_matmul}} in %arg1 : (!transform.any_op) -> !transform.any_op
        %tiled_matmul_1, %inner_forall =
          transform.structured.tile_using_forall %matmul_1 tile_sizes [{forall_l1_m}, {forall_l1_n}, 0] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
        transform.annotate %inner_forall "compute_forall" : !transform.any_op
        transform.annotate %tiled_matmul_1 "matmul_compute" : !transform.any_op

{bubble_up.replace("%func_bubble", "%func_bubble_herd")}        %fused_lhs_l1_pack2, %6 = transform.structured.fuse_into_containing_op {lhs_pack} into %inner_forall : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op)
        %fused_rhs_l1_pack2, %7 = transform.structured.fuse_into_containing_op {rhs_pack} into %inner_forall : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op)
{fuse_preps.replace("LOOP", "%inner_forall").replace("TAG", "herd")}{tail_forall}
        %func_2 = transform.structured.match ops{{["func.func"]}} in %arg1 : (!transform.any_op) -> !transform.any_op
        transform.apply_patterns to %func_2 {{
            transform.apply_patterns.linalg.tiling_canonicalization
            transform.apply_patterns.scf.for_loop_canonicalization
            transform.apply_patterns.canonicalization
        }} : !transform.any_op
        transform.apply_cse to %func_2 : !transform.any_op

    //==========================================================================
    // PHASE 6: PROMOTE INPUTS TO L1 AND TILE PROLOGUE/EPILOGUE
    //==========================================================================

{promote_decoded}        // Promote A and B to L1
        %buffer_a, %new_a = transform.structured.bufferize_to_allocation %fused_lhs_l1_pack2
          <{{memory_space = 2, bufferize_destination_only, emit_dealloc}}> : !transform.any_op
        %buffer_b, %new_b = transform.structured.bufferize_to_allocation %fused_rhs_l1_pack2
          <{{memory_space = 2, bufferize_destination_only, emit_dealloc}}> : !transform.any_op
{tail_share}
{tail_l1}
        // Prologue: fill -> generalize -> interchange -> tile for herd
        %fill_op = transform.structured.match ops{{["linalg.fill"]}} in %arg1 : (!transform.any_op) -> !transform.any_op
        %generic_fill_op = transform.structured.generalize %fill_op
            : (!transform.any_op) -> !transform.any_op
        transform.annotate %generic_fill_op "init_fill" : !transform.any_op
        %interchanged_fill_op = transform.structured.interchange %generic_fill_op
          iterator_interchange = [1, 0, 2, 3]
          : (!transform.any_op) -> !transform.any_op
        %prologue_tiled_fill, %prologue_forall =
          transform.structured.tile_using_forall %interchanged_fill_op tile_sizes [{forall_l1_m}, {forall_l1_n}]
            : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
        transform.annotate %prologue_forall "prologue_forall" : !transform.any_op

        // Epilogue: unpack -> tile for L2 write-back
{unpack_match}        %epilogue_tiled_unpack, %epilogue_forall =
          transform.structured.tile_using_forall {unpack_target} tile_sizes [{l1_m}, {l1_n}]
            : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
        transform.annotate %epilogue_forall "epilogue_forall" : !transform.any_op
{ep_fuse}
        %func_3 = transform.structured.match ops{{["func.func"]}} in %arg1 : (!transform.any_op) -> !transform.any_op
        transform.apply_patterns to %func_3 {{
            transform.apply_patterns.linalg.tiling_canonicalization
            transform.apply_patterns.scf.for_loop_canonicalization
            transform.apply_patterns.canonicalization
        }} : !transform.any_op
        transform.apply_cse to %func_3 : !transform.any_op

    //==========================================================================
    // PHASE 7: BUFFERIZATION AND MEMORY OPTIMIZATION
    //==========================================================================

        %func_op = transform.structured.match ops{{["func.func"]}} in %arg1 : (!transform.any_op) -> !transform.any_op
        %func_bufferized = transform.bufferization.one_shot_bufferize %func_op : (!transform.any_op) -> !transform.any_op

        %func6 = transform.structured.match ops{{["func.func"]}} in %arg1 : (!transform.any_op) -> !transform.any_op
        transform.apply_patterns to %func6 {{
            transform.apply_patterns.linalg.tiling_canonicalization
            transform.apply_patterns.scf.for_loop_canonicalization
            transform.apply_patterns.canonicalization
        }} : !transform.any_op
        transform.apply_cse to %func6 : !transform.any_op
        transform.apply_patterns to %func6 {{
            transform.apply_patterns.canonicalization
        }} : !transform.any_op
        %func_op_updated = transform.air.remove_uninitialized_copy %func6 : (!transform.any_op) -> !transform.any_op
        %func_op_updated_1 = transform.air.eliminate_cascade_memcpy %func_op_updated : (!transform.any_op) -> !transform.any_op
{hoist_allocs}{tail_share_after_hoist}
{phase_8}    //==========================================================================
    // PHASE 9: TILE FOR VECTORIZATION
    //==========================================================================

{decode_vector_tiling}        %generic1 = transform.structured.match ops{{["linalg.generic"]}} attributes{{init_fill}} in %arg1 : (!transform.any_op) -> !transform.any_op
{matmul_vector_tiling}{ep_vector_tiling}        %inner_most_fills, %vec_fill_loops:2 =
          transform.structured.tile_using_for %generic1 tile_sizes [1, 1, 0, 0]
          : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op)

    //==========================================================================
    // PHASE 10: CONVERT TO AIE HERDS AND VECTORIZE
    //==========================================================================

        %forall1 = transform.structured.match ops{{["scf.forall"]}} attributes{{prologue_forall}} in %arg1 : (!transform.any_op) -> !transform.any_op
        %forall2 = transform.structured.match ops{{["scf.forall"]}} attributes{{compute_forall}} in %arg1 : (!transform.any_op) -> !transform.any_op
        %forall3 = transform.structured.match ops{{["scf.forall"]}} attributes{{epilogue_forall}} in %arg1 : (!transform.any_op) -> !transform.any_op
        %parallel1 = transform.loop.forall_to_parallel %forall1  : (!transform.any_op) -> !transform.any_op
        %herd1 = transform.air.par_to_herd %parallel1 : (!transform.any_op) -> !transform.any_op
        transform.annotate %herd1 "prologue_herd" : !transform.any_op
        // (two or three with a peeled last K step: the loop's and the tail's)
        transform.foreach %forall2 : !transform.any_op {{
        ^bb0(%forall2_one: !transform.any_op):
          %parallel2 = transform.loop.forall_to_parallel %forall2_one  : (!transform.any_op) -> !transform.any_op
          %herd2 = transform.air.par_to_herd %parallel2 : (!transform.any_op) -> !transform.any_op
          transform.annotate %herd2 "compute_herd" : !transform.any_op
        }}
        %parallel3 = transform.loop.forall_to_parallel %forall3  : (!transform.any_op) -> !transform.any_op
        %herd3 = transform.air.par_to_herd %parallel3 : (!transform.any_op) -> !transform.any_op
        transform.annotate %herd3 "epilogue_herd" : !transform.any_op

{decoded_dmas}        %herds = transform.structured.match ops{{["air.herd"]}}{herd_vectorize_filter} in %arg1 : (!transform.any_op) -> !transform.any_op
        %vectorized_herds = transform.structured.vectorize_children_and_apply_patterns %herds : (!transform.any_op) -> !transform.any_op
{decode_transfers}{ep_herd_cast}
        %func7 = transform.structured.match ops{{["func.func"]}} in %arg1 : (!transform.any_op) -> !transform.any_op
        transform.apply_patterns to %func7 {{
            transform.apply_patterns.linalg.tiling_canonicalization
            transform.apply_patterns.scf.for_loop_canonicalization
            transform.apply_patterns.canonicalization
            transform.apply_patterns.memref.fold_memref_alias_ops
        }} : !transform.any_op
        %func_fold_1 = transform.structured.match ops{{["func.func"]}} in %arg1 : (!transform.any_op) -> !transform.any_op
        %func_folded_1 = transform.air.fold_unit_extent_dims %func_fold_1 : (!transform.any_op) -> !transform.any_op

        %func7_rematch = transform.structured.match ops{{["func.func"]}} in %arg1 : (!transform.any_op) -> !transform.any_op
        %func1_optimized = transform.air.eliminate_redundant_vector_transfers %func7_rematch : (!transform.any_op) -> !transform.any_op

{phase_11_12}        %func9 = transform.structured.match ops{{["func.func"]}} in %arg1 : (!transform.any_op) -> !transform.any_op
        transform.apply_patterns to %func9 {{
            transform.apply_patterns.linalg.tiling_canonicalization
            transform.apply_patterns.scf.for_loop_canonicalization
            transform.apply_patterns.canonicalization
            transform.apply_patterns.memref.fold_memref_alias_ops
        }} : !transform.any_op
        %func_fold_2 = transform.structured.match ops{{["func.func"]}} in %arg1 : (!transform.any_op) -> !transform.any_op
        %func_folded_2 = transform.air.fold_unit_extent_dims %func_fold_2 : (!transform.any_op) -> !transform.any_op

    transform.yield
  }}
}}
"""


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate matmul transform dialect MLIR scripts"
    )
    parser.add_argument(
        "--l1-m", type=int, default=64, help="L1 per-core tile M (default: 64)"
    )
    parser.add_argument(
        "--l1-n", type=int, default=64, help="L1 per-core tile N (default: 64)"
    )
    parser.add_argument("--l2-k", type=int, default=64, help="L2 tile K (default: 64)")
    parser.add_argument(
        "--l1-k", type=int, default=None, help="L1 per-core tile K (default: --l2-k)"
    )
    parser.add_argument(
        "--pack-sizes",
        type=int,
        nargs=3,
        default=[8, 8, 8],
        help="Pack sizes for M N K (default: 8 8 8)",
    )
    parser.add_argument(
        "--accum-type",
        type=str,
        default="f32",
        choices=["f32", "i32", "i64"],
        help="Accumulator element type (default: f32)",
    )
    parser.add_argument(
        "--contract-input-type",
        type=str,
        default=None,
        choices=["bf16", "i16", "i32"],
        help="Cast vector.contract inputs to this type (bf16 for f32 data "
        "under bf16 emulation). Leave unset for integer matmul, so the AIEVec "
        "lowering can read operand signedness off the extsi/extui it peels.",
    )
    parser.add_argument(
        "--bf16-emulation",
        action="store_true",
        help="Shorthand for --contract-input-type bf16",
    )
    parser.add_argument(
        "--k-loop",
        action="store_true",
        help="The matmul sits in the kernel's own K loop, one l2_k per step",
    )
    parser.add_argument(
        "--epilogue",
        action="store_true",
        help="The kernel carries an elementwise tail past its matmul "
        "(scale, activation, cast) reading only the accumulator and scalars",
    )
    parser.add_argument(
        "-o", "--output", type=str, default=None, help="Output file (default: stdout)"
    )

    args = parser.parse_args()
    result = generate_matmul_transform(
        l1_m=args.l1_m,
        l1_n=args.l1_n,
        l2_k=args.l2_k,
        l1_k=args.l1_k,
        pack_sizes=tuple(args.pack_sizes),
        accum_type=args.accum_type,
        contract_input_type=args.contract_input_type,
        bf16_emulation=args.bf16_emulation,
        k_loop=args.k_loop,
        epilogue=args.epilogue,
    )
    if args.output:
        with open(args.output, "w") as f:
            f.write(result)
        print(f"Written to {args.output}")
    else:
        print(result)
