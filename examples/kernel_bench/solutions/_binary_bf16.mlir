// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Binary elementwise transform, bf16. The kernel's block is [8, BLOCK/8]
// (npu_util.block_offsets); it is split 8 x 2 and par_to_herd maps the tiles to
// the Strix array's 8 columns and 2 of its 4 rows, 16 cores. Each core streams
// in two operands, so four rows would need 8 memtile-to-core channels per column,
// and a memtile has 6.

module attributes {transform.with_named_sequence} {
  transform.named_sequence @tile_forall_8x2(
      %module: !transform.any_op {transform.readonly}) {
    %op = transform.structured.match ops{["linalg.generic"]} in %module
        : (!transform.any_op) -> !transform.any_op
    %op_res_shared, %new_op = transform.structured.bufferize_to_allocation
        %op
        <{memory_space = 1, bufferize_destination_only, emit_dealloc}>
        : !transform.any_op
    %op_1 = transform.structured.match ops{["linalg.generic"]} in %module
        : (!transform.any_op) -> !transform.any_op
    %tiled_op_1, %forall_op_1 =
        transform.structured.tile_using_forall %op_1 num_threads [8, 2]
        : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    transform.yield
  }

  transform.named_sequence @__transform_main(
      %arg1: !transform.any_op {transform.readonly}) {
    transform.include @canonicalize_with_fold_dims failures(propagate)
        (%arg1) : (!transform.any_op) -> ()
    transform.include @fuse_elementwise_and_canonicalize failures(propagate)
        (%arg1) : (!transform.any_op) -> ()
    transform.include @tile_forall_8x2 failures(propagate)
        (%arg1) : (!transform.any_op) -> ()
    transform.include @canonicalize_with_cse failures(propagate)
        (%arg1) : (!transform.any_op) -> ()
    transform.include @pad_and_promote_binary_bf16 failures(propagate)
        (%arg1) : (!transform.any_op) -> ()
    transform.include @canonicalize_with_cse failures(propagate)
        (%arg1) : (!transform.any_op) -> ()
    transform.include @one_shot_bufferize failures(propagate)
        (%arg1) : (!transform.any_op) -> ()
    transform.include @post_bufferize_cleanup failures(propagate)
        (%arg1) : (!transform.any_op) -> ()
    // The tile a core gets is [1, n]: vectorize its row 32 bf16 lanes at a time,
    // one 512-bit register (16 lanes: 1.2-1.4x slower on compute-bound kernels).
    %generics = transform.structured.match ops{["linalg.generic"]} in %arg1
        : (!transform.any_op) -> !transform.any_op
    %vec_tiled, %vec_loops:2 = transform.structured.tile_using_for %generics
        tile_sizes [1, 32]
        : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op)
    %vh = transform.include @air_herd_mapping_and_vectorize
        failures(propagate) (%arg1) : (!transform.any_op) -> !transform.any_op
    // The [1, 16] tiles vectorize to vector<1x16x..>: drop the unit dimension,
    // which the LLVM lowering of f32 vectors does not take.
    transform.apply_patterns to %vh {
      transform.apply_patterns.vector.cast_away_vector_leading_one_dim
    } : !transform.any_op
    transform.include @cast_bf16_only_ops failures(propagate)
        (%vh) : (!transform.any_op) -> ()
    transform.yield
  }
}
