// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
// A block of R rows reduced to one: each of the 8 cores takes an eighth of
// the columns, all R rows of it, and writes that many sums.

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func0 = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func0 { transform.apply_patterns.canonicalization
        transform.apply_patterns.linalg.fold_unit_extent_dims_via_reshapes } : !transform.any_op
    transform.apply_cse to %func0 : !transform.any_op
    %reduces = transform.structured.match ops{["linalg.reduce"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %red_g = transform.structured.generalize %reduces : (!transform.any_op) -> !transform.any_op
    %transposes = transform.structured.match ops{["linalg.transpose"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %tr_g = transform.structured.generalize %transposes : (!transform.any_op) -> !transform.any_op
    %func_f = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %fused = transform.air.fuse_elementwise_linalg %func_f : (!transform.any_op) -> !transform.any_op
    %func1 = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func1 { transform.apply_patterns.canonicalization } : !transform.any_op
    transform.apply_cse to %func1 : !transform.any_op

    // one core per slab. The kernel ends in an elementwise op so that there
    // is a destination to allocate in L2; the reduce and its fill follow it in.
    %gens = transform.structured.match ops{["linalg.generic"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %red, %out = transform.split_handle %gens : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    %fill = transform.structured.match ops{["linalg.fill"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %ob, %nb = transform.structured.bufferize_to_allocation %out <{memory_space = 1, bufferize_destination_only, emit_dealloc}> : !transform.any_op
    %t, %fl = transform.structured.tile_using_forall %out num_threads [8] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    %f1, %fl1 = transform.structured.fuse_into_containing_op %red into %fl : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op)
    %f2, %fl2 = transform.structured.fuse_into_containing_op %fill into %fl1 : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op)
    %fills3 = transform.structured.match ops{["linalg.fill"]} in %fl2 : (!transform.any_op) -> !transform.any_op
    %fill_buf, %fill_new = transform.structured.bufferize_to_allocation %fills3
        <{memory_space = 2, bufferize_destination_only, emit_dealloc}> : !transform.any_op

    %f2c = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %f2c { transform.apply_patterns.canonicalization } : !transform.any_op
    transform.apply_cse to %f2c : !transform.any_op
    transform.include @one_shot_bufferize failures(propagate) (%arg1) : (!transform.any_op) -> ()
    %f6 = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %f6 { transform.apply_patterns.canonicalization } : !transform.any_op
    transform.apply_cse to %f6 : !transform.any_op
    %lc = transform.structured.match ops{["linalg.copy"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %mc = transform.structured.linalg_copy_to_memref %lc : (!transform.any_op) -> !transform.any_op
    %fu = transform.air.remove_uninitialized_copy %f6 : (!transform.any_op) -> (!transform.any_op)
    %fu2 = transform.air.eliminate_cascade_memcpy %fu : (!transform.any_op) -> (!transform.any_op)

    // the slab into L1
    %forall_op = transform.structured.match ops{["scf.forall"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %gens_f = transform.structured.match ops{["linalg.generic"]} in %forall_op : (!transform.any_op) -> !transform.any_op
    %promoted = transform.air.linalg_promote %gens_f <{memory_space = "L1"}> : (!transform.any_op) -> !transform.any_op
    %f_pp = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %f_pp { transform.apply_patterns.canonicalization } : !transform.any_op
    transform.apply_cse to %f_pp : !transform.any_op
    %f_pp2 = transform.air.remove_uninitialized_copy %f_pp : (!transform.any_op) -> (!transform.any_op)
    %f_pp3 = transform.air.eliminate_cascade_memcpy %f_pp2 : (!transform.any_op) -> (!transform.any_op)

    // herd and DMA
    %fh = transform.structured.match ops{["scf.forall"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %pa = transform.loop.forall_to_parallel %fh : (!transform.any_op) -> !transform.any_op
    %h = transform.air.par_to_herd %pa : (!transform.any_op) -> !transform.any_op
    %mc2 = transform.structured.match ops{["memref.copy"]} in %h : (!transform.any_op) -> !transform.any_op
    %dm = transform.air.copy_to_dma %mc2 : (!transform.any_op) -> !transform.any_op

    // 16 lanes along the slab's width; the rows stay a loop of vector adds
    %h2 = transform.structured.match ops{["air.herd"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %gens_h = transform.structured.match ops{["linalg.generic"]} in %h2 : (!transform.any_op) -> !transform.any_op
    %red_h, %out_h = transform.split_handle %gens_h : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    %inner_r, %inner_rl:2 = transform.structured.tile_using_for %red_h tile_sizes [1, 16] : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op)
    %inner_o, %inner_ol:1 = transform.structured.tile_using_for %out_h tile_sizes [16] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    %fills_h = transform.structured.match ops{["linalg.fill"]} in %h2 : (!transform.any_op) -> !transform.any_op
    %fill_scl = transform.structured.convert_to_loops %fills_h : (!transform.any_op) -> !transform.any_op
    %vh = transform.structured.vectorize_children_and_apply_patterns %h2 : (!transform.any_op) -> !transform.any_op
    %func_final = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func_final {
        transform.apply_patterns.vector.cast_away_vector_leading_one_dim
        transform.apply_patterns.vector.reorder_multi_reduction_dims lowering_strategy = "innerparallel"
        transform.apply_patterns.vector.multi_reduction_flattening lowering_strategy = "innerparallel"
        transform.apply_patterns.vector.multi_reduction_unrolling lowering_strategy = "innerparallel"
        transform.apply_patterns.vector.lower_transfer
        transform.apply_patterns.canonicalization
    } : !transform.any_op
    transform.apply_cse to %func_final : !transform.any_op

    // The map runs in bf16 (f32 multiply and max are not legal); the adds
    // stay f32, which is what makes the sum exact.
    %vh2 = transform.structured.match ops{["air.herd"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %narrow = transform.structured.match ops{["arith.subf", "arith.mulf", "arith.maxnumf", "arith.maximumf"]} in %vh2 : (!transform.any_op) -> !transform.any_op
    %narrow_cast = transform.air.vector_type_cast %narrow <{target_element_type = bf16}> : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}
