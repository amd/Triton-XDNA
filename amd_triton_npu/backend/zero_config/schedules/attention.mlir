// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
// An attention core (attention.attn_core): attn_bfp16.cc's loops, each
// matmul in 8x8x8 blocks reading its bfp16 operands, the softmax in vectors.
module attributes {transform.with_named_sequence} {
  transform.named_sequence @zc_pack_matmul(%mm: !transform.any_op {transform.consumed}) {
    %packed = transform.structured.pack %mm packed_sizes = [8, 8, 8] : (!transform.any_op) -> (!transform.any_op)
    %pa = transform.get_producer_of_operand %packed[0] : (!transform.any_op) -> (!transform.any_op)
    %packed_a, %pack_a, %ua = transform.structured.pack_transpose %pa with_compute_op(%packed)
      outer_perm = [1, 0] : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op)
    %pb = transform.get_producer_of_operand %packed_a[1] : (!transform.any_op) -> (!transform.any_op)
    %packed_b, %pack_b, %ub = transform.structured.pack_transpose %pb with_compute_op(%packed_a)
      outer_perm = [1, 0] : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op)
    %unpack = transform.get_consumers_of_result %packed_b[0] : (!transform.any_op) -> (!transform.any_op)
    %packed_c, %pack_c, %unpack_c = transform.structured.pack_transpose %unpack with_compute_op(%packed_b)
      outer_perm = [1, 0] : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op)
    transform.annotate %packed_c "packed_matmul" : !transform.any_op
    transform.annotate %pack_a "a_pack" : !transform.any_op
    transform.annotate %pack_b "b_pack" : !transform.any_op
    transform.annotate %pack_c "acc_pack" : !transform.any_op
    transform.yield
  }
  // A matmul of a transposed operand (S = q K^T, o += P V with V^T
  // stored): it reads the operand transposed, the transpose this adds
  // cancelling the kernel's
  transform.named_sequence @zc_match_mm_trans_rhs(%op: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %op ["linalg.matmul"] : !transform.any_op
    %p = transform.get_producer_of_operand %op[1] : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %p ["linalg.transpose"] : !transform.any_op
    transform.yield %op : !transform.any_op
  }
  transform.named_sequence @zc_read_rhs_transposed(%op: !transform.any_op {transform.consumed}) {
    %t = transform.structured.transpose_matmul %op <rhs> : (!transform.any_op) -> !transform.any_op
    transform.annotate %t "rhs_nk" : !transform.any_op
    transform.yield
  }
  // As @zc_pack_matmul for a matmul that reads B as [N, K]: its packed B is
  // [N/8][K/8] already.
  transform.named_sequence @zc_pack_matmul_nk(%mm: !transform.any_op {transform.consumed}) {
    %packed = transform.structured.pack %mm packed_sizes = [8, 8, 8] : (!transform.any_op) -> (!transform.any_op)
    %pa = transform.get_producer_of_operand %packed[0] : (!transform.any_op) -> (!transform.any_op)
    %packed_a, %pack_a, %ua = transform.structured.pack_transpose %pa with_compute_op(%packed)
      outer_perm = [1, 0] : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op)
    %unpack = transform.get_consumers_of_result %packed_a[0] : (!transform.any_op) -> (!transform.any_op)
    %packed_c, %pack_c, %unpack_c = transform.structured.pack_transpose %unpack with_compute_op(%packed_a)
      outer_perm = [1, 0] : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op)
    %pb = transform.get_producer_of_operand %packed_c[1] : (!transform.any_op) -> (!transform.any_op)
    %packed_b, %pack_b, %ub = transform.structured.pack_transpose %pb with_compute_op(%packed_c)
      outer_perm = [1, 0] : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op)
    transform.annotate %packed_b "packed_matmul" : !transform.any_op
    transform.annotate %pack_a "a_pack" : !transform.any_op
    transform.annotate %pack_b "b_pack" : !transform.any_op
    transform.annotate %pack_c "acc_pack" : !transform.any_op
    transform.yield
  }
  // o's pairs of 8x8 blocks as [8 rows][2][8] (rank 3, read or written
  // whole): a block a trip, whose 64 values are contiguous
  transform.named_sequence @match_rank3(%op: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %op ["linalg.generic"] : !transform.any_op
    %r = transform.match.structured failures(propagate) %op : (!transform.any_op) -> !transform.param<i64> {
    ^bb0(%s: !transform.any_op):
      transform.match.structured.dim %s[all] parallel : !transform.any_op
      %ni = transform.match.structured.num_inputs %s : (!transform.any_op) -> !transform.param<i64>
      %c0 = transform.param.constant 0 : i64 -> !transform.param<i64>
      transform.match.param.cmpi gt %ni, %c0 : !transform.param<i64>
      transform.match.structured.input %s[all] permutation : !transform.any_op
      %rank = transform.match.structured.rank %s : (!transform.any_op) -> !transform.param<i64>
      transform.match.structured.yield %rank : !transform.param<i64>
    }
    %c = transform.param.constant 3 : i64 -> !transform.param<i64>
    transform.match.param.cmpi eq %r, %c : !transform.param<i64>
    transform.yield %op : !transform.any_op
  }
  transform.named_sequence @tile_blocks(%op: !transform.any_op {transform.consumed}) {
    %t, %l = transform.structured.tile_using_for %op tile_sizes [0, 1, 0] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    transform.yield
  }
  // a bfp16 decode, by its operands (the only i8 ones): reshaping the ops
  // around it rebuilds it without its name
  transform.named_sequence @match_decode(%op: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %op ["linalg.generic"] : !transform.any_op
    %w = transform.match.structured failures(propagate) %op : (!transform.any_op) -> !transform.param<i64> {
    ^bb0(%s: !transform.any_op):
      %ni = transform.match.structured.num_inputs %s : (!transform.any_op) -> !transform.param<i64>
      %c0 = transform.param.constant 0 : i64 -> !transform.param<i64>
      transform.match.param.cmpi gt %ni, %c0 : !transform.param<i64>
      %in = transform.match.structured.input %s[0] : (!transform.any_op) -> !transform.any_value
      %bw = transform.match.structured.elemental_bitwidth %in : (!transform.any_value) -> !transform.param<i64>
      transform.match.structured.yield %bw : !transform.param<i64>
    }
    %c8 = transform.param.constant 8 : i64 -> !transform.param<i64>
    transform.match.param.cmpi eq %w, %c8 : !transform.param<i64>
    transform.yield %op : !transform.any_op
  }
  transform.named_sequence @name_decode(%op: !transform.any_op {transform.readonly}) {
    transform.annotate %op "bfp16_decode" : !transform.any_op
    transform.yield
  }
  // a long 1-D fill (attn_init's of o and the sums): a loop over 64 lanes
  transform.named_sequence @match_long_fill(%op: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %op ["linalg.fill"] : !transform.any_op
    %d = transform.match.structured failures(propagate) %op : (!transform.any_op) -> !transform.param<i64> {
    ^bb0(%s: !transform.any_op):
      %rank = transform.match.structured.rank %s : (!transform.any_op) -> !transform.param<i64>
      %c1 = transform.param.constant 1 : i64 -> !transform.param<i64>
      transform.match.param.cmpi eq %rank, %c1 : !transform.param<i64>
      %d0 = transform.match.structured.dim %s[0] : (!transform.any_op) -> !transform.param<i64>
      transform.match.structured.yield %d0 : !transform.param<i64>
    }
    %c64 = transform.param.constant 64 : i64 -> !transform.param<i64>
    transform.match.param.cmpi gt %d, %c64 : !transform.param<i64>
    transform.yield %op : !transform.any_op
  }
  transform.named_sequence @tile_fill_64(%op: !transform.any_op {transform.consumed}) {
    %t, %l = transform.structured.tile_using_for %op tile_sizes [64] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    transform.yield
  }
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.consumed}, %cx: !transform.param<i64>, %cy: !transform.param<i64>) {
    %f0 = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %f0 {
      transform.apply_patterns.linalg.tiling_canonicalization
      transform.apply_patterns.canonicalization
    } : !transform.any_op
    transform.apply_cse to %f0 : !transform.any_op
    // attn_bfp16.cc's functions: attn_blk is the loop over query row blocks
    // of a key block (where the softmax's exp2 is), attn_fin the one that
    // scales by 1/l; outlined at the end
    %e2 = transform.structured.match ops{["math.exp2"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %blk = transform.get_parent_op %e2 <{op_name = "scf.for", deduplicate}> : (!transform.any_op) -> !transform.any_op
    transform.annotate %blk "attn_blk" : !transform.any_op
    %dv = transform.structured.match ops{["arith.divf"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %fin = transform.get_parent_op %dv <{op_name = "scf.for", deduplicate}> : (!transform.any_op) -> !transform.any_op
    transform.annotate %fin "attn_fin" : !transform.any_op
    // tl.dot with an accumulator: a matmul into zeros and an add, folded
    // into the matmul's accumulator
    %fold_mms = transform.structured.match ops{["linalg.matmul"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.foreach %fold_mms : !transform.any_op {
    ^bb0(%fm: !transform.any_op):
      %fu0 = transform.get_consumers_of_result %fm[0] : (!transform.any_op) -> !transform.any_op
      %fu = transform.merge_handles deduplicate %fu0 : !transform.any_op
      transform.foreach %fu : !transform.any_op {
      ^bb1(%fx: !transform.any_op):
        transform.sequence %fx : !transform.any_op failures(suppress) {
        ^bb2(%fy: !transform.any_op):
          transform.structured.specialize %fy emit_category = true : (!transform.any_op) -> !transform.any_op
        }
      }
    }
    %fold_f = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %fold_f { transform.apply_patterns.linalg.fold_add_into_dest } : !transform.any_op
    %fold_left = transform.structured.match ops{["linalg.elementwise"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.foreach %fold_left : !transform.any_op {
    ^bb0(%fe: !transform.any_op):
      transform.sequence %fe : !transform.any_op failures(suppress) {
      ^bb1(%fz: !transform.any_op):
        transform.structured.generalize %fz : (!transform.any_op) -> !transform.any_op
      }
    }
    // each K step's matmul in 8x8x8 blocks
    %ft = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %ft1 = transform.foreach_match in %ft @zc_match_mm_trans_rhs -> @zc_read_rhs_transposed : (!transform.any_op) -> !transform.any_op
    %ft2 = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %ft2 { transform.apply_patterns.canonicalization } : !transform.any_op
    %mms_nk = transform.structured.match ops{["linalg.matmul"]} attributes{rhs_nk} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.foreach %mms_nk : !transform.any_op {
    ^bb0(%mm: !transform.any_op):
      transform.include @zc_pack_matmul_nk failures(propagate) (%mm) : (!transform.any_op) -> ()
    }
    %mms = transform.structured.match ops{["linalg.matmul"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.foreach %mms : !transform.any_op {
    ^bb0(%mm: !transform.any_op):
      transform.include @zc_pack_matmul failures(propagate) (%mm) : (!transform.any_op) -> ()
    }
    %f1 = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %f1 { transform.apply_patterns.canonicalization } : !transform.any_op
    transform.apply_cse to %f1 : !transform.any_op
    // the kd loop carries S's accumulators packed
    %kls = transform.structured.match ops{["scf.for"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.foreach %kls : !transform.any_op {
    ^bb0(%loop: !transform.any_op):
      transform.sequence %loop : !transform.any_op failures(suppress) {
      ^bb1(%l1: !transform.any_op):
        %kp, %hp = transform.air.hoist_loop_carried_pack %l1 : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
        transform.annotate %kp "kd_loop" : !transform.any_op
      }
    }
    %f2 = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %f2 {
      transform.apply_patterns.linalg.data_layout_propagation
      transform.apply_patterns.canonicalization
    } : !transform.any_op
    transform.apply_cse to %f2 : !transform.any_op
    // the packs and unpacks left (P's blocks, the accumulators' and S's):
    // transposes and reshapes, the transposes generic
    %pks = transform.structured.match ops{["linalg.pack"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.foreach %pks : !transform.any_op {
    ^bb0(%pk: !transform.any_op):
      %pkt = transform.cast %pk : !transform.any_op to !transform.op<"linalg.pack">
      %pp, %pe, %ptr = transform.structured.lower_pack %pkt : (!transform.op<"linalg.pack">) -> (!transform.op<"tensor.pad">, !transform.op<"tensor.expand_shape">, !transform.op<"linalg.transpose">)
    }
    %ups = transform.structured.match ops{["linalg.unpack"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.foreach %ups : !transform.any_op {
    ^bb0(%up: !transform.any_op):
      %upt = transform.cast %up : !transform.any_op to !transform.op<"linalg.unpack">
      %ue, %ut, %uc, %us, %uf = transform.structured.lower_unpack %upt : (!transform.op<"linalg.unpack">) -> (!transform.op<"tensor.empty">, !transform.op<"linalg.transpose">, !transform.op<"tensor.collapse_shape">, !transform.op<"tensor.extract_slice">, !transform.op<"linalg.copy">)
    }
    %fl = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %fl {
      transform.apply_patterns.tensor.fold_tensor_empty
      transform.apply_patterns.canonicalization
    } : !transform.any_op
    transform.apply_cse to %fl : !transform.any_op
    %trs = transform.structured.match ops{["linalg.transpose", "linalg.copy"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %trg = transform.structured.generalize %trs : (!transform.any_op) -> !transform.any_op
    // the row sums' block of ones a generic, so that the sums stay a matmul
    // (a fill would fold into it)
    %pms1 = transform.structured.match ops{["linalg.generic"]} attributes{packed_matmul} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.foreach %pms1 : !transform.any_op {
    ^bb0(%pm: !transform.any_op):
      %pb1 = transform.get_producer_of_operand %pm[1] : (!transform.any_op) -> !transform.any_op
      transform.sequence %pb1 : !transform.any_op failures(suppress) {
      ^bb1(%b1: !transform.any_op):
        transform.match.operation_name %b1 ["linalg.fill"] : !transform.any_op
        %b1g = transform.structured.generalize %b1 : (!transform.any_op) -> !transform.any_op
      }
    }
    // the transposes into the elementwise steps next to them, each element
    // still computed once
    %fz = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %fz {
      transform.apply_patterns.tensor.reassociative_reshape_folding
      transform.apply_patterns.canonicalization
    } : !transform.any_op
    %fz1 = transform.air.fuse_elementwise_linalg %fz fold_reshapes no_recompute : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %fz1 {
      transform.apply_patterns.linalg.fold_unit_extent_dims_via_reshapes
      transform.apply_patterns.tensor.reassociative_reshape_folding
      transform.apply_patterns.canonicalization
    } : !transform.any_op
    transform.apply_cse to %fz1 : !transform.any_op
    %fz2 = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %fz3 = transform.foreach_match in %fz2 @match_decode -> @name_decode : (!transform.any_op) -> !transform.any_op
    // the loads of the core's own buffers read them where they are (after
    // the fusion above, which can move a read past a write of its buffer)
    %fr = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %fr1 = transform.air.forward_copy_into_destination %fr read_in_place : (!transform.any_op) -> !transform.any_op
    // BUFFERS: one-shot bufferization, everything in the core's memory; a
    // value stored into a buffer is computed in it
    %fee = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.bufferization.eliminate_empty_tensors %fee : !transform.any_op
    %te = transform.structured.match ops{["tensor.empty"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %te1 = transform.cast %te : !transform.any_op to !transform.op<"tensor.empty">
    %te2 = transform.bufferization.empty_tensor_to_alloc_tensor %te1 : (!transform.op<"tensor.empty">) -> !transform.op<"bufferization.alloc_tensor">
    %fbz = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %fbz1 = transform.bufferization.one_shot_bufferize %fbz <{allow_return_allocs_from_loops = true}> : (!transform.any_op) -> !transform.any_op
    %fbc = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %fbc {
      transform.apply_patterns.linalg.tiling_canonicalization
      transform.apply_patterns.scf.for_loop_canonicalization
      transform.apply_patterns.canonicalization
    } : !transform.any_op
    transform.apply_cse to %fbc : !transform.any_op
    %fbr = transform.air.remove_uninitialized_copy %fbc : (!transform.any_op) -> !transform.any_op
    %fbe = transform.air.eliminate_cascade_memcpy %fbr : (!transform.any_op) -> !transform.any_op
    %fh = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    // (no hoisting: each block of the code keeps its own buffers)
    // q's, K's and V's decodes as loop nests, which mlir-aie reads as bfp16
    // blocks
    %decs = transform.structured.match ops{["linalg.generic"]} attributes{bfp16_decode} in %arg1 : (!transform.any_op) -> !transform.any_op
    %decs_l = transform.structured.convert_to_loops %decs : (!transform.any_op) -> !transform.any_op
    %fr3 = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %fr3b = transform.foreach_match in %fr3 @match_rank3 -> @tile_blocks : (!transform.any_op) -> !transform.any_op
    // the matmuls: an 8x8x8 block a trip, K innermost
    %mmc = transform.structured.match ops{["linalg.generic"]} attributes{packed_matmul} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.foreach %mmc : !transform.any_op {
    ^bb0(%m: !transform.any_op):
      %mt, %ml:3 = transform.structured.tile_using_for %m tile_sizes [1, 1, 1, 0, 0, 0]
        : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op, !transform.any_op)
      transform.annotate %ml#2 "mm_inner_loop" : !transform.any_op
    }
    %ffl = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %ffl1 = transform.foreach_match in %ffl @match_long_fill -> @tile_fill_64 : (!transform.any_op) -> !transform.any_op
    // THE HERD
    %f2h = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %mw = transform.apply_registered_pass "air-wrap-func-with-parallel"
        with options = { "loop-bounds" = "1,1" } to %arg1
        : (!transform.any_op) -> !transform.any_op
    %ph = transform.structured.match ops{["scf.parallel"]} in %mw : (!transform.any_op) -> !transform.any_op
    %h = transform.air.par_to_herd %ph : (!transform.any_op) -> !transform.any_op
    %h1 = transform.air.override_memref_memory_space %h <{memory_space = 2 : i32}> : (!transform.any_op) -> !transform.any_op
    // (the copies within the core's memory, which bufferization leaves where
    // a value is reshaped into its buffer, are not DMAs: they stay copies,
    // in vectors)
    transform.apply_patterns to %h1 { transform.apply_patterns.canonicalization } : !transform.any_op
    %cph2 = transform.structured.match ops{["memref.copy"]} in %mw : (!transform.any_op) -> !transform.any_op
    transform.foreach %cph2 : !transform.any_op {
    ^bb0(%c: !transform.any_op):
      transform.sequence %c : !transform.any_op failures(suppress) {
      ^bb1(%c1: !transform.any_op):
        %dm = transform.air.copy_to_dma %c1 : (!transform.any_op) -> !transform.any_op
      }
    }
    %h3 = transform.structured.match ops{["air.herd"]} in %mw : (!transform.any_op) -> !transform.any_op
    %lcps = transform.structured.match ops{["memref.copy"]} in %h3 : (!transform.any_op) -> !transform.any_op
    %lcps1 = transform.air.convert_memref_copy_to_linalg_copy %lcps : (!transform.any_op) -> !transform.any_op
    // VECTORS
    %herds = transform.structured.match ops{["air.herd"]} in %mw : (!transform.any_op) -> !transform.any_op
    %vh = transform.structured.vectorize_children_and_apply_patterns %herds : (!transform.any_op) -> !transform.any_op
    %hv = transform.structured.match ops{["air.herd"]} in %mw : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %hv {
      transform.apply_patterns.vector.cast_away_vector_leading_one_dim
      transform.apply_patterns.canonicalization
    } : !transform.any_op
    transform.apply_patterns to %hv { transform.apply_patterns.memref.fold_memref_alias_ops } : !transform.any_op
    %f_cse = transform.structured.match ops{["func.func"]} in %mw : (!transform.any_op) -> !transform.any_op
    transform.apply_cse to %f_cse : !transform.any_op
    // each value from one step to the next in registers, not through the
    // buffer bufferization gave it
    %hfw = transform.structured.match ops{["air.herd"]} in %mw : (!transform.any_op) -> !transform.any_op
    transform.memref.erase_dead_alloc_and_stores %hfw : (!transform.any_op) -> ()
    %hfw1 = transform.air.eliminate_redundant_vector_transfers %hfw : (!transform.any_op) -> !transform.any_op
    // the maxima on bf16, as the scores are (Triton takes them on f32)
    %mx = transform.structured.match ops{["arith.maxnumf"]} in %hfw1 : (!transform.any_op) -> !transform.any_op
    %mx1 = transform.air.vector_type_cast %mx <{target_element_type = bf16}> : (!transform.any_op) -> !transform.any_op
    %mr = transform.structured.match ops{["vector.multi_reduction"]} attributes{kind = #vector.kind<maxnumf>} in %hfw1 : (!transform.any_op) -> !transform.any_op
    %mr1 = transform.air.vector_type_cast %mr <{target_element_type = bf16}> : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %hfw1 { transform.apply_patterns.canonicalization } : !transform.any_op
    // S's four accumulators in registers across the head-dim loop, as
    // attn_bfp16.cc's c0..c3
    %fkc = transform.structured.match ops{["func.func"]} in %mw : (!transform.any_op) -> !transform.any_op
    transform.apply_cse to %fkc : !transform.any_op
    %hk = transform.structured.match ops{["air.herd"]} in %mw : (!transform.any_op) -> !transform.any_op
    %kds = transform.structured.match ops{["scf.for"]} attributes{kd_loop} in %hk : (!transform.any_op) -> !transform.any_op
    transform.foreach %kds : !transform.any_op {
    ^bb1(%kd: !transform.any_op):
      %k3 = transform.air.hoist_loop_invariant_transfers %hk, %kd : (!transform.any_op, !transform.any_op) -> !transform.any_op
      %k4 = transform.air.flatten_for_iter_args %k3 : (!transform.any_op) -> !transform.any_op
    }
    // (and the accumulators' buffers, only written now, gone)
    %hk2 = transform.structured.match ops{["air.herd"]} in %mw : (!transform.any_op) -> !transform.any_op
    transform.memref.erase_dead_alloc_and_stores %hk2 : (!transform.any_op) -> ()
    %hk3 = transform.air.eliminate_redundant_vector_transfers %hk2 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %hk3 { transform.apply_patterns.canonicalization } : !transform.any_op
    // transfers of whole contiguous blocks, one vector each
    %hf = transform.structured.match ops{["air.herd"]} in %mw : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %hf {
      transform.apply_patterns.vector.cast_away_vector_leading_one_dim
      transform.apply_patterns.vector.rank_reducing_subview_patterns
      transform.apply_patterns.vector.flatten_vector_transfer_ops
      transform.apply_patterns.canonicalization
    } : !transform.any_op
    // the row maxima: the block transposed (one shuffle), its rows' maxima
    // lane by lane
    %hx = transform.structured.match ops{["air.herd"]} in %mw : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %hx {
      transform.apply_patterns.vector.lower_transpose lowering_strategy = "shuffle_1d"
      transform.apply_patterns.vector.multi_reduction_unrolling lowering_strategy = "innerparallel"
      transform.apply_patterns.canonicalization
    } : !transform.any_op
    // the softmax's vectors rank 1, as the cores take them
    %hl = transform.structured.match ops{["air.herd"]} in %mw : (!transform.any_op) -> !transform.any_op
    %hl1 = transform.air.linearize_vectors %hl arch = "aie2p" f32_lanes = 32 : (!transform.any_op) -> !transform.any_op
    // (a column of values, [8, 1], written as the vector it is)
    %hw = transform.structured.match ops{["air.herd"]} in %mw : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %hw {
      transform.apply_patterns.vector.transfer_permutation_patterns
    } : !transform.any_op
    transform.apply_patterns to %hw {
      transform.apply_patterns.vector.drop_inner_most_unit_dims_from_xfer_ops
    } : !transform.any_op
    %func7 = transform.structured.match ops{["func.func"]} in %mw : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func7 {
      transform.apply_patterns.linalg.tiling_canonicalization
      transform.apply_patterns.scf.for_loop_canonicalization
      transform.apply_patterns.canonicalization
      transform.apply_patterns.memref.fold_memref_alias_ops
    } : !transform.any_op
    %func_fold_1 = transform.structured.match ops{["func.func"]} in %mw : (!transform.any_op) -> !transform.any_op
    %func_folded_1 = transform.air.fold_unit_extent_dims %func_fold_1 : (!transform.any_op) -> !transform.any_op
    %func7_rematch = transform.structured.match ops{["func.func"]} in %mw : (!transform.any_op) -> !transform.any_op
    %func1_optimized = transform.air.eliminate_redundant_vector_transfers %func7_rematch : (!transform.any_op) -> !transform.any_op
    // the contractions' accumulators in f32, their inputs as they are
    %vector_contracts = transform.structured.match ops{["vector.contract"]} in %mw : (!transform.any_op) -> !transform.any_op
    %vc = transform.air.vector_type_cast %vector_contracts <{target_element_type = f32, input_indices = [2], output_indices = [0]}> : (!transform.any_op) -> !transform.any_op
    // the loops stay loops, as attn_bfp16.cc's (LLVM would unroll the
    // constant trip counts, and the core's program would not fit)
    %hlo = transform.structured.match ops{["air.herd"]} in %mw : (!transform.any_op) -> !transform.any_op
    %alo = transform.structured.match ops{["scf.for"]} in %hlo : (!transform.any_op) -> !transform.any_op
    %nounroll = transform.param.constant #llvm.loop_annotation<unroll = <disable = true>> -> !transform.any_param
    transform.annotate %alo "loop_annotation" = %nounroll : !transform.any_op, !transform.any_param
    // As attn_bfp16.cc, attn_blk and attn_fin functions of their own (the
    // two key blocks' attn_blk one function), so that the core's program
    // stays small
    %blks = transform.structured.match ops{["scf.for"]} attributes{attn_blk} in %mw : (!transform.any_op) -> !transform.any_op
    transform.foreach %blks : !transform.any_op {
    ^bb0(%l: !transform.any_op):
      %fn, %call = transform.loop.outline %l func_name = "attn_blk" : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
      %priv = transform.param.constant "private" -> !transform.any_param
      transform.annotate %fn "sym_visibility" = %priv : !transform.any_op, !transform.any_param
    }
    %fins = transform.structured.match ops{["scf.for"]} attributes{attn_fin} in %mw : (!transform.any_op) -> !transform.any_op
    transform.foreach %fins : !transform.any_op {
    ^bb0(%l: !transform.any_op):
      %fn, %call = transform.loop.outline %l func_name = "attn_fin" : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
      %priv = transform.param.constant "private" -> !transform.any_param
      transform.annotate %fn "sym_visibility" = %priv : !transform.any_op, !transform.any_param
    }
    %mod = transform.structured.match ops{["builtin.module"]} in %mw : (!transform.any_op) -> !transform.any_op
    %m_dfe = transform.apply_registered_pass "duplicate-function-elimination" to %mod : (!transform.any_op) -> !transform.any_op
    %m_sccp = transform.apply_registered_pass "sccp" to %m_dfe : (!transform.any_op) -> !transform.any_op
    %m_rdv = transform.apply_registered_pass "remove-dead-values" to %m_sccp : (!transform.any_op) -> !transform.any_op
    // attn_fin's two buffers (o and l) apart, as attn_bfp16.cc's __restrict
    %fin_fn = transform.structured.match ops{["func.func"]} attributes{sym_name = "attn_fin"} in %m_rdv : (!transform.any_op) -> !transform.any_op
    %na = transform.param.constant [{llvm.noalias}, {llvm.noalias}] -> !transform.any_param
    transform.annotate %fin_fn "arg_attrs" = %na : !transform.any_op, !transform.any_param
    // the functions' buffers of their own on the stack, as attn_bfp16.cc's
    // locals
    // (out of the loops: an alloca in a loop takes more stack every trip)
    %afns = transform.structured.match ops{["func.func"]} attributes{sym_visibility = "private"} in %m_rdv : (!transform.any_op) -> !transform.any_op
    %afns1 = transform.apply_registered_pass "promote-buffers-to-stack" with options = { "max-alloc-size-in-bytes" = 4096 } to %afns : (!transform.any_op) -> !transform.any_op
    %afns2 = transform.apply_registered_pass "buffer-loop-hoisting" to %afns1 : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}
