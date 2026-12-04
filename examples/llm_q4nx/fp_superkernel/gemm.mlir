// A GEMM core (gemm.gemm_core): each K step's matmul packed into 8x8
// blocks, A's tile the decode of its bfp16 blocks, B's the dequant of its
// packet written as packed tiles, the accumulator carried packed ([N/8][M/8]
// [8][8], the fused prefill's acc) across the K loops.
module attributes {transform.with_named_sequence} {
  transform.named_sequence @pack_matmul(%mm: !transform.any_op {transform.consumed}) {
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
  // A matmul of a transposed operand (the bf16 loops' B^T, packets of
  // N rows): it reads the operand transposed, the transpose this adds
  // cancelling the kernel's (as the attention cores' schedule)
  transform.named_sequence @match_mm_trans_rhs(%op: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %op ["linalg.matmul"] : !transform.any_op
    %p = transform.get_producer_of_operand %op[1] : (!transform.any_op) -> !transform.any_op
    transform.match.operation_name %p ["linalg.transpose"] : !transform.any_op
    transform.yield %op : !transform.any_op
  }
  transform.named_sequence @read_rhs_transposed(%op: !transform.any_op {transform.consumed}) {
    %t = transform.structured.transpose_matmul %op <rhs> : (!transform.any_op) -> !transform.any_op
    transform.annotate %t "rhs_nk" : !transform.any_op
    transform.yield
  }
  // As @pack_matmul for a matmul that reads B as [N, K]: its packed B is
  // [N/8][K/8] already.
  transform.named_sequence @pack_matmul_nk(%mm: !transform.any_op {transform.consumed}) {
    %packed = transform.structured.pack %mm packed_sizes = [8, 8, 8] : (!transform.any_op) -> (!transform.any_op)
    %pa = transform.get_producer_of_operand %packed[0] : (!transform.any_op) -> (!transform.any_op)
    %packed_a, %pack_a, %ua = transform.structured.pack_transpose %pa with_compute_op(%packed)
      outer_perm = [1, 0] : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op)
    %unpack = transform.get_consumers_of_result %packed_a[0] : (!transform.any_op) -> (!transform.any_op)
    %packed_c, %pack_c, %unpack_c = transform.structured.pack_transpose %unpack with_compute_op(%packed_a)
      outer_perm = [1, 0] : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op)
    %pb = transform.get_producer_of_operand %packed_c[1] : (!transform.any_op) -> (!transform.any_op)
    transform.annotate %packed_c "packed_matmul" : !transform.any_op
    transform.annotate %pack_a "a_pack" : !transform.any_op
    transform.annotate %pb "b_pack" : !transform.any_op
    transform.annotate %pack_c "acc_pack" : !transform.any_op
    transform.yield
  }
  // A packed matmul: a 6-D multiply-accumulate (named by its structure:
  // fusing a transpose into it rebuilds it)
  transform.named_sequence @match_packed_mm(%op: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %op ["linalg.generic"] : !transform.any_op
    %r = transform.match.structured failures(propagate) %op : (!transform.any_op) -> !transform.param<i64> {
    ^bb0(%s: !transform.any_op):
      transform.match.structured.body %s contraction = ["arith.mulf", "arith.addf"] : !transform.any_op
      %rank = transform.match.structured.rank %s : (!transform.any_op) -> !transform.param<i64>
      transform.match.structured.yield %rank : !transform.param<i64>
    }
    %c6 = transform.param.constant 6 : i64 -> !transform.param<i64>
    transform.match.param.cmpi eq %r, %c6 : !transform.param<i64>
    transform.yield %op : !transform.any_op
  }
  transform.named_sequence @name_packed_mm(%op: !transform.any_op {transform.readonly}) {
    transform.annotate %op "packed_matmul" : !transform.any_op
    transform.yield
  }
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.consumed}, %cx: !transform.param<i64>, %cy: !transform.param<i64>) {
    %f0 = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %f0 {
      transform.apply_patterns.linalg.tiling_canonicalization
      transform.apply_patterns.canonicalization
    } : !transform.any_op
    transform.apply_cse to %f0 : !transform.any_op
    // The kernel's loads of its own buffers (A's tile, the packet's parts)
    // read the buffers the channels fill, as the fused prefill's cores do.
    %fr = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %fr1 = transform.air.forward_copy_into_destination %fr read_in_place : (!transform.any_op) -> !transform.any_op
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
    %ft1 = transform.foreach_match in %ft @match_mm_trans_rhs -> @read_rhs_transposed : (!transform.any_op) -> !transform.any_op
    %ft2 = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %ft2 { transform.apply_patterns.canonicalization } : !transform.any_op
    %mms_nk = transform.structured.match ops{["linalg.matmul"]} attributes{rhs_nk} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.foreach %mms_nk : !transform.any_op {
    ^bb0(%mm: !transform.any_op):
      transform.include @pack_matmul_nk failures(propagate) (%mm) : (!transform.any_op) -> ()
    }
    %mms = transform.structured.match ops{["linalg.matmul"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.foreach %mms : !transform.any_op {
    ^bb0(%mm: !transform.any_op):
      transform.include @pack_matmul failures(propagate) (%mm) : (!transform.any_op) -> ()
    }
    %f1 = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %f1 { transform.apply_patterns.canonicalization } : !transform.any_op
    transform.apply_cse to %f1 : !transform.any_op
    // the K loops carry the accumulator packed
    %kls = transform.structured.match ops{["scf.for"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.foreach %kls : !transform.any_op {
    ^bb0(%loop: !transform.any_op):
      transform.sequence %loop : !transform.any_op failures(suppress) {
      ^bb1(%l1: !transform.any_op):
        %kp, %hp = transform.air.hoist_loop_carried_pack %l1 : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
      }
    }
    %f2 = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %f2 {
      transform.apply_patterns.linalg.data_layout_propagation
      transform.apply_patterns.canonicalization
    } : !transform.any_op
    transform.apply_cse to %f2 : !transform.any_op
    // B's pack cannot pass the reshape to K x N (a tile of 8 columns spans
    // two of the dequant's dims): lower it, and fold its reshape and
    // transpose into the dequant, which then writes the packed tiles itself.
    // (The bf16 loops' B pack reaches the decode's dims through the layout
    // propagation, which drops its name: every pack left is a B's.)
    %b_pk = transform.structured.match ops{["linalg.pack"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.foreach %b_pk : !transform.any_op {
    ^bb0(%bp: !transform.any_op):
      %b_pk_t = transform.cast %bp : !transform.any_op to !transform.op<"linalg.pack">
      %bp_pad, %bp_ex, %bp_tr = transform.structured.lower_pack %b_pk_t : (!transform.op<"linalg.pack">) -> (!transform.op<"tensor.pad">, !transform.op<"tensor.expand_shape">, !transform.op<"linalg.transpose">)
      transform.annotate %bp_tr "b_lowered" : !transform.op<"linalg.transpose">
    }
    %fb = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %fb1 = transform.apply_registered_pass "canonicalize" to %fb : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %fb1 {
      transform.apply_patterns.tensor.reassociative_reshape_folding
      transform.apply_patterns.canonicalization
    } : !transform.any_op
    %fb2 = transform.air.swap_transpose_with_collapse %fb1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %fb2 {
      transform.apply_patterns.tensor.reassociative_reshape_folding
      transform.apply_patterns.canonicalization
    } : !transform.any_op
    %bp_tr2 = transform.structured.match ops{["linalg.transpose"]} attributes{b_lowered} in %arg1 : (!transform.any_op) -> !transform.any_op
    %bp_g = transform.structured.generalize %bp_tr2 : (!transform.any_op) -> !transform.any_op
    %fb3 = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %fb4 = transform.air.fuse_elementwise_linalg %fb3 fold_reshapes : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %fb4 {
      transform.apply_patterns.linalg.fold_unit_extent_dims_via_reshapes
      transform.apply_patterns.canonicalization
    } : !transform.any_op
    transform.apply_cse to %fb4 : !transform.any_op
    // the scales' and mins' permutes to the dequant's dim order: generic, so
    // they fold into its indexing maps
    %sm_perm = transform.structured.match ops{["linalg.transpose"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %sm_perm_g = transform.structured.generalize %sm_perm : (!transform.any_op) -> !transform.any_op
    %fs = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %fs1 = transform.air.fuse_elementwise_linalg %fs fold_reshapes : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %fs1 {
      transform.apply_patterns.linalg.fold_unit_extent_dims_via_reshapes
      transform.apply_patterns.canonicalization
    } : !transform.any_op
    transform.apply_cse to %fs1 : !transform.any_op
    // The drains read the packed accumulator and store it in the same block
    // order (the fused prefill's f32_to_bf16_mn writes C's blocks as acc
    // holds them): the unpack and the store's transpose cancel.
    %ups = transform.structured.match ops{["linalg.unpack"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.foreach %ups : !transform.any_op {
    ^bb0(%up: !transform.any_op):
      %upt = transform.cast %up : !transform.any_op to !transform.op<"linalg.unpack">
      %ue, %ut, %uc, %us, %uf = transform.structured.lower_unpack %upt : (!transform.op<"linalg.unpack">) -> (!transform.op<"tensor.empty">, !transform.op<"linalg.transpose">, !transform.op<"tensor.collapse_shape">, !transform.op<"tensor.extract_slice">, !transform.op<"linalg.copy">)
      %ufg = transform.structured.generalize %uf : (!transform.op<"linalg.copy">) -> !transform.any_op
    }
    %dtr = transform.structured.match ops{["linalg.transpose"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %dtrg = transform.structured.generalize %dtr : (!transform.any_op) -> !transform.any_op
    %fd = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %fd1 = transform.air.fuse_elementwise_linalg %fd fold_reshapes : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %fd1 {
      transform.apply_patterns.linalg.fold_unit_extent_dims_via_reshapes
      transform.apply_patterns.tensor.reassociative_reshape_folding
      transform.apply_patterns.tensor.fold_tensor_empty
      transform.apply_patterns.canonicalization
    } : !transform.any_op
    transform.apply_cse to %fd1 : !transform.any_op
    // names: the matmuls; A's decodes; B's, the int4 loops' dequant or the
    // bf16 loops' packet decode (through a reshape)
    %fn0 = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %fn1 = transform.foreach_match in %fn0 @match_packed_mm -> @name_packed_mm : (!transform.any_op) -> !transform.any_op
    %pms = transform.structured.match ops{["linalg.generic"]} attributes{packed_matmul} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.foreach %pms : !transform.any_op {
    ^bb0(%pm: !transform.any_op):
      %ac = transform.get_producer_of_operand %pm[0] : (!transform.any_op) -> !transform.any_op
      %ae = transform.get_producer_of_operand %ac[0] : (!transform.any_op) -> !transform.any_op
      %ad = transform.get_producer_of_operand %ae[0] : (!transform.any_op) -> !transform.any_op
      transform.annotate %ad "bfp16_decode" : !transform.any_op
      %bc = transform.get_producer_of_operand %pm[1] : (!transform.any_op) -> !transform.any_op
      %bx = transform.get_producer_of_operand %bc[0] : (!transform.any_op) -> !transform.any_op
      transform.sequence %bx : !transform.any_op failures(suppress) {
      ^bb1(%b1: !transform.any_op):
        transform.match.operation_name %b1 ["linalg.generic"] : !transform.any_op
        transform.annotate %b1 "b_dequant" : !transform.any_op
      }
      transform.sequence %bx : !transform.any_op failures(suppress) {
      ^bb1(%b1: !transform.any_op):
        transform.match.operation_name %b1 ["tensor.expand_shape"] : !transform.any_op
        %bd = transform.get_producer_of_operand %b1[0] : (!transform.any_op) -> !transform.any_op
        transform.annotate %bd "bfp16_decode" : !transform.any_op
      }
    }
    // A's decode right before the matmul that reads it, after B's dequant:
    // nothing in between that mlir-aie could take for a write of A's blocks
    %mm_sink = transform.structured.match ops{["linalg.generic"]} attributes{packed_matmul} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.air.sink_operand_producers %mm_sink operand_indices = [0] : !transform.any_op
    // BUFFERS: one-shot bufferization, everything in the core's memory; a
    // value stored into a buffer is computed in it
    // (the stores' buffers are the core's own, which only the stores and the
    // channel puts after them use: restrict, so the value is computed there)
    %mids = transform.structured.match ops{["bufferization.materialize_in_destination"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.annotate %mids "restrict" : !transform.any_op
    transform.foreach %mids : !transform.any_op {
    ^bb0(%mid: !transform.any_op):
      %drp = transform.get_producer_of_operand %mid[0] : (!transform.any_op) -> !transform.any_op
      transform.annotate %drp "drain" : !transform.any_op
    }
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
    // One B tile for both K loops, as the fused prefill's bdq (f32 here, which
    // mlir-aie stores as bfp16 blocks).
    %fh = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.air.hoist_static_alloc %fh : (!transform.any_op) -> ()
    %bt = transform.structured.match ops{["memref.alloc"]} filter_result_type = memref<2x4x4x2x2x8x2x4xf32> in %arg1 : (!transform.any_op) -> !transform.any_op
    %bt1 = transform.air.share_alloc %bt : (!transform.any_op) -> !transform.any_op
    // A's decodes as loop nests, which mlir-aie reads as bfp16 blocks
    %decs = transform.structured.match ops{["linalg.generic"]} attributes{bfp16_decode} in %arg1 : (!transform.any_op) -> !transform.any_op
    %decs_l = transform.structured.convert_to_loops %decs : (!transform.any_op) -> !transform.any_op

    // VECTOR TILES
    // the matmul: a 2x2 block of acc a trip, K innermost, unrolled
    %mmc = transform.structured.match ops{["linalg.generic"]} attributes{packed_matmul} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.foreach %mmc : !transform.any_op {
    ^bb0(%m: !transform.any_op):
      %mt, %ml:3 = transform.structured.tile_using_for %m tile_sizes [2, 2, 1, 0, 0, 0]
        : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op, !transform.any_op)
      %mt2, %mu:2 = transform.structured.tile_using_for %mt tile_sizes [1, 1, 0, 0, 0, 0]
        : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op)
      transform.loop.unroll %mu#1 factor = 2 : !transform.any_op
      transform.annotate %ml#2 "mm_inner_loop" : !transform.any_op
      transform.annotate %ml#0 "mm_outer_loop" : !transform.any_op
      transform.loop.unroll %mu#0 factor = 2 : !transform.any_op
    }
    // the dequant: as the fused prefill's dq4_bfp16, a trip a column block
    // pair and a K group, its eight tiles unrolled, the pair's blocks
    // innermost
    %dqs = transform.structured.match ops{["linalg.generic"]} attributes{b_dequant} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.foreach %dqs : !transform.any_op {
    ^bb0(%dq: !transform.any_op):
      %dq_tiled, %dq_vloops:5 = transform.structured.tile_using_for %dq tile_sizes [1, 2, 1, 1, 1, 0, 0, 0]
        : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op, !transform.any_op, !transform.any_op, !transform.any_op)
      %dq_tiled2, %dq_pair = transform.structured.tile_using_for %dq_tiled tile_sizes [0, 1, 0, 0, 0, 0, 0, 0]
        : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
      transform.annotate %dq_vloops#0 "dq_loops" : !transform.any_op
      transform.loop.unroll %dq_pair factor = 2 : !transform.any_op
      transform.loop.unroll %dq_vloops#4 factor = 2 : !transform.any_op
      transform.loop.unroll %dq_vloops#3 factor = 2 : !transform.any_op
    }
    // the drains: one loop over the tile's vectors (32 lanes), unrolled
    // twice by LLVM, as the fused prefill's f32_to_bf16_mn and
    // f32_to_bf16_silu_mn
    %drs = transform.structured.match ops{["linalg.generic"]} attributes{drain} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.foreach %drs : !transform.any_op {
    ^bb0(%dr: !transform.any_op):
      %dt, %dl:3 = transform.structured.tile_using_for %dr tile_sizes [1, 1, 4, 0]
        : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op, !transform.any_op)
      %df = transform.loop.coalesce %dl#0 : (!transform.any_op) -> !transform.any_op
      transform.annotate %df "epi_loops" : !transform.any_op
      %unroll2 = transform.param.constant #llvm.loop_annotation<unroll = <count = 2 : i32>, mustProgress = true> -> !transform.any_param
      transform.annotate %df "loop_annotation" = %unroll2 : !transform.any_op, !transform.any_param
    }

    // the accumulators' zeroing: one loop over their 8x8 blocks (64 lanes),
    // as the fused prefill's zero_f32_mn
    %zf = transform.structured.match ops{["linalg.fill"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.foreach %zf : !transform.any_op {
    ^bb0(%z: !transform.any_op):
      %zt, %zl:2 = transform.structured.tile_using_for %z tile_sizes [1, 1, 0, 0]
        : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op)
      %zc = transform.loop.coalesce %zl#0 : (!transform.any_op) -> !transform.any_op
      transform.annotate %zc "zero_loops" : !transform.any_op
    }
    // THE HERD: the function on one core, everything in its memory, the
    // channels' copies its DMAs
    %f2h = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %mw = transform.apply_registered_pass "air-wrap-func-with-parallel"
        with options = { "loop-bounds" = "1,1" } to %arg1
        : (!transform.any_op) -> !transform.any_op
    %ph = transform.structured.match ops{["scf.parallel"]} in %mw : (!transform.any_op) -> !transform.any_op
    %h = transform.air.par_to_herd %ph : (!transform.any_op) -> !transform.any_op
    %h1 = transform.air.override_memref_memory_space %h <{memory_space = 2 : i32}> : (!transform.any_op) -> !transform.any_op
    %cph = transform.structured.match ops{["memref.copy"]} in %h1 : (!transform.any_op) -> !transform.any_op
    transform.foreach %cph : !transform.any_op {
    ^bb0(%c: !transform.any_op):
      %dm = transform.air.copy_to_dma %c : (!transform.any_op) -> !transform.any_op
    }

    // VECTORS
    %herds = transform.structured.match ops{["air.herd"]} in %mw : (!transform.any_op) -> !transform.any_op
    %vh = transform.structured.vectorize_children_and_apply_patterns %herds : (!transform.any_op) -> !transform.any_op
    %hv = transform.structured.match ops{["air.herd"]} in %mw : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %hv { transform.apply_patterns.memref.fold_memref_alias_ops } : !transform.any_op
    %f_cse = transform.structured.match ops{["func.func"]} in %mw : (!transform.any_op) -> !transform.any_op
    transform.apply_cse to %f_cse : !transform.any_op
    %dqloops = transform.structured.match ops{["scf.for"]} attributes{dq_loops} in %mw : (!transform.any_op) -> !transform.any_op
    %dqlin = transform.air.linearize_vectors %dqloops arch = "aie2p" f32_lanes = 64 contract : (!transform.any_op) -> !transform.any_op
    %dq_outer = transform.structured.match ops{["scf.for"]} attributes{dq_loops} in %mw : (!transform.any_op) -> !transform.any_op
    transform.foreach %dq_outer : !transform.any_op {
    ^bb0(%dql: !transform.any_op):
      %dq_flat = transform.loop.coalesce %dql : (!transform.any_op) -> !transform.any_op
    }
    // q and the B tile advance by a constant per trip: walk them with
    // pointers instead of recomputing each address
    %f_dqx = transform.structured.match ops{["func.func"]} in %mw : (!transform.any_op) -> !transform.any_op
    %f_dqx2 = transform.apply_registered_pass "affine-expand-index-ops-as-affine" to %f_dqx : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %f_dqx2 { transform.apply_patterns.canonicalization } : !transform.any_op
    %dq_flat_r = transform.structured.match ops{["scf.for"]} attributes{dq_loops} in %mw : (!transform.any_op) -> !transform.any_op
    transform.foreach %dq_flat_r : !transform.any_op {
    ^bb0(%dqf: !transform.any_op):
      %dq_ptr = transform.air.hoist_vector_transfer_pointers %dqf : (!transform.any_op) -> !transform.any_op
    }
    // scale and base depend only on the column block and the group: their
    // reads and arithmetic leave the inner loops
    %f_hoist = transform.structured.match ops{["func.func"]} in %mw : (!transform.any_op) -> !transform.any_op
    %f_hoisted = transform.structured.hoist_redundant_vector_transfers %f_hoist : (!transform.any_op) -> !transform.any_op
    %c_herd3 = transform.structured.match ops{["air.herd"]} in %mw : (!transform.any_op) -> !transform.any_op
    %c_loops = transform.structured.match ops{["scf.for"]} in %c_herd3 : (!transform.any_op) -> !transform.any_op
    transform.apply_licm to %c_loops : !transform.any_op
    %epiloops = transform.structured.match ops{["scf.for"]} attributes{epi_loops} in %mw : (!transform.any_op) -> !transform.any_op
    %epilin = transform.air.linearize_vectors %epiloops arch = "aie2p" f32_lanes = 32 contract : (!transform.any_op) -> !transform.any_op
    // a drain's write is 32 contiguous bf16 of the out tile: one vector
    %epiloops2 = transform.structured.match ops{["scf.for"]} attributes{epi_loops} in %mw : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %epiloops2 {
      transform.apply_patterns.vector.cast_away_vector_leading_one_dim
      transform.apply_patterns.vector.flatten_vector_transfer_ops
      transform.apply_patterns.canonicalization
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
    // the contraction's accumulator in f32; the inputs as they are (A's
    // decoded, B's dequantized f32, which the cores round to bfp16 once)
    %vector_contracts = transform.structured.match ops{["vector.contract"]} in %mw : (!transform.any_op) -> !transform.any_op
    %vc = transform.air.vector_type_cast %vector_contracts <{target_element_type = f32, input_indices = [2], output_indices = [0]}> : (!transform.any_op) -> !transform.any_op
    %herd2_1 = transform.structured.match ops{["air.herd"]} in %mw : (!transform.any_op) -> !transform.any_op
    %innermost_for = transform.structured.match ops{["scf.for"]} attributes{mm_inner_loop} in %herd2_1 : (!transform.any_op) -> !transform.any_op
    transform.foreach %innermost_for : !transform.any_op {
    ^bb1(%ifor: !transform.any_op):
      %i3 = transform.air.hoist_loop_invariant_transfers %herd2_1, %ifor : (!transform.any_op, !transform.any_op) -> !transform.any_op
      %i4 = transform.air.flatten_for_iter_args %i3 : (!transform.any_op) -> !transform.any_op
      %i5 = transform.air.hoist_vector_transfer_pointers %i4 : (!transform.any_op) -> !transform.any_op
      // LLVM unrolls the k loop four times, as the fused prefill's mm
      %unroll4 = transform.param.constant #llvm.loop_annotation<unroll = <count = 4 : i32>, mustProgress = true> -> !transform.any_param
      transform.annotate %i5 "loop_annotation" = %unroll4 : !transform.any_op, !transform.any_param
    }
    %func9 = transform.structured.match ops{["func.func"]} in %mw : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func9 {
      transform.apply_patterns.linalg.tiling_canonicalization
      transform.apply_patterns.scf.for_loop_canonicalization
      transform.apply_patterns.canonicalization
      transform.apply_patterns.memref.fold_memref_alias_ops
    } : !transform.any_op
    %func_fold_2 = transform.structured.match ops{["func.func"]} in %mw : (!transform.any_op) -> !transform.any_op
    %func_folded_2 = transform.air.fold_unit_extent_dims %func_fold_2 : (!transform.any_op) -> !transform.any_op
    // As the fused prefill's dq4_bfp16, the dequant a function of its own
    %dq_outs = transform.structured.match ops{["scf.for"]} attributes{dq_loops} in %mw : (!transform.any_op) -> !transform.any_op
    transform.foreach %dq_outs : !transform.any_op {
    ^bb0(%l: !transform.any_op):
      %fn, %call = transform.loop.outline %l func_name = "dq4_bf16" : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
      transform.annotate %fn "no_inline" : !transform.any_op
      %priv = transform.param.constant "private" -> !transform.any_param
      transform.annotate %fn "sym_visibility" = %priv : !transform.any_op, !transform.any_param
    }
    // As the fused prefill's mm_bfp16 and its drains (f32_to_bf16_mn,
    // _silu_mn): the matmul of a K step and each drain a function, so that
    // the cores' program stays small; calls of the same code call one
    // function.
    %mm_outs = transform.structured.match ops{["scf.for"]} attributes{mm_outer_loop} in %mw : (!transform.any_op) -> !transform.any_op
    transform.foreach %mm_outs : !transform.any_op {
    ^bb0(%l: !transform.any_op):
      %fn, %call = transform.loop.outline %l func_name = "mm_bfp16" : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
      %priv = transform.param.constant "private" -> !transform.any_param
      transform.annotate %fn "sym_visibility" = %priv : !transform.any_op, !transform.any_param
    }
    %epi_outs = transform.structured.match ops{["scf.for"]} attributes{epi_loops} in %mw : (!transform.any_op) -> !transform.any_op
    transform.foreach %epi_outs : !transform.any_op {
    ^bb0(%l: !transform.any_op):
      %fn, %call = transform.loop.outline %l func_name = "f32_to_bf16" : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
      %priv = transform.param.constant "private" -> !transform.any_param
      transform.annotate %fn "sym_visibility" = %priv : !transform.any_op, !transform.any_param
    }
    %z_outs = transform.structured.match ops{["scf.for"]} attributes{zero_loops} in %mw : (!transform.any_op) -> !transform.any_op
    transform.foreach %z_outs : !transform.any_op {
    ^bb0(%l: !transform.any_op):
      %fn, %call = transform.loop.outline %l func_name = "zero_f32" : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
      %priv = transform.param.constant "private" -> !transform.any_param
      transform.annotate %fn "sym_visibility" = %priv : !transform.any_op, !transform.any_param
    }
    %mod = transform.structured.match ops{["builtin.module"]} in %mw : (!transform.any_op) -> !transform.any_op
    %m_dfe = transform.apply_registered_pass "duplicate-function-elimination" to %mod : (!transform.any_op) -> !transform.any_op
    %m_sccp = transform.apply_registered_pass "sccp" to %m_dfe : (!transform.any_op) -> !transform.any_op
    %m_rdv = transform.apply_registered_pass "remove-dead-values" to %m_sccp : (!transform.any_op) -> !transform.any_op
    %dq_fns = transform.structured.match ops{["func.func"]} attributes{no_inline} in %m_rdv : (!transform.any_op) -> !transform.any_op
    %noalias = transform.param.constant [{llvm.noalias}, {llvm.noalias}, {llvm.noalias}, {llvm.noalias}] -> !transform.any_param
    transform.annotate %dq_fns "arg_attrs" = %noalias : !transform.any_op, !transform.any_param
    // the drains' and the zeroing's buffers apart too, as the C kernels'
    // __restrict
    %na2 = transform.param.constant [{llvm.noalias}, {llvm.noalias}] -> !transform.any_param
    %na1 = transform.param.constant [{llvm.noalias}] -> !transform.any_param
    %drain = transform.structured.match ops{["func.func"]} attributes{sym_name = "f32_to_bf16"} in %m_rdv : (!transform.any_op) -> !transform.any_op
    transform.annotate %drain "arg_attrs" = %na2 : !transform.any_op, !transform.any_param
    %drain0 = transform.structured.match ops{["func.func"]} attributes{sym_name = "f32_to_bf16_0"} in %m_rdv : (!transform.any_op) -> !transform.any_op
    transform.annotate %drain0 "arg_attrs" = %na2 : !transform.any_op, !transform.any_param
    %zero = transform.structured.match ops{["func.func"]} attributes{sym_name = "zero_f32"} in %m_rdv : (!transform.any_op) -> !transform.any_op
    transform.annotate %zero "arg_attrs" = %na1 : !transform.any_op, !transform.any_param
    transform.yield
  }
}
