// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Wide rows: a program's rows on one core, each op a
// loop over blocks of the row from DDR, as matmul's K loop. From vector_sk.mlir.
module attributes {transform.with_named_sequence} {
  // A 2-D linalg op, to be computed a row at a time.
  transform.named_sequence @match_rank2(%op: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %op ["linalg.generic", "linalg.fill", "linalg.copy"] : !transform.any_op
    %r = transform.match.structured failures(propagate) %op : (!transform.any_op) -> !transform.param<i64> {
    ^bb0(%s: !transform.any_op):
      %rank = transform.match.structured.rank %s : (!transform.any_op) -> !transform.param<i64>
      transform.match.structured.yield %rank : !transform.param<i64>
    }
    %c2 = transform.param.constant 2 : i64 -> !transform.param<i64>
    transform.match.param.cmpi eq %r, %c2 : !transform.param<i64>
    transform.yield %op : !transform.any_op
  }
  // A 1-D linalg op, to be computed 32 elements at a time.
  transform.named_sequence @match_rank1(%op: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %op ["linalg.generic", "linalg.fill", "linalg.copy"] : !transform.any_op
    %r = transform.match.structured failures(propagate) %op : (!transform.any_op) -> !transform.param<i64> {
    ^bb0(%s: !transform.any_op):
      %rank = transform.match.structured.rank %s : (!transform.any_op) -> !transform.param<i64>
      transform.match.structured.yield %rank : !transform.param<i64>
    }
    %c1 = transform.param.constant 1 : i64 -> !transform.param<i64>
    transform.match.param.cmpi eq %r, %c1 : !transform.param<i64>
    transform.yield %op : !transform.any_op
  }
  // A 1-D reduction, 16 elements at a time: the cores' f32 vector sum is a
  // 16-lane op
  transform.named_sequence @match_reduce1(%op: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %op ["linalg.generic"] : !transform.any_op
    transform.match.structured failures(propagate) %op : !transform.any_op {
    ^bb0(%s: !transform.any_op):
      %rank = transform.match.structured.rank %s : (!transform.any_op) -> !transform.param<i64>
      %c1 = transform.param.constant 1 : i64 -> !transform.param<i64>
      transform.match.param.cmpi eq %rank, %c1 : !transform.param<i64>
      "transform.match.structured.dim"(%s) <{raw_dim_list = array<i64: 0>, reduction}> : (!transform.any_op) -> ()
      transform.match.structured.yield
    }
    transform.yield %op : !transform.any_op
  }
  transform.named_sequence @tile_16(%op: !transform.any_op {transform.consumed}) {
    %t, %l = transform.structured.tile_using_for %op tile_sizes [16] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    transform.yield
  }
  transform.named_sequence @tile_32(%op: !transform.any_op {transform.consumed}) {
    %t, %l = transform.structured.tile_using_for %op tile_sizes [32] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    transform.yield
  }
  // Vectors where the op's shape allows; the rest stays scalar.
  transform.named_sequence @vectorize_one(%op: !transform.any_op {transform.consumed}) {
    transform.structured.vectorize %op : !transform.any_op
    transform.yield
  }
  // AIE2P's vector transcendentals and float compares are bf16 only.
  transform.named_sequence @match_transcendental(%op: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %op ["math.exp", "math.tanh"] : !transform.any_op
    transform.yield %op : !transform.any_op
  }
  transform.named_sequence @tile_rows(%op: !transform.any_op {transform.consumed}) {
    %t, %l0, %l1 = transform.structured.tile_using_for %op tile_sizes [1, 32] : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op)
    transform.yield
  }
  // A 1-D reduction a loop over blocks of the row (1024 partials, merged
  // after it; matmul's K loop), its inputs' blocks in L1.
  transform.named_sequence @tile_row_reduction(%op: !transform.any_op {transform.consumed}) {
    %i, %p, %m, %l = transform.structured.tile_reduction_using_for %op reduction_dims = [0] by tile_sizes = [1024] : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op, !transform.any_op)
    %x = transform.get_operand %p[except(-1)] : (!transform.any_op) -> !transform.any_value
    transform.structured.promote_tensor to 2 %x : !transform.any_value
    transform.yield
  }
  // A 1-D elementwise op (an output) a loop over blocks, its inputs' blocks
  // in L1; its destination gets an L1 block later.
  transform.named_sequence @tile_row_parallel(%op: !transform.any_op {transform.consumed}) {
    %t, %l = transform.structured.tile_using_for %op tile_sizes [1024] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    %x = transform.get_operand %t[except(-1)] : (!transform.any_op) -> !transform.any_value
    transform.structured.promote_tensor to 2 %x : !transform.any_value
    transform.annotate %t "sl_out_block" : !transform.any_op
    transform.yield
  }
  // A 1-D elementwise op of one result, at least a block long.
  transform.named_sequence @match_row_parallel(%op: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %op ["linalg.generic"] : !transform.any_op
    transform.match.structured failures(propagate) %op : !transform.any_op {
    ^bb0(%s: !transform.any_op):
      %rank = transform.match.structured.rank %s : (!transform.any_op) -> !transform.param<i64>
      %c1 = transform.param.constant 1 : i64 -> !transform.param<i64>
      transform.match.param.cmpi eq %rank, %c1 : !transform.param<i64>
      "transform.match.structured.dim"(%s) <{raw_dim_list = array<i64: 0>, parallel}> : (!transform.any_op) -> ()
      %ni = transform.match.structured.num_inits %s : (!transform.any_op) -> !transform.param<i64>
      transform.match.param.cmpi eq %ni, %c1 : !transform.param<i64>
      %d = transform.match.structured.dim %s[0] : (!transform.any_op) -> !transform.param<i64>
      %cb = transform.param.constant 1024 : i64 -> !transform.param<i64>
      transform.match.param.cmpi ge %d, %cb : !transform.param<i64>
      transform.match.structured.yield
    }
    transform.yield %op : !transform.any_op
  }
  // A 1-D reduction at least a block long.
  transform.named_sequence @match_row_reduce(%op: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %op ["linalg.generic"] : !transform.any_op
    transform.match.structured failures(propagate) %op : !transform.any_op {
    ^bb0(%s: !transform.any_op):
      %rank = transform.match.structured.rank %s : (!transform.any_op) -> !transform.param<i64>
      %c1 = transform.param.constant 1 : i64 -> !transform.param<i64>
      transform.match.param.cmpi eq %rank, %c1 : !transform.param<i64>
      "transform.match.structured.dim"(%s) <{raw_dim_list = array<i64: 0>, reduction}> : (!transform.any_op) -> ()
      %d = transform.match.structured.dim %s[0] : (!transform.any_op) -> !transform.param<i64>
      %cb = transform.param.constant 1024 : i64 -> !transform.param<i64>
      transform.match.param.cmpi ge %d, %cb : !transform.param<i64>
      transform.match.structured.yield
    }
    transform.yield %op : !transform.any_op
  }
  // 2-D ops a block of rows at a time. The transform dialect takes tile
  // sizes as constants, so there is one rule per row width.
  transform.named_sequence @match_r2_acc_reduce(%op: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %op ["linalg.generic"] : !transform.any_op
    %p = transform.match.structured failures(propagate) %op : (!transform.any_op) -> !transform.any_op {
    ^bb0(%s: !transform.any_op):
      %rank = transform.match.structured.rank %s : (!transform.any_op) -> !transform.param<i64>
      %c2 = transform.param.constant 2 : i64 -> !transform.param<i64>
      transform.match.param.cmpi eq %rank, %c2 : !transform.param<i64>
      "transform.match.structured.dim"(%s) <{raw_dim_list = array<i64: 0>, reduction}> : (!transform.any_op) -> ()
      %x = transform.match.structured.input %s[0] : (!transform.any_op) -> !transform.any_op
      transform.match.structured.yield %x : !transform.any_op
    }
    transform.match.operation_name %p ["scf.for"] : !transform.any_op
    transform.yield %op : !transform.any_op
  }
  transform.named_sequence @keep_r2_acc_reduce(%op: !transform.any_op {transform.readonly}) {
    transform.yield
  }
  transform.named_sequence @match_r2_parallel_16(%op: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %op ["linalg.generic"] : !transform.any_op
    transform.match.structured failures(propagate) %op : !transform.any_op {
    ^bb0(%s: !transform.any_op):
      %rank = transform.match.structured.rank %s : (!transform.any_op) -> !transform.param<i64>
      %c2 = transform.param.constant 2 : i64 -> !transform.param<i64>
      transform.match.param.cmpi eq %rank, %c2 : !transform.param<i64>
      "transform.match.structured.dim"(%s) <{raw_dim_list = array<i64: 0>, parallel}> : (!transform.any_op) -> ()
      "transform.match.structured.dim"(%s) <{raw_dim_list = array<i64: 1>, parallel}> : (!transform.any_op) -> ()
      %c1 = transform.param.constant 1 : i64 -> !transform.param<i64>
      %ni = transform.match.structured.num_inits %s : (!transform.any_op) -> !transform.param<i64>
      transform.match.param.cmpi eq %ni, %c1 : !transform.param<i64>
      %w = transform.match.structured.dim %s[1] : (!transform.any_op) -> !transform.param<i64>
      %cw = transform.param.constant 16 : i64 -> !transform.param<i64>
      transform.match.param.cmpi eq %w, %cw : !transform.param<i64>
      %r = transform.match.structured.dim %s[0] : (!transform.any_op) -> !transform.param<i64>
      %cr = transform.param.constant 64 : i64 -> !transform.param<i64>
      transform.match.param.cmpi gt %r, %cr : !transform.param<i64>
      transform.match.structured.yield
    }
    transform.yield %op : !transform.any_op
  }
  transform.named_sequence @tile_r2_parallel_16(%op: !transform.any_op {transform.consumed}) {
    %t, %l = transform.structured.tile_using_for %op tile_sizes [64, 0] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    %x = transform.get_operand %t[except(-1)] : (!transform.any_op) -> !transform.any_value
    transform.structured.promote_tensor to 2 %x : !transform.any_value
    transform.annotate %t "sl_out_block" : !transform.any_op
    transform.yield
  }
  transform.named_sequence @match_r2_reduce_16(%op: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %op ["linalg.generic"] : !transform.any_op
    transform.match.structured failures(propagate) %op : !transform.any_op {
    ^bb0(%s: !transform.any_op):
      %rank = transform.match.structured.rank %s : (!transform.any_op) -> !transform.param<i64>
      %c2 = transform.param.constant 2 : i64 -> !transform.param<i64>
      transform.match.param.cmpi eq %rank, %c2 : !transform.param<i64>
      "transform.match.structured.dim"(%s) <{raw_dim_list = array<i64: 0>, reduction}> : (!transform.any_op) -> ()
      "transform.match.structured.dim"(%s) <{raw_dim_list = array<i64: 1>, parallel}> : (!transform.any_op) -> ()
      %c1 = transform.param.constant 1 : i64 -> !transform.param<i64>
      %ni = transform.match.structured.num_inits %s : (!transform.any_op) -> !transform.param<i64>
      transform.match.param.cmpi eq %ni, %c1 : !transform.param<i64>
      %w = transform.match.structured.dim %s[1] : (!transform.any_op) -> !transform.param<i64>
      %cw = transform.param.constant 16 : i64 -> !transform.param<i64>
      transform.match.param.cmpi eq %w, %cw : !transform.param<i64>
      %r = transform.match.structured.dim %s[0] : (!transform.any_op) -> !transform.param<i64>
      %cr = transform.param.constant 64 : i64 -> !transform.param<i64>
      transform.match.param.cmpi gt %r, %cr : !transform.param<i64>
      transform.match.structured.yield
    }
    transform.yield %op : !transform.any_op
  }
  transform.named_sequence @tile_r2_reduce_16(%op: !transform.any_op {transform.consumed}) {
    %t, %l = transform.structured.tile_using_for %op tile_sizes [64, 0] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    %x = transform.get_operand %t[except(-1)] : (!transform.any_op) -> !transform.any_value
    transform.structured.promote_tensor to 2 %x : !transform.any_value
    transform.yield
  }
  transform.named_sequence @match_r2_parallel_32(%op: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %op ["linalg.generic"] : !transform.any_op
    transform.match.structured failures(propagate) %op : !transform.any_op {
    ^bb0(%s: !transform.any_op):
      %rank = transform.match.structured.rank %s : (!transform.any_op) -> !transform.param<i64>
      %c2 = transform.param.constant 2 : i64 -> !transform.param<i64>
      transform.match.param.cmpi eq %rank, %c2 : !transform.param<i64>
      "transform.match.structured.dim"(%s) <{raw_dim_list = array<i64: 0>, parallel}> : (!transform.any_op) -> ()
      "transform.match.structured.dim"(%s) <{raw_dim_list = array<i64: 1>, parallel}> : (!transform.any_op) -> ()
      %c1 = transform.param.constant 1 : i64 -> !transform.param<i64>
      %ni = transform.match.structured.num_inits %s : (!transform.any_op) -> !transform.param<i64>
      transform.match.param.cmpi eq %ni, %c1 : !transform.param<i64>
      %w = transform.match.structured.dim %s[1] : (!transform.any_op) -> !transform.param<i64>
      %cw = transform.param.constant 32 : i64 -> !transform.param<i64>
      transform.match.param.cmpi eq %w, %cw : !transform.param<i64>
      %r = transform.match.structured.dim %s[0] : (!transform.any_op) -> !transform.param<i64>
      %cr = transform.param.constant 32 : i64 -> !transform.param<i64>
      transform.match.param.cmpi gt %r, %cr : !transform.param<i64>
      transform.match.structured.yield
    }
    transform.yield %op : !transform.any_op
  }
  transform.named_sequence @tile_r2_parallel_32(%op: !transform.any_op {transform.consumed}) {
    %t, %l = transform.structured.tile_using_for %op tile_sizes [32, 0] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    %x = transform.get_operand %t[except(-1)] : (!transform.any_op) -> !transform.any_value
    transform.structured.promote_tensor to 2 %x : !transform.any_value
    transform.annotate %t "sl_out_block" : !transform.any_op
    transform.yield
  }
  transform.named_sequence @match_r2_reduce_32(%op: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %op ["linalg.generic"] : !transform.any_op
    transform.match.structured failures(propagate) %op : !transform.any_op {
    ^bb0(%s: !transform.any_op):
      %rank = transform.match.structured.rank %s : (!transform.any_op) -> !transform.param<i64>
      %c2 = transform.param.constant 2 : i64 -> !transform.param<i64>
      transform.match.param.cmpi eq %rank, %c2 : !transform.param<i64>
      "transform.match.structured.dim"(%s) <{raw_dim_list = array<i64: 0>, reduction}> : (!transform.any_op) -> ()
      "transform.match.structured.dim"(%s) <{raw_dim_list = array<i64: 1>, parallel}> : (!transform.any_op) -> ()
      %c1 = transform.param.constant 1 : i64 -> !transform.param<i64>
      %ni = transform.match.structured.num_inits %s : (!transform.any_op) -> !transform.param<i64>
      transform.match.param.cmpi eq %ni, %c1 : !transform.param<i64>
      %w = transform.match.structured.dim %s[1] : (!transform.any_op) -> !transform.param<i64>
      %cw = transform.param.constant 32 : i64 -> !transform.param<i64>
      transform.match.param.cmpi eq %w, %cw : !transform.param<i64>
      %r = transform.match.structured.dim %s[0] : (!transform.any_op) -> !transform.param<i64>
      %cr = transform.param.constant 32 : i64 -> !transform.param<i64>
      transform.match.param.cmpi gt %r, %cr : !transform.param<i64>
      transform.match.structured.yield
    }
    transform.yield %op : !transform.any_op
  }
  transform.named_sequence @tile_r2_reduce_32(%op: !transform.any_op {transform.consumed}) {
    %t, %l = transform.structured.tile_using_for %op tile_sizes [32, 0] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    %x = transform.get_operand %t[except(-1)] : (!transform.any_op) -> !transform.any_value
    transform.structured.promote_tensor to 2 %x : !transform.any_value
    transform.yield
  }
  transform.named_sequence @match_r2_parallel_64(%op: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %op ["linalg.generic"] : !transform.any_op
    transform.match.structured failures(propagate) %op : !transform.any_op {
    ^bb0(%s: !transform.any_op):
      %rank = transform.match.structured.rank %s : (!transform.any_op) -> !transform.param<i64>
      %c2 = transform.param.constant 2 : i64 -> !transform.param<i64>
      transform.match.param.cmpi eq %rank, %c2 : !transform.param<i64>
      "transform.match.structured.dim"(%s) <{raw_dim_list = array<i64: 0>, parallel}> : (!transform.any_op) -> ()
      "transform.match.structured.dim"(%s) <{raw_dim_list = array<i64: 1>, parallel}> : (!transform.any_op) -> ()
      %c1 = transform.param.constant 1 : i64 -> !transform.param<i64>
      %ni = transform.match.structured.num_inits %s : (!transform.any_op) -> !transform.param<i64>
      transform.match.param.cmpi eq %ni, %c1 : !transform.param<i64>
      %w = transform.match.structured.dim %s[1] : (!transform.any_op) -> !transform.param<i64>
      %cw = transform.param.constant 64 : i64 -> !transform.param<i64>
      transform.match.param.cmpi eq %w, %cw : !transform.param<i64>
      %r = transform.match.structured.dim %s[0] : (!transform.any_op) -> !transform.param<i64>
      %cr = transform.param.constant 16 : i64 -> !transform.param<i64>
      transform.match.param.cmpi gt %r, %cr : !transform.param<i64>
      transform.match.structured.yield
    }
    transform.yield %op : !transform.any_op
  }
  transform.named_sequence @tile_r2_parallel_64(%op: !transform.any_op {transform.consumed}) {
    %t, %l = transform.structured.tile_using_for %op tile_sizes [16, 0] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    %x = transform.get_operand %t[except(-1)] : (!transform.any_op) -> !transform.any_value
    transform.structured.promote_tensor to 2 %x : !transform.any_value
    transform.annotate %t "sl_out_block" : !transform.any_op
    transform.yield
  }
  transform.named_sequence @match_r2_reduce_64(%op: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %op ["linalg.generic"] : !transform.any_op
    transform.match.structured failures(propagate) %op : !transform.any_op {
    ^bb0(%s: !transform.any_op):
      %rank = transform.match.structured.rank %s : (!transform.any_op) -> !transform.param<i64>
      %c2 = transform.param.constant 2 : i64 -> !transform.param<i64>
      transform.match.param.cmpi eq %rank, %c2 : !transform.param<i64>
      "transform.match.structured.dim"(%s) <{raw_dim_list = array<i64: 0>, reduction}> : (!transform.any_op) -> ()
      "transform.match.structured.dim"(%s) <{raw_dim_list = array<i64: 1>, parallel}> : (!transform.any_op) -> ()
      %c1 = transform.param.constant 1 : i64 -> !transform.param<i64>
      %ni = transform.match.structured.num_inits %s : (!transform.any_op) -> !transform.param<i64>
      transform.match.param.cmpi eq %ni, %c1 : !transform.param<i64>
      %w = transform.match.structured.dim %s[1] : (!transform.any_op) -> !transform.param<i64>
      %cw = transform.param.constant 64 : i64 -> !transform.param<i64>
      transform.match.param.cmpi eq %w, %cw : !transform.param<i64>
      %r = transform.match.structured.dim %s[0] : (!transform.any_op) -> !transform.param<i64>
      %cr = transform.param.constant 16 : i64 -> !transform.param<i64>
      transform.match.param.cmpi gt %r, %cr : !transform.param<i64>
      transform.match.structured.yield
    }
    transform.yield %op : !transform.any_op
  }
  transform.named_sequence @tile_r2_reduce_64(%op: !transform.any_op {transform.consumed}) {
    %t, %l = transform.structured.tile_using_for %op tile_sizes [16, 0] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    %x = transform.get_operand %t[except(-1)] : (!transform.any_op) -> !transform.any_value
    transform.structured.promote_tensor to 2 %x : !transform.any_value
    transform.yield
  }
  transform.named_sequence @match_r2_parallel_128(%op: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %op ["linalg.generic"] : !transform.any_op
    transform.match.structured failures(propagate) %op : !transform.any_op {
    ^bb0(%s: !transform.any_op):
      %rank = transform.match.structured.rank %s : (!transform.any_op) -> !transform.param<i64>
      %c2 = transform.param.constant 2 : i64 -> !transform.param<i64>
      transform.match.param.cmpi eq %rank, %c2 : !transform.param<i64>
      "transform.match.structured.dim"(%s) <{raw_dim_list = array<i64: 0>, parallel}> : (!transform.any_op) -> ()
      "transform.match.structured.dim"(%s) <{raw_dim_list = array<i64: 1>, parallel}> : (!transform.any_op) -> ()
      %c1 = transform.param.constant 1 : i64 -> !transform.param<i64>
      %ni = transform.match.structured.num_inits %s : (!transform.any_op) -> !transform.param<i64>
      transform.match.param.cmpi eq %ni, %c1 : !transform.param<i64>
      %w = transform.match.structured.dim %s[1] : (!transform.any_op) -> !transform.param<i64>
      %cw = transform.param.constant 128 : i64 -> !transform.param<i64>
      transform.match.param.cmpi eq %w, %cw : !transform.param<i64>
      %r = transform.match.structured.dim %s[0] : (!transform.any_op) -> !transform.param<i64>
      %cr = transform.param.constant 8 : i64 -> !transform.param<i64>
      transform.match.param.cmpi gt %r, %cr : !transform.param<i64>
      transform.match.structured.yield
    }
    transform.yield %op : !transform.any_op
  }
  transform.named_sequence @tile_r2_parallel_128(%op: !transform.any_op {transform.consumed}) {
    %t, %l = transform.structured.tile_using_for %op tile_sizes [8, 0] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    %x = transform.get_operand %t[except(-1)] : (!transform.any_op) -> !transform.any_value
    transform.structured.promote_tensor to 2 %x : !transform.any_value
    transform.annotate %t "sl_out_block" : !transform.any_op
    transform.yield
  }
  transform.named_sequence @match_r2_reduce_128(%op: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %op ["linalg.generic"] : !transform.any_op
    transform.match.structured failures(propagate) %op : !transform.any_op {
    ^bb0(%s: !transform.any_op):
      %rank = transform.match.structured.rank %s : (!transform.any_op) -> !transform.param<i64>
      %c2 = transform.param.constant 2 : i64 -> !transform.param<i64>
      transform.match.param.cmpi eq %rank, %c2 : !transform.param<i64>
      "transform.match.structured.dim"(%s) <{raw_dim_list = array<i64: 0>, reduction}> : (!transform.any_op) -> ()
      "transform.match.structured.dim"(%s) <{raw_dim_list = array<i64: 1>, parallel}> : (!transform.any_op) -> ()
      %c1 = transform.param.constant 1 : i64 -> !transform.param<i64>
      %ni = transform.match.structured.num_inits %s : (!transform.any_op) -> !transform.param<i64>
      transform.match.param.cmpi eq %ni, %c1 : !transform.param<i64>
      %w = transform.match.structured.dim %s[1] : (!transform.any_op) -> !transform.param<i64>
      %cw = transform.param.constant 128 : i64 -> !transform.param<i64>
      transform.match.param.cmpi eq %w, %cw : !transform.param<i64>
      %r = transform.match.structured.dim %s[0] : (!transform.any_op) -> !transform.param<i64>
      %cr = transform.param.constant 8 : i64 -> !transform.param<i64>
      transform.match.param.cmpi gt %r, %cr : !transform.param<i64>
      transform.match.structured.yield
    }
    transform.yield %op : !transform.any_op
  }
  transform.named_sequence @tile_r2_reduce_128(%op: !transform.any_op {transform.consumed}) {
    %t, %l = transform.structured.tile_using_for %op tile_sizes [8, 0] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    %x = transform.get_operand %t[except(-1)] : (!transform.any_op) -> !transform.any_value
    transform.structured.promote_tensor to 2 %x : !transform.any_value
    transform.yield
  }
  transform.named_sequence @match_r2_parallel_256(%op: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %op ["linalg.generic"] : !transform.any_op
    transform.match.structured failures(propagate) %op : !transform.any_op {
    ^bb0(%s: !transform.any_op):
      %rank = transform.match.structured.rank %s : (!transform.any_op) -> !transform.param<i64>
      %c2 = transform.param.constant 2 : i64 -> !transform.param<i64>
      transform.match.param.cmpi eq %rank, %c2 : !transform.param<i64>
      "transform.match.structured.dim"(%s) <{raw_dim_list = array<i64: 0>, parallel}> : (!transform.any_op) -> ()
      "transform.match.structured.dim"(%s) <{raw_dim_list = array<i64: 1>, parallel}> : (!transform.any_op) -> ()
      %c1 = transform.param.constant 1 : i64 -> !transform.param<i64>
      %ni = transform.match.structured.num_inits %s : (!transform.any_op) -> !transform.param<i64>
      transform.match.param.cmpi eq %ni, %c1 : !transform.param<i64>
      %w = transform.match.structured.dim %s[1] : (!transform.any_op) -> !transform.param<i64>
      %cw = transform.param.constant 256 : i64 -> !transform.param<i64>
      transform.match.param.cmpi eq %w, %cw : !transform.param<i64>
      %r = transform.match.structured.dim %s[0] : (!transform.any_op) -> !transform.param<i64>
      %cr = transform.param.constant 4 : i64 -> !transform.param<i64>
      transform.match.param.cmpi gt %r, %cr : !transform.param<i64>
      transform.match.structured.yield
    }
    transform.yield %op : !transform.any_op
  }
  transform.named_sequence @tile_r2_parallel_256(%op: !transform.any_op {transform.consumed}) {
    %t, %l = transform.structured.tile_using_for %op tile_sizes [4, 0] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    %x = transform.get_operand %t[except(-1)] : (!transform.any_op) -> !transform.any_value
    transform.structured.promote_tensor to 2 %x : !transform.any_value
    transform.annotate %t "sl_out_block" : !transform.any_op
    transform.yield
  }
  transform.named_sequence @match_r2_reduce_256(%op: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %op ["linalg.generic"] : !transform.any_op
    transform.match.structured failures(propagate) %op : !transform.any_op {
    ^bb0(%s: !transform.any_op):
      %rank = transform.match.structured.rank %s : (!transform.any_op) -> !transform.param<i64>
      %c2 = transform.param.constant 2 : i64 -> !transform.param<i64>
      transform.match.param.cmpi eq %rank, %c2 : !transform.param<i64>
      "transform.match.structured.dim"(%s) <{raw_dim_list = array<i64: 0>, reduction}> : (!transform.any_op) -> ()
      "transform.match.structured.dim"(%s) <{raw_dim_list = array<i64: 1>, parallel}> : (!transform.any_op) -> ()
      %c1 = transform.param.constant 1 : i64 -> !transform.param<i64>
      %ni = transform.match.structured.num_inits %s : (!transform.any_op) -> !transform.param<i64>
      transform.match.param.cmpi eq %ni, %c1 : !transform.param<i64>
      %w = transform.match.structured.dim %s[1] : (!transform.any_op) -> !transform.param<i64>
      %cw = transform.param.constant 256 : i64 -> !transform.param<i64>
      transform.match.param.cmpi eq %w, %cw : !transform.param<i64>
      %r = transform.match.structured.dim %s[0] : (!transform.any_op) -> !transform.param<i64>
      %cr = transform.param.constant 4 : i64 -> !transform.param<i64>
      transform.match.param.cmpi gt %r, %cr : !transform.param<i64>
      transform.match.structured.yield
    }
    transform.yield %op : !transform.any_op
  }
  transform.named_sequence @tile_r2_reduce_256(%op: !transform.any_op {transform.consumed}) {
    %t, %l = transform.structured.tile_using_for %op tile_sizes [4, 0] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    %x = transform.get_operand %t[except(-1)] : (!transform.any_op) -> !transform.any_value
    transform.structured.promote_tensor to 2 %x : !transform.any_value
    transform.yield
  }
  transform.named_sequence @match_r2_parallel_512(%op: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %op ["linalg.generic"] : !transform.any_op
    transform.match.structured failures(propagate) %op : !transform.any_op {
    ^bb0(%s: !transform.any_op):
      %rank = transform.match.structured.rank %s : (!transform.any_op) -> !transform.param<i64>
      %c2 = transform.param.constant 2 : i64 -> !transform.param<i64>
      transform.match.param.cmpi eq %rank, %c2 : !transform.param<i64>
      "transform.match.structured.dim"(%s) <{raw_dim_list = array<i64: 0>, parallel}> : (!transform.any_op) -> ()
      "transform.match.structured.dim"(%s) <{raw_dim_list = array<i64: 1>, parallel}> : (!transform.any_op) -> ()
      %c1 = transform.param.constant 1 : i64 -> !transform.param<i64>
      %ni = transform.match.structured.num_inits %s : (!transform.any_op) -> !transform.param<i64>
      transform.match.param.cmpi eq %ni, %c1 : !transform.param<i64>
      %w = transform.match.structured.dim %s[1] : (!transform.any_op) -> !transform.param<i64>
      %cw = transform.param.constant 512 : i64 -> !transform.param<i64>
      transform.match.param.cmpi eq %w, %cw : !transform.param<i64>
      %r = transform.match.structured.dim %s[0] : (!transform.any_op) -> !transform.param<i64>
      %cr = transform.param.constant 2 : i64 -> !transform.param<i64>
      transform.match.param.cmpi gt %r, %cr : !transform.param<i64>
      transform.match.structured.yield
    }
    transform.yield %op : !transform.any_op
  }
  transform.named_sequence @tile_r2_parallel_512(%op: !transform.any_op {transform.consumed}) {
    %t, %l = transform.structured.tile_using_for %op tile_sizes [2, 0] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    %x = transform.get_operand %t[except(-1)] : (!transform.any_op) -> !transform.any_value
    transform.structured.promote_tensor to 2 %x : !transform.any_value
    transform.annotate %t "sl_out_block" : !transform.any_op
    transform.yield
  }
  transform.named_sequence @match_r2_reduce_512(%op: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %op ["linalg.generic"] : !transform.any_op
    transform.match.structured failures(propagate) %op : !transform.any_op {
    ^bb0(%s: !transform.any_op):
      %rank = transform.match.structured.rank %s : (!transform.any_op) -> !transform.param<i64>
      %c2 = transform.param.constant 2 : i64 -> !transform.param<i64>
      transform.match.param.cmpi eq %rank, %c2 : !transform.param<i64>
      "transform.match.structured.dim"(%s) <{raw_dim_list = array<i64: 0>, reduction}> : (!transform.any_op) -> ()
      "transform.match.structured.dim"(%s) <{raw_dim_list = array<i64: 1>, parallel}> : (!transform.any_op) -> ()
      %c1 = transform.param.constant 1 : i64 -> !transform.param<i64>
      %ni = transform.match.structured.num_inits %s : (!transform.any_op) -> !transform.param<i64>
      transform.match.param.cmpi eq %ni, %c1 : !transform.param<i64>
      %w = transform.match.structured.dim %s[1] : (!transform.any_op) -> !transform.param<i64>
      %cw = transform.param.constant 512 : i64 -> !transform.param<i64>
      transform.match.param.cmpi eq %w, %cw : !transform.param<i64>
      %r = transform.match.structured.dim %s[0] : (!transform.any_op) -> !transform.param<i64>
      %cr = transform.param.constant 2 : i64 -> !transform.param<i64>
      transform.match.param.cmpi gt %r, %cr : !transform.param<i64>
      transform.match.structured.yield
    }
    transform.yield %op : !transform.any_op
  }
  transform.named_sequence @tile_r2_reduce_512(%op: !transform.any_op {transform.consumed}) {
    %t, %l = transform.structured.tile_using_for %op tile_sizes [2, 0] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    %x = transform.get_operand %t[except(-1)] : (!transform.any_op) -> !transform.any_value
    transform.structured.promote_tensor to 2 %x : !transform.any_value
    transform.yield
  }
  transform.named_sequence @match_r2_parallel_1024(%op: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %op ["linalg.generic"] : !transform.any_op
    transform.match.structured failures(propagate) %op : !transform.any_op {
    ^bb0(%s: !transform.any_op):
      %rank = transform.match.structured.rank %s : (!transform.any_op) -> !transform.param<i64>
      %c2 = transform.param.constant 2 : i64 -> !transform.param<i64>
      transform.match.param.cmpi eq %rank, %c2 : !transform.param<i64>
      "transform.match.structured.dim"(%s) <{raw_dim_list = array<i64: 0>, parallel}> : (!transform.any_op) -> ()
      "transform.match.structured.dim"(%s) <{raw_dim_list = array<i64: 1>, parallel}> : (!transform.any_op) -> ()
      %c1 = transform.param.constant 1 : i64 -> !transform.param<i64>
      %ni = transform.match.structured.num_inits %s : (!transform.any_op) -> !transform.param<i64>
      transform.match.param.cmpi eq %ni, %c1 : !transform.param<i64>
      %w = transform.match.structured.dim %s[1] : (!transform.any_op) -> !transform.param<i64>
      %cw = transform.param.constant 1024 : i64 -> !transform.param<i64>
      transform.match.param.cmpi eq %w, %cw : !transform.param<i64>
      %r = transform.match.structured.dim %s[0] : (!transform.any_op) -> !transform.param<i64>
      %cr = transform.param.constant 1 : i64 -> !transform.param<i64>
      transform.match.param.cmpi gt %r, %cr : !transform.param<i64>
      transform.match.structured.yield
    }
    transform.yield %op : !transform.any_op
  }
  transform.named_sequence @tile_r2_parallel_1024(%op: !transform.any_op {transform.consumed}) {
    %t, %l = transform.structured.tile_using_for %op tile_sizes [1, 0] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    %x = transform.get_operand %t[except(-1)] : (!transform.any_op) -> !transform.any_value
    transform.structured.promote_tensor to 2 %x : !transform.any_value
    transform.annotate %t "sl_out_block" : !transform.any_op
    transform.yield
  }
  transform.named_sequence @match_r2_reduce_1024(%op: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %op ["linalg.generic"] : !transform.any_op
    transform.match.structured failures(propagate) %op : !transform.any_op {
    ^bb0(%s: !transform.any_op):
      %rank = transform.match.structured.rank %s : (!transform.any_op) -> !transform.param<i64>
      %c2 = transform.param.constant 2 : i64 -> !transform.param<i64>
      transform.match.param.cmpi eq %rank, %c2 : !transform.param<i64>
      "transform.match.structured.dim"(%s) <{raw_dim_list = array<i64: 0>, reduction}> : (!transform.any_op) -> ()
      "transform.match.structured.dim"(%s) <{raw_dim_list = array<i64: 1>, parallel}> : (!transform.any_op) -> ()
      %c1 = transform.param.constant 1 : i64 -> !transform.param<i64>
      %ni = transform.match.structured.num_inits %s : (!transform.any_op) -> !transform.param<i64>
      transform.match.param.cmpi eq %ni, %c1 : !transform.param<i64>
      %w = transform.match.structured.dim %s[1] : (!transform.any_op) -> !transform.param<i64>
      %cw = transform.param.constant 1024 : i64 -> !transform.param<i64>
      transform.match.param.cmpi eq %w, %cw : !transform.param<i64>
      %r = transform.match.structured.dim %s[0] : (!transform.any_op) -> !transform.param<i64>
      %cr = transform.param.constant 1 : i64 -> !transform.param<i64>
      transform.match.param.cmpi gt %r, %cr : !transform.param<i64>
      transform.match.structured.yield
    }
    transform.yield %op : !transform.any_op
  }
  transform.named_sequence @tile_r2_reduce_1024(%op: !transform.any_op {transform.consumed}) {
    %t, %l = transform.structured.tile_using_for %op tile_sizes [1, 0] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    %x = transform.get_operand %t[except(-1)] : (!transform.any_op) -> !transform.any_value
    transform.structured.promote_tensor to 2 %x : !transform.any_value
    transform.yield
  }
  transform.named_sequence @match_r1_small(%op: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %op ["linalg.generic"] : !transform.any_op
    transform.match.structured failures(propagate) %op : !transform.any_op {
    ^bb0(%s: !transform.any_op):
      %rank = transform.match.structured.rank %s : (!transform.any_op) -> !transform.param<i64>
      %c1 = transform.param.constant 1 : i64 -> !transform.param<i64>
      transform.match.param.cmpi eq %rank, %c1 : !transform.param<i64>
      %d = transform.match.structured.dim %s[0] : (!transform.any_op) -> !transform.param<i64>
      %cb = transform.param.constant 1024 : i64 -> !transform.param<i64>
      transform.match.param.cmpi lt %d, %cb : !transform.param<i64>
      transform.match.structured.yield
    }
    transform.yield %op : !transform.any_op
  }
  transform.named_sequence @promote_r1_small(%op: !transform.any_op {transform.readonly}) {
    %x = transform.get_operand %op[except(-1)] : (!transform.any_op) -> !transform.any_value
    transform.structured.promote_tensor to 2 %x : !transform.any_value
    transform.yield
  }
  // Marks this schedule for the read-in-place rewrite that zero_config's
  // fixups run before it: a load is read from its source a block at a time.
  transform.named_sequence @sl_forward_read_views() {
    transform.yield
  }
  // Stage 1. zero_config's fixups run it first and then compute stored
  // results in their destinations; linalg fusion in the main sequence would
  // undo that if it ran before.
  transform.named_sequence @sl_stage1(%arg1: !transform.any_op {transform.consumed}) {
    %f0 = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %f0 {
      transform.apply_patterns.linalg.tiling_canonicalization
      transform.apply_patterns.canonicalization
    } : !transform.any_op
    transform.apply_cse to %f0 : !transform.any_op
    // the reductions as generics, the elementwise ops fused into them and
    // into the output (recomputed: no row-sized temporaries)
    %rd = transform.structured.match ops{["linalg.reduce"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %rdg = transform.structured.generalize %rd : (!transform.any_op) -> !transform.any_op
    %f1 = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    // first the chains of one use (no copies: a deep DAG, as exp_core's,
    // would be copied per use), then each remaining intermediate into its
    // consumers -- one copy each, no row-sized temporaries
    %f2a = transform.air.fuse_elementwise_linalg %f1 no_recompute : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %f2a { transform.apply_patterns.canonicalization } : !transform.any_op
    %f1b = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %f2 = transform.air.fuse_elementwise_linalg %f1b : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %f2 { transform.apply_patterns.canonicalization } : !transform.any_op
    transform.yield
  }
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.consumed},
      %cores_x: !transform.param<i64>, %cores_y: !transform.param<i64>) {
    // each op a loop over blocks of the row (matmul's K loop): a reduction
    // into 1024 partials, merged after the loop; each block copied into L1
    // each reduction and each output a loop over blocks of the row
    %gens = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %gt = transform.foreach_match in %gens @match_row_reduce -> @tile_row_reduction, @match_row_parallel -> @tile_row_parallel, @match_r2_acc_reduce -> @keep_r2_acc_reduce, @match_r2_reduce_16 -> @tile_r2_reduce_16, @match_r2_parallel_16 -> @tile_r2_parallel_16, @match_r2_reduce_32 -> @tile_r2_reduce_32, @match_r2_parallel_32 -> @tile_r2_parallel_32, @match_r2_reduce_64 -> @tile_r2_reduce_64, @match_r2_parallel_64 -> @tile_r2_parallel_64, @match_r2_reduce_128 -> @tile_r2_reduce_128, @match_r2_parallel_128 -> @tile_r2_parallel_128, @match_r2_reduce_256 -> @tile_r2_reduce_256, @match_r2_parallel_256 -> @tile_r2_parallel_256, @match_r2_reduce_512 -> @tile_r2_reduce_512, @match_r2_parallel_512 -> @tile_r2_parallel_512, @match_r2_reduce_1024 -> @tile_r2_reduce_1024, @match_r2_parallel_1024 -> @tile_r2_parallel_1024, @match_r1_small -> @promote_r1_small: (!transform.any_op) -> !transform.any_op
    // an output block's destination is not read, so not copied in (linalg's
    // RemoveOutsDependency, run by the fusion; a block read and written back
    // looks to AIR like an accumulation, hoisted out of the loop)
    %fo = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %fo2 = transform.air.fuse_elementwise_linalg %fo no_recompute : (!transform.any_op) -> !transform.any_op
    // fills in L1: a fill stored as a result
    // would otherwise fill its DDR destination from the core
    %fl = transform.structured.match ops{["linalg.fill"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %flb, %fln = transform.structured.bufferize_to_allocation %fl <{memory_space = 2 : i32, bufferize_destination_only, emit_dealloc}> : !transform.any_op
    %ob = transform.structured.match ops{["linalg.generic"]} attributes{sl_out_block} in %arg1 : (!transform.any_op) -> !transform.any_op
    %b3, %n3 = transform.structured.bufferize_to_allocation %ob <{memory_space = 2 : i32, bufferize_destination_only, emit_dealloc}> : !transform.any_op
    %ft = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %ft {
      transform.apply_patterns.linalg.tiling_canonicalization
      transform.apply_patterns.scf.for_loop_canonicalization
      transform.apply_patterns.canonicalization
    } : !transform.any_op
    transform.apply_cse to %ft : !transform.any_op
    %rd2 = transform.structured.match ops{["linalg.reduce"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %rd2g = transform.structured.generalize %rd2 : (!transform.any_op) -> !transform.any_op
    // the output's blocks written into its destination (DDR), not into a
    // row-sized buffer copied out at the end
    %fe = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.bufferization.eliminate_empty_tensors %fe : !transform.any_op
    %te = transform.structured.match ops{["tensor.empty"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %te1 = transform.cast %te : !transform.any_op to !transform.op<"tensor.empty">
    %te2 = transform.bufferization.empty_tensor_to_alloc_tensor %te1 : (!transform.op<"tensor.empty">) -> !transform.op<"bufferization.alloc_tensor">
    %fbz = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %fbz1 = transform.bufferization.one_shot_bufferize %fbz <{allow_return_allocs_from_loops = true}> : (!transform.any_op) -> !transform.any_op
    // post_bufferize_cleanup, less eliminate_cascade_memcpy: a buffer each
    // value stored, none written again while its DMA may still read it
    %fb = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %fb {
      transform.apply_patterns.linalg.tiling_canonicalization
      transform.apply_patterns.scf.for_loop_canonicalization
      transform.apply_patterns.canonicalization
    } : !transform.any_op
    transform.apply_cse to %fb : !transform.any_op
    %lc = transform.structured.match ops{["linalg.copy"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %mc = transform.structured.linalg_copy_to_memref %lc : (!transform.any_op) -> !transform.any_op
    // (no remove_uninitialized_copy: it turns a fill copied to a DDR result into
    // a fill of the DDR destination by the core; output blocks are not read in)
    // (a one-trip parallel canonicalizes away: made only now, and taken to
    // a herd at once)
    // the blocks' buffers at the herd's entry: air.reuse_herd_allocs then
    // merges those never live together (a row's passes over one input), not
    // those used in the same loop step
    %fsa = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.air.hoist_static_alloc %fsa : (!transform.any_op) -> ()
    %f3 = transform.apply_registered_pass "air-wrap-func-with-parallel"
        with options = { "loop-bounds" = "1,1" } to %arg1
        : (!transform.any_op) -> !transform.any_op
    %p = transform.structured.match ops{["scf.parallel"]} in %f3 : (!transform.any_op) -> !transform.any_op
    %h = transform.air.par_to_herd %p : (!transform.any_op) -> !transform.any_op
    %h1 = transform.air.override_memref_memory_space %h <{memory_space = 2 : i32}> : (!transform.any_op) -> !transform.any_op
    // copies between two of the core's buffers stay with the core, as
    // vectors
    %mcp = transform.structured.match ops{["memref.copy"]} in %h1 : (!transform.any_op) -> !transform.any_op
    %lcp = transform.air.convert_memref_copy_to_linalg_copy %mcp : (!transform.any_op) -> !transform.any_op
    %cp = transform.structured.match ops{["memref.copy", "linalg.copy"]} in %h1 : (!transform.any_op) -> !transform.any_op
    transform.foreach %cp : !transform.any_op {
    ^bb0(%c: !transform.any_op):
      %dm = transform.air.copy_to_dma %c : (!transform.any_op) -> !transform.any_op
    }
    %h1q = transform.foreach_match in %h1 @match_rank2 -> @tile_rows, @match_reduce1 -> @tile_16, @match_rank1 -> @tile_32 : (!transform.any_op) -> !transform.any_op
    %h1r = transform.structured.match ops{["air.herd"]} in %f3 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %h1r {
      transform.apply_patterns.linalg.tiling_canonicalization
      transform.apply_patterns.scf.for_loop_canonicalization
      transform.apply_patterns.canonicalization
    } : !transform.any_op
    %vg = transform.structured.match ops{["linalg.generic", "linalg.fill", "linalg.copy"]} in %h1r : (!transform.any_op) -> !transform.any_op
    transform.foreach %vg : !transform.any_op {
    ^bb0(%v: !transform.any_op):
      transform.include @vectorize_one failures(suppress) (%v) : (!transform.any_op) -> ()
    }
    %hc = transform.structured.match ops{["air.herd"]} in %f3 : (!transform.any_op) -> !transform.any_op
    transform.include @post_vectorize_reduce_cleanup failures(propagate) (%hc) : (!transform.any_op) -> ()
    // a reduction to a scalar as a vector.reduction
    %hm = transform.structured.match ops{["air.herd"]} in %f3 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %hm {
      transform.apply_patterns.vector.multi_reduction_flattening lowering_strategy = "innerreduction"
      transform.apply_patterns.vector.multi_reduction_unrolling lowering_strategy = "innerreduction"
    } : !transform.any_op
    %hx = transform.structured.match ops{["air.herd"]} in %f3 : (!transform.any_op) -> !transform.any_op
    %hx1 = transform.foreach_match in %hx @match_transcendental -> @action_cast_to_bf16, @match_cmpf -> @action_cast_cmpf_to_bf16 : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}
