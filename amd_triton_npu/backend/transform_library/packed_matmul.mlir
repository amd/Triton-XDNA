// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
// A core's matmul in 8x8x8 blocks, for schedules that compute each matmul
// on packed operands: A as [M/8][K/8][8][8], B as [N/8][K/8][8][8], the
// accumulator as [N/8][M/8][8][8]. Each sequence names what it makes, for
// the steps after it to match: the packed matmul "packed_matmul", the packs
// "a_pack", "b_pack" and "acc_pack".

// A matmul whose B is a transpose (a kernel's tl.dot(a, tl.trans(b))).
transform.named_sequence @match_mm_trans_rhs(
    %op: !transform.any_op {transform.readonly}) -> !transform.any_op {
  transform.match.operation_name %op ["linalg.matmul"] : !transform.any_op
  %p = transform.get_producer_of_operand %op[1] : (!transform.any_op) -> !transform.any_op
  transform.match.operation_name %p ["linalg.transpose"] : !transform.any_op
  transform.yield %op : !transform.any_op
}

// Such a matmul reading B as [N, K]: the transpose this adds cancels the
// kernel's. Named "rhs_nk" for @pack_matmul_nk.
transform.named_sequence @read_rhs_transposed(
    %op: !transform.any_op {transform.consumed}) {
  %t = transform.structured.transpose_matmul %op <rhs> : (!transform.any_op) -> !transform.any_op
  transform.annotate %t "rhs_nk" : !transform.any_op
  transform.yield
}

// A linalg.matmul [M, K] x [K, N] in 8x8x8 blocks.
transform.named_sequence @pack_matmul(
    %mm: !transform.any_op {transform.consumed}) {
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

// As @pack_matmul for a matmul that reads B as [N, K] (@read_rhs_transposed):
// B's pack is [N/8][K/8][8 n][8 k], left as it is. Yields the packed matmul.
transform.named_sequence @pack_matmul_nk(
    %mm: !transform.any_op {transform.consumed}) -> !transform.any_op {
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
  transform.yield %packed_c : !transform.any_op
}
