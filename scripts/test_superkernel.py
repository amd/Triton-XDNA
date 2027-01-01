#!/usr/bin/env python3
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Superkernels: one @triton.jit function that runs kernels side by side on
the NPU, wave after wave (`tl.extra.air`).

Each case checks the AIR module its superkernel lowers to, then launches it
on the NPU and compares with numpy:

  chain      one herd writes an L2 buffer that the other reads, and a
             DDR buffer is updated in place every wave
  phases     a herd calls one kernel twice per wave, writing two L2
             buffers: a loop over phases
  table      an int per wave from `air.table`, and an int argument set by
             the host
  multicore  a herd on two cores, its schedule given the core count
  steps      a wave of four herds: the cores of one name run two phases,
             another herd's call between them
  stream     a core puts blocks into a channel that another core gets
  spmd       a kernel run as one program a core, air.herd_id its core
  bcast      one core's blocks broadcast to the two cores of another
  merge      two cores put into a FIFO each, one core gets both
  grid       a rank-3 channel between two 2x2 herds
  gather     segment code gathers two cores' halves in an L2 buffer and
             sends it three times to a third core
  feed       the host puts DDR blocks into a channel a core gets, and gets
             the core's results back into DDR
  neighbours two neighbouring cores share an L1 buffer of the segment,
             handed over with a pair of counting tokens
  reversed   two cores put into each other's FIFO (index 1 - herd_id)
  wave_alloc an L2 buffer allocated in the wave loop, written by one herd
             and read by another
  segment_fill segment code fills an L2 buffer from DDR that a herd reads
  late_offset a get into DDR at an offset computed before the wave loop
             from an int argument
  core_put   a core puts slices of two DDR buffers into a channel at
             offsets it reads from its own L1 buffer, in a loop: the
             transfers the core starts itself, armed by the host before
             its own transfers
  q4gemv     a core gets q4 weight blocks into a buffer of its own and
             reads them in parts: 32 rows of a GEMV, in vectors
  call       a core calls a noinline function (one copy, in a loop) on its
             buffers: its buffers' writes before the call and the call's
             writes seen after it
  proj16     a GEMV on 16 cores: x broadcast through a memtile, weight
             streams through the cores' memtiles, rows gathered back
             through them as packets whose header picks one of three
             consumers
  extern     two segment instances (air.segment, air.segment_id), a core
             each with an L1 buffer of its own (per_core), calling a
             function of an object a generator compiles (air.extern) on
             each half of it, at the instance's own values
  front end  (IR only) a core's buffers allocated in a loop, a
             two-dimensional buffer, helpers inlined into a core, jit
             function names, the generated objects' cache, and the errors
             of air.segment / segment_id / alloc / extern / call misuse

Also checks the errors reading a superkernel reports. Needs an npu2 device
for the runs; with no NPU only the IR checks run.
"""

from __future__ import annotations

import os
import re
import sys
import tempfile

try:
    import numpy as np
    import torch
    import triton
    import triton.language as tl
    from triton.language.extra import air
except ImportError as e:
    print(f"SKIP: {e}")
    sys.exit(77)

D, DP = 1536, 2048  # vector length, and the power of two it is padded to
# A vector the two cores of the multicore case split evenly: an L2 buffer only
# holds a masked vector's valid elements.
D2 = 2048
WAVES = 4
ROWS = (3, 0, 2, 1)

# The vector-add schedule, on as many cores as the herd is given.
ELEMENTWISE = """
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(
      %arg1: !transform.any_op {transform.readonly},
      %cores: !transform.param<i64>) {
    %op = transform.structured.match ops{["linalg.generic"]} in %arg1
        : (!transform.any_op) -> !transform.any_op
    %flat = transform.structured.flatten_elementwise %op
        : (!transform.any_op) -> !transform.any_op
    %res, %new = transform.structured.bufferize_to_allocation %flat
        <{memory_space = 1, bufferize_destination_only, emit_dealloc}>
        : !transform.any_op
    %op1 = transform.structured.match ops{["linalg.generic"]} in %arg1
        : (!transform.any_op) -> !transform.any_op
    %tiled, %forall = transform.structured.tile_using_forall %op1
        num_threads [%cores] (mapping = [#gpu.thread<x>])
        : (!transform.any_op, !transform.param<i64>)
        -> (!transform.any_op, !transform.any_op)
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
    transform.include @vectorize_generics_at_32 failures(propagate)
        (%arg1) : (!transform.any_op) -> ()
    %vh = transform.include @air_herd_mapping_and_vectorize
        failures(propagate) (%arg1) : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}
"""

# A kernel whole on each of its cores, for kernels that move their own data
# (channels, program ids): every copy a DMA of the core. Loops may carry
# buffers.
DIRECT = """
// A kernel whole on one core: its body in a 1x1 herd, every buffer it
// allocates in the core's L1, every copy a DMA of the core.
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.consumed},
      %cores_x: !transform.param<i64>, %cores_y: !transform.param<i64>) {
    // A masked load's fill and box copy as tensor ops: the box gets a buffer
    // of its own, so no DMA writes a buffer the core also fills.
    %fr = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %fr1 = transform.air.raise_load_buffer_to_tensor %fr : (!transform.any_op) -> !transform.any_op
    %f0 = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %f0 {
      transform.apply_patterns.linalg.tiling_canonicalization
      transform.apply_patterns.canonicalization
    } : !transform.any_op
    transform.apply_cse to %f0 : !transform.any_op
    %f1 = transform.air.fuse_elementwise_linalg %f0 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %f1 { transform.apply_patterns.canonicalization } : !transform.any_op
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
    %fb2 = transform.air.remove_uninitialized_copy %fb : (!transform.any_op) -> !transform.any_op
    // (a one-trip parallel canonicalizes away: made only now, and taken to
    // a herd at once)
    %f3 = transform.apply_registered_pass "air-wrap-func-with-parallel"
        with options = { "loop-bounds" = "1,1" } to %arg1
        : (!transform.any_op) -> !transform.any_op
    %p = transform.structured.match ops{["scf.parallel"]} in %f3 : (!transform.any_op) -> !transform.any_op
    %h = transform.air.par_to_herd %p : (!transform.any_op) -> !transform.any_op
    %h1 = transform.air.override_memref_memory_space %h <{memory_space = 2 : i32}> : (!transform.any_op) -> !transform.any_op
    %cp = transform.structured.match ops{["memref.copy", "linalg.copy"]} in %h1 : (!transform.any_op) -> !transform.any_op
    transform.foreach %cp : !transform.any_op {
    ^bb0(%c: !transform.any_op):
      %dm = transform.air.copy_to_dma %c : (!transform.any_op) -> !transform.any_op
    }
    transform.yield
  }
}
"""

# The same with the core's compute in vectors.
VECTOR = """

// DIRECT, with the core's compute in vectors: each 1-D op 32 elements at a
// time, each 2-D op a row at a time.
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
    %t, %l = transform.structured.tile_using_for %op tile_sizes [1, 0] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    transform.yield
  }
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.consumed},
      %cores_x: !transform.param<i64>, %cores_y: !transform.param<i64>) {
    // A masked load's fill and box copy as tensor ops: the box gets a buffer
    // of its own, so no DMA writes a buffer the core also fills.
    %fr = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %fr1 = transform.air.raise_load_buffer_to_tensor %fr : (!transform.any_op) -> !transform.any_op
    %f0 = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %f0 {
      transform.apply_patterns.linalg.tiling_canonicalization
      transform.apply_patterns.canonicalization
    } : !transform.any_op
    transform.apply_cse to %f0 : !transform.any_op
    %f1 = transform.air.fuse_elementwise_linalg %f0 no_recompute : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %f1 { transform.apply_patterns.canonicalization } : !transform.any_op
    // reductions as generics, the elementwise ops before them fused in
    %rd = transform.structured.match ops{["linalg.reduce"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %rdg = transform.structured.generalize %rd : (!transform.any_op) -> !transform.any_op
    %fz = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %fz1 = transform.air.fuse_elementwise_linalg %fz no_recompute : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %fz1 { transform.apply_patterns.canonicalization } : !transform.any_op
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
    %fb2 = transform.air.remove_uninitialized_copy %fb : (!transform.any_op) -> !transform.any_op
    // (a one-trip parallel canonicalizes away: made only now, and taken to
    // a herd at once)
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
    %h1q = transform.foreach_match in %h1 @match_rank2 -> @tile_rows, @match_rank1 -> @tile_32 : (!transform.any_op) -> !transform.any_op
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
    // The functions the core calls out of line (air.core_helper): core code
    // on its own buffers, scheduled as the herd's body but for DMAs; one
    // function at a time, matched again after each step (some consume it)
    %cf = transform.structured.match ops{["func.func"]} attributes {air.core_helper} in %f3 : (!transform.any_op) -> !transform.any_op
    transform.foreach %cf : !transform.any_op {
    ^bb0(%k0: !transform.any_op):
      %k0r = transform.air.override_memref_memory_space %k0 <{memory_space = 2 : i32}> : (!transform.any_op) -> !transform.any_op
    }
    %cfa = transform.structured.match ops{["func.func"]} attributes {air.core_helper} in %f3 : (!transform.any_op) -> !transform.any_op
    transform.foreach %cfa : !transform.any_op {
    ^bb0(%k1: !transform.any_op):
      %k1r = transform.air.convert_memref_copy_to_linalg_copy %k1 : (!transform.any_op) -> !transform.any_op
    }
    %cfb = transform.structured.match ops{["func.func"]} attributes {air.core_helper} in %f3 : (!transform.any_op) -> !transform.any_op
    %cfq = transform.foreach_match in %cfb @match_rank2 -> @tile_rows, @match_rank1 -> @tile_32 : (!transform.any_op) -> !transform.any_op
    %cfc = transform.structured.match ops{["func.func"]} attributes {air.core_helper} in %f3 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %cfc {
      transform.apply_patterns.linalg.tiling_canonicalization
      transform.apply_patterns.scf.for_loop_canonicalization
      transform.apply_patterns.canonicalization
    } : !transform.any_op
    transform.foreach %cfc : !transform.any_op {
    ^bb0(%k2: !transform.any_op):
      %cfv = transform.structured.match ops{["linalg.generic", "linalg.fill", "linalg.copy"]} in %k2 : (!transform.any_op) -> !transform.any_op
      transform.foreach %cfv : !transform.any_op {
      ^bb0(%v: !transform.any_op):
        transform.include @vectorize_one failures(suppress) (%v) : (!transform.any_op) -> ()
      }
    }
    %cfd = transform.structured.match ops{["func.func"]} attributes {air.core_helper} in %f3 : (!transform.any_op) -> !transform.any_op
    transform.foreach %cfd : !transform.any_op {
    ^bb0(%k3: !transform.any_op):
      transform.include @post_vectorize_reduce_cleanup failures(propagate) (%k3) : (!transform.any_op) -> ()
    }
    // the copies through buffers of the function's own forwarded in
    // registers: a function a herd calls allocates nothing
    %cfh = transform.structured.match ops{["func.func"]} attributes {air.core_helper} in %f3 : (!transform.any_op) -> !transform.any_op
    transform.foreach %cfh : !transform.any_op {
    ^bb0(%k4: !transform.any_op):
      %k4r = transform.air.eliminate_redundant_vector_transfers %k4 : (!transform.any_op) -> !transform.any_op
    }
    %cfk = transform.structured.match ops{["func.func"]} attributes {air.core_helper} in %f3 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %cfk { transform.apply_patterns.canonicalization } : !transform.any_op
    transform.yield
  }
}
"""

failures = 0


def check(ok, what):
    global failures
    print(f"  {'ok  ' if ok else 'FAIL'} {what}", flush=True)
    failures += not ok


@triton.jit
def scale(X, W, Y, row, D: tl.constexpr, DP: tl.constexpr):
    i = tl.arange(0, DP)
    m = i < D
    x = tl.load(X + i, mask=m)
    tl.store(Y + i, x * tl.load(W + row * D + i, mask=m), mask=m)


@triton.jit
def add(X, Y, Z, D: tl.constexpr, DP: tl.constexpr):
    i = tl.arange(0, DP)
    m = i < D
    tl.store(Z + i, tl.load(X + i, mask=m) + tl.load(Y + i, mask=m), mask=m)


@triton.jit
def sub(X, Y, Z, D: tl.constexpr, DP: tl.constexpr, SWAP: tl.constexpr):
    i = tl.arange(0, DP)
    m = i < D
    a, b = tl.load(X + i, mask=m), tl.load(Y + i, mask=m)
    tl.store(Z + i, b - a if SWAP else a - b, mask=m)


@triton.jit
def chain(X, W, NW: tl.constexpr, D: tl.constexpr, DP: tl.constexpr, S: tl.constexpr):
    h = air.alloc([D], tl.bfloat16, memory_space=air.L2)
    for wave in range(NW):
        air.herd(scale, (X, W, h, wave, D, DP), 1, S)
        air.herd(add, (X, h, X, D, DP), 1, S)


@triton.jit
def scale_twice(X, W, h0, h1, wave, D: tl.constexpr, DP: tl.constexpr):
    hs = (h0, h1)
    for p in tl.static_range(2):
        scale(X, W, hs[p], wave * 2 + p, D, DP)


@triton.jit
def phases(X, W, NW: tl.constexpr, D: tl.constexpr, DP: tl.constexpr, S: tl.constexpr):
    h0 = air.alloc([D], tl.bfloat16, memory_space=air.L2)
    h1 = air.alloc([D], tl.bfloat16, memory_space=air.L2)
    for wave in range(NW):
        air.herd(scale_twice, (X, W, h0, h1, wave, D, DP), 1, S)
        air.herd(add, (h0, h1, X, D, DP), 1, S)


@triton.jit(do_not_specialize=["k"])
def table(
    X,
    W,
    k,
    NW: tl.constexpr,
    D: tl.constexpr,
    DP: tl.constexpr,
    S: tl.constexpr,
    ROWS: tl.constexpr,
):
    h = air.alloc([D], tl.bfloat16, memory_space=air.L2)
    for wave in range(NW):
        air.herd(scale, (X, W, h, air.table(ROWS, wave), D, DP), 1, S)
        air.herd(scale, (h, W, X, k, D, DP), 1, S)


@triton.jit
def multicore(
    X, W, NW: tl.constexpr, D: tl.constexpr, DP: tl.constexpr, S: tl.constexpr
):
    h = air.alloc([D], tl.bfloat16, memory_space=air.L2)
    for wave in range(NW):
        air.herd(scale, (X, W, h, wave, D, DP), 1, S)
        air.herd(add, (X, h, X, D, DP), 2, S)


@triton.jit
def steps(X, W, NW: tl.constexpr, D: tl.constexpr, DP: tl.constexpr, S: tl.constexpr):
    h0 = air.alloc([D], tl.bfloat16, memory_space=air.L2)
    h1 = air.alloc([D], tl.bfloat16, memory_space=air.L2)
    g = air.alloc([D], tl.bfloat16, memory_space=air.L2)
    for wave in range(NW):
        air.herd(scale, (X, W, h0, wave * 2, D, DP), 1, S, name="s")
        air.herd(add, (h0, X, g, D, DP), 1, S, name="b")
        air.herd(scale, (X, W, h1, wave * 2 + 1, D, DP), 1, S, name="s")
        air.herd(add, (g, h1, X, D, DP), 1, S, name="a")


@triton.jit
def scale_at(X, W, Y, row, at, D: tl.constexpr, DP: tl.constexpr):
    i = tl.arange(0, DP)
    m = i < D
    x = tl.load(X + i, mask=m)
    tl.store(Y + at + i, x * tl.load(W + row * D + i, mask=m), mask=m)


@triton.jit
def add_halves(H, Z, D: tl.constexpr, DP: tl.constexpr):
    i = tl.arange(0, DP)
    m = i < D
    tl.store(Z + i, tl.load(H + i, mask=m) + tl.load(H + D + i, mask=m), mask=m)


@triton.jit
def scale_halves(X, W, H, wave, D: tl.constexpr, DP: tl.constexpr):
    for p in tl.static_range(2):
        scale_at(X, W, H, wave * 2 + p, p * D, D, DP)


@triton.jit
def two_halves(
    X, W, NW: tl.constexpr, D: tl.constexpr, DP: tl.constexpr, S: tl.constexpr
):
    # The two phases of one herd write the two halves of one on-chip tensor:
    # where they land moves with the phase loop.
    h = air.alloc([2 * D], tl.bfloat16, memory_space=air.L2)
    for wave in range(NW):
        air.herd(scale_halves, (X, W, h, wave, D, DP), 1, S)
        air.herd(add_halves, (h, X, D, DP), 1, S)


@triton.jit
def src(X, D: tl.constexpr, T: tl.constexpr):
    for t in range(D // T):
        air.ChannelPut("toSink", tl.load(X + t * T + tl.arange(0, T)) * 2)


@triton.jit
def sink(Y, D: tl.constexpr, T: tl.constexpr):
    for t in range(D // T):
        y = air.ChannelGet("toSink", [T], tl.bfloat16)
        tl.store(Y + t * T + tl.arange(0, T), y + 1)


@triton.jit
def stream(X, Y, NW: tl.constexpr, D: tl.constexpr, T: tl.constexpr, S: tl.constexpr):
    air.Channel("toSink")
    for wave in range(NW):
        air.herd(src, (X, D, T), 1, S)
        air.herd(sink, (Y, D, T), 1, S)


@triton.jit
def twice(X, Y, D: tl.constexpr):
    p = air.herd_id(0)
    x = tl.load(X + p * D + tl.arange(0, D))
    tl.store(Y + p * D + tl.arange(0, D), x * 2)


@triton.jit
def spmd(X, Y, NW: tl.constexpr, D: tl.constexpr, T: tl.constexpr, S: tl.constexpr):
    for wave in range(NW):
        air.herd(twice, (X, Y, D), 2, S)


@triton.jit
def bc_sink(Y, D: tl.constexpr, T: tl.constexpr):
    p = air.herd_id(0)
    for t in range(D // T):
        y = air.ChannelGet("toSink", [T], tl.bfloat16, indices=[p, 0])
        tl.store(Y + p * D + t * T + tl.arange(0, T), y + p.to(tl.bfloat16))


@triton.jit
def bc_src(X, D: tl.constexpr, T: tl.constexpr):
    for t in range(D // T):
        air.ChannelPut(
            "toSink", tl.load(X + t * T + tl.arange(0, T)) * 2, indices=[0, 0]
        )


@triton.jit
def bcast(X, Y, NW: tl.constexpr, D: tl.constexpr, T: tl.constexpr, S: tl.constexpr):
    air.Channel("toSink", size=[1, 1], broadcast_shape=[2, 1])
    for wave in range(NW):
        air.herd(bc_src, (X, D, T), 1, S)
        air.herd(bc_sink, (Y, D, T), 2, S)


@triton.jit
def m_src(X, D: tl.constexpr, T: tl.constexpr):
    p = air.herd_id(0)
    for t in range(D // T):
        x = tl.load(X + p * D + t * T + tl.arange(0, T))
        air.ChannelPut("parts", x * 2, indices=[p])


@triton.jit
def m_sink(Y, D: tl.constexpr, T: tl.constexpr):
    for t in range(D // T):
        a = air.ChannelGet("parts", [T], tl.bfloat16, indices=[0])
        b = air.ChannelGet("parts", [T], tl.bfloat16, indices=[1])
        tl.store(Y + t * T + tl.arange(0, T), a + b)


@triton.jit
def merge(X, Y, NW: tl.constexpr, D: tl.constexpr, T: tl.constexpr, S: tl.constexpr):
    air.Channel("parts", size=[2])
    for wave in range(NW):
        air.herd(m_src, (X, D, T), 2, S)
        air.herd(m_sink, (Y, D, T), 1, S)


@triton.jit
def m_src_rev(X, D: tl.constexpr, T: tl.constexpr):
    p = air.herd_id(0)
    for t in range(D // T):
        x = tl.load(X + p * D + t * T + tl.arange(0, T))
        air.ChannelPut("parts", x * 2, indices=[1 - p])


@triton.jit
def m_sink_sub(Y, D: tl.constexpr, T: tl.constexpr):
    for t in range(D // T):
        a = air.ChannelGet("parts", [T], tl.bfloat16, indices=[0])
        b = air.ChannelGet("parts", [T], tl.bfloat16, indices=[1])
        tl.store(Y + t * T + tl.arange(0, T), a - b)


@triton.jit
def reversed_(
    X, Y, NW: tl.constexpr, D: tl.constexpr, T: tl.constexpr, S: tl.constexpr
):
    air.Channel("parts", size=[2])
    for wave in range(NW):
        air.herd(m_src_rev, (X, D, T), 2, S)
        air.herd(m_sink_sub, (Y, D, T), 1, S)


@triton.jit
def g_src(X, D: tl.constexpr, T: tl.constexpr):
    i = air.herd_id(0)
    j = air.herd_id(1)
    for t in range(D // T):
        x = tl.load(X + (i * 2 + j) * D + t * T + tl.arange(0, T))
        air.ChannelPut("cells", x * 2, indices=[0, i, j])


@triton.jit
def g_sink(Y, D: tl.constexpr, T: tl.constexpr):
    i = air.herd_id(0)
    j = air.herd_id(1)
    for t in range(D // T):
        y = air.ChannelGet("cells", [T], tl.bfloat16, indices=[0, i, j])
        tl.store(Y + (i * 2 + j) * D + t * T + tl.arange(0, T), y + 1)


@triton.jit
def grid(X, Y, NW: tl.constexpr, D: tl.constexpr, T: tl.constexpr, S: tl.constexpr):
    air.Channel("cells", size=[1, 2, 2])
    for wave in range(NW):
        air.herd(g_src, (X, D, T), (2, 2), S)
        air.herd(g_sink, (Y, D, T), (2, 2), S)


@triton.jit
def half(X, D: tl.constexpr, T: tl.constexpr):
    p = air.herd_id(0)
    air.ChannelPut("halves", tl.load(X + p * T + tl.arange(0, T)) * 2, indices=[p])


@triton.jit
def use3(Y, D: tl.constexpr, T: tl.constexpr):
    acc = air.ChannelGet("whole", [2 * T], tl.bfloat16)
    acc += air.ChannelGet("whole", [2 * T], tl.bfloat16)
    acc += air.ChannelGet("whole", [2 * T], tl.bfloat16)
    tl.store(Y + tl.arange(0, 2 * T), acc)


@triton.jit
def gather(X, Y, NW: tl.constexpr, D: tl.constexpr, T: tl.constexpr, S: tl.constexpr):
    air.Channel("halves", size=[2])
    air.Channel("whole")
    for wave in range(NW):
        air.herd(half, (X, D, T), 2, S, name="half")
        buf = air.alloc([2 * T], tl.bfloat16, memory_space=air.L2, memtile_col=3)
        for h in tl.static_range(2):
            air.ChannelGet("halves", buf, indices=[h], offsets=[h * T], sizes=[T])
        for r in range(3):
            air.ChannelPut("whole", buf, offsets=[0], sizes=[2 * T])
        air.herd(use3, (Y, D, T), 1, S, name="use")


@triton.jit
def gather_dynamic(
    X, Y, NW: tl.constexpr, D: tl.constexpr, T: tl.constexpr, S: tl.constexpr
):
    air.Channel("halves", size=[2])
    air.Channel("whole")
    for wave in range(NW):
        air.herd(half, (X, D, T), 2, S, name="half")
        buf = air.alloc([2 * T], tl.bfloat16, memory_space=air.L2)
        for h in range(2):
            air.ChannelGet("halves", buf, indices=[h], offsets=[h * T], sizes=[T])
        air.herd(use3, (Y, D, T), 1, S, name="use")


@triton.jit
def dbl(D: tl.constexpr, T: tl.constexpr):
    for t in range(D // T):
        x = air.ChannelGet("inp", [T], tl.bfloat16)
        air.ChannelPut("out", x * 2)


@triton.jit
def feed(X, Y, NW: tl.constexpr, D: tl.constexpr, T: tl.constexpr, S: tl.constexpr):
    air.Channel("inp")
    air.Channel("out")
    for wave in range(NW):
        for t in range(D // T):
            air.ChannelPut("inp", X, offsets=[t * T], sizes=[T])
        air.herd(dbl, (D, T), 1, S, name="dbl")
        for t in range(D // T):
            air.ChannelGet("out", Y, offsets=[t * T], sizes=[T])


@triton.jit
def wr(X, Sh, D: tl.constexpr):
    tl.store(Sh + tl.arange(0, D), tl.load(X + tl.arange(0, D)) * 2)


@triton.jit
def rd(Sh, Y, D: tl.constexpr):
    tl.store(Y + tl.arange(0, D), tl.load(Sh + tl.arange(0, D)) + 1)


@triton.jit
def wave_alloc(
    X, Y, NW: tl.constexpr, D: tl.constexpr, T: tl.constexpr, S: tl.constexpr
):
    for wave in range(NW):
        h = air.alloc([D], tl.bfloat16, memory_space=air.L2)
        air.herd(wr, (X, h, D), 1, S, name="wr")
        air.herd(rd, (h, Y, D), 1, S, name="rd")


@triton.jit
def segment_fill(
    X, Y, NW: tl.constexpr, D: tl.constexpr, T: tl.constexpr, S: tl.constexpr
):
    air.Channel("inp")
    h = air.alloc([D], tl.bfloat16, memory_space=air.L2)
    for wave in range(NW):
        air.ChannelPut("inp", X, offsets=[0], sizes=[D])
        air.ChannelGet("inp", h, offsets=[0], sizes=[D])
        air.herd(rd, (h, Y, D), 1, S, name="rd")


@triton.jit(do_not_specialize=["k"])
def late_offset(
    X, Y, k, NW: tl.constexpr, D: tl.constexpr, T: tl.constexpr, S: tl.constexpr
):
    air.Channel("inp")
    air.Channel("out")
    base = k * T
    for wave in range(NW):
        for t in range(D // T):
            air.ChannelPut("inp", X, offsets=[t * T], sizes=[T])
        air.herd(dbl, (D, T), 1, S, name="dbl")
        for t in range(D // T):
            air.ChannelGet("out", Y, offsets=[base + t * T], sizes=[T])


@triton.jit
def wr_l1(X, Sh, D: tl.constexpr):
    # the neighbour's L1 buffer, once it has read the last value
    air.TokenAcquire("sh_empty")
    tl.store(Sh + tl.arange(0, D), tl.load(X + tl.arange(0, D)) * 2)
    air.TokenRelease("sh_full")


@triton.jit
def rd_l1(Sh, Y, D: tl.constexpr):
    air.TokenAcquire("sh_full")
    v = tl.load(Sh + tl.arange(0, D))
    air.TokenRelease("sh_empty")
    tl.store(Y + tl.arange(0, D), v + 1)


@triton.jit
def neighbours(
    X, Y, NW: tl.constexpr, D: tl.constexpr, T: tl.constexpr, S: tl.constexpr
):
    # One L1 buffer two neighbouring herds share, handed over with a pair of
    # counting tokens: wr takes "empty" and gives "full", rd the reverse.
    sh = air.alloc([D], tl.bfloat16, memory_space=air.L1)
    air.CountingToken("sh_empty", sh, init=1)
    air.CountingToken("sh_full", sh)
    for wave in range(NW):
        air.herd(wr_l1, (X, sh, D), 1, S, name="wr", at=(2, 2))
        air.herd(rd_l1, (sh, Y, D), 1, S, name="rd", at=(3, 2))


@triton.jit
def snd(Sh, D: tl.constexpr):
    air.TokenAcquire("sh_full")
    air.ChannelPut("out", Sh, offsets=[0], sizes=[D])
    air.TokenRelease("sh_empty")


@triton.jit
def send_shared(
    X, Y, NW: tl.constexpr, D: tl.constexpr, T: tl.constexpr, S: tl.constexpr
):
    # A herd sends its neighbour's L1 buffer through a channel: its kernel
    # copies the buffer, read in place, into one of its own and sends that.
    air.Channel("out")
    sh = air.alloc([D], tl.bfloat16, memory_space=air.L1)
    air.CountingToken("sh_empty", sh, init=1)
    air.CountingToken("sh_full", sh)
    for wave in range(NW):
        air.herd(wr_l1, (X, sh, D), 1, S, name="wr", at=(2, 2))
        air.herd(snd, (sh, D), 1, S, name="snd", at=(3, 2))
        air.ChannelGet("out", Y, offsets=[0], sizes=[D])


@triton.jit
def q4_group(xq, w, acc, t, sx, g):
    """Group g (32 columns) of a q4 block at w (2560 int16: scales [8][32]
    and mins [8][32] as bf16, then per group 8 words a row, word j of a row
    holding its columns 4 j .. 4 j + 3 at bits 0, 4, 8 and 12) times x, added
    to the 32 rows' sums at acc. xq [4][256] holds x times 2^(-4 s) for s =
    0 .. 3, then 32 elements in which a value of x is repeated; sx each
    group's sum of x; t is a buffer for the group's sums."""
    r = tl.arange(0, 32)
    xv = xq + 1024
    tl.store(t + r, tl.zeros([32], tl.float32))
    for j in range(8):
        v = tl.load(w + 512 + g * 256 + j * 32 + r)
        tj = tl.load(t + r)
        for s in tl.static_range(4):
            # Column 4 j + s times 2^(4 s), exactly, as bf16. The top nibble
            # is masked with bit 15 flipped, so that the masked word keeps
            # its sign as an int16, and the flip added back.
            if s == 3:
                q = ((v ^ -32768) & -4096).to(tl.bfloat16) + 32768.0
            else:
                q = (v & (15 << (4 * s))).to(tl.bfloat16)
            xs = tl.load(xq + s * 256 + g * 32 + j * 4 + s)
            tl.store(xv + r, tl.full([32], xs, tl.bfloat16))
            tj += q.to(tl.float32) * tl.load(xv + r).to(tl.float32)
        tl.store(t + r, tj)
    part = tl.load(t + r).to(tl.bfloat16).to(tl.float32)
    tl.store(xv + r, tl.full([32], tl.load(sx + g).to(tl.bfloat16), tl.bfloat16))
    red = tl.load(xv + r).to(tl.float32)
    scale = tl.load(w + g * 32 + r).to(tl.bfloat16, bitcast=True).to(tl.float32)
    mn = tl.load(w + 256 + g * 32 + r).to(tl.bfloat16, bitcast=True).to(tl.float32)
    tl.store(acc + r, tl.load(acc + r) + part * scale + mn * red)


@triton.jit
def q4_block(xb, w, acc, xq, t, sx):
    """A q4 block at w times the 256 x at xb, added to acc."""
    k = tl.arange(0, 256)
    xs = tl.reshape(tl.load(xb + k), [8, 32]).to(tl.float32)
    tl.store(sx + tl.arange(0, 8), tl.sum(xs, axis=1))
    for s in tl.static_range(4):
        xs4 = tl.load(xb + k).to(tl.float32) * (1.0 / (1 << (4 * s)))
        tl.store(xq + s * 256 + k, xs4.to(tl.bfloat16))
    for g in range(8):
        q4_group(xq, w, acc, t, sx, g)


@triton.jit
def gemv_core(NB: tl.constexpr):
    w = air.alloc([2560], tl.int16, memory_space=air.L1)
    xb = air.alloc([256], tl.bfloat16, memory_space=air.L1)
    acc = air.alloc([32], tl.float32, memory_space=air.L1)
    xq = air.alloc([1056], tl.bfloat16, memory_space=air.L1)
    t = air.alloc([32], tl.float32, memory_space=air.L1)
    sx = air.alloc([8], tl.float32, memory_space=air.L1)
    r = tl.arange(0, 32)
    tl.store(acc + r, tl.zeros([32], tl.float32))
    for j in range(NB):
        air.ChannelGet("inX", xb, sizes=[256])
        air.ChannelGet("inW", w, sizes=[2560])
        q4_block(xb, w, acc, xq, t, sx)
    air.ChannelPut("outY", tl.load(acc + r).to(tl.bfloat16))


@triton.jit
def q4gemv(
    X, Y, W, NW: tl.constexpr, D: tl.constexpr, T: tl.constexpr, S: tl.constexpr
):
    air.backend(
        use_lock_race_condition_fix_v2=True,
        merge_contiguous_feeds=False,
        stack_size=4096,
    )
    air.Channel("inX")
    air.Channel("inW")
    air.Channel("outY")
    for wave in range(NW):
        for j in range(D // T):
            air.ChannelPut("inX", X, offsets=[j * 256], sizes=[256])
            air.ChannelPut("inW", W, offsets=[j * 2560], sizes=[2560])
        air.herd(gemv_core, (D // T,), 1, S, name="gemv")
        air.ChannelGet("outY", Y, offsets=[0], sizes=[32])


@triton.jit(noinline=True)
def sumsq_at(a, ao, sq, k1):
    """sq[0:32] = the 32 lanes' sums of a[ao + 32 i + lane]^2 over 8 i, out of
    line: a call of the core's, its code once. k1 the run-time 1 (a call
    takes buffers and ints)."""
    r = tl.arange(0, 32)
    tl.store(sq + r, tl.zeros([32], tl.float32))
    for i in range(8):
        v = tl.load(a + ao + i * 32 + r) * k1.to(tl.float32)
        tl.store(sq + r, tl.load(sq + r) + v * v)


@triton.jit
def call_core(k1):
    """Four streams of 256 floats copied into one buffer, then each stream's
    lane sums by sumsq_at, plus the 1.0 the core put in sq before the call
    (a value written before a call must not reach a read after it)."""
    res = air.alloc([1024], tl.float32, memory_space=air.L1)
    rec = air.alloc([256], tl.float32, memory_space=air.L1)
    sq = air.alloc([32], tl.float32, memory_space=air.L1)
    o = air.alloc([128], tl.float32, memory_space=air.L1)
    r = tl.arange(0, 32)
    for s in range(4):
        air.ChannelGet("inR", rec, sizes=[256])
        for c in range(8):
            tl.store(res + s * 256 + c * 32 + r, tl.load(rec + c * 32 + r))
    for s in range(4):
        tl.store(sq + r, tl.full([32], 1.0, tl.float32))
        sumsq_at(res, s * 256, sq, k1)
        tl.store(o + s * 32 + r, tl.load(sq + r) + 1.0)
    air.ChannelPut("outO", o, sizes=[128])


# ---- air.extern, air.segment / air.segment_id, per-core buffers ----


def _gen_add_k(out_dir):
    """add_k.o: x[0:32] += k, C compiled by Peano for the core (an object an
    air.objects generator writes)."""
    import subprocess

    from triton.backends.amd_triton_npu.driver import find_peano_root

    src = os.path.join(out_dir, "add_k.c")
    with open(src, "w") as f:
        f.write(
            "void add_k(float *x, int k) {\n"
            "  for (int i = 0; i < 32; i++) x[i] += (float)k;\n}\n"
        )
    obj = os.path.join(out_dir, "add_k.o")
    subprocess.run(
        [
            os.path.join(find_peano_root(), "bin", "clang"),
            "--target=aie2p-none-unknown-elf",
            "-O2",
            "-c",
            src,
            "-o",
            obj,
        ],
        check=True,
    )
    return obj


ADD_K = tl.constexpr(
    air.extern(
        "add_k",
        air.objects("add_k", _gen_add_k),
        [air.buffer(32, tl.float32), tl.int32],
        no_lock_acquires=True,
    )
)


@triton.jit
def ext_core(sx, a, b, k):
    """Instance sx's core: 32 floats into each of its own two buffers,
    add_k on each (k + sx, then k + sx + 1), sent back. (k a constexpr: a
    herd in an iteration space takes no run-time int.)"""
    air.ChannelGet("exL1", a, indices=[sx], sizes=[32])
    air.ChannelGet("exL1", b, indices=[sx], sizes=[32])
    air.call(ADD_K, a, k + sx)
    air.call(ADD_K, b, k + sx + 1)
    air.ChannelPut("exL2", a, indices=[sx], sizes=[32])
    air.ChannelPut("exL2", b, indices=[sx], sizes=[32])


@triton.jit
def ext_sk(X, Y, S: tl.constexpr, K: tl.constexpr):
    # a flash-attention-style data path: the host and an instance's segment
    # code through its memtile, the segment code and its core
    air.segment([2])
    air.Channel("exIn", size=[2])
    air.Channel("exL1", size=[2])
    air.Channel("exL2", size=[2])
    air.Channel("exOut", size=[2])
    for wave in range(1):
        for u in tl.static_range(2):
            air.ChannelPut("exIn", X, indices=[u], offsets=[u * 64], sizes=[64])
        sx = air.segment_id(0)
        # (the memtile's buffers in and out apart, as the attention's q and o)
        t_in = air.alloc([64], tl.float32, memory_space=air.L2)
        t_out = air.alloc([64], tl.float32, memory_space=air.L2)
        a = air.alloc([32], tl.float32, memory_space=air.L1, per_core=True)
        b = air.alloc([32], tl.float32, memory_space=air.L1, per_core=True)
        air.ChannelGet("exIn", t_in, indices=[sx], offsets=[0], sizes=[64])
        for h in tl.static_range(2):
            air.ChannelPut("exL1", t_in, indices=[sx], offsets=[h * 32], sizes=[32])
        air.herd(ext_core, (sx, a, b, K), 1, S, name="ext")
        for h in tl.static_range(2):
            air.ChannelGet("exL2", t_out, indices=[sx], offsets=[h * 32], sizes=[32])
        air.ChannelPut("exOut", t_out, indices=[sx], offsets=[0], sizes=[64])
        for u in tl.static_range(2):
            air.ChannelGet("exOut", Y, indices=[u], offsets=[u * 64], sizes=[64])


@triton.jit
def ext_rt_core(sx, k):
    a = air.alloc([32], tl.float32, memory_space=air.L1)
    air.ChannelGet("exL1", a, indices=[sx], sizes=[32])
    air.call(ADD_K, a, k + sx)
    air.ChannelPut("exL2", a, indices=[sx], sizes=[32])


@triton.jit(do_not_specialize=["k"])
def ext_rt(X, Y, k, S: tl.constexpr):
    air.segment([2])
    air.Channel("exIn", size=[2])
    air.Channel("exL1", size=[2])
    air.Channel("exL2", size=[2])
    air.Channel("exOut", size=[2])
    for wave in range(1):
        for u in tl.static_range(2):
            air.ChannelPut("exIn", X, indices=[u], offsets=[u * 32], sizes=[32])
        sx = air.segment_id(0)
        t_in = air.alloc([32], tl.float32, memory_space=air.L2)
        t_out = air.alloc([32], tl.float32, memory_space=air.L2)
        air.ChannelGet("exIn", t_in, indices=[sx], offsets=[0], sizes=[32])
        air.ChannelPut("exL1", t_in, indices=[sx], offsets=[0], sizes=[32])
        air.herd(ext_rt_core, (sx, k), 1, S, name="ext_rt")
        air.ChannelGet("exL2", t_out, indices=[sx], offsets=[0], sizes=[32])
        air.ChannelPut("exOut", t_out, indices=[sx], offsets=[0], sizes=[32])
        for u in tl.static_range(2):
            air.ChannelGet("exOut", Y, indices=[u], offsets=[u * 32], sizes=[32])


@triton.jit
def ext_off_core(k):
    buf = air.alloc([64], tl.float32, memory_space=air.L1)
    air.ChannelGet("exIn", buf, sizes=[64])
    air.call(ADD_K, buf + 32, k)
    air.ChannelPut("exOut", buf, sizes=[64])


@triton.jit(do_not_specialize=["k"])
def ext_off(X, Y, k, S: tl.constexpr):
    air.Channel("exIn")
    air.Channel("exOut")
    for wave in range(1):
        air.ChannelPut("exIn", X, offsets=[0], sizes=[64])
        air.herd(ext_off_core, (k,), 1, S, name="ext_off")
        air.ChannelGet("exOut", Y, offsets=[0], sizes=[64])


@triton.jit
def ext_dtype_core(k):
    buf = air.alloc([32], tl.int32, memory_space=air.L1)
    air.ChannelGet("exIn", buf, sizes=[32])
    air.call(ADD_K, buf, k)
    air.ChannelPut("exOut", buf, sizes=[32])


@triton.jit(do_not_specialize=["k"])
def ext_dtype(X, Y, k, S: tl.constexpr):
    air.Channel("exIn")
    air.Channel("exOut")
    for wave in range(1):
        air.ChannelPut("exIn", X, offsets=[0], sizes=[32])
        air.herd(ext_dtype_core, (k,), 1, S, name="ext_dtype")
        air.ChannelGet("exOut", Y, offsets=[0], sizes=[32])


@triton.jit
def _get_32(dst):
    air.ChannelGet("laIn", dst, sizes=[32])


@triton.jit
def loop_alloc_core(n):
    """A buffer per iteration of a loop, added into one that outlives it; a
    two-dimensional buffer; channel gets in an inlined helper."""
    offs = tl.arange(0, 32)
    acc = air.alloc([32], tl.float32, memory_space=air.L1)
    _get_32(acc)
    for kk in range(n):
        t = air.alloc([32], tl.float32, memory_space=air.L1)
        _get_32(t)
        tl.store(acc + offs, tl.load(acc + offs) + tl.load(t + offs))
    m = air.alloc([2, 16], tl.float32, memory_space=air.L1)
    air.ChannelGet("laIn", m, sizes=[2, 16])
    tl.store(acc + offs, tl.load(acc + offs) + tl.load(m + offs))
    air.ChannelPut("laOut", acc, sizes=[32])


@triton.jit(do_not_specialize=["n"])
def loop_alloc(X, Y, n, S: tl.constexpr):
    air.Channel("laIn")
    air.Channel("laOut")
    for wave in range(1):
        for i in range(n + 2):
            air.ChannelPut("laIn", X, offsets=[i * 32], sizes=[32])
        air.herd(loop_alloc_core, (n,), 1, S, name="loop_alloc")
        air.ChannelGet("laOut", Y, offsets=[0], sizes=[32])


@triton.jit
def branch_alloc_core(n):
    """A buffer allocated in the else branch of an if in a loop."""
    offs = tl.arange(0, 32)
    acc = air.alloc([32], tl.float32, memory_space=air.L1)
    _get_32(acc)
    for kk in range(n):
        if kk % 2 == 0:
            tl.store(acc + offs, tl.load(acc + offs) * 2.0)
        else:
            t = air.alloc([32], tl.float32, memory_space=air.L1)
            _get_32(t)
            tl.store(acc + offs, tl.load(acc + offs) + tl.load(t + offs))
    air.ChannelPut("laOut", acc, sizes=[32])


@triton.jit(do_not_specialize=["n"])
def branch_alloc(X, Y, n, S: tl.constexpr):
    air.Channel("laIn")
    air.Channel("laOut")
    for wave in range(1):
        for i in range(n + 1):
            air.ChannelPut("laIn", X, offsets=[i * 32], sizes=[32])
        air.herd(branch_alloc_core, (n,), 1, S, name="branch_alloc")
        air.ChannelGet("laOut", Y, offsets=[0], sizes=[32])


@triton.jit
def guard_core(X, CASE: tl.constexpr):
    buf = air.alloc([32], tl.float32, memory_space=air.L1)
    air.ChannelGet("gIn", buf, sizes=[32])
    if CASE == "call_args":
        air.call(ADD_K, buf)
    if CASE == "segment_in_herd":
        air.segment([2])
    air.ChannelPut("gOut", buf, sizes=[32])


@triton.jit
def guard_sk(X, Y, S: tl.constexpr, CASE: tl.constexpr):
    """A superkernel that is fine but for the misuse CASE names."""
    if CASE == "segment_twice":
        air.segment([2])
        air.segment([2])
    if CASE == "segment_zero":
        air.segment([0])
    if CASE == "segment_id_axis":
        air.segment([2])
        air.segment_id(2)
    if CASE == "per_core_l2":
        air.alloc([32], tl.float32, memory_space=air.L2, per_core=True)
    if CASE == "call_outside":
        air.call(ADD_K, X, 1)
    air.Channel("gIn")
    air.Channel("gOut")
    for wave in range(1):
        air.ChannelPut("gIn", X, offsets=[0], sizes=[32])
        air.herd(guard_core, (X, CASE), 1, S, name="guard")
        air.ChannelGet("gOut", Y, offsets=[0], sizes=[32])


@triton.jit(do_not_specialize=["k1"])
def call_sk(X, Y, k1, S: tl.constexpr):
    air.backend(stack_size=4096)
    air.Channel("inR")
    air.Channel("outO")
    for wave in range(1):
        air.ChannelPut("inR", X, offsets=[0], sizes=[1024])
        air.herd(call_core, (k1,), 1, S, name="call", at=(2, 2))
        air.ChannelGet("outO", Y, offsets=[0], sizes=[128])


@triton.jit
def proj_core(CX0: tl.constexpr, I2: tl.constexpr, J2: tl.constexpr):
    """Rows i 512 + cx 128 + cy 32 + [0, 32) of round i, over 2 J2 blocks of
    256 columns, sent to consumer i % 3; core (cx, cy) of the 4x4 cores of
    two herds."""
    cx = CX0 + air.herd_id(0)
    cy = air.herd_id(1)
    w = air.alloc([2560], tl.int16, memory_space=air.L1)
    xb = air.alloc([256], tl.bfloat16, memory_space=air.L1)
    acc = air.alloc([32], tl.float32, memory_space=air.L1)
    xq = air.alloc([1056], tl.bfloat16, memory_space=air.L1)
    t = air.alloc([32], tl.float32, memory_space=air.L1)
    sx = air.alloc([8], tl.float32, memory_space=air.L1)
    # The rows at [32, 64), where a vector store is aligned; the packet's
    # header in the word before them.
    y = air.alloc([64], tl.bfloat16, memory_space=air.L1)
    r = tl.arange(0, 32)
    for i in range(I2):
        tl.store(acc + r, tl.zeros([32], tl.float32))
        for j in range(2 * J2):
            air.ChannelGet("inX", xb, indices=[cx, cy], sizes=[256])
            air.ChannelGet("wL2ToL1", w, indices=[cx, cy], sizes=[2560])
            q4_block(xb, w, acc, xq, t, sx)
        tl.store(y + 32 + r, tl.load(acc + r).to(tl.bfloat16))
        air.ChannelPut(
            "outA", y, indices=[cx, cy], offsets=[30], sizes=[34], dest=i % 3
        )


@triton.jit
def consumer(D: tl.constexpr, N: tl.constexpr):
    """Consumer D's N rounds, doubled, plus 64 D, to the host."""
    for n in range(N):
        v = air.ChannelGet("outY", [512], tl.bfloat16, indices=[0, D])
        v = (v + v) + 64.0 * D
        if D == 0:
            air.ChannelPut("res0", v)
        if D == 1:
            air.ChannelPut("res1", v)
        if D == 2:
            air.ChannelPut("res2", v)


@triton.jit
def proj16(X, Y, W, I2: tl.constexpr, J2: tl.constexpr, S: tl.constexpr):
    """y = W x on 16 cores, 512 rows a round, round i to consumer i % 3: x
    lands in memtile 3 and is broadcast to every core; each of 8 weight
    streams fills a memtile's buffer with a block for each of two cores;
    each column's memtile gathers its 4 cores' rows behind the first one's
    packet header, memtile 2 the 4 columns', and the header picks the
    consumer the round goes to."""
    air.backend(
        use_lock_race_condition_fix_v2=True,
        merge_contiguous_feeds=False,
        stack_size=4096,
    )
    air.Channel("xnorm")
    air.Channel("inX", size=[1, 1], broadcast_shape=[4, 4])
    air.Channel("inW", size=[4, 2])
    air.Channel("wL2ToL1", size=[4, 4])
    air.Channel("outA", size=[4, 4], channel_type="npu_dma_packet")
    air.Channel("toMain", size=[4], channel_type="npu_dma_packet")
    air.Channel(
        "outY", size=[1, 1], broadcast_shape=[1, 3], channel_type="npu_dma_packet"
    )
    air.Channel("res0")
    air.Channel("res1")
    air.Channel("res2")
    NF: tl.constexpr = I2 * 2 * J2  # fills of each weight stream
    for i in range(I2):
        air.ChannelPut("xnorm", X, offsets=[0], sizes=[512 * J2])
    for x in tl.static_range(4):
        for k in tl.static_range(2):
            base = (x * 2 + k) * NF * 5120
            air.ChannelPut("inW", W, indices=[x, k], offsets=[base], sizes=[NF * 5120])
    for n in range(I2 * J2):
        xl = air.alloc([512], tl.bfloat16, memory_space=air.L2, memtile_col=3)
        air.ChannelGet("xnorm", xl, offsets=[0], sizes=[512])
        for h in tl.static_range(2):
            air.ChannelPut("inX", xl, indices=[0, 0], offsets=[h * 256], sizes=[256])
    for x in tl.static_range(4):
        for k in tl.static_range(2):
            for n in range(NF):
                # in the memtile under the cores: columns 0, 1, 6 and 7
                wf = air.alloc(
                    [5120], tl.int16, memory_space=air.L2, memtile_col=x + (x // 2) * 4
                )
                air.ChannelGet("inW", wf, indices=[x, k], offsets=[0], sizes=[5120])
                for c in tl.static_range(2):
                    air.ChannelPut(
                        "wL2ToL1",
                        wf,
                        indices=[x, 2 * k + c],
                        offsets=[c * 2560],
                        sizes=[2560],
                    )
    air.herd(proj_core, (0, I2, J2), (2, 4), S, name="proj_blk0", at=(0, 2))
    air.herd(proj_core, (2, I2, J2), (2, 4), S, name="proj_blk1", at=(6, 2))
    for i in range(I2):
        for x in tl.static_range(4):
            g = air.alloc(
                [130], tl.bfloat16, memory_space=air.L2, memtile_col=x + (x // 2) * 4
            )
            # the first row's packet with its header, the others' without
            air.ChannelGet("outA", g, indices=[x, 0], offsets=[0], sizes=[34])
            for c in tl.static_range(1, 4):
                air.ChannelGet(
                    "outA", g, indices=[x, c], offsets=[2 + c * 32], sizes=[32]
                )
            air.ChannelPut("toMain", g, indices=[x], offsets=[0], sizes=[130])
        m = air.alloc([514], tl.bfloat16, memory_space=air.L2, memtile_col=2)
        air.ChannelGet("toMain", m, indices=[0], offsets=[0], sizes=[130])
        for x in tl.static_range(1, 4):
            air.ChannelGet("toMain", m, indices=[x], offsets=[2 + x * 128], sizes=[128])
        air.ChannelPut("outY", m, indices=[0, 0], offsets=[0], sizes=[514])
    air.herd(consumer, (0, (I2 + 2) // 3), 1, S, name="rope", at=(2, 3))
    air.herd(consumer, (1, (I2 + 1) // 3), 1, S, name="rms", at=(2, 2))
    air.herd(consumer, (2, I2 // 3), 1, S, name="glu", at=(5, 3))
    # consumer d's rounds at Y[d NC 512 ...]
    NC: tl.constexpr = (I2 + 2) // 3
    for n in range((I2 + 2) // 3):
        air.ChannelGet("res0", Y, offsets=[n * 512], sizes=[512])
    for n in range((I2 + 1) // 3):
        air.ChannelGet("res1", Y, offsets=[(NC + n) * 512], sizes=[512])
    for n in range(I2 // 3):
        air.ChannelGet("res2", Y, offsets=[(2 * NC + n) * 512], sizes=[512])


# Superkernels that reading rejects.


@triton.jit
def pid_kernel(X, D: tl.constexpr, DP: tl.constexpr):
    i = tl.arange(0, DP)
    m = i < D
    p = tl.program_id(0)
    tl.store(X + p * D + i, tl.load(X + i, mask=m), mask=m)


@triton.jit
def program_id_in_herd(
    X, NW: tl.constexpr, D: tl.constexpr, DP: tl.constexpr, S: tl.constexpr
):
    for wave in range(NW):
        air.herd(pid_kernel, (X, D, DP), 2, S)


@triton.jit(noinline=True)
def mark_helper(X):
    air.bfp16(X, "rows")


@triton.jit(noinline=True)
def mark_leaf(X):
    mark_helper(X)


@triton.jit
def mark_helper_kernel(X, D: tl.constexpr, DP: tl.constexpr):
    mark_leaf(X)


@triton.jit
def mark_in_helper(
    X, NW: tl.constexpr, D: tl.constexpr, DP: tl.constexpr, S: tl.constexpr
):
    for wave in range(NW):
        air.herd(mark_helper_kernel, (X, D, DP), 1, S)


@triton.jit
def herd_id_outside(
    X, NW: tl.constexpr, D: tl.constexpr, DP: tl.constexpr, S: tl.constexpr
):
    p = air.herd_id(0)
    for wave in range(NW):
        air.herd(scale, (X, X, X, p, D, DP), 1, S)


@triton.jit
def unwritten(X, NW: tl.constexpr, D: tl.constexpr, DP: tl.constexpr, S: tl.constexpr):
    h = air.alloc([D], tl.bfloat16, memory_space=air.L2)
    for wave in range(NW):
        air.herd(add, (h, X, X, D, DP), 1, S)


@triton.jit
def overlap(X, NW: tl.constexpr, D: tl.constexpr, DP: tl.constexpr, S: tl.constexpr):
    for wave in range(NW):
        air.herd(add, (X, X, X, D, DP), 2, S, at=(2, 2))
        air.herd(add, (X, X, X, D, DP), 1, S, at=(3, 2))


@triton.jit
def two_shapes(X, NW: tl.constexpr, D: tl.constexpr, DP: tl.constexpr, S: tl.constexpr):
    for wave in range(NW):
        air.herd(add, (X, X, X, D, DP), 1, S, name="a")
        air.herd(add, (X, X, X, D, DP), 2, S, name="a")


@triton.jit
def wave_and_scalar(
    X, W, k, NW: tl.constexpr, D: tl.constexpr, DP: tl.constexpr, S: tl.constexpr
):
    for wave in range(NW):
        air.herd(scale, (X, W, X, wave + k, D, DP), 1, S)


@triton.jit
def read_two(X, h0, h1, o, D: tl.constexpr, DP: tl.constexpr):
    add(h0, X, o, D, DP)
    add(h1, X, o, D, DP)


@triton.jit
def phased_inputs(
    X, NW: tl.constexpr, D: tl.constexpr, DP: tl.constexpr, S: tl.constexpr
):
    h0 = air.alloc([D], tl.bfloat16, memory_space=air.L2)
    h1 = air.alloc([D], tl.bfloat16, memory_space=air.L2)
    o = air.alloc([D], tl.bfloat16, memory_space=air.L2)
    for wave in range(NW):
        air.herd(scale_twice, (X, X, h0, h1, wave, D, DP), 1, S)
        air.herd(read_two, (X, h0, h1, o, D, DP), 1, S)
        air.herd(add, (o, X, X, D, DP), 1, S)


@triton.jit
def interleaved(X, W, h0, h1, wave, D: tl.constexpr, DP: tl.constexpr):
    scale(X, W, h0, wave * 2, D, DP)
    add(X, h0, X, D, DP)
    scale(X, W, h1, wave * 2 + 1, D, DP)


@triton.jit
def phase_order(
    X, W, NW: tl.constexpr, D: tl.constexpr, DP: tl.constexpr, S: tl.constexpr
):
    h0 = air.alloc([D], tl.bfloat16, memory_space=air.L2)
    h1 = air.alloc([D], tl.bfloat16, memory_space=air.L2)
    for wave in range(NW):
        air.herd(interleaved, (X, W, h0, h1, wave, D, DP), 1, S)
        air.herd(add, (X, h1, X, D, DP), 1, S)


@triton.jit
def both_ways(X, Y, o0, o1, D: tl.constexpr, DP: tl.constexpr):
    sub(X, Y, o0, D, DP, False)
    sub(X, Y, o1, D, DP, True)


@triton.jit
def wiring(X, Y, NW: tl.constexpr, D: tl.constexpr, DP: tl.constexpr, S: tl.constexpr):
    o0 = air.alloc([D], tl.bfloat16, memory_space=air.L2)
    o1 = air.alloc([D], tl.bfloat16, memory_space=air.L2)
    for wave in range(NW):
        air.herd(both_ways, (X, Y, o0, o1, D, DP), 1, S)
        air.herd(add, (o0, o1, X, D, DP), 1, S)


def bf(a):
    """Round float32 values to bfloat16, as float32."""
    import numpy as np

    u = np.asarray(a, np.float32).view(np.uint32)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return u.view(np.float32)


def ref_chain(x, w):
    w = w.reshape(-1, x.size)
    for l in range(WAVES):
        x = bf(x + bf(x * w[l]))
    return x


def ref_phases(x, w):
    w = w.reshape(-1, x.size)
    for l in range(WAVES):
        x = bf(bf(x * w[2 * l]) + bf(x * w[2 * l + 1]))
    return x


def ref_table(x, w, k):
    w = w.reshape(-1, x.size)
    for l in range(WAVES):
        x = bf(bf(x * w[ROWS[l]]) * w[k])
    return x


def ref_steps(x, w):
    w = w.reshape(-1, x.size)
    for l in range(WAVES):
        x = bf(bf(bf(x * w[2 * l]) + x) + bf(x * w[2 * l + 1]))
    return x


def ref_multicore(x, w):
    w = w.reshape(-1, x.size)
    for l in range(WAVES):
        x = bf(x + bf(x * w[l]))
    return x


CASES = {
    "chain": (chain, (), {}, ref_chain, D),
    "phases": (phases, (), {}, ref_phases, D),
    "table": (table, (2,), {"ROWS": ROWS}, ref_table, D),
    "multicore": (multicore, (), {}, ref_multicore, D2),
    "steps": (steps, (), {}, ref_steps, D),
    "two_halves": (two_halves, (), {}, ref_phases, D),
}


def _bfx(x):
    return torch.from_numpy(bf(x)).to(torch.bfloat16)


# name: kernel, x and y lengths, y from x, what the module must show
XD, XT = 1024, 256
EXPLICIT = {
    "stream": (
        stream,
        XD,
        XD,
        lambda x: bf(bf(2 * x) + 1),
        ["air.channel @toSink [1]", "air.channel.put", "air.channel.get"],
    ),
    "spmd": (spmd, 2 * XD, 2 * XD, lambda x: bf(2 * x), ["in (%arg17=%c2"]),
    "bcast": (
        bcast,
        XD,
        2 * XD,
        lambda x: np.concatenate([bf(bf(2 * x) + p) for p in range(2)]),
        ["air.channel @toSink [1, 1] {broadcast_shape = [2, 1]}"],
    ),
    "merge": (
        merge,
        2 * XD,
        XD,
        lambda x: bf(bf(2 * x[:XD]) + bf(2 * x[XD:])),
        ["air.channel @parts [2]"],
    ),
    "reversed": (
        reversed_,
        2 * XD,
        XD,
        lambda x: bf(bf(2 * x[XD:]) - bf(2 * x[:XD])),
        ["air.channel @parts [2]"],
    ),
    "gather": (
        gather,
        2 * XT,
        2 * XT,
        lambda x: bf(bf(bf(2 * x) * 2) + bf(2 * x)),
        [
            "air.channel.get  @halves[",
            "air.channel.put  @whole[] (%alloc",
            "air.memtile_col = 3 : i32",
        ],
    ),
    "neighbours": (
        neighbours,
        XD,
        XD,
        lambda x: bf(bf(2 * x) + 1),
        [
            "memref<1024xbf16, 2 : i32>, memref<*xbf16>",
            "air.token.alloc %alloc init(1) : memref<1024xbf16, 2 : i32>",
            "air.token.acquire",
            "air.token.release",
        ],
    ),
    # A herd reads its neighbour's buffer in place, through a view of it: the
    # copy into its own buffer is the core's, no DMA of one core touching
    # another's memory.
    "send_shared": (
        send_shared,
        XD,
        XD,
        lambda x: bf(2 * x),
        [
            "memref<1024xbf16, strided<[1]>, 2 : i32> to memref<1024xbf16, 2 : i32>",
            "air.token.acquire",
        ],
    ),
    "wave_alloc": (
        wave_alloc,
        XD,
        XD,
        lambda x: bf(bf(2 * x) + 1),
        ["memref<1024xbf16, 1 : i32>"],
    ),
    "segment_fill": (
        segment_fill,
        XD,
        XD,
        lambda x: bf(x + 1),
        ["air.channel.get  @inp[] (%alloc"],
    ),
    "feed": (
        feed,
        XD,
        XD,
        lambda x: bf(2 * x),
        ["air.channel.put  @inp[] (%arg", "air.channel.get  @out[] (%arg"],
    ),
    "grid": (
        grid,
        4 * XD,
        4 * XD,
        lambda x: bf(bf(2 * x) + 1),
        ["air.channel @cells [1, 2, 2]", "@cells[%c0"],
    ),
}


# core_put: NE slices of [R][4][B] bytes; a core picks one per step. The
# steps of a loop are short: a core restarting a transfer of its own does not
# wait for the last start of it to finish. A long run (B longer than a BD
# dimension holds) is one step.
CP_NE = 8
CP_CASES = ((4, 8, 64), (1, 2, 2048))  # steps, R, B


@triton.jit
def cp_pick(W, W2, L: tl.constexpr, R: tl.constexpr, B: tl.constexpr):
    """Slice e's first half from W, its second from W2."""
    ids = air.alloc([16], tl.int32, memory_space=air.L1)
    air.ChannelGet("cpIdx", ids, sizes=[16])
    for j in range(L):
        e = tl.load(ids + j)
        air.ChannelPut(
            "cpW",
            W,
            indices=[0, 0],
            offsets=[e, 0, 0, 0],
            sizes=[1, R, 2, B],
            strides=[R * 4 * B, 4 * B, B, 1],
        )
        air.ChannelPut(
            "cpW",
            W2,
            indices=[0, 1],
            offsets=[e, 0, 2, 0],
            sizes=[1, R, 2, B],
            strides=[R * 4 * B, 4 * B, B, 1],
        )


@triton.jit
def cp_sink(Y, L: tl.constexpr, HALF: tl.constexpr):
    for j in range(L):
        for h in tl.static_range(2):
            y = air.ChannelGet("cpL1", [HALF], tl.uint8, indices=[h])
            tl.store(Y + (j * 2 + h) * HALF + tl.arange(0, HALF), y)


@triton.jit
def core_put(
    W,
    W2,
    IDX,
    Y,
    L: tl.constexpr,
    R: tl.constexpr,
    B: tl.constexpr,
    HALF: tl.constexpr,
    S: tl.constexpr,
):
    # the transfers a core starts are counted by AIR, not unrolled feeds
    air.backend(unroll_feed_loops=False)
    air.Channel("cpIdx")
    air.Channel("cpW", size=[1, 2])
    air.Channel("cpL1", size=[2])
    for wave in range(1):
        air.ChannelPut("cpIdx", IDX, offsets=[0], sizes=[16])
        air.herd(cp_pick, (W, W2, L, R, B), 1, S, name="pick", at=(5, 4))
        for j in range(L):
            for h in tl.static_range(2):
                t = air.alloc([HALF], tl.uint8, memory_space=air.L2, memtile_col=5)
                air.ChannelGet("cpW", t, indices=[0, h], offsets=[0], sizes=[HALF])
                air.ChannelPut("cpL1", t, indices=[h], offsets=[0], sizes=[HALF])
        air.herd(cp_sink, (Y, L, HALF), 1, S, name="sink", at=(5, 5))


def q4_pack(q, scale, mn):
    """q [32 rows, 256 columns] of 0..15 and scale, mn [8 groups, 32 rows]:
    the 2560 int16 of a q4 block, as q4_group reads it."""
    s16 = lambda a: (bf(a).view(np.uint32) >> 16).astype(np.uint16)  # noqa: E731
    out = np.zeros(2560, np.uint16)
    out[:256], out[256:512] = s16(scale).reshape(-1), s16(mn).reshape(-1)
    words = np.zeros((8, 8, 32), np.uint16)  # [group][j][row]
    for g in range(8):
        for j in range(8):
            for s in range(4):
                words[g, j] |= q[:, g * 32 + 4 * j + s].astype(np.uint16) << (4 * s)
    out[512:] = words.reshape(-1)
    return out.view(np.int16)


def q4_ref(x, q, scale, mn):
    """A q4nx block's 32 rows times x, rounded as the decode's cores do."""
    xg = x.reshape(8, 32)
    part = bf(np.einsum("gcr,gc->gr", q.T.reshape(8, 32, 32).astype(np.float32), xg))
    return (part * scale + mn * bf(xg.sum(1))[:, None]).sum(0)


def run_late_offset(script, has_npu, proj):
    k = 1
    rng = np.random.default_rng(4)
    x0 = bf(rng.standard_normal(XD))
    x = _bfx(x0)
    y = torch.zeros(XD + XT, dtype=torch.bfloat16)
    kw = dict(NW=2, D=XD, T=XT, S=script)
    text = module_text(late_offset, (x, y, k), kw, proj)
    check("air.channel.get  @out[] (%arg" in text, "late_offset: the gets go to DDR")
    if not has_npu:
        return
    from triton.backends.amd_triton_npu.driver_scope import driver_scope

    with driver_scope("npu"):
        late_offset[(1,)](x, y, k, **kw)
    got = y.to(torch.float32).numpy()
    want = np.concatenate([np.zeros(XT), bf(2 * x0)])
    check(
        bool(np.array_equal(got, want)),
        "late_offset: NPU result at the run-time offset k * T",
    )


def run_core_put(script, has_npu, proj):
    for case, (steps, r, b) in enumerate(CP_CASES):
        core_put_case(script, has_npu, f"{proj}_{case}", steps, r, b)


def core_put_case(script, has_npu, proj, steps, r, b):
    name = f"core_put ({steps} x {r} x {b} B)"
    half = r * 2 * b
    rng = np.random.default_rng(7)
    w, w2 = (
        torch.from_numpy(rng.integers(0, 256, (CP_NE, r, 4, b), dtype=np.uint8))
        for _ in range(2)
    )
    picks = [5, 2, 7, 2][:steps]
    idx = torch.zeros(16, dtype=torch.int32)
    idx[:steps] = torch.tensor(picks)
    y = torch.zeros(steps * 2 * half, dtype=torch.uint8)
    kw = dict(L=steps, R=r, B=b, HALF=half, S=script)
    text = module_text(core_put, (w, w2, idx, y), kw, proj)
    # the pick herd's body: up to the sink herd, which follows it
    herd = text[text.index("air.herd @pick") : text.index("air.herd @sink")]
    check(
        bool(re.search(r"air\.channel\.put\s+@cpW\[[^]]*\] \(%\w+\[%\w+, ", herd)),
        f"{name}: the pick core puts the DDR slices, at an offset it computes",
    )
    check("air.transfer" not in text, f"{name}: no transfer calls are left")
    # AIR arms the core's transfers where its herd is: before the host's own
    launch = text[text.index("air.launch") :]
    check(
        launch.index("air.segment") < launch.index("air.channel.put  @cpIdx"),
        f"{name}: the host's transfers come after the segment",
    )
    sizes = re.findall(
        r"air\.channel\.put\s+@cpW\[[^]]*\] \(%\w+\[[^]]*\] \[([^]]*)\]", herd
    )
    check(
        bool(sizes) and all(int(v) <= 1023 for z in sizes for v in z.split(",")),
        f"{name}: the DDR slices' sizes fit a BD's dimensions",
    )
    if not has_npu:
        return
    from triton.backends.amd_triton_npu.driver_scope import driver_scope

    with driver_scope("npu"):
        core_put[(1,)](w, w2, idx, y, **kw)
    want = torch.cat(
        [
            t[e, :, 2 * h : 2 * h + 2, :].reshape(-1)
            for e in picks
            for h, t in ((0, w), (1, w2))
        ]
    )
    check(torch.equal(y, want), f"{name}: NPU result holds the picked slices")


def run_q4gemv(script, has_npu, proj):
    nb = 6
    rng = np.random.default_rng(2)
    x0 = bf(rng.standard_normal(nb * 256))
    blocks = [
        (
            rng.integers(0, 16, (32, 256)),
            bf(rng.uniform(0.01, 0.1, (8, 32))),
            bf(rng.uniform(-0.5, 0, (8, 32))),
        )
        for _ in range(nb)
    ]
    W = torch.from_numpy(np.concatenate([q4_pack(*b) for b in blocks]))
    want = bf(
        sum(q4_ref(x0[j * 256 : (j + 1) * 256], *b) for j, b in enumerate(blocks))
    )
    x = _bfx(x0)
    y = torch.zeros(32, dtype=torch.bfloat16)
    kw = dict(NW=1, D=nb * 256, T=256, S=script)
    text = module_text(q4gemv, (x, y, W), kw, proj)
    check(
        "air.channel.get  @inW[%c0" in text,
        "q4gemv: weights get into the core's buffer",
    )
    if not has_npu:
        return
    from triton.backends.amd_triton_npu.driver_scope import driver_scope

    with driver_scope("npu"):
        q4gemv[(1,)](x, y, W, **kw)
    got = y.to(torch.float32).numpy()
    ulp = np.abs(want) * 2.0**-7 + 1e-6
    check(
        bool(np.all(np.abs(got - want) <= ulp)),
        "q4gemv: NPU result matches numpy to one ulp",
    )


def run_extern(script, has_npu, proj):
    from triton.backends.amd_triton_npu.driver import find_peano_root

    if not find_peano_root():
        print("  (no Peano: the generator cannot compile add_k; skipped)")
        return
    x = torch.from_numpy(
        np.random.default_rng(5).standard_normal(128).astype(np.float32)
    )
    y = torch.zeros(128, dtype=torch.float32)
    k = 3
    text = module_text(ext_sk, (x, y), dict(S=script, K=k), proj)
    decl = re.search(
        r"func\.func private @add_k\((.*?)\)( attributes \{[^\n]*\})?", text
    )
    check(bool(decl), "extern: add_k declared in the module")
    attrs = (decl[2] or "") if decl else ""
    check(
        bool(decl) and re.search(r'link_with = "[^"]*/add_k\.o"', attrs) is not None,
        "extern: its declaration links the generator's object",
    )
    check(
        "aie.no_lock_acquires" in attrs, "extern: no_lock_acquires on the declaration"
    )
    check(
        bool(decl) and decl[1].count("memref<32xf32") == 1 and decl[1].endswith("i32"),
        "extern: a 32-float view of the core's buffer, then the int",
    )
    check(
        text.count("call @add_k(") == 2,
        "extern: called on each of the core's two buffers",
    )
    check(
        bool(re.search(r"air\.segment @\S+\s+unroll\(", text)),
        "extern: the segment an unrolled space of two instances",
    )
    launch = text[text.index("air.launch") :]
    seg = launch[launch.index("air.segment") : launch.index("air.herd @ext")]
    check(
        len(re.findall(r"memref\.alloc\(\) : memref<[^>]*xf32, 2 : i32>", seg)) == 2,
        "extern: the per-core buffers allocated by the segment, one block for its cores",
    )
    try:
        module_text(ext_rt, (x, y, k), dict(S=script), proj + "_rt")
        check(False, "a run-time int to a herd of a segment space: no error")
    except ValueError as e:
        check(
            "no run-time int" in str(e),
            f"a run-time int to a herd of a segment space: {e}",
        )
    try:
        module_text(ext_off, (x, y, k), dict(S=script), proj + "_off")
        check(False, "extern at an offset: no error")
    except Exception as e:  # raised as Triton compiles the superkernel
        check(
            "whole" in str(e), f"extern at an offset: {str(e).splitlines()[-1][:120]}"
        )
    try:
        module_text(ext_dtype, (x, y, k), dict(S=script), proj + "_dtype")
        check(False, "extern on a buffer of another type: no error")
    except Exception as e:  # raised as Triton compiles the superkernel
        msg = error_text(e)
        check(
            "the function takes fp32" in msg,
            "extern on a buffer of another type: "
            + next((ln for ln in msg.splitlines() if "takes" in ln), "no such error"),
        )
    if not has_npu:
        return
    from triton.backends.amd_triton_npu.driver_scope import driver_scope

    with driver_scope("npu"):
        ext_sk[(1,)](x, y, S=script, K=k)
    a = x.numpy().reshape(2, 2, 32)  # (instance, buffer, value)
    want = a + (k + np.arange(2)[:, None, None] + np.arange(2)[None, :, None]).astype(
        np.float32
    )
    check(
        bool(np.allclose(y.numpy().reshape(2, 2, 32), want, rtol=1e-6, atol=1e-6)),
        "extern: NPU result (each instance's own values, each half its own call)",
    )


def error_text(e):
    """An error's message and the messages it was raised from (Triton wraps the
    errors a kernel's tracing raises in its own)."""
    out = []
    while e is not None:
        out.append(str(e))
        e = e.__cause__ or e.__context__
    return "\n".join(out)


def run_frontend(script, proj):
    """IR checks (no NPU, no Peano) of the superkernel front end: buffers
    allocated in a loop, two-dimensional buffers, inlined helpers, the names
    of jit functions, the object cache, and the errors misuse reports."""
    from triton.backends.amd_triton_npu.superkernel_jit import _kernel_name

    x = torch.zeros(256, dtype=torch.float32)
    y = torch.zeros(32, dtype=torch.float32)
    text = module_text(loop_alloc, (x, y, 3), dict(S=script), proj + "_loop")

    def region(lines, at):
        """The lines of the op at line `at`'s region: those indented past it."""
        depth = len(lines[at]) - len(lines[at].lstrip())
        out = []
        for ln in lines[at + 1 :]:
            if len(ln) - len(ln.lstrip()) <= depth:
                break
            out.append(ln)
        return out

    lines = text.splitlines()
    herd_lines = region(
        lines, next(i for i, ln in enumerate(lines) if "air.herd @loop_alloc" in ln)
    )
    herd = "\n".join(herd_lines)
    at = next(i for i, ln in enumerate(herd_lines) if "scf.for" in ln)
    body = "\n".join(region(herd_lines, at))
    t = re.search(r"(%\S+) = memref\.alloc\(\) \{air\.local", body)
    check(
        bool(t) and f"memref.dealloc {t[1]} " in body,
        "loop alloc: a buffer allocated in a loop is allocated and freed in its body",
    )
    check(
        "memref<2x16xf32, 2 : i32>" in herd,
        "loop alloc: a two-dimensional L1 buffer keeps its shape",
    )
    check(
        herd.count("air.channel.get") == 3,
        "loop alloc: the helper's channel gets inlined into the core (twice), "
        "with the core's own",
    )

    text = module_text(branch_alloc, (x, y, 3), dict(S=script), proj + "_branch")
    lines = text.splitlines()
    at = next(i for i, ln in enumerate(lines) if "} else {" in ln)
    other = "\n".join(region(lines, at))
    t = re.search(r"(%\S+) = memref\.alloc\(\) \{air\.local", other)
    check(
        bool(t)
        and f"memref.dealloc {t[1]} " in other
        and text.count(f"memref.dealloc {t[1]} ") == 1,
        "branch alloc: a buffer allocated in an else branch is freed in it",
    )
    from air.ir import Context, Module

    with Context():
        try:
            Module.parse(text)
            valid = True
        except Exception as e:
            valid = str(e).splitlines()[0]
    check(valid is True, f"branch alloc: the module verifies ({valid})")

    check(
        _kernel_name("__main__.core__i32_1.5") == "core",
        "names: __main__ and a float constexpr",
    )
    check(_kernel_name("pkg.mod.f__i32") == "f", "names: a qualified name")
    check(_kernel_name("f") == "f", "names: no specialization")

    import tempfile

    runs = []

    def gen(out_dir):
        runs.append(out_dir)
        path = os.path.join(out_dir, "x.o")
        with open(path, "wb") as f:
            f.write(b"x")
        return path

    def no_file(out_dir):
        return os.path.join(out_dir, "missing.o")

    old = os.environ.get("TRITON_CACHE_DIR")
    with tempfile.TemporaryDirectory() as d:
        os.environ["TRITON_CACHE_DIR"] = d
        try:
            p1 = air.objects("x", gen, key=(1,)).path()
            p2 = air.objects("x", gen, key=(1,)).path()
            check(
                len(runs) == 1 and p1 == p2 and p1.read_bytes() == b"x",
                "objects: generated once for a key, then taken from the cache",
            )
            p3 = air.objects("x", gen, key=(2,)).path()
            check(len(runs) == 2 and p3 != p1, "objects: another key generates anew")
            # Another process may read the marker the moment it exists: it is
            # written elsewhere and renamed into place, whole.
            from pathlib import Path

            written, write_text = [], Path.write_text
            Path.write_text = lambda f, *a, **k: (
                written.append(f),
                write_text(f, *a, **k),
            )[1]
            try:
                p4 = air.objects("x", gen, key=(3,)).path()
            finally:
                Path.write_text = write_text
            check(
                written
                and all(f.parent != p4.parent for f in written)
                and sorted(f.name for f in p4.parent.iterdir()) == ["done", "x.o"],
                "objects: the marker is renamed into place, and nothing else is left",
            )
            try:
                air.objects("y", no_file).path()
                check(False, "objects: a generator that writes no file: no error")
            except RuntimeError as e:
                check("not a file" in str(e), f"objects: no file: {e}")
        finally:
            if old is None:
                del os.environ["TRITON_CACHE_DIR"]
            else:
                os.environ["TRITON_CACHE_DIR"] = old

    try:
        air.extern("f", air.objects("f", gen), [tl.float32])
        check(False, "extern: a float parameter: no error")
    except ValueError as e:
        check("tl.int32" in str(e), f"extern: a float parameter: {e}")

    def error_of(kernel, args, kwargs, tag):
        try:
            module_text(kernel, args, kwargs, proj + "_" + tag)
        except Exception as e:  # (raised as Triton compiles the superkernel)
            return error_text(e)
        return ""

    for case, want in (
        ("segment_twice", "given twice"),
        ("segment_zero", "positive extents"),
        ("segment_id_axis", "axes are 0 and 1"),
        ("per_core_l2", "per_core is an L1 buffer"),
        ("call_outside", "only in a herd"),
        ("call_args", "1 arguments"),
        ("segment_in_herd", "not in a herd"),
    ):
        msg = error_of(guard_sk, (x, y), dict(S=script, CASE=case), case)
        check(
            want in msg,
            f"error: {case}: {msg.splitlines()[-1][:100] if msg else 'none'}",
        )


def run_call(script, has_npu, proj):
    x = torch.from_numpy(
        np.random.default_rng(4).standard_normal(1024).astype(np.float32)
    )
    y = torch.zeros(128, dtype=torch.float32)
    kw = dict(S=script)
    text = module_text(call_sk, (x, y, 1), kw, proj)
    helper = re.search(r"func\.func private @(\S*sumsq_at\S*)\((.*?)\)", text)
    check(bool(helper), "call: a noinline function stays a function of its own")
    check(
        bool(helper) and text.count(f"call @{helper[1]}(") == 1,
        "call: the core calls it (once, in its loop over the streams)",
    )
    check(
        bool(helper)
        and "memref<*x" not in helper[2]
        and "memref<1xf32, 2 : i32>" in helper[2],
        "call: its buffers are passed as L1 pointers, not unranked descriptors",
    )
    if not has_npu:
        return
    from triton.backends.amd_triton_npu.driver_scope import driver_scope

    with driver_scope("npu"):
        call_sk[(1,)](x, y, 1, **kw)
    a = x.numpy().astype(np.float64).reshape(4, 8, 32)
    want = (a * a).sum(1) + 1.0
    got = y.numpy().reshape(4, 32)
    check(
        bool(np.allclose(got, want, rtol=1e-5)),
        "call: NPU result matches numpy (the call's writes seen after it)",
    )


def run_proj16(script, has_npu, proj):
    i2, j2 = 6, 1
    rng = np.random.default_rng(3)
    x0 = bf(rng.standard_normal(512 * j2))
    nrb, ncb = i2 * 16, 2 * j2
    blk = [
        [
            (
                rng.integers(0, 16, (32, 256)),
                bf(rng.uniform(0.01, 0.1, (8, 32))),
                bf(rng.uniform(-0.5, 0, (8, 32))),
            )
            for _ in range(ncb)
        ]
        for _ in range(nrb)
    ]
    rows = np.concatenate(
        [
            bf(sum(q4_ref(x0[j * 256 : (j + 1) * 256], *blk[b][j]) for j in range(ncb)))
            for b in range(nrb)
        ]
    )
    nc = (i2 + 2) // 3
    want = np.zeros(3 * nc * 512, np.float32)
    for i in range(i2):
        d, n = i % 3, i // 3
        part = bf(bf(2 * rows[i * 512 : (i + 1) * 512]) + 64.0 * d)
        want[(d * nc + n) * 512 : (d * nc + n + 1) * 512] = part
    # Stream (x, k): per round i and column block j, the blocks of cores
    # (x, 2 k) and (x, 2 k + 1), whose rows are i 512 + x 128 + cy 32.
    order = [
        (i * 16 + x * 4 + 2 * k + c, j)
        for x in range(4)
        for k in range(2)
        for i in range(i2)
        for j in range(ncb)
        for c in range(2)
    ]
    W = torch.from_numpy(np.concatenate([q4_pack(*blk[b][j]) for b, j in order]))
    x = _bfx(x0)
    y = torch.zeros(3 * nc * 512, dtype=torch.bfloat16)
    kw = dict(I2=i2, J2=j2, S=script)
    text = module_text(proj16, (x, y, W), kw, proj)
    check(
        "air.channel @inX [1, 1] {broadcast_shape = [4, 4]}" in text
        and "air.herd @proj_blk1" in text,
        "proj16: x broadcast to two 2x4 herds",
    )
    check(text.count(" dest(") == 2, "proj16: the cores' puts pick the consumer")
    if not has_npu:
        return
    from triton.backends.amd_triton_npu.driver_scope import driver_scope

    with driver_scope("npu"):
        proj16[(1,)](x, y, W, **kw)
    got = y.to(torch.float32).numpy()
    ulp = np.abs(want) * 2.0**-7 + 1e-6
    check(
        bool(np.all(np.abs(got - want) <= ulp)),
        "proj16: each consumer gets its rounds, to one ulp",
    )


def run_explicit(name, script, has_npu, proj):
    kernel, nx, ny, ref, shows = EXPLICIT[name]
    rng = np.random.default_rng(1)
    x0 = bf(rng.standard_normal(nx))
    x = _bfx(x0)
    y = torch.zeros(ny, dtype=torch.bfloat16)
    kw = dict(NW=2, D=XD, T=XT, S=script)
    text = module_text(kernel, (x, y), kw, proj)
    for want in shows:
        check(want in text, f"{name}: the module shows {want}")
    if not has_npu:
        return
    from triton.backends.amd_triton_npu.driver_scope import driver_scope

    with driver_scope("npu"):
        kernel[(1,)](x, y, **kw)
    got = y.to(torch.float32).numpy()
    want = ref(x0)
    # The cores round bf16 sums toward zero: one ulp of the result.
    ulp = np.abs(want) * 2.0**-7 + 1e-6
    ok = bool(np.all(np.abs(got - want) <= ulp))
    check(ok, f"{name}: NPU result matches numpy to one ulp")


def module_text(kernel, args, kwargs, proj, stack_size=None):
    """The AIR module the superkernel `kernel` lowers to, as text."""
    from triton.backends.amd_triton_npu.config import config_context
    from triton.backends.amd_triton_npu.driver_scope import driver_scope
    from triton.backends.amd_triton_npu.superkernel_jit import read

    with driver_scope("npu"), config_context(compile_only=True):
        c = kernel.warmup(*args, grid=(1,), **kwargs)
    ttir = c.asm["ttsharedir"]
    ttir = ttir.decode() if isinstance(ttir, bytes) else ttir
    return read(ttir, proj, c.metadata.enable_fp_fusion)[0].module_text(stack_size)


def ir_checks(name, text):
    """What each case's module must show."""
    func = text[text.index("func.func") :].split("\n", 1)[0]
    check(text.count("air.segment @") == 1, f"{name}: one segment")
    loop = re.search(r"scf\.for %\S+ = %\S+ to (%\S+) step", text)
    trips = loop and re.search(
        rf"{re.escape(loop[1])} = arith.constant (\d+) : index", text
    )
    check(bool(trips) and int(trips[1]) == WAVES, f"{name}: a loop over the waves")
    # Copies between two L2 buffers are left to aircc's air-dma-to-channel.
    l2_copy = re.search(
        r"air\.dma_memcpy_nd[^\n]*: \(memref<[^\n]*, 1( : i32)?>, "
        r"memref<[^\n]*, 1( : i32)?>\)",
        text,
    )
    check(
        "air.channel @" in text or bool(l2_copy),
        f"{name}: L2 buffers moved by channels or L2-to-L2 copies",
    )
    check(func.count("memref<*xbf16>") == 2, f"{name}: only X and W are buffers")
    if name == "phases":
        check("air.disable_ping_pong" in text, "phases: a phase loop")
        check("npu_dma_packet" in text, "phases: outputs routed by packet")
    if name == "table":
        check("i32" in func, "table: k is an argument of the func")
        check("arith.select" in text, "table: per-wave values selected")
    if name == "steps":
        check("air.disable_ping_pong" in text, "steps: a phase loop for s")
    if name == "two_halves":
        check("air.disable_ping_pong" in text, "two_halves: a phase loop")
    if name == "multicore":
        sizes = re.findall(r"air\.herd @(\w+) .*? in \(%\w+=(%\w+)", text)
        two = [h for h, s in sizes if re.search(rf"{s} = arith.constant 2 :", text)]
        check(bool(two), "multicore: a herd on two cores")


def error_checks(script, direct, proj):
    x = torch.empty(D, dtype=torch.bfloat16)
    common = dict(NW=WAVES, D=D, DP=DP, S=script)
    bad = [
        ("unwritten", unwritten, (x,), "which nothing writes"),
        ("overlap", overlap, (x,), "overlaps"),
        ("two shapes", two_shapes, (x,), "is given"),
        ("wave and scalar", wave_and_scalar, (x, x, 3), "only ints from constants"),
        ("phased inputs", phased_inputs, (x,), "not supported"),
        ("phase order", phase_order, (x, x), "listed between the phases"),
        ("phase wiring", wiring, (x, x), "differ"),
        ("program id in a herd", program_id_in_herd, (x,), "air.herd_id"),
    ]
    explicit = dict(NW=2, D=XD, T=XT)
    y = torch.empty(2 * XT, dtype=torch.bfloat16)
    try:
        module_text(
            gather_dynamic, (y, y), dict(explicit, S=direct), os.path.join(proj, "dyn")
        )
        check(False, "dynamic segment indices: no error")
    except ValueError as e:
        check("constant indices" in str(e), f"dynamic segment indices: {e}")
    try:
        module_text(herd_id_outside, (x,), common, os.path.join(proj, "outside"))
        check(False, "herd id outside a herd: no error")
    except Exception as e:  # raised as Triton compiles the superkernel
        check(
            "only in a herd's kernel" in str(e),
            "herd id outside a herd: air.herd_id only in a herd's kernel",
        )
    for what, kernel, args, want in bad:
        try:
            module_text(kernel, args, common, os.path.join(proj, what))
            check(False, f"{what}: no error")
        except ValueError as e:
            check(want in str(e), f"{what}: {e}")
    # Each herd carries the stack the superkernel is compiled with, and only
    # then.
    for size in (None, 4096):
        text = module_text(
            chain, (x, x), common, os.path.join(proj, f"stack{size}"), size
        )
        herds = text.count("air.herd @")
        marked = len(re.findall(r"air\.herd @[^\n]*stack_size = 4096", text))
        check(
            marked == (herds if size else 0) and herds > 0,
            f"stack_size {size}: {marked} of {herds} herds carry it",
        )
    # A mark on an argument of a function a herd's kernel calls would be
    # dropped as the superkernel inlines the call.
    x8 = torch.empty(D, dtype=torch.uint8)
    try:
        module_text(mark_in_helper, (x8,), common, os.path.join(proj, "mark in helper"))
        check(False, "mark in a helper: no error")
    except ValueError as e:
        check("a function the kernel calls" in str(e), f"mark in a helper: {e}")
    with open(script) as f:
        fixed = (
            f.read()
            .replace(",\n      %cores: !transform.param<i64>) {", ") {")
            .replace("[%cores]", "[1]")
            .replace("!transform.any_op, !transform.param<i64>", "!transform.any_op")
        )
    lit = os.path.join(proj, "fixed.mlir")
    with open(lit, "w") as f:
        f.write(fixed)
    try:
        module_text(chain, (x, x), dict(common, S=lit), os.path.join(proj, "fixed"))
        check(False, "a schedule without core counts is an error")
    except ValueError as e:
        check("does not take the core counts" in str(e), f"fixed cores: {e}")


def run(name, kernel, extra, kw, ref, n):
    import numpy as np

    rng = np.random.default_rng(0)
    x0 = bf(rng.standard_normal(n))
    w0 = bf(1 + 0.1 * rng.standard_normal(2 * WAVES * n))
    x = torch.from_numpy(x0).to(torch.bfloat16)
    w = torch.from_numpy(w0).to(torch.bfloat16)
    kernel[(1,)](x, w, *extra, **kw)
    got = x.to(torch.float32).numpy()
    want = ref(x0, w0, *extra)
    err = float(np.max(np.abs(got - want) / (np.abs(want) + 1e-2)))
    check(err < 2e-2, f"{name}: NPU result matches numpy (max rel err {err:.2e})")


def reopen(script):
    """Each launched superkernel keeps its hw_context, but no more are held
    than the backend's limit; one whose context was given back opens another
    at its next launch."""
    from triton.backends.amd_triton_npu import driver
    from triton.backends.amd_triton_npu.driver_scope import driver_scope

    print("reopen:", flush=True)
    held = [k for k in driver._live_sessions if k[0] == "superkernel"]
    check(
        0 < len(held) <= driver._MAX_LIVE_SESSIONS,
        f"reopen: {len(held)} hw_contexts held, at most {driver._MAX_LIVE_SESSIONS}",
    )
    driver._release_all_sessions()
    kernel, extra, kwargs, ref, n = CASES["chain"]
    kw = dict(NW=WAVES, D=n, DP=1 << (n - 1).bit_length(), S=script, **kwargs)
    with driver_scope("npu"):
        run("reopen: chain", kernel, extra, kw, ref, n)


def elf_runs(script, direct, tmp):
    """Kernels built as full ELFs (npu_config.output_format): a host
    transfer at a run-time offset, a core given a run-time scalar, transfers
    cores start; each run's scalars written to its scratchpad."""
    from triton.backends.amd_triton_npu import npu_runner
    from triton.backends.amd_triton_npu.config import config_context
    from triton.backends.amd_triton_npu.driver_scope import driver_scope

    # each case must run on an ELF device: the kernels ran as xclbins
    # earlier in this process, and a launch built for one format must not
    # serve another
    opened = []
    init = npu_runner.ElfDevice.__init__

    def counted(self, *a, **k):
        opened.append(self)
        init(self, *a, **k)

    def on_elf(name, before):
        check(len(opened) > before, f"{name}: on an ELF device")

    npu_runner.ElfDevice.__init__ = counted
    try:
        with config_context(output_format="elf"):
            print("elf late_offset:", flush=True)
            n0 = len(opened)
            run_late_offset(direct, True, os.path.join(tmp, "elf_late_offset"))
            on_elf("elf late_offset", n0)
            print("elf core_put:", flush=True)
            n0 = len(opened)
            run_core_put(direct, True, os.path.join(tmp, "elf_core_put"))
            on_elf("elf core_put", n0)
            print("elf table:", flush=True)
            kernel, extra, kwargs, ref, n = CASES["table"]
            kw = dict(NW=WAVES, D=n, DP=1 << (n - 1).bit_length(), S=script, **kwargs)
            n0 = len(opened)
            with driver_scope("npu"):
                run("elf table", kernel, extra, kw, ref, n)
            on_elf("elf table", n0)
    finally:
        npu_runner.ElfDevice.__init__ = init


def main():
    try:
        import pyxrt

        pyxrt.device(0)
        has_npu = True
    except Exception as e:
        print(f"no NPU ({e}): IR checks only")
        has_npu = False
    os.environ.setdefault("AMD_TRITON_NPU_TARGET", "npu2")
    from triton.backends.amd_triton_npu.config import config_context
    from triton.backends.amd_triton_npu.driver_scope import driver_scope

    with tempfile.TemporaryDirectory() as tmp:
        script = os.path.join(tmp, "elementwise.mlir")
        with open(script, "w") as f:
            f.write(ELEMENTWISE)
        direct = os.path.join(tmp, "direct.mlir")
        with open(direct, "w") as f:
            f.write(DIRECT)
        vector = os.path.join(tmp, "vector.mlir")
        with open(vector, "w") as f:
            f.write(VECTOR)
        with config_context(bf16_emulation=False):
            error_checks(script, direct, os.path.join(tmp, "bad"))
            for name in EXPLICIT:
                print(f"{name}:", flush=True)
                run_explicit(name, direct, has_npu, os.path.join(tmp, name))
            print("late_offset:", flush=True)
            run_late_offset(direct, has_npu, os.path.join(tmp, "late_offset"))
            print("core_put:", flush=True)
            run_core_put(direct, has_npu, os.path.join(tmp, "core_put"))
            print("q4gemv:", flush=True)
            run_q4gemv(vector, has_npu, os.path.join(tmp, "q4gemv"))
            print("call:", flush=True)
            run_call(vector, has_npu, os.path.join(tmp, "call"))
            print("extern:", flush=True)
            run_extern(direct, has_npu, os.path.join(tmp, "extern"))
            print("front end:", flush=True)
            run_frontend(direct, os.path.join(tmp, "frontend"))
            print("proj16:", flush=True)
            run_proj16(vector, has_npu, os.path.join(tmp, "proj16"))
            for name, (kernel, extra, kwargs, ref, n) in CASES.items():
                print(f"{name}:", flush=True)
                x = torch.empty(n, dtype=torch.bfloat16)
                w = torch.empty(2 * WAVES * n, dtype=torch.bfloat16)
                dp = 1 << (n - 1).bit_length()
                kw = dict(NW=WAVES, D=n, DP=dp, S=script, **kwargs)
                text = module_text(kernel, (x, w, *extra), kw, os.path.join(tmp, name))
                ir_checks(name, text)
                if has_npu:
                    with driver_scope("npu"):
                        run(name, kernel, extra, kw, ref, n)
            if has_npu:
                reopen(script)
                elf_runs(script, direct, tmp)
    if failures:
        print(f"{failures} check(s) failed")
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
