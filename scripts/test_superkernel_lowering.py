#!/usr/bin/env python3
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Rewrites of a superkernel's AIR module, on small modules written by hand:

  forward copies  a block loaded from a channel and stored unchanged into
                  the kernel's own buffer is one copy
  forwarding      a vector a core writes to a buffer replaces reads of it in
                  the same order; a buffer sent on a channel stays
  placement       herds without `at` go where AIR's placer puts them, around
                  the pinned ones; herds that do not fit are an error
  index casts     a constant cast to index becomes an index constant; a cast
                  from index keeps its type
  herd depth      whether code is a herd's is kept per thread of compilation
  tool args       air.backend's opt_args and llc_args reach aircc as one -Xopt
                  or -Xllc each, commas kept
  call buffers    a buffer only a call reads stays, with the call, through the
                  herds' rewrites; one nothing reads goes; a write before a
                  call is not forwarded to a read after it
  helper args     an out-of-line function's L1 buffer parameters become
                  memref<1xT> pointers, each call passing the buffer itself
  write through   a core's vector writes into a buffer it sends, through a
                  view of it, name the buffer, at the view's offset, so that
                  AIR orders them before the transfers that send the buffer;
                  writes into a buffer nothing sends stay on their views
  rounding        a herd's rounding_mode goes on its vector ops that round
                  to bf16 (truncf, mulf, ...) as arith's roundingmode; float32
                  and scalar ops keep none; an unknown mode is an error

Needs no NPU.

    python3 scripts/test_superkernel_lowering.py
"""

import os
import sys
import threading

try:
    from air.ir import Context, IntegerAttr, Location, Module
    from triton.backends.amd_triton_npu import superkernel as S
    from triton.backends.amd_triton_npu import superkernel_jit as SJ
    from triton.language.extra.air import superkernel as L
except ImportError as e:
    print(f"SKIP: {e}")
    sys.exit(77)

failures = 0


def check(ok, what):
    global failures
    print(f"  {'ok  ' if ok else 'FAIL'} {what}")
    failures += not ok


def herd_module(body):
    return f"""
module {{
  air.channel @c [1]
  func.func @f() {{
    %c1 = arith.constant 1 : index
    air.herd tile (%tx, %ty) in (%sx=%c1, %sy=%c1) {{
      %c0 = arith.constant 0 : index
      %c32 = arith.constant 32 : index
      %pad = arith.constant 0.0 : bf16
{body}
    }}
    return
  }}
}}
"""


def herd_of(module):
    return S._ops_named(module.operation, "air.herd")[0]


def alloc(module, n):
    """The `n`th memref.alloc of the herd."""
    return S._ops_named(herd_of(module), "memref.alloc")[n].results[0]


def forward_copies():
    # A block loaded from a channel's address and stored into the kernel's own
    # buffer unchanged, as triton-shared lowers it.
    text = """
func.func @k(%chan: memref<*xbf16>, %own: memref<*xbf16>) {
  %c0 = arith.constant 0 : index
  %src = memref.reinterpret_cast %chan to offset: [%c0], sizes: [256], strides: [1] : memref<*xbf16> to memref<256xbf16, strided<[1], offset: ?>>
  %dst = memref.reinterpret_cast %own to offset: [0], sizes: [256], strides: [1] : memref<*xbf16> to memref<256xbf16, strided<[1]>>
  %buf = memref.alloc() : memref<256xbf16>
  memref.copy %src, %buf : memref<256xbf16, strided<[1], offset: ?>> to memref<256xbf16>
  %t = bufferization.to_tensor %buf restrict writable : memref<256xbf16> to tensor<256xbf16>
  bufferization.materialize_in_destination %t in writable %dst : (tensor<256xbf16>, memref<256xbf16, strided<[1]>>) -> ()
  return
}
"""
    own = S._Local(256, "bf16", "air.local.0")
    got = S._forward_copies(text, ["chan", own])
    check(
        got.count("memref.copy") == 1
        and "materialize_in_destination" not in got
        and "memref.alloc" not in got,
        "forward copies: a channel load stored into the kernel's buffer is one copy",
    )
    check(
        S._forward_copies(text, ["chan", "ddr"]) == text,
        "forward copies: a kernel without buffers of its own is left as it is",
    )


def forwarding():
    from air.compiler.util import run_transform

    def herds(body):
        m = Module.parse(herd_module("      %f0 = arith.constant 0.0 : f32\n" + body))
        run_transform(Module.parse(S._HERDS), m)
        return m

    write = """
      %buf = memref.alloc() : memref<8x8xf32, 2>
      %cst = arith.constant dense<1.0> : vector<8x8xf32>
      vector.transfer_write %cst, %buf[%c0, %c0] {{in_bounds = [true, true]}} : vector<8x8xf32>, memref<8x8xf32, 2>
"""
    read = """
      %r = vector.transfer_read %buf[%c0, %c0], %f0 {{in_bounds = [true, true]{map}}} : memref<8x8xf32, 2>, vector<8x8xf32>
      %out = memref.alloc() : memref<8x8xf32, 2>
      vector.transfer_write %r, %out[%c0, %c0] {{in_bounds = [true, true]}} : vector<8x8xf32>, memref<8x8xf32, 2>
      air.channel.put @c[%c0] (%out[] [] []) : (memref<8x8xf32, 2>)
"""
    for perm, want, what in (
        ("", True, "a read of the whole buffer takes the written vector"),
        (
            ", permutation_map = affine_map<(d0, d1) -> (d1, d0)>",
            False,
            "a transposed read keeps reading the buffer",
        ),
    ):
        m = herds((write + read).format(map=perm))
        h = herd_of(m)
        reads = S._ops_named(h, "vector.transfer_read")
        check((not reads) == want, f"forwarding: {what}")
        check(
            len(S._ops_named(h, "air.channel.put")) == 1,
            f"forwarding: the sent buffer stays ({what})",
        )
    send = "      air.channel.put @c[%c0] (%buf[] [] []) : (memref<8x8xf32, 2>)\n"
    m = herds(write.format() + send)
    h = herd_of(m)
    check(
        len(S._ops_named(h, "vector.transfer_write")) == 1
        and len(S._ops_named(h, "air.channel.put")) == 1,
        "forwarding: a buffer the core fills and sends stays, with its write",
    )


def placement():
    def seg_module(herds):
        body = "".join(f"""
        air.herd @{name} tile (%tx, %ty) in (%sx=%c{w}, %sy=%c1){attrs} {{
        }}""" for name, w, attrs in herds)
        return f"""
module {{
  func.func @f() {{
    air.launch () in () {{
      air.segment @seg attributes {{x_loc = 0 : i64, y_loc = 2 : i64}} {{
        %c1 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %c8 = arith.constant 8 : index{body}
      }}
    }}
    return
  }}
}}
"""

    def places(m):
        return {
            str(h.attributes["sym_name"]).strip('"'): (
                IntegerAttr(h.attributes["x_loc"]).value,
                IntegerAttr(h.attributes["y_loc"]).value,
            )
            for h in S._ops_named(m.operation, "air.herd")
        }

    pinned = " attributes {x_loc = 0 : i64, y_loc = 2 : i64}"
    m = Module.parse(seg_module([("p", 2, pinned), ("q", 2, "")]))
    seg = S._ops_named(m.operation, "air.segment")[0]
    S._place_herds(m, seg, "npu2")
    got = places(m)
    check(
        got["p"] == (0, 2)
        and got["q"][1] in range(2, 6)
        and got["q"][0] + 2 <= 8
        and got["q"] not in ((0, 2), (1, 2)),
        f"placement: a herd without `at` goes beside the pinned one ({got})",
    )
    m = Module.parse(seg_module([("p", 2, pinned)]))
    seg = S._ops_named(m.operation, "air.segment")[0]
    S._place_herds(m, seg, "npu1")
    check(places(m) == {"p": (0, 2)}, "placement: pinned herds need no array")
    m = Module.parse(seg_module([(f"h{i}", 8, "") for i in range(5)]))
    seg = S._ops_named(m.operation, "air.segment")[0]
    try:
        S._place_herds(m, seg, "npu2")
        failed = False
    except Exception:
        failed = True
    check(failed, "placement: herds that do not fit are an error")


def index_casts():
    text = """
module {
  func.func @f() -> (index, i32) {
    %a = arith.constant 7 : i32
    %b = arith.constant 9 : index
    %ai = arith.index_cast %a : i32 to index
    %bi = arith.index_cast %b : index to i32
    return %ai, %bi : index, i32
  }
}
"""
    m = Module.parse(text)
    S._fold_constant_casts(m.operation, m.operation)
    casts = S._ops_named(m.operation, "arith.index_cast")
    check(
        len(casts) == 1 and str(casts[0].results[0].type) == "i32",
        "index casts: only the cast to index is folded",
    )
    check(m.operation.verify(), "index casts: the module verifies")


def herd_depth():
    entered, checked = threading.Event(), threading.Event()
    seen = []

    def in_herd():
        token = L._HERD.set(L._HERD.get() + 1)
        entered.set()
        checked.wait()
        L._HERD.reset(token)

    def outside():
        entered.wait()
        seen.append(L._in_herd())
        checked.set()

    threads = [threading.Thread(target=f) for f in (in_herd, outside)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    check(seen == [False], "herd depth: another thread is not in the herd")


def tool_args():
    gep = (
        "--passes-ep-optimizer-last=function(separate-const-offset-from-gep,early-cse)"
    )
    opts = {
        k: L._backend_text(k, v)
        for k, v in dict(
            opt_args=[gep, "-b"],
            llc_args="--c",
            stack_size=4096,
            channel_multiplexing=["L1", "L2"],
        ).items()
    }
    check(
        opts["channel_multiplexing"] == "L1,L2",
        "tool args: other lists still joined by commas",
    )
    check(
        L._backend_text("opt_args", None) is None,
        "tool args: an option not given has no text",
    )
    args = SJ._aircc_options(opts)["extra_args"]
    check(
        [a for a in args if a.startswith("-X")]
        == [f"-Xopt={gep}", "-Xopt=-b", "-Xllc=--c"],
        "tool args: one -Xopt/-Xllc each, in order, commas kept",
    )
    trace = dict(trace_size=8192, trace_offset=64, trace_tiles=["0:2", "3:5"])
    args = SJ._aircc_options({k: L._backend_text(k, v) for k, v in trace.items()})
    check(
        args["extra_args"]
        == ("--trace-size=8192", "--trace-offset=64", "--trace-tiles=0:2,3:5"),
        "trace: the tiles go to aircc's --trace-tiles after the size",
    )
    args = SJ._aircc_options({"trace_tiles": "0:2"})["extra_args"]
    check(args == (), "trace: no tiles without a trace size")


def elf_parameters():
    """An ELF superkernel's run-time scalars reach its scratchpad as AIR's
    XRTBackend writes them: a core's parameter from the sequence argument
    air_params.txt names, a transfer offset's from its name; the scalars
    being the sequence's arguments after its buffers."""
    import tempfile

    from air.backend.xrt import _HostSide
    from triton.backends.amd_triton_npu.npu_runner import ElfDevice

    with tempfile.TemporaryDirectory() as d:
        host = os.path.join(d, "air_project", "host")
        os.makedirs(host)
        with open(os.path.join(host, "air_params.txt"), "w") as f:
            f.write("__air_param_lm_0 4 1 0\n")
        params = os.path.join(d, "params.txt")
        off = "__air_param_argoff_5_x64_m8"
        # a second command, whose parameter is set from an argument (7)
        # command k does not have
        off_j = "__air_param_argoff_7_x4_p0"
        with open(params, "w") as f:
            f.write(f"3 3\n__air_param_lm_0 0 i32 core - -\n{off} 1 i32 addr 0 99\n")
            f.write(f"{off_j} 2 i32 addr 0 99\n")
            f.write(f"0\n2\nmain:k 2 __air_param_lm_0 {off}\nmain:j 1 {off_j}\n")
        from triton.backends.amd_triton_npu.npu_runner import parse_params

        dev = object.__new__(ElfDevice)
        dev.nargs, dev.host, dev.params = 4, _HostSide(host), params
        dev.commands = parse_params(params)[1]
        check(
            dev.parameters((3, 2), "main:k")
            == [("__air_param_lm_0", 3), (off, 2 * 64 - 8)],
            "elf: each parameter from its scalar, scaled and offset",
        )
        check(
            dev.parameters((0, 0, 0, 5), "main:j") == [(off_j, 20)],
            "elf: a command's parameters only, another's argument not needed",
        )
        elf_scratchpad(params, off, off_j)


def elf_scratchpad(params, off, off_j):
    """npu_runner's params.txt reader and the scratchpad it writes through
    pyxrt (as mlir-aie's ParameterScratchpad encodes it): a core parameter
    shifted left by 2, an addr one as is and checked against its range; a
    command's scratchpad holds only its parameters."""
    import numpy as np
    from triton.backends.amd_triton_npu.npu_runner import Scratchpad, parse_params

    p, cmds = parse_params(params)
    check(
        p
        == {
            "__air_param_lm_0": (0, "core", None),
            off: (1, "addr", (0, 99)),
            off_j: (2, "addr", (0, 99)),
        }
        and cmds == {"main:k": ["__air_param_lm_0", off], "main:j": [off_j]},
        "elf: params.txt's parameters and each command's",
    )

    class Bo:
        def __init__(self):
            self.words, self.synced = np.zeros(4, np.uint32), 0

        def map(self):
            return self.words

        def sync(self, _):
            self.synced += 1

    class Run:
        bo = Bo()

        def get_ctrl_scratchpad_bo(self):
            return self.bo

    # no XRT: the sync's direction from a stand-in for pyxrt
    import types

    from triton.backends.amd_triton_npu import npu_runner as NR

    fake = types.SimpleNamespace(
        xclBOSyncDirection=types.SimpleNamespace(XCL_BO_SYNC_BO_TO_DEVICE=0)
    )
    saved, NR._xrt = NR._xrt, lambda: fake
    try:
        run = Run()
        pad = Scratchpad(run, params, "main:k")
        pad.write("__air_param_lm_0", 3)
        pad.write(off, 99)
        pad.sync()
        check(
            list(run.bo.words[:2]) == [12, 99] and run.bo.synced == 1,
            "elf: a core parameter shifted by 2, an addr one as is",
        )
        try:
            pad.write(off_j, 1)
            check(False, "elf: another command's parameter is refused")
        except KeyError:
            pass
        try:
            pad.write(off, 100)
            check(False, "elf: an addr parameter past its range is refused")
        except ValueError:
            pass
        try:
            Scratchpad(run, params, "main:other")
            check(False, "elf: a command params.txt does not have is refused")
        except ValueError:
            pass
    finally:
        NR._xrt = saved


def call_buffers():
    from air.compiler.util import run_transform

    def module(body):
        return Module.parse(
            """
module {
  func.func private @use(memref<8xf32, 2>)
  func.func private @use2(memref<8xf32, 2>, memref<4xf32, strided<[1], offset: 2>, 2>)
  func.func private @get(memref<8xf32, 2>) -> f32
  func.func @f() {
    %c1 = arith.constant 1 : index
    air.herd tile (%tx, %ty) in (%sx=%c1, %sy=%c1) {
      %c0 = arith.constant 0 : index
      %x = arith.constant 1.0 : f32
      %buf = memref.alloc() : memref<8xf32, 2>
      memref.store %x, %buf[%c0] : memref<8xf32, 2>
"""
            + body
            + """
    }
    return
  }
}
"""
        )

    def herds(m):
        S._hide_call_buffers(m.operation)
        run_transform(Module.parse(S._HERDS), m)
        S._unhide_call_buffers(m.operation)
        h = herd_of(m)
        casts = S._ops_named(h, "builtin.unrealized_conversion_cast")
        marks = S._ops_named(h, S._CALL_BUFFER)
        return h, not casts and not marks and m.operation.verify()

    def owners(op):
        return [v.owner.name for v in op.operands]

    m = module("""
      func.call @use(%buf) : (memref<8xf32, 2>) -> ()
      %dead = memref.alloc() : memref<8xf32, 2>
      memref.store %x, %dead[%c0] : memref<8xf32, 2>
""")
    h, clean = herds(m)
    calls = S._ops_named(h, "func.call")
    check(
        len(calls) == 1
        and owners(calls[0]) == ["memref.alloc"]
        and len(S._ops_named(h, "memref.alloc")) == 1,
        "call buffers: a buffer only a call reads stays, and the call takes it;"
        " one nothing reads goes",
    )
    check(clean, "call buffers: no cast is left, and the module verifies")

    # The buffer twice in one call, once through a view.
    m = module("""
      %v = memref.subview %buf[2] [4] [1] : memref<8xf32, 2> to memref<4xf32, strided<[1], offset: 2>, 2>
      func.call @use2(%buf, %v) : (memref<8xf32, 2>, memref<4xf32, strided<[1], offset: 2>, 2>) -> ()
""")
    h, clean = herds(m)
    calls = S._ops_named(h, "func.call")
    check(
        len(calls) == 1 and owners(calls[0]) == ["memref.alloc", "memref.subview"],
        "call buffers: a buffer a call takes twice, once through a view, stays",
    )
    check(clean, "call buffers: no cast is left after a call taking two")

    # A call with a result is one the erasure keeps already: left as it is.
    m = module("""
      %r = func.call @get(%buf) : (memref<8xf32, 2>) -> f32
      memref.store %r, %buf[%c0] : memref<8xf32, 2>
""")
    S._hide_call_buffers(m.operation)
    call = S._ops_named(herd_of(m), "func.call")[0]
    check(
        owners(call) == ["memref.alloc"],
        "call buffers: a call with a result is not given casts",
    )

    # A vector written before the call is not forwarded past it to a read
    # after it: the call may write the buffer.
    m = module("""
      %w = arith.constant dense<2.0> : vector<8xf32>
      vector.transfer_write %w, %buf[%c0] {in_bounds = [true]} : vector<8xf32>, memref<8xf32, 2>
      func.call @use(%buf) : (memref<8xf32, 2>) -> ()
      %r = vector.transfer_read %buf[%c0], %x {in_bounds = [true]} : memref<8xf32, 2>, vector<8xf32>
      vector.transfer_write %r, %buf[%c0] {in_bounds = [true]} : vector<8xf32>, memref<8xf32, 2>
      func.call @use(%buf) : (memref<8xf32, 2>) -> ()
""")
    h, clean = herds(m)
    check(
        len(S._ops_named(h, "vector.transfer_read")) == 1,
        "call buffers: a write before a call is not forwarded to a read after it",
    )
    check(clean, "call buffers: no marker is left after a forwarding check")

    # Casts not made here are not undone.
    m = module("""
      %c = builtin.unrealized_conversion_cast %buf : memref<8xf32, 2> to memref<8xf32, 2>
      func.call @use(%c) : (memref<8xf32, 2>) -> ()
""")
    S._hide_call_buffers(m.operation)
    S._unhide_call_buffers(m.operation)
    call = S._ops_named(herd_of(m), "func.call")[0]
    check(
        owners(call) == ["builtin.unrealized_conversion_cast"],
        "call buffers: a herd's own cast stays",
    )


def helper_args():
    print("helper args")
    m = Module.parse("""
module {
  func.func private @h(%a: memref<*xf32, 2 : i32>, %n: i32) attributes {air.core_helper} {
    %c0 = arith.constant 0 : index
    %v = memref.reinterpret_cast %a to offset: [4], sizes: [4], strides: [1] : memref<*xf32, 2 : i32> to memref<4xf32, strided<[1], offset: 4>, 2 : i32>
    %x = arith.constant 1.0 : f32
    memref.store %x, %v[%c0] : memref<4xf32, strided<[1], offset: 4>, 2 : i32>
    return
  }
  func.func @f(%n: i32) {
    %c1 = arith.constant 1 : index
    air.herd tile (%tx, %ty) in (%sx=%c1, %sy=%c1) args(%k=%n) : i32 {
      %buf = memref.alloc() : memref<16xf32, 2 : i32>
      %s = memref.memory_space_cast %buf : memref<16xf32, 2 : i32> to memref<16xf32>
      %u = memref.cast %s : memref<16xf32> to memref<*xf32>
      %l = memref.memory_space_cast %u : memref<*xf32> to memref<*xf32, 2 : i32>
      func.call @h(%l, %k) : (memref<*xf32, 2 : i32>, i32) -> ()
    }
    return
  }
}
""")
    S._rank_helper_args(m)
    text = str(m)
    check(
        "@h(%arg0: memref<1xf32, 2 : i32>, %arg1: i32)" in text,
        "helper args: an unranked L1 parameter becomes memref<1xf32> (a pointer)",
    )
    call = S._ops_named(herd_of(m), "func.call")[0]
    rc = call.operands[0].owner
    check(
        rc.name == "memref.reinterpret_cast"
        and rc.operands[0].owner.name == "memref.alloc",
        "helper args: the call passes the core's buffer itself, from its start",
    )
    check(
        "memref<*x" not in text.split("func.func @f", 1)[1],
        "helper args: the casts to an unranked memref are gone from the caller",
    )
    m.operation.verify()
    check(True, "helper args: the module verifies")


def bd_wraps():
    """A transfer's dimensions longer than a BD wrap (1023) split until each
    fits: the contiguous one into a multiple of the alignment, its offset
    kept on the innermost piece; a size with no factor left whole."""
    import numpy as np

    W = S._bd_wraps
    o, n, st = W([5], [1048576], [1], "z", 4)
    check(
        all(v <= S.BD_WRAP for v in n)
        and int(np.prod(n)) == 1048576
        and o[-1] == 5
        and all(v == "z" for v in o[:-1])
        and st[-1] == 1
        and n[-1] % 4 == 0,
        f"bd wraps: 1M contiguous elements split until each wrap fits: {n} {st}",
    )
    # each piece's stride is the product of the sizes inside it
    check(
        all(st[k] == st[k + 1] * n[k + 1] for k in range(len(n) - 1)),
        "bd wraps: outer strides step over the inner pieces",
    )
    o, n, st = W([0, 3], [8, 2048], [2048, 1], "z", 2)
    check(
        (o, n, st) == ([0, "z", 3], [8, 4, 512], [2048, 512, 1]),
        f"bd wraps: a short dimension kept, a long one split: {o} {n} {st}",
    )
    check(
        W([0], [1031], [1], "z", 1) == ([0], [1031], [1]),
        "bd wraps: a prime size past the limit left for aircc to report",
    )


def write_through():
    text = """
module {
  air.channel @c [1]
  func.func @k(%arg: memref<64xbf16, 2 : i32>, %i: index) {
    %c1 = arith.constant 1 : index
    air.herd tile (%tx, %ty) in (%sx=%c1, %sy=%c1) args(%a=%arg, %d=%i) : memref<64xbf16, 2 : i32>, index {
      %c0 = arith.constant 0 : index
      %v = arith.constant dense<1.0> : vector<16xbf16>
      %m = arith.constant dense<true> : vector<16xi1>
      %y = memref.alloc() : memref<64xbf16, 2 : i32>
      %s = memref.reinterpret_cast %y to offset: [32], sizes: [16], strides: [1] : memref<64xbf16, 2 : i32> to memref<16xbf16, strided<[1], offset: 32>, 2 : i32>
      %t = memref.reinterpret_cast %y to offset: [%d], sizes: [16], strides: [1] : memref<64xbf16, 2 : i32> to memref<16xbf16, strided<[1], offset: ?>, 2 : i32>
      %u = memref.reinterpret_cast %a to offset: [16], sizes: [16], strides: [1] : memref<64xbf16, 2 : i32> to memref<16xbf16, strided<[1], offset: 16>, 2 : i32>
      %w = memref.reinterpret_cast %y to offset: [0], sizes: [16], strides: [2] : memref<64xbf16, 2 : i32> to memref<16xbf16, strided<[2]>, 2 : i32>
      vector.transfer_write %v, %s[%c0] {in_bounds = [true]} : vector<16xbf16>, memref<16xbf16, strided<[1], offset: 32>, 2 : i32>
      vector.transfer_write %v, %t[%c0] {in_bounds = [true]} : vector<16xbf16>, memref<16xbf16, strided<[1], offset: ?>, 2 : i32>
      vector.transfer_write %v, %s[%c0], %m {in_bounds = [true]} : vector<16xbf16>, memref<16xbf16, strided<[1], offset: 32>, 2 : i32>
      vector.transfer_write %v, %u[%c0] {in_bounds = [true]} : vector<16xbf16>, memref<16xbf16, strided<[1], offset: 16>, 2 : i32>
      vector.transfer_write %v, %w[%c0] {in_bounds = [true]} : vector<16xbf16>, memref<16xbf16, strided<[2]>, 2 : i32>
      %c8 = arith.constant 8 : index
      vector.transfer_write %v, %s[%c8] {in_bounds = [false]} : vector<16xbf16>, memref<16xbf16, strided<[1], offset: 32>, 2 : i32>
      air.channel.put @c[%c0] (%y[] [] []) : (memref<64xbf16, 2 : i32>)
      %z = memref.alloc() : memref<64xbf16, 2 : i32>
      %r = memref.reinterpret_cast %z to offset: [32], sizes: [16], strides: [1] : memref<64xbf16, 2 : i32> to memref<16xbf16, strided<[1], offset: 32>, 2 : i32>
      vector.transfer_write %v, %r[%c0] {in_bounds = [true]} : vector<16xbf16>, memref<16xbf16, strided<[1], offset: 32>, 2 : i32>
    }
    return
  }
}
"""
    m = Module.parse(text)
    S._write_through_buffers(m)
    writes = S._ops_named(herd_of(m), "vector.transfer_write")
    base = [w for w in writes if w.operands[1].owner.name == "memref.alloc"]
    check(
        len(base) == 2,
        "write through: unmasked writes through unit-stride views of the "
        "core's buffer write the buffer",
    )
    clipped = [
        w
        for w in writes
        if w.operands[1].owner.name == "memref.reinterpret_cast"
        and "false" in str(w.attributes["in_bounds"])
    ]
    check(
        len(clipped) == 1,
        "write through: a write not known in bounds stays on its view, "
        "which clips it",
    )
    at = [S._linear(w.operands[2]) for w in base]
    check(
        at[0] == (32, [])
        and at[1][0] == 0
        and len(at[1][1]) == 1
        and at[1][1][0][1] == 1,
        "write through: at the view's offset, constant or run-time",
    )
    others = [w.operands[1].owner.name for w in writes if w not in base]
    check(
        others.count("memref.reinterpret_cast") == 5,
        "write through: a masked write, a view of a buffer the herd is passed, "
        "a strided view, one not known in bounds and a view of a buffer no "
        "transfer reads are left as they are",
    )


def rounding():
    print("rounding")
    m = Module.parse(
        herd_module("""      %a = arith.constant dense<1.5> : vector<32xf32>
      %t = arith.truncf %a : vector<32xf32> to vector<32xbf16>
      %p = arith.mulf %t, %t : vector<32xbf16>
      %q = arith.mulf %a, %a : vector<32xf32>
      %s = arith.constant 2.5 : f32
      %u = arith.truncf %s : f32 to bf16""")
    )
    S._round_bf16_results(m, "downward")
    ops = {n: S._ops_named(herd_of(m), n) for n in ("arith.truncf", "arith.mulf")}
    mode = lambda o: (  # noqa: E731
        str(o.attributes["roundingmode"]) if "roundingmode" in o.attributes else None
    )
    tv, ts = ops["arith.truncf"]
    mb, mf = ops["arith.mulf"]
    check(mode(tv) is not None, "a vector truncf to bf16 takes the mode")
    check(mode(mb) is not None, "a bf16 vector mulf takes the mode")
    check(mode(mf) is None, "a float32 vector mulf keeps none")
    check(mode(ts) is None, "a scalar truncf keeps none")
    m.operation.verify()
    check("downward" in str(m), "the module prints arith's downward mode")
    try:
        L._ROUNDING_MODES.index("floor")
        check(False, "floor is not a mode")
    except ValueError:
        check(True, "an unknown mode is no mode")


def main():
    with Context() as ctx, Location.unknown():
        ctx.allow_unregistered_dialects = True
        forward_copies()
        forwarding()
        placement()
        index_casts()
        call_buffers()
        write_through()
        bd_wraps()
        rounding()
        helper_args()
    herd_depth()
    tool_args()
    elf_parameters()
    if failures:
        print(f"{failures} check(s) failed")
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
