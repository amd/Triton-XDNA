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
  channel index   `ty - 1` in a channel's address is index ty - 1; a
                  constant index of 200 is index 200, with no dest; a
                  constant -1 is an error
  copy forwarding a core's reads of a copied buffer read its source while
                  nothing writes the source, and the copy goes; a value
                  computed into a buffer only copied out is computed where
                  it goes (its alloc moved ahead of the producer if made
                  after it); a copy out of the buffer itself, a write of the
                  source before the read, and a helper's arguments not known
                  distinct keep the copy; so does a loop writing the source
                  at another offset than it reads the copy
  nested copies   the same inside a loop of the herd
  bf16 max        truncf(max(extf a, extf b)) is a bf16 max; a constant
                  bf16 cannot hold keeps the float32 max
  index loops     an i32 loop with run-time bounds is an index loop, its
                  bounds affine.apply of the ints; no unused arithmetic stays
  herd operands   a herd's operands in the order of the func's arguments
  ddr sizes       a host transfer of a run-time size reads its buffer
                  through a cast to the buffer's size; a transfer of
                  constant sizes, and one on no buffer of the func, keep the
                  unranked buffer
  helper types    a helper's parameter passed and read as a whole buffer
                  takes its type, one read through a part of it stays a
                  pointer; noalias when every call passes distinct buffers;
                  helpers kept out of line, internal, for size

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


def channel_indices():
    from air.ir import InsertionPoint

    m = Module.parse("""
module {
  func.func @f(%ty: index) {
    %c16 = arith.constant 16 : index
    %a = arith.muli %ty, %c16 : index
    %o = arith.subi %a, %c16 : index
    return
  }
}
""")
    block = m.body.operations[0].regions[0].blocks[0]
    ty = block.arguments[0]
    off = S._ops_named(m.operation, "arith.subi")[0].results[0]
    c = S._Channel("c", [4], None, None, None)
    with InsertionPoint.at_block_terminator(block):
        (i,), dest = S._channel_indices(c, off, 16)
        (k,), kdest = S._channel_indices(c, 200 * 16, 16)
        try:
            S._channel_indices(c, -16, 16)
            negative = ""
        except ValueError as e:
            negative = str(e)
    const, terms = S._linear(i)
    check(
        const == -1 and len(terms) == 1 and terms[0] == (ty, 1) and dest is None,
        "channel index: `ty - 1` is index ty - 1",
    )
    check(
        "more indices than its rank" in negative,
        "channel index: a constant -1 is no channel index: an error",
    )
    check(
        S._linear(k) == (200, []) and kdest is None,
        f"channel index: a constant 200 is index 200, no dest "
        f"(got {S._linear(k)}, dest {kdest and S._linear(kdest)})",
    )


def ew_module(body, helpers=""):
    """A module of a herd of `body` and the functions `helpers`, with the
    constants loop_text's loops use."""
    return Module.parse(f"""
module {{
  air.channel @c [1]
{helpers}
  func.func @f() {{
    %c1 = arith.constant 1 : index
    air.herd tile (%tx, %ty) in (%sx=%c1, %sy=%c1) {{
      %c0 = arith.constant 0 : index
      %c16 = arith.constant 16 : index
      %c32 = arith.constant 32 : index
      %pad = arith.constant 0.0 : bf16
{body}
    }}
    return
  }}
}}
""")


_loops = [0]  # loops made, for SSA names of their own


def loop_text(
    src,
    dst,
    op="copy",
    st="memref<32xbf16, 2>",
    dt="memref<32xbf16, 2>",
    lo="%c0",
    hi="%c32",
):
    """An elementwise loop over [lo, hi) (of 0, 16, 32) by 16: dst = src
    (`op` "copy"), src + src ("twice") or a constant ("fill", src unused)."""
    n = _loops[0] = _loops[0] + 1
    view = "memref<16xbf16, strided<[1], offset: ?>, 2>"
    read = f"""
        %s{n} = memref.subview {src}[%i{n}] [16] [1] : {st} to {view}
        %v{n} = vector.transfer_read %s{n}[%c0], %pad {{in_bounds = [true]}} : {view}, vector<16xbf16>"""
    val = {
        "copy": (read, f"%v{n}"),
        "twice": (
            read + f"\n        %w{n} = arith.addf %v{n}, %v{n} : vector<16xbf16>",
            f"%w{n}",
        ),
        "fill": (
            f"\n        %w{n} = arith.constant dense<1.0> : vector<16xbf16>",
            f"%w{n}",
        ),
    }[op]
    return f"""      scf.for %i{n} = {lo} to {hi} step %c16 {{{val[0]}
        %d{n} = memref.subview {dst}[%i{n}] [16] [1] : {dt} to {view}
        vector.transfer_write {val[1]}, %d{n}[%c0] {{in_bounds = [true]}} : vector<16xbf16>, {view}
      }}
"""


def buf(name, n=32):
    return f"      {name} = memref.alloc() : memref<{n}xbf16, 2>\n"


def get(name, n=32):
    return f"      air.channel.get @c[%c0] ({name}[] [] []) : (memref<{n}xbf16, 2>)\n"


def put(name, n=32):
    return f"      air.channel.put @c[%c0] ({name}[] [] []) : (memref<{n}xbf16, 2>)\n"


def verifies(m):
    try:
        return m.operation.verify()
    except Exception as e:
        print(f"    {str(e).splitlines()[0:2]}")
        return False


def reads_of(op):
    return [r.operands[0] for r in S._ops_named(op, "vector.transfer_read")]


def writes_of(op):
    return [w.operands[1] for w in S._ops_named(op, "vector.transfer_write")]


def copy_forwarding():
    print("copy forwarding")

    def run(body, helpers=""):
        m = ew_module(body, helpers)
        S._core_vector_code(m)
        return m, herd_of(m)

    # (a) a loaded value: the read of the copy reads the source
    m, h = run(
        buf("%a")
        + get("%a")
        + buf("%t")
        + loop_text("%a", "%t")
        + buf("%o")
        + loop_text("%t", "%o", "twice")
        + put("%o")
    )
    allocs = [o.results[0] for o in S._ops_named(h, "memref.alloc")]
    loops = S._ops_named(h, "scf.for")
    check(
        len(allocs) == 2 and len(loops) == 1 and reads_of(loops[0]) == [allocs[0]],
        "copy forwarding: a read of a copy reads its source, the copy and its "
        "buffer go",
    )
    check(verifies(m), "copy forwarding: the module verifies")

    # (b) the source written between the copy and the read
    m, h = run(
        buf("%a")
        + get("%a")
        + buf("%t")
        + loop_text("%a", "%t")
        + loop_text("%a", "%a", "twice")
        + buf("%o")
        + loop_text("%t", "%o", "twice")
        + put("%o")
    )
    allocs = [o.results[0] for o in S._ops_named(h, "memref.alloc")]
    loops = S._ops_named(h, "scf.for")
    check(
        len(allocs) == 3 and len(loops) == 3 and reads_of(loops[2]) == [allocs[1]],
        "copy forwarding: a source written before the read keeps the copy",
    )

    # (c) a stored value: the producer writes the destination, which is
    # allocated before it, or after it (the producer cannot write a buffer
    # not yet allocated)
    for d_first in (True, False):
        where = "before" if d_first else "after"
        m, h = run(
            buf("%a")
            + get("%a")
            + buf("%t")
            + (buf("%d") if d_first else "")
            + loop_text("%a", "%t", "twice")
            + ("" if d_first else buf("%d"))
            + loop_text("%t", "%d")
            + put("%d")
        )
        d = S._ops_named(h, "air.channel.put")[0].operands[-1]
        loops = S._ops_named(h, "scf.for")
        check(
            len(S._ops_named(h, "memref.alloc")) == 2
            and len(loops) == 1
            and writes_of(loops[0]) == [d],
            "copy forwarding: a value only copied out is computed into the "
            f"destination, the copy goes (destination allocated {where})",
        )
        check(
            verifies(m),
            f"copy forwarding: the module verifies (destination allocated {where})",
        )

    # (d) a copy out of a view of the temporary itself
    tv = "memref<32xbf16, strided<[1], offset: 32>, 2>"
    m, h = run(
        buf("%t", 64)
        + get("%t", 64)
        + "      %tv = memref.subview %t[32] [32] [1] : memref<64xbf16, 2> to "
        + tv
        + "\n"
        + loop_text("%tv", "%t", st=tv, dt="memref<64xbf16, 2>")
        + buf("%o")
        + loop_text("%t", "%o", "twice", st="memref<64xbf16, 2>")
        + put("%o")
    )
    loops = S._ops_named(h, "scf.for")
    t = S._ops_named(h, "memref.alloc")[0].results[0]
    check(
        len(loops) == 2
        and [r.owner.name for r in reads_of(loops[0])] == ["memref.subview"]
        and reads_of(loops[1]) == [t],
        "copy forwarding: a copy out of a view of its own buffer stays",
    )

    # (e) a helper's two buffer arguments, written between the copy and the
    # read: may be one buffer unless the helper says they are distinct
    def helper(noalias):
        attrs = "air.core_helper" + (", air.noalias_args" if noalias else "")
        body = (
            buf("%t")
            + loop_text("%x", "%t")
            + loop_text("", "%y", "fill")
            + loop_text("%t", "%y", "twice")
        )
        return f"""
  func.func private @h(%x: memref<32xbf16, 2>, %y: memref<32xbf16, 2>) attributes {{{attrs}}} {{
    %c0 = arith.constant 0 : index
    %c16 = arith.constant 16 : index
    %c32 = arith.constant 32 : index
    %pad = arith.constant 0.0 : bf16
{body}    return
  }}
"""

    for noalias, want, what in (
        (False, False, "arguments not known distinct keep the copy"),
        (True, True, "distinct arguments: the read reads the source"),
    ):
        m = ew_module("", helper(noalias))
        S._core_vector_code(m)
        f = next(
            o
            for o in S._ops_named(m.operation, "func.func")
            if "air.core_helper" in o.attributes
        )
        x = f.regions[0].blocks[0].arguments[0]
        forwarded = not S._ops_named(f, "memref.alloc") and reads_of(
            S._ops_named(f, "scf.for")[-1]
        ) == [x]
        check(forwarded == want, f"copy forwarding: a helper's {what}")

    # (f) the read loop writes the source at another offset than the copy
    # read it: reading the source there would read elements already written
    a0 = "memref<32xbf16, strided<[1]>, 2>"
    a1 = "memref<32xbf16, strided<[1], offset: 16>, 2>"
    m, h = run(
        buf("%a", 64)
        + get("%a", 64)
        + f"      %a0 = memref.subview %a[0] [32] [1] : memref<64xbf16, 2> to {a0}\n"
        + f"      %a1 = memref.subview %a[16] [32] [1] : memref<64xbf16, 2> to {a1}\n"
        + buf("%t")
        + loop_text("%a0", "%t", st=a0)
        + loop_text("%t", "%a1", "twice", dt=a1)
        + put("%a", 64)
    )
    t = [
        o
        for o in S._ops_named(h, "memref.alloc")
        if "32xbf16" in str(o.results[0].type)
    ]
    check(
        len(t) == 1 and len(S._ops_named(h, "scf.for")) == 2,
        "copy forwarding: a loop writing the source at another offset keeps "
        "the copy",
    )

    # (g) a copy of part of the temporary: a read of all of it reads the
    # temporary's own values past the copy; a read inside the copy forwards
    for rd_hi, want, what in (
        ("%c32", False, "a read past a partial copy keeps reading the temporary"),
        ("%c16", True, "a read within a partial copy reads the source"),
    ):
        m, h = run(
            buf("%a")
            + get("%a")
            + buf("%t")
            + get("%t")
            + loop_text("%a", "%t", hi="%c16")
            + buf("%o")
            + get("%o")
            + loop_text("%t", "%o", "twice", hi=rd_hi)
            + put("%o")
        )
        a = S._ops_named(h, "memref.alloc")[0].results[0]
        last = S._ops_named(h, "scf.for")[-1]
        check((reads_of(last) == [a]) == want, f"copy forwarding: {what}")

    # (h) a stored value copied out in part: the producer writes all of the
    # temporary, the copy half of the destination
    m, h = run(
        buf("%a")
        + get("%a")
        + buf("%t")
        + buf("%d")
        + get("%d")
        + loop_text("%a", "%t", "twice")
        + loop_text("%t", "%d", hi="%c16")
        + put("%d")
    )
    check(
        len(S._ops_named(h, "scf.for")) == 2,
        "copy forwarding: a partial copy of a stored value stays",
    )

    # (i) the temporary written again only in part after the copy: the
    # producer's other elements are still read
    m, h = run(
        buf("%a")
        + get("%a")
        + buf("%t")
        + buf("%d")
        + loop_text("%a", "%t", "twice")
        + loop_text("%t", "%d")
        + loop_text("", "%t", "fill", hi="%c16")
        + buf("%o")
        + loop_text("%t", "%o", "twice")
        + put("%d")
        + put("%o")
    )
    t = S._ops_named(h, "memref.alloc")[1].results[0]
    loops = S._ops_named(h, "scf.for")
    check(
        len(loops) == 4 and writes_of(loops[0]) == [t],
        "copy forwarding: a temporary rewritten in part after the copy keeps "
        "its producer",
    )


def nested_copies():
    print("nested copies")
    body = (
        buf("%a")
        + get("%a")
        + buf("%t")
        + loop_text("%a", "%t")
        + buf("%o")
        + loop_text("%t", "%o", "twice")
        + put("%o")
    )
    inner = "".join("  " + line + "\n" for line in body.splitlines())
    m = ew_module("      scf.for %j = %c0 to %c32 step %c16 {\n" + inner + "      }\n")
    S._core_vector_code(m)
    h = herd_of(m)
    outer = [
        o for o in S._ops_named(h, "scf.for") if o.parent.operation.name == "air.herd"
    ]
    allocs = [o.results[0] for o in S._ops_named(h, "memref.alloc")]
    inner_loops = S._ops_named(outer[0], "scf.for") if outer else []
    check(
        len(outer) == 1
        and len(allocs) == 2
        and len(inner_loops) == 1
        and reads_of(inner_loops[0]) == [allocs[0]],
        "nested copies: a copy in a loop of the herd is forwarded",
    )
    check(verifies(m), "nested copies: the module verifies")


def bf16_minmax():
    print("bf16 max")

    def run(const=None):
        # max(extf x, extf y), or max(extf x, const), truncated to bf16
        k = (
            f"""
      %k = arith.constant dense<{const}> : vector<16xf32>"""
            if const
            else ""
        )
        m = Module.parse(
            herd_module(
                f"""      %a = memref.alloc() : memref<16xbf16, 2>
      %b = memref.alloc() : memref<16xbf16, 2>
      %x = vector.transfer_read %a[%c0], %pad {{in_bounds = [true]}} : memref<16xbf16, 2>, vector<16xbf16>
      %y = vector.transfer_read %b[%c0], %pad {{in_bounds = [true]}} : memref<16xbf16, 2>, vector<16xbf16>
      %ex = arith.extf %x : vector<16xbf16> to vector<16xf32>
      %ey = arith.extf %y : vector<16xbf16> to vector<16xf32>{k}
      %m = arith.maximumf %ex, {"%k" if const else "%ey"} : vector<16xf32>
      %r = arith.truncf %m : vector<16xf32> to vector<16xbf16>
      vector.transfer_write %r, %a[%c0] {{in_bounds = [true]}} : vector<16xbf16>, memref<16xbf16, 2>"""
            )
        )
        h = herd_of(m)
        S._narrow_bf16_minmax(h.regions[0].blocks[0])
        maxes = S._ops_named(h, "arith.maximumf")
        types = [str(o.results[0].type) for o in maxes]
        return m, h, types

    m, h, types = run()
    check(
        types == ["vector<16xbf16>"]
        and not S._ops_named(h, "arith.extf")
        and not S._ops_named(h, "arith.truncf"),
        "bf16 max: truncf(max(extf a, extf b)) is one bf16 max",
    )
    check(verifies(m), "bf16 max: the module verifies")
    m, h, types = run("0.1")
    check(
        types == ["vector<16xf32>"] and len(S._ops_named(h, "arith.truncf")) == 1,
        "bf16 max: a constant bf16 cannot hold keeps the float32 max",
    )
    m, h, types = run("0.5")
    check(
        types == ["vector<16xbf16>"] and not S._ops_named(h, "arith.truncf"),
        "bf16 max: a constant bf16 holds is a bf16 operand",
    )
    check(verifies(m), "bf16 max: the module verifies (constant)")


def index_loops():
    print("index loops")
    m = Module.parse("""
module {
  func.func @f(%n: i32) {
    %c1 = arith.constant 1 : index
    air.herd tile (%tx, %ty) in (%sx=%c1, %sy=%c1) args(%k=%n) : i32 {
      %c0 = arith.constant 0 : i32
      %one = arith.constant 1 : i32
      %c2 = arith.constant 2 : i32
      %c4 = arith.constant 4 : i32
      %a = arith.muli %k, %c2 : i32
      %ub = arith.divsi %a, %c4 : i32
      %buf = memref.alloc() : memref<64xf32, 2>
      scf.for %i = %c0 to %ub step %one : i32 {
        %x = arith.sitofp %i : i32 to f32
        %ii = arith.index_cast %i : i32 to index
        memref.store %x, %buf[%ii] : memref<64xf32, 2>
      }
    }
    return
  }
}
""")
    S._index_loops(m)
    h = herd_of(m)
    loops = S._ops_named(h, "scf.for")
    bounds = [str(v.type) for v in loops[0].operands[:3]] if loops else []
    ub = loops[0].operands[1].owner if loops else None
    check(
        len(loops) == 1 and bounds == ["index"] * 3,
        "index loops: an i32 loop with run-time bounds is an index loop",
    )
    check(
        ub is not None
        and ub.name == "affine.apply"
        and "floordiv 4" in str(ub.attributes["map"]),
        f"index loops: its bound an affine.apply of the int "
        f"({ub and str(ub.attributes['map'])})",
    )
    arith = [o for o in S._walk_ops(h) if o.name.startswith("arith.")]
    check(
        all(any(list(r.uses) for r in o.results) for o in arith)
        and not any(o.name in ("arith.muli", "arith.divsi") for o in arith),
        "index loops: no unused arithmetic stays",
    )
    store = S._ops_named(h, "memref.store")[0]
    check(
        store.operands[2] == loops[0].regions[0].blocks[0].arguments[0],
        "index loops: an index cast of the loop's index is the index",
    )
    check(verifies(m), "index loops: the module verifies")


def herd_operands():
    print("herd operands")
    from air.ir import BlockArgument

    m = Module.parse("""
module {
  func.func @f(%p: memref<8xf32, 2>, %q: memref<8xf32, 2>, %r: memref<8xf32, 2>, %s: memref<8xf32, 2>) {
    %c1 = arith.constant 1 : index
    air.herd tile (%tx, %ty) in (%sx=%c1, %sy=%c1) args(%x=%s, %y=%q) : memref<8xf32, 2>, memref<8xf32, 2> {
      %c0 = arith.constant 0 : index
      %v = memref.load %x[%c0] : memref<8xf32, 2>
      memref.store %v, %y[%c0] : memref<8xf32, 2>
    }
    return
  }
}
""")
    S._order_herd_operands(m)
    h = herd_of(m)
    ops = list(h.operands)[2:]
    check(
        [BlockArgument(v).arg_number for v in ops] == [1, 3],
        "herd operands: in the order of the func's arguments",
    )
    body = h.regions[0].blocks[0]
    first = len(body.arguments) - len(h.operands)
    load = S._ops_named(h, "memref.load")[0]
    store = S._ops_named(h, "memref.store")[0]
    check(
        load.operands[0] == body.arguments[first + 3]
        and store.operands[1] == body.arguments[first + 2],
        "herd operands: the body reads argument 3 and writes argument 1",
    )
    check(verifies(m), "herd operands: the module verifies")


def ddr_sizes():
    m = Module.parse("""
module {
  air.channel @c [1]
  func.func @f(%a: memref<*xi8>, %b: memref<*xi8>, %n: i32) {
    %c1 = arith.constant 1 : index
    air.launch (%x) in (%sx=%c1) args(%p=%a, %q=%b, %m=%n) : memref<*xi8>, memref<*xi8>, i32 {
      %c0 = arith.constant 0 : index
      %one = arith.constant 1 : index
      %c64 = arith.constant 64 : index
      %k = arith.index_cast %m : i32 to index
      air.channel.put @c[] (%p[%c0, %c0] [%k, %c64] [%c64, %one]) : (memref<*xi8>)
      air.channel.put @c[] (%q[%c0] [%c64] [%one]) : (memref<*xi8>)
      %t = memref.alloc() : memref<64xi8>
      air.channel.get @c[] (%t[%c0] [%k] [%one]) : (memref<64xi8>)
    }
    return
  }
}
""")
    S._size_ddr_transfers(m, 2, [4096, 64])
    ops = S._ops_named(m.operation, "air.channel.put")
    src = [op.operands[0] for op in ops]
    cast = getattr(src[0].owner, "operation", None)
    check(
        cast is not None
        and cast.name == "memref.cast"
        and str(cast.results[0].type) == "memref<4096xi8>",
        "ddr sizes: a run-time size reads the buffer as memref<4096xi8>",
    )
    check(
        str(src[1].type) == "memref<*xi8>",
        "ddr sizes: constant sizes keep the unranked buffer",
    )
    got = S._ops_named(m.operation, "air.channel.get")[0]
    check(
        str(got.operands[0].type) == "memref<64xi8>"
        and len(S._ops_named(m.operation, "memref.cast")) == 1,
        "ddr sizes: a transfer on no buffer of the func is left alone",
    )
    check(m.operation.verify(), "ddr sizes: the module verifies")


def helper_types():
    print("helper types")
    from air.ir import ArrayAttr, FunctionType, StringAttr, TypeAttr

    def helper(name):
        return f"""
  func.func private @{name}(%a: memref<1xf32, 2 : i32>, %b: memref<1xf32, 2 : i32>, %c: memref<1xf32, 2 : i32>, %n: i32) attributes {{air.core_helper}} {{
    %c0 = arith.constant 0 : index
    %va = memref.reinterpret_cast %a to offset: [0], sizes: [16], strides: [1] : memref<1xf32, 2 : i32> to memref<16xf32, 2 : i32>
    %vb = memref.reinterpret_cast %b to offset: [0], sizes: [16], strides: [1] : memref<1xf32, 2 : i32> to memref<16xf32, 2 : i32>
    %vc = memref.reinterpret_cast %c to offset: [4], sizes: [4], strides: [1] : memref<1xf32, 2 : i32> to memref<4xf32, strided<[1], offset: 4>, 2 : i32>
    %x = memref.load %va[%c0] : memref<16xf32, 2 : i32>
    memref.store %x, %vb[%c0] : memref<16xf32, 2 : i32>
    memref.store %x, %vc[%c0] : memref<4xf32, strided<[1], offset: 4>, 2 : i32>
    return
  }}"""

    def ptr(v, buf):
        return (
            f"      {v} = memref.reinterpret_cast {buf} to offset: [0], sizes: [1], "
            f"strides: [1] : memref<16xf32, 2 : i32> to memref<1xf32, 2 : i32>\n"
        )

    call = (
        "      func.call @{}({}, {}, {}, %n) : (memref<1xf32, 2 : i32>, "
        "memref<1xf32, 2 : i32>, memref<1xf32, 2 : i32>, i32) -> ()\n"
    )
    m = Module.parse(
        "module {"
        + helper("d")
        + helper("s")
        + """
  func.func @f() {
    %c1 = arith.constant 1 : index
    air.herd tile (%tx, %ty) in (%sx=%c1, %sy=%c1) {
      %n = arith.constant 3 : i32
      %p = memref.alloc() : memref<16xf32, 2 : i32>
      %q = memref.alloc() : memref<16xf32, 2 : i32>
      %r = memref.alloc() : memref<16xf32, 2 : i32>
"""
        + ptr("%pa", "%p")
        + ptr("%qa", "%q")
        + ptr("%ra", "%r")
        + ptr("%pb", "%p")
        + call.format("d", "%pa", "%qa", "%ra")
        + call.format("s", "%pa", "%qa", "%ra")
        + call.format("s", "%pa", "%pb", "%ra")
        + """    }
    return
  }
}
"""
    )
    S._type_helper_args(m)
    funcs = {
        StringAttr(f.attributes["sym_name"]).value: f
        for f in S._ops_named(m.operation, "func.func")
    }
    d, s = funcs["d"], funcs["s"]

    def inputs(f):
        ft = FunctionType(TypeAttr(f.attributes["function_type"]).value)
        return [str(t) for t in ft.inputs]

    whole, ptr_t = "memref<16xf32, 2 : i32>", "memref<1xf32, 2 : i32>"
    check(
        inputs(d) == [whole, whole, ptr_t, "i32"]
        and inputs(s) == [whole, whole, ptr_t, "i32"],
        "helper types: a parameter read as the whole buffer takes its type, "
        "one read through a part stays a pointer",
    )
    check(
        [str(t.type) for t in d.regions[0].blocks[0].arguments]
        == [whole, whole, ptr_t, "i32"]
        and len(S._ops_named(d, "memref.reinterpret_cast")) == 1,
        "helper types: the body reads the parameter itself",
    )
    herd = herd_of(m)
    calls = S._ops_named(herd, "func.call")
    check(
        all(
            [v.owner.name for v in c.operands][:2] == ["memref.alloc"] * 2
            for c in calls
        )
        and len(S._ops_named(herd, "memref.reinterpret_cast")) == 1,
        "helper types: each call passes the buffers, the casts left go",
    )
    attrs = (
        [str(a) for a in ArrayAttr(d.attributes["arg_attrs"])]
        if ("arg_attrs" in d.attributes)
        else []
    )
    check(
        "air.noalias_args" in d.attributes and attrs == ["{llvm.noalias}"] * 3 + ["{}"],
        f"helper types: distinct buffers at every call: noalias ({attrs})",
    )
    check(
        "air.noalias_args" not in s.attributes
        and "llvm.noalias" not in str(s.attributes),
        "helper types: one buffer passed twice: no noalias",
    )
    for f in (d, s):
        check(
            "internal" in str(f.attributes["llvm.linkage"])
            and "llvm.no_inline" in f.attributes
            and [str(a) for a in ArrayAttr(f.attributes["llvm.passthrough"])]
            == ['"minsize"', '"optsize"'],
            "helper types: internal, not inlined, minsize and optsize",
        )
    check(verifies(m), "helper types: the module verifies")

    # Buffers a call is given through a herd's arguments are the herd's
    # operands; two parameters of a function making the call may be one.
    t16 = "memref<16xf32, 2 : i32>"
    m = Module.parse(
        "module {"
        + helper("d")
        + helper("s")
        + helper("w")
        + f"""
  func.func private @o(%x: {t16}, %y: {t16}) attributes {{air.core_helper}} {{
    %n = arith.constant 3 : i32
    %r = memref.alloc() : {t16}
"""
        + ptr("%xa", "%x")
        + ptr("%ya", "%y")
        + ptr("%ra", "%r")
        + call.format("w", "%xa", "%ya", "%ra")
        + f"""    return
  }}
  func.func @f() {{
    %c1 = arith.constant 1 : index
    %p = memref.alloc() : {t16}
    %q = memref.alloc() : {t16}
    air.herd tile (%tx, %ty) in (%sx=%c1, %sy=%c1) args(%hp=%p, %hq=%q, %hs=%p) : {t16}, {t16}, {t16} {{
      %n = arith.constant 3 : i32
      %r = memref.alloc() : {t16}
"""
        + ptr("%pa", "%hp")
        + ptr("%qa", "%hq")
        + ptr("%sa", "%hs")
        + ptr("%ra", "%r")
        + call.format("d", "%pa", "%qa", "%ra")
        + call.format("s", "%pa", "%sa", "%ra")
        + """    }
    return
  }
}
"""
    )
    S._type_helper_args(m)
    funcs = {
        StringAttr(f.attributes["sym_name"]).value: f
        for f in S._ops_named(m.operation, "func.func")
    }
    check(
        "air.noalias_args" in funcs["d"].attributes
        and "air.noalias_args" not in funcs["s"].attributes,
        "helper types: a herd's arguments are its operands: distinct ones "
        "noalias, one buffer given twice not",
    )
    check(
        "air.noalias_args" not in funcs["w"].attributes
        and "llvm.noalias" not in str(funcs["w"].attributes),
        "helper types: two parameters of the calling function: no noalias",
    )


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
        channel_indices()
        copy_forwarding()
        nested_copies()
        bf16_minmax()
        index_loops()
        herd_operands()
        helper_types()
        ddr_sizes()
    herd_depth()
    tool_args()
    elf_parameters()
    if failures:
        print(f"{failures} check(s) failed")
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
