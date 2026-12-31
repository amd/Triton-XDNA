# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""`fused_device`'s rewrite of a kernel's func before it joins the device,
and how the ops' modules are linked into one.

Its int arguments are bound to the op's values, and the scalars nothing reads
any more are erased from the func and its type, so the op's runtime sequence
takes only buffers and the scalars it still uses. Its buffers are then moved
to the device buffers they bind to, unused buffer arguments taking the places
around them. No NPU and no Triton compile: the kernel is a stand-in for its
parameter list.
"""

import contextlib
from types import SimpleNamespace

from air.ir import ArrayAttr, Context, FunctionType, Module, TypeAttr

from triton.backends.amd_triton_npu.fused_device import (
    FusedDevice,
    _bind_ints,
    _drop_unused_scalars,
    _entry,
    _link,
    _ops_named,
    _set_multiplexing,
    _shift_buffers,
    canonical,
)


@contextlib.contextmanager
def _raises(match=""):
    """Expect a ValueError whose message has `match`. The file also runs as a
    plain script, without pytest."""
    try:
        yield
    except ValueError as e:
        assert match in str(e), e
    else:
        raise AssertionError("no ValueError")


IR = """
func.func private @helper(%x: i32) -> i32 {
  return %x : i32
}
func.func @kern(%a: memref<16xbf16> {tt.divisibility = 16 : i32}, %n: i32,
                %k: i32, %s: f32, %u: f32 {tt.u}, %pid: i32,
                %out: memref<16xbf16> {tt.out}) {
  %0 = arith.addi %n, %k : i32
  %1 = arith.addi %0, %pid : i32
  %2 = func.call @helper(%1) : (i32) -> i32
  %3 = arith.mulf %s, %s : f32
  return
}
"""


def _kernel(*names, constexpr=()):
    params = [SimpleNamespace(name=n, is_constexpr=n in constexpr) for n in names]
    return SimpleNamespace(params=params)


def _signature(fn):
    block = fn.regions[0].blocks[0]
    ftype = FunctionType(TypeAttr(fn.attributes["function_type"]).value)
    return [str(a.type) for a in block.arguments], [str(t) for t in ftype.inputs]


def _arg_attrs(fn):
    return [str(a) for a in ArrayAttr(fn.attributes["arg_attrs"])]


def test_unread_scalars_erased():
    with Context():
        m = Module.parse(IR)
        fn = _entry(m)
        assert str(fn.attributes["sym_name"]) == '"kern"'
        _drop_unused_scalars(fn)
        args, inputs = _signature(fn)
        # %u is the one scalar nothing reads.
        want = ["memref<16xbf16>", "i32", "i32", "f32", "i32", "memref<16xbf16>"]
        assert args == want, args
        assert inputs == want, inputs
        # Each kept argument keeps its own attributes.
        attrs = _arg_attrs(fn)
        assert attrs[0] == "{tt.divisibility = 16 : i32}", attrs
        assert attrs[1:5] == ["{}"] * 4 and attrs[5] == "{tt.out}", attrs
        m.operation.verify()


def test_bound_ints_erased():
    """Bound ints and floats leave only the buffers and the unbound scalar."""
    with Context():
        m = Module.parse(IR)
        # a, n, BLOCK (constexpr, not in the func), k, s, u, then the grid's %pid
        kernel = _kernel("a", "n", "BLOCK", "k", "s", "u", constexpr=("BLOCK",))
        _bind_ints(m, kernel, (None, 128, 64, 256, 0.5, 1.0))
        fn = _entry(m)
        _drop_unused_scalars(fn)
        args, inputs = _signature(fn)
        want = ["memref<16xbf16>", "i32", "memref<16xbf16>"]
        assert args == want, args
        assert inputs == want, inputs
        assert _arg_attrs(fn) == ["{tt.divisibility = 16 : i32}", "{}", "{tt.out}"]
        m.operation.verify()
        text = str(m)
        assert "arith.constant 128 : i32" in text and "arith.constant 256" in text


def test_kept_ints_stay_arguments():
    """An int named in `keep` stays an argument of the func, unbound."""
    with Context():
        m = Module.parse(IR)
        kernel = _kernel("a", "n", "BLOCK", "k", "s", "u", constexpr=("BLOCK",))
        _bind_ints(m, kernel, (None, 128, 64, 256, 0.5, 1.0), keep=("n",))
        fn = _entry(m)
        _drop_unused_scalars(fn)
        args, _ = _signature(fn)
        assert args == ["memref<16xbf16>", "i32", "i32", "memref<16xbf16>"], args
        m.operation.verify()


def test_memref_kept_unread():
    with Context():
        m = Module.parse("func.func @k(%a: memref<4xf32>, %n: i32) {\n  return\n}\n")
        fn = _entry(m)
        _drop_unused_scalars(fn)
        assert _signature(fn) == (["memref<4xf32>"], ["memref<4xf32>"])
        m.operation.verify()


BUFFERS = """
func.func @k(%a: memref<*xbf16> {tt.divisibility = 16 : i32},
             %b: memref<*xbf16> {tt.b}%SCALAR%) {
  return
}
"""


def test_shift_buffers_only():
    """A func of buffers alone gets the unused buffers behind its own too."""
    with Context():
        m = Module.parse(BUFFERS.replace("%SCALAR%", ""))
        _shift_buffers(m, 1, after=2)
        fn = _entry(m)
        args, inputs = _signature(fn)
        assert args == inputs == ["memref<*xbf16>"] * 5
        assert _arg_attrs(fn) == [
            "{}",
            "{tt.divisibility = 16 : i32}",
            "{tt.b}",
            "{}",
            "{}",
        ]
        m.operation.verify()


def test_shift_buffers_ahead_of_scalars():
    with Context():
        m = Module.parse(BUFFERS.replace("%SCALAR%", ", %n: i32 {tt.n}"))
        _shift_buffers(m, 0, after=1)
        fn = _entry(m)
        args, inputs = _signature(fn)
        assert args == inputs == ["memref<*xbf16>"] * 3 + ["i32"]
        assert _arg_attrs(fn)[2:] == ["{}", "{tt.n}"]
        m.operation.verify()


def test_unknown_kept_name_rejected():
    with Context():
        m = Module.parse(IR)
        kernel = _kernel("a", "n", "k", "s", "u", "pid", "out")
        with _raises("nn"):
            _bind_ints(m, kernel, (None, 1, 2, 0.5, 0.25, 0, None), keep=("nn",))


def test_shift_ranked_buffers():
    # Ranked buffers count as buffers too, and the filler takes the first
    # buffer's type.
    with Context():
        m = Module.parse(
            "func.func @k(%a: memref<16xbf16>, %b: memref<8xi32>, %n: i32) {\n"
            "  return\n}"
        )
        _shift_buffers(m, 1, after=1)
        args, _ = _signature(_entry(m))
        assert args == [
            "memref<16xbf16>",
            "memref<16xbf16>",
            "memref<8xi32>",
            "memref<16xbf16>",
            "i32",
        ]


def test_shift_buffers_after_scalar_rejected():
    with Context():
        m = Module.parse("func.func @k(%n: i32, %a: memref<16xbf16>) {\n  return\n}")
        with _raises():
            _shift_buffers(m, 1)


def test_multiplexing_attribute():
    with Context():
        m = Module.parse(IR)
        _set_multiplexing(m, ("L2",))
        attr = _entry(m).attributes["air.channel_multiplexing"]
        assert str(attr) == '["L2"]'


# An op: `nbuf` buffers, one L2 buffer passed to one herd `cols` columns wide,
# at column `at` if it is placed already.
def _op(nbuf, cols=1, at=None):
    args = ", ".join(f"%b{i}: memref<*xbf16>" for i in range(nbuf))
    loc = "" if at is None else f" attributes {{x_loc = {at} : i64, y_loc = 2 : i64}}"
    return f"""
func.func @k({args}) {{
  %c1 = arith.constant 1 : index
  air.launch (%x) in (%sx=%c1) {{
    air.segment @s {{
      %c1s = arith.constant 1 : index
      %cw = arith.constant {cols} : index
      %l2 = memref.alloc() : memref<64xbf16, 1>
      air.herd @h tile (%tx, %ty) in (%hx=%cw, %hy=%c1s) args(%l=%l2) : memref<64xbf16, 1>{loc} {{
      }}
      memref.dealloc %l2 : memref<64xbf16, 1>
    }}
  }}
  return
}}
"""


def _dev(*ops):
    dev = FusedDevice("dev", "/tmp")
    dev.ops = list(ops)
    return dev


def test_module_text_pads_pins_and_places():
    # Every op's func takes the device's buffers; a pinned op's L2 buffers sit
    # in its column; ops of different keys get columns side by side.
    dev = _dev(("a", "ka", _op(2)), ("b", "kb", _op(3)))
    dev.pinned.add("ka")
    with Context():
        m = Module.parse(dev.module_text())
        funcs = {
            str(f.attributes["sym_name"]): f
            for f in _ops_named(m.operation, "func.func")
        }
        for f in funcs.values():
            args, _ = _signature(f)
            assert args == ["memref<*xbf16>"] * 3
        allocs = {name: _ops_named(f, "memref.alloc")[0] for name, f in funcs.items()}
        assert "air.no_split" in allocs['"a"'].attributes
        assert "air.memtile_col" in allocs['"a"'].attributes
        assert "air.no_split" not in allocs['"b"'].attributes
        cols = sorted(
            str(h.attributes["x_loc"]) for h in _ops_named(m.operation, "air.herd")
        )
        assert len(set(cols)) == 2


def test_pin_l2_needs_one_column():
    dev = _dev(("a", "ka", _op(2, cols=2)))
    dev.pinned.add("ka")
    with _raises("one column"):
        dev.module_text()


def test_pin_l2_buffer_of_one_column():
    # Two herds side by side, each pinning the L2 buffer it gets to its own
    # column: one buffer passed to both cannot be in both memtiles.
    op = _op(1).replace(
        "      memref.dealloc",
        "      air.herd @g tile (%tx, %ty) in (%hx=%c1s, %hy=%c1s) args(%l=%l2)"
        " : memref<64xbf16, 1> {\n      }\n      memref.dealloc",
    )
    dev = _dev(("a", "ka", op))
    dev.pinned.add("ka")
    with _raises("two columns"):
        dev.module_text()


def _funcs(m):
    return {
        str(f.attributes["sym_name"]): f for f in _ops_named(m.operation, "func.func")
    }


def test_prebuilt_op_named_and_padded():
    # A prebuilt op's func takes its name and the device's buffers; its herds
    # keep their columns.
    dev = _dev(("a", "ka", _op(3)), ("p", None, _op(2, at=5)))
    with Context():
        m = Module.parse(dev.module_text())
        funcs = _funcs(m)
        assert set(funcs) == {'"a"', '"p"'}, set(funcs)
        assert _signature(funcs['"p"'])[0] == ["memref<*xbf16>"] * 3
        h = _ops_named(funcs['"p"'], "air.herd")[0]
        assert int(str(h.attributes["x_loc"]).split(":")[0]) == 5


def test_prebuilt_op_keeps_its_buffers_first():
    # The device's buffers past the op's own come after them.
    op = _op(2, at=5).replace(
        "  %c1 = arith.constant 1 : index\n",
        "  %c1 = arith.constant 1 : index\n"
        "  %u = memref.cast %b1 : memref<*xbf16> to memref<*xbf16>\n",
        1,
    )
    dev = _dev(("a", "ka", _op(3)), ("p", None, op))
    with Context():
        m = Module.parse(dev.module_text())
        args = _funcs(m)['"p"'].regions[0].blocks[0].arguments
        used = [len(list(a.uses)) > 0 for a in args]
        assert used == [False, True, False], used


def test_prebuilt_op_with_the_devices_buffers_renamed_only():
    dev = _dev(("a", "ka", _op(2)), ("p", None, _op(2, at=5)))
    with Context():
        m = Module.parse(dev.module_text())
        funcs = _funcs(m)
        assert set(funcs) == {'"a"', '"p"'}, set(funcs)
        assert _signature(funcs['"p"'])[0] == ["memref<*xbf16>"] * 2


def test_prebuilt_op_called_as_its_kernel():
    # With `call`, a FusedProgram call of the kernel reaches the prebuilt op:
    # its pointers are the op's buffers in order, its ints run-time
    # arguments in order, its constexprs bound.
    from triton.backends.amd_triton_npu.fused_program import FusedProgram, _Op

    def gemm():
        pass

    kern = _kernel("A", "W", "C", "nr", "kq", "R", constexpr=("R",))
    kern.fn = gemm
    buf = lambda dt: SimpleNamespace(data_ptr=lambda: 0, dtype=dt)  # noqa: E731
    args = (buf("uint8"), buf("uint8"), buf("bfloat16"), 8, 4)
    dev = FusedDevice("dev", "/tmp/unused")
    dev.add_air("g", _op(3), call=(kern, args, {"R": 8}, ("C",)))
    sig = dev.signatures["g"]
    assert sig["slots"] == {"A": 0, "W": 1, "C": 2}, sig
    assert sig["runtime"] == ["nr", "kq"], sig
    assert sig["bound"] == {"R": 8}, sig
    assert sig["written"] == ["C"], sig
    assert sig["types"] == {"A": "uint8", "W": "uint8", "C": "bfloat16"}, sig
    prog = object.__new__(FusedProgram)
    prog.ops = {sig["kernel"]: [(_Op("g", sig), sig)]}
    values = dict(zip(("A", "W", "C", "nr", "kq", "R"), (*args, 8)))
    assert prog.find(kern, values, (1, 1, 1)).name == "g"
    with contextlib.suppress(KeyError):
        prog.find(kern, dict(values, R=4), (1, 1, 1))
        raise AssertionError("an op built for R 8 ran for R 4")

    # a constexpr passed in its place among the arguments is bound, not taken
    # for a run-time int
    kern = _kernel("A", "R", "C", "n", constexpr=("R",))
    kern.fn = gemm
    dev.add_air("h", _op(3), call=(kern, (buf("uint8"), 8, buf("bfloat16"), 4), {}, ()))
    sig = dev.signatures["h"]
    assert sig["slots"] == {"A": 0, "C": 1}, sig
    assert sig["runtime"] == ["n"], sig
    assert sig["bound"] == {"R": 8}, sig


LINKED = """
func.func private @kern(memref<4xf32>)
func.func @%NAME%(%a: memref<4xf32>) {
  func.call @kern(%a) : (memref<4xf32>) -> ()
  return
}
"""


def test_link_keeps_shared_declarations_once():
    text = _link([LINKED.replace("%NAME%", n) for n in ("a", "b")])
    with Context():
        names = [
            str(op.attributes["sym_name"]) for op in Module.parse(text).body.operations
        ]
    assert names == ['"kern"', '"a"', '"b"'], names


def test_link_rejects_conflicting_declarations():
    other = LINKED.replace("%NAME%", "b").replace(
        "func.func private @kern(memref<4xf32>)",
        'func.func private @kern(memref<4xf32>) attributes {link_with = "b.o"}',
    )
    with _raises("differently"):
        _link([LINKED.replace("%NAME%", "a"), other])



def test_file_constexpr_matched_by_content():
    import os
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        a, b, c = (os.path.join(d, n) for n in ("a.mlir", "b.mlir", "c.mlir"))
        for path, text in ((a, "x"), (b, "x"), (c, "y")):
            with open(path, "w") as f:
                f.write(text)
        assert canonical(a) == canonical(b), "one script at two paths"
        assert canonical(a) != canonical(c), "two scripts"
        assert canonical(a).startswith("file sha256 "), canonical(a)
    assert canonical("not/a/file") == "not/a/file"
    assert canonical(3) == 3 and canonical((1, 2)) == "(1, 2)"

if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print(f"PASS {name}")
