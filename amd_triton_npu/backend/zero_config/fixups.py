# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""The mlir-air transform ops the route's schedules run around the driver's
schedule: before it, a wide row's loads read in place (`@sl_forward_read_views`
in the schedule); between its two stages (`@sl_stage1`), accumulators updated
in place, results computed in their destinations and loaded blocks stored
through a copy; after it, the herds' L1 temporaries sharing buffers.

The kernel's memref arguments are marked `llvm.noalias` first: the route runs
a kernel on the NPU only when the tensors a launch passes do not overlap."""

import contextlib

_done = False
#: whether the route is compiling: other compiles run the schedule alone
_active = 0

#: the wide schedule's block (rowwise.mlir's tile size): shorter results are
#: computed in a buffer of the core's
BLOCK = 1024


def _seq(rt0, m, body, *a, **k):
    """Run transform ops `body` (on %f, the payload's functions; %arg0 is the
    payload) on module `m`, through the driver's run_transform."""
    import air.ir as ir

    t = ir.Module.parse(
        "module attributes {transform.with_named_sequence} {\n"
        "  transform.named_sequence @__transform_main("
        "%arg0: !transform.any_op {transform.readonly}) {\n"
        '    %f = transform.structured.match ops{["func.func"]} in %arg0 '
        ": (!transform.any_op) -> !transform.any_op\n"
        + body
        + "    transform.yield\n  }\n}\n",
        context=m.context,
    )
    rt0(t, m, *a, **k)


def _mark_noalias(m):
    """The functions' memref arguments `llvm.noalias`."""
    import air.ir as ir

    for op in m.body.operations:
        if op.operation.name != "func.func":
            continue
        f = op.operation
        args = f.regions[0].blocks[0].arguments
        attrs = (
            list(f.attributes["arg_attrs"])
            if "arg_attrs" in f.attributes
            else [ir.DictAttr.get({})] * len(args)
        )
        new = []
        for i, arg in enumerate(args):
            d = {x.name: x.attr for x in ir.DictAttr(attrs[i])}
            if str(arg.type).startswith("memref<"):
                d["llvm.noalias"] = ir.UnitAttr.get()
            new.append(ir.DictAttr.get(d))
        f.attributes["arg_attrs"] = ir.ArrayAttr.get(new)


_READ_IN_PLACE = (
    "    %r = transform.air.forward_copy_into_destination %f read_in_place "
    "arguments : (!transform.any_op) -> !transform.any_op\n"
)
_STAGE1 = (
    '    %g = transform.structured.match ops{["linalg.generic"]} in %f '
    ": (!transform.any_op) -> !transform.any_op\n"
    "    %g2 = transform.air.reuse_input_as_init %g carried "
    ": (!transform.any_op) -> !transform.any_op\n"
    f"    %s = transform.air.restrict_stores %f min_elements = {BLOCK} "
    ": (!transform.any_op) -> !transform.any_op\n"
    "    transform.bufferization.eliminate_empty_tensors %s : !transform.any_op\n"
    # (after the elimination: a copy keeps an init of its own, moved through
    # the core's buffer)
    "    %c = transform.air.copy_loaded_stores %s "
    ": (!transform.any_op) -> !transform.any_op\n"
)
_REUSE = (
    '    %h = transform.structured.match ops{["air.herd"]} in %arg0 '
    ": (!transform.any_op) -> !transform.any_op\n"
    '    %u = transform.air.reuse_herd_allocs %h keep = "air.local" '
    ": (!transform.any_op) -> !transform.any_op\n"
)


def install():
    """Wrap the driver's run_transform with the ops around the schedule."""
    global _done
    if _done:
        return
    from triton.backends.amd_triton_npu import driver as D

    rt0 = D.run_transform

    def run_transform(t, m, *a, **k):
        if not _active:
            return rt0(t, m, *a, **k)
        ts = str(t)
        if "@sl_forward_read_views" in ts:
            _mark_noalias(m)
            _seq(rt0, m, _READ_IN_PLACE, *a, **k)
        if "@sl_stage1" in ts:
            # a schedule in two stages: @sl_stage1 (as the main sequence), the
            # ops on its result, then the main sequence
            import air.ir as ir

            t1 = ir.Module.parse(
                ts.replace("@__transform_main", "@sl_main2").replace(
                    "@sl_stage1", "@__transform_main"
                ),
                context=t.context,
            )
            rt0(t1, m, *a, **k)
            _seq(rt0, m, _STAGE1, *a, **k)
        r = rt0(t, m, *a, **k)
        _seq(rt0, m, _REUSE, *a, **k)
        return r

    D.run_transform = run_transform
    _done = True


@contextlib.contextmanager
def scope():
    """The route's compiles: the ops run around their schedules."""
    global _active
    install()
    _active += 1
    try:
        yield
    finally:
        _active -= 1
