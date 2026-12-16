# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""Checks for the zero-config route's integration in the NPU backend.

- which kernels the driver hands to the route: no transform script, no matmul
  schedule derived from the IR, the route enabled, npu2;
- the launcher rebuilds the kernel's call from the launch's arguments, and
  reports the launch's time when the autotuner asks for it;
- tensors sharing memory are found, so that such launches stay on the CPU;
- the transform ops around a schedule run only inside the route's scope, and
  mark the kernel's memref arguments `llvm.noalias` only there;
- NPUOptions accepts AMD GPU tuning options;
- the device cache key follows the toolchain;
- launches the slices would get wrong run on the CPU: with fp fusion off, a
  load after a store through the same argument, an integer locked
  accumulation, a non-finite value where the cores' selects are not exact;
- the cores' stand-ins for selects and math give a non-finite value where
  inexact (a vector one and a scalar one);
- route devices hold their hw_contexts in the driver's pool;
- the routes are kept only when asked for, the fuzz worker's in full;
- the attention template's check is per kernel, and kept only when passed;
- the fuzz oracle counts a lost NaN as a mismatch;
- a locked accumulation rounds each add to the target's type, skips fully
  masked stores and refuses non-contiguous targets;
- what the slices cannot keep is refused: integer GEMM operands, a tl.dot
  chain in another loop, control flow on loaded data;
- a changed global the kernel reads slices it again;
- the attention template takes only the kernel it computes;
- launches from several threads run one at a time.

Needs no NPU.
"""

import ast
import os
import sys
import tempfile

import torch

failures = []


def check(ok, what):
    print(f"  {'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        failures.append(what)


def check_applies():
    from triton.backends.amd_triton_npu import driver
    from triton.backends.amd_triton_npu.config import config_context

    print("driver decision:")
    applies = driver._zero_config_applies
    with config_context(target="npu2"):
        check(applies(None, None), "no script, no matmul schedule, npu2: route")
        check(not applies("t.mlir", None), "a transform script: not the route")
        check(not applies(None, {"m": 64}), "a derived matmul schedule: not the route")
        with config_context(zero_config=False):
            check(not applies(None, None), "zero_config disabled: not the route")
    with config_context(target="npu1"):
        check(not applies(None, None), "npu1: not the route")


def check_launcher():
    import triton
    import triton.language as tl
    from triton.backends.amd_triton_npu import driver
    from triton.backends.amd_triton_npu.zero_config import Launcher, route

    print("launcher:")

    @triton.jit
    def k(X, Y, n, BLOCK: tl.constexpr):
        pass

    class Src:
        fn = k

    calls = []
    real = route.launch

    def fake(fn, grid, args, kwargs, fp_fusion=True):
        calls.append((fn, grid, args, kwargs, fp_fusion))
        return []

    route.launch = fake
    cwd = os.getcwd()
    try:
        x, y = torch.zeros(4), torch.zeros(4)
        Launcher(Src())(3, 1, 1, (x, y, 4, 32))
        fn, grid, args, kwargs, fp_fusion = calls[0]
        check(fn is k and grid == (3, 1, 1), "launches the kernel on the grid")
        check(fp_fusion, "fp fusion on by default")
        check(
            args == () and list(kwargs) == ["X", "Y", "n", "BLOCK"],
            "the arguments by name, constexprs included",
        )
        check(kwargs["X"] is x and kwargs["BLOCK"] == 32, "the values passed through")
        with tempfile.TemporaryDirectory() as d:
            os.chdir(d)
            driver.autotune_time = True
            Launcher(Src())(1, 1, 1, (x, y, 4, 32))
            ok = os.path.exists("data.txt") and float(open("data.txt").read()) >= 0
            check(ok, "reports the launch's time in data.txt for the autotuner")
        driver.autotune_time = False

        class Meta:
            enable_fp_fusion = False

        calls.clear()
        Launcher(Src(), Meta())(1, 1, 1, (x, y, 4, 32))
        check(calls[0][4] is False, "the launch's enable_fp_fusion=False passed on")
        from triton.backends.amd_triton_npu.config import config_context

        calls.clear()
        with config_context(compile_only=True):
            Launcher(Src())(1, 1, 1, (x, y, 4, 32))
        check(not calls, "compile-only: nothing launched, not even on the CPU")
    finally:
        driver.autotune_time = False
        os.chdir(cwd)
        route.launch = real


def check_overlap():
    from triton.backends.amd_triton_npu.zero_config.route import _overlap

    print("overlap:")
    a, b = torch.zeros(64), torch.zeros(64)
    check(_overlap((a, b, 3), {}) is None, "separate tensors do not overlap")
    check(_overlap((a,), {"y": a}) is not None, "a tensor passed twice overlaps")
    check(_overlap((a[:40], a[30:]), {}) is not None, "overlapping views overlap")
    check(
        _overlap((a[:32], a[32:]), {}) is not None,
        "two slices of one storage count as overlapping (pointer arithmetic may "
        "leave a view)",
    )
    check(_overlap((torch.zeros(0), a), {}) is None, "an empty tensor is ignored")


PAYLOAD = """
module {
  func.func @k(%arg0: memref<*xf32>, %arg1: memref<*xf32>, %arg2: i32) {
    return
  }
}
"""

MARKED = """
module attributes {transform.with_named_sequence} {
  transform.named_sequence @sl_forward_read_views() {
    transform.yield
  }
  transform.named_sequence @__transform_main(%arg0: !transform.any_op {transform.readonly}) {
    transform.yield
  }
}
"""


def check_fixups():
    import air.ir as ir
    from triton.backends.amd_triton_npu import driver
    from triton.backends.amd_triton_npu.zero_config import fixups

    print("fixups:")
    fixups.install()
    with ir.Context(), ir.Location.unknown():
        m = ir.Module.parse(PAYLOAD)
        driver.run_transform(ir.Module.parse(MARKED), m)
        check("llvm.noalias" not in str(m), "outside the scope the schedule runs alone")
        with fixups.scope():
            driver.run_transform(ir.Module.parse(MARKED), m)
        text = str(m)
        check(
            text.count("llvm.noalias") == 2, "inside, the memref arguments are noalias"
        )
        check("%arg2: i32 {llvm.noalias" not in text, "and only the memref ones")


def check_options():
    from triton.backends.amd_triton_npu.compiler import NPUBackend
    from triton.backends.compiler import GPUTarget

    print("options:")
    opts = NPUBackend(GPUTarget("npu", "npu2", 0)).parse_options(
        {"matrix_instr_nonkdim": 16, "waves_per_eu": 2, "kpack": 2, "num_warps": 4}
    )
    check(
        opts.matrix_instr_nonkdim == 16 and opts.waves_per_eu == 2 and opts.kpack == 2,
        "AMD GPU tuning options are accepted",
    )


def check_build_key():
    from triton.backends.amd_triton_npu.zero_config import toolchain

    print("build key:")
    toolchain.build_key.cache_clear()
    k1 = toolchain.build_key()
    check(len(k1) == 16 and k1 == toolchain.build_key(), "a stable 16-digit key")
    saved = os.environ.get("MLIR_AIR_INSTALL_DIR")
    os.environ["MLIR_AIR_INSTALL_DIR"] = "/elsewhere"
    try:
        toolchain.build_key.cache_clear()
        check(toolchain.build_key() != k1, "another mlir-air install gives another key")
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "bin"))
            tool = os.path.join(d, "bin", "air-opt")
            open(tool, "w").write("a")
            os.utime(tool, ns=(1, 1))
            os.environ["MLIR_AIR_INSTALL_DIR"] = d
            toolchain.build_key.cache_clear()
            k2 = toolchain.build_key()
            open(tool, "w").write("ab")
            toolchain.build_key.cache_clear()
            check(
                toolchain.build_key() != k2,
                "an air-opt rebuilt in place gives another key",
            )
    finally:
        if saved is None:
            os.environ.pop("MLIR_AIR_INSTALL_DIR")
        else:
            os.environ["MLIR_AIR_INSTALL_DIR"] = saved
        toolchain.build_key.cache_clear()


import triton  # noqa: E402
import triton.language as tl  # noqa: E402


@triton.jit
def _scale(X, Y, stride, N: tl.constexpr):
    r = tl.program_id(0)
    x = tl.load(X + r * stride + tl.arange(0, N))
    tl.store(Y + r * stride + tl.arange(0, N), x * 3.0)


@triton.jit
def _store_then_load(X, Y, N: tl.constexpr):
    c = tl.arange(0, N)
    x = tl.load(X + c)
    tl.store(X + c, x + 1.0)
    tl.store(Y + c, tl.load(X + c))


@triton.jit
def _in_place_loop(X, T: tl.constexpr, N: tl.constexpr):
    c = tl.arange(0, N)
    for i in range(T):
        x = tl.load(X + c)
        tl.store(X + c, x * 2.0)


def check_route_cpu():
    from triton.backends.amd_triton_npu.zero_config import route, slicer

    print("launches the slices would get wrong:")
    x = torch.arange(8, dtype=torch.float32)
    y = torch.zeros(8)
    recs = route.launch(_scale, (1, 1, 1), (), dict(X=x, Y=y, stride=8, N=8), False)
    check(
        [r["route"] for r in recs] == ["host"] and "fp_fusion" in recs[0]["why"],
        "enable_fp_fusion=False: on the CPU",
    )
    check(torch.equal(y, x * 3), "and computed there")
    s = slicer.Sliced(_scale)
    check(s.loads_after_stores == {}, "an integer stride shared by X and Y: no hazard")
    s = slicer.Sliced(_store_then_load)
    check(
        "X" in s.loads_after_stores and "Y" not in s.loads_after_stores,
        "X loaded after a store to it (Y only stored)",
    )
    x = torch.arange(8, dtype=torch.float32)
    y = torch.zeros(8)
    recs = route.launch(_store_then_load, (1, 1, 1), (), dict(X=x, Y=y, N=8))
    check(
        [r["route"] for r in recs] == ["host"] and "after a store" in recs[0]["why"],
        "such a launch: on the CPU",
    )
    check(
        torch.equal(y, torch.arange(8.0) + 1), "where the load reads the stored value"
    )
    s = slicer.Sliced(_in_place_loop)
    check(
        "X" in s.loads_after_stores,
        "a load in the loop of a store to it (the next iteration's load)",
    )


@triton.jit
def _locked_sum(X, Acc, Lock, N: tl.constexpr):
    c = tl.arange(0, N)
    x = tl.load(X + tl.program_id(0) * N + c)
    Count = Lock + 1
    while tl.atomic_cas(Lock, 0, 1) == 1:
        pass
    count = tl.load(Count)
    if count == 0:
        tl.atomic_xchg(Count, 1)
    else:
        x += tl.load(Acc + c)
    tl.store(Acc + c, x)
    tl.debug_barrier()
    tl.atomic_xchg(Lock, 0)


@triton.jit
def _locked_two(X, A, B, Lock, N: tl.constexpr, M: tl.constexpr):
    c = tl.arange(0, N)
    x = tl.load(X + tl.program_id(0) * N + c)
    y = x * 2.0
    Count = Lock + 1
    while tl.atomic_cas(Lock, 0, 1) == 1:
        pass
    count = tl.load(Count)
    if count == 0:
        tl.atomic_xchg(Count, 1)
    else:
        x += tl.load(A + c)
        y += tl.load(B + c, mask=c < M)
    tl.store(A + c, x)
    tl.store(B + c, y, mask=c < M)
    tl.debug_barrier()
    tl.atomic_xchg(Lock, 0)


def check_lockacc_dtype():
    from triton.backends.amd_triton_npu.driver_scope import driver_scope
    from triton.backends.amd_triton_npu.zero_config import lockacc

    print("locked accumulation:")
    la = lockacc.LockAcc(_locked_sum)

    class Reached(Exception):
        pass

    def device(*a):
        raise Reached

    def run(dtype):
        kw = dict(
            X=torch.ones(8, dtype=dtype),
            Acc=torch.zeros(4, dtype=dtype),
            Lock=torch.zeros(2, dtype=torch.int32),
            N=4,
        )
        try:
            la.run((2,), (), kw, device, lambda: driver_scope("cpu"))
        except Reached:
            return "device"
        except lockacc.NotLockAcc as e:
            return str(e)
        return "ran"

    check(run(torch.float32) == "device", "a float32 sum reaches the device")
    check("float32" in run(torch.int32), "an int32 sum is refused before it runs")

    def on_cpu(dev, grid, args, opts):
        # (the device kernel's contributions, computed on the CPU)
        with driver_scope("cpu"):
            dev[grid](*args, **opts)

    lock = torch.tensor([0, 1], dtype=torch.int32)  # Count already set
    acc = torch.full((4,), 2048.0, dtype=torch.float16)
    kw = dict(X=torch.ones(2048 * 4, dtype=torch.float16), Acc=acc, Lock=lock, N=4)
    la.run((2048,), (), kw, on_cpu, lambda: driver_scope("cpu"))
    check(
        bool((acc == 2048).all()),
        "fp16 2048 plus 2048 ones, each add rounded: 2048, as on the CPU",
    )
    kw = dict(
        X=torch.ones(8),
        Acc=torch.zeros(2, 2).t(),
        Lock=torch.zeros(2, dtype=torch.int32),
        N=4,
    )
    try:
        la.run((2,), (), kw, on_cpu, lambda: driver_scope("cpu"))
        refused = False
    except lockacc.NotLockAcc as e:
        refused = "contiguous" in str(e)
    check(refused, "a non-contiguous target is refused")
    la2 = lockacc.LockAcc(_locked_two)
    a, b = torch.zeros(4), torch.zeros(4)
    kw = dict(
        X=torch.ones(8), A=a, B=b, Lock=torch.zeros(2, dtype=torch.int32), N=4, M=0
    )
    la2.run((2,), (), kw, on_cpu, lambda: driver_scope("cpu"))
    check(
        bool((a == 2).all() and (b == 0).all()),
        "a fully masked second store: the first summed once, no error",
    )


def check_core_math():
    import importlib.util

    from triton.backends.amd_triton_npu.driver_scope import driver_scope
    from triton.backends.amd_triton_npu.zero_config import slicer

    print("the cores' stand-ins:")
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "zc_helpers.py")
        with open(path, "w") as f:
            f.write(
                "import triton\nimport triton.language as tl\n"
                "from triton.language.extra import air\n" + slicer.HELPERS + """

@triton.jit
def probe(A, B, M, L2, MX, W, RS, SQ, SC, N: tl.constexpr):
    c = tl.arange(0, N)
    a = tl.load(A + c)
    b = tl.load(B + c)
    m = tl.load(M + c)
    tl.store(L2 + c, _sl_log2(a))
    tl.store(MX + c, _sl_maximum(a, b))
    tl.store(W + c, _sl_where(m, a, b, 0.0))
    tl.store(RS + c, _sl_rsqrt(a))
    tl.store(SQ + c, _sl_sqrt(a))
    tl.store(SC, _sl_log2(tl.load(A)))
    tl.store(SC + 1, _sl_rsqrt(tl.load(A + 2)))
    tl.store(SC + 2, _sl_sqrt(tl.load(A + 2)))
    tl.store(SC + 3, _sl_sqrt(tl.load(A + 3)))
    tl.store(SC + 4, _sl_rsqrt(tl.load(A + 4)))
"""
            )
        spec = importlib.util.spec_from_file_location("zc_helpers", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        inf, nan = float("inf"), float("nan")
        a = torch.tensor([8.0, 0.5, 0.0, -1.0, inf, nan, 1e-40, 3.0])
        b = torch.tensor([1.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, -inf])
        m = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        out = [torch.zeros(8) for _ in range(6)]
        with driver_scope("cpu"):
            mod.probe[(1,)](a, b, m, *out, N=8)
    l2, mx, w, rs, sq, sc = out
    check(
        abs(l2[0] - 3) < 1e-4 and abs(l2[1] + 1) < 1e-4,
        "log2 of positive normal floats",
    )
    check(
        not bool(torch.isfinite(l2[2:7]).any()),
        "log2 of 0, -1, inf, NaN, subnormal: non-finite",
    )
    check(mx[0] == 8 and mx[1] == 2, "maximum of finite values")
    check(bool(torch.isnan(mx[7])), "maximum(3, -inf): NaN, not a wrong finite")
    check(bool(torch.isnan(w[7])), "where selecting 3 over -inf: NaN")
    check(
        abs(rs[0] - 8**-0.5) < 1e-6 and abs(sq[0] - 8**0.5) < 1e-5,
        "rsqrt, sqrt of 8",
    )
    check(
        not bool(torch.isfinite(rs[2:7]).any()),
        "rsqrt of 0, -1, inf, NaN, subnormal: non-finite",
    )
    check(sq[2] == 0, "sqrt(0) = 0")
    check(
        abs(sc[0] - 3) < 1e-4 and sc[2] == 0,
        "scalar: log2(8) = 3, sqrt(0) = 0",
    )
    check(
        not bool(torch.isfinite(sc[[1, 3, 4]]).any()),
        "scalar: rsqrt(0), sqrt(-1), rsqrt(inf) non-finite",
    )
    check(
        not bool(torch.isfinite(sq[3:7]).any()),
        "sqrt of -1, inf, NaN, subnormal: non-finite",
    )


def check_guard():
    from types import SimpleNamespace

    from triton.backends.amd_triton_npu.zero_config import slicer

    print("non-finite guard:")
    t = torch.tensor([1.0, float("-inf")])

    def raises(inexact):
        try:
            slicer.Sliced._guard(SimpleNamespace(inexact=inexact), [t], "tiles")
        except slicer.NotSliceable:
            return True
        return False

    check(raises(True), "cores with inexact selects given -inf: to the host")
    check(not raises(False), "cores with real selects given -inf: stay")
    check(slicer.Sliced(_scale).inexact is False, "x * 3 has no inexact select")


def check_session_pool():
    from triton.backends.amd_triton_npu import driver
    from triton.backends.amd_triton_npu.zero_config import toolchain

    print("hw_context pool:")

    class Dev:
        def __init__(self):
            self.ctx, self.opens = None, 0

        def open(self):
            self.ctx, self.opens = object(), self.opens + 1

        def close(self):
            self.ctx = None

    class Run:
        def __init__(self, dev):
            self.dev = dev

        def start(self):
            assert self.dev.ctx is not None

        def wait(self):
            pass

    saved = driver._MAX_LIVE_SESSIONS, dict(driver._live_sessions)
    driver._MAX_LIVE_SESSIONS = 2
    driver._live_sessions.clear()
    try:
        devs = [Dev() for _ in range(3)]
        for d in devs:
            toolchain.dispatch(d, Run(d))
        check(
            devs[0].ctx is None and devs[2].ctx is not None,
            "a third device closes the least recently used one's context",
        )
        toolchain.dispatch(devs[0], Run(devs[0]))
        check(devs[0].opens == 2, "which opens it again at its next launch")
    finally:
        driver._MAX_LIVE_SESSIONS = saved[0]
        driver._live_sessions.clear()
        driver._live_sessions.update(saved[1])


def check_records():
    from triton.backends.amd_triton_npu.zero_config import route

    print("route records:")
    x, y = torch.arange(8.0), torch.zeros(8)
    route.ROUTES.clear()
    kw = dict(X=x, Y=y, stride=8, N=8)
    recs = route.launch(_scale, (1, 1, 1), (), kw, False)
    check(len(recs) == 1 and route.ROUTES == [], "returned, not kept by default")
    route.RECORD = True
    try:
        route.launch(_scale, (1, 1, 1), (), kw, False)
        check(len(route.ROUTES) == 1, "kept with RECORD")
    finally:
        route.RECORD = False
        route.ROUTES.clear()

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from fuzz import worker

    real = worker._run

    def fake(case, backend, seed, workdir):
        route.ROUTES.append({"route": "attention"})
        res = {"routes": list(route.ROUTES)}
        route.ROUTES.append({"route": "host", "why": "rerun"})
        return res

    worker._run = fake
    try:
        res = worker.run(None, "npu", 0, "")
        check(
            [r["route"] for r in res["routes"]] == ["attention", "host"],
            "the fuzz worker reports the reruns' routes too",
        )
    finally:
        worker._run = real
        route.RECORD = False
        route.ROUTES.clear()


def check_attention_check():
    from triton.backends.amd_triton_npu.zero_config import attention, attention_prog

    print("attention template check:")
    r = dict(
        q=torch.zeros(1, 1, 64, 64),
        k=torch.zeros(1, 1, 64, 64),
        v=torch.zeros(1, 1, 64, 64),
        o=torch.zeros(1, 1, 64, 64),
        M=torch.zeros(1, 1, 64),
        sm_scale=1.0,
        causal=False,
        block_m=64,
    )

    class S:
        def __init__(self):
            self.kernel = self
            self.runs = 0
            self._afp = next(iter(attention.KNOWN))

        def bind(self, args, kwargs):
            return {"q": r["q"], "o": r["o"], "M": r["M"]}, {}

        def census(self, *a):
            return None

        counts = torch.zeros(1)

        def __getitem__(self, grid):
            def run(*a, **k):
                self.runs += 1

            return run

    real = attention.recognize, attention_prog.attn_npu
    attention.recognize = lambda *a: r
    attention_prog.attn_npu = lambda *a: (
        torch.ones(1, 1, 64, 64),
        torch.zeros(1, 1, 64),
    )
    try:
        s = S()
        for _ in range(2):
            try:
                attention.run(s, (1, 1, 1), (), {})
            except RuntimeError:
                pass
        check(s.runs == 2, "a failed check is made again at the next launch")
        attention_prog.attn_npu = lambda *a: (
            torch.zeros(1, 1, 64, 64),
            torch.zeros(1, 1, 64),
        )
        s1, s2 = S(), S()
        attention.run(s1, (1, 1, 1), (), {})
        attention.run(s1, (1, 1, 1), (), {})
        attention.run(s2, (1, 1, 1), (), {})
        check(s1.runs == 1, "a passed check is kept for the kernel")
        check(s2.runs == 1, "and not taken for another kernel")
    finally:
        attention.recognize, attention_prog.attn_npu = real


@triton.jit
def _batched_dot(A, B, C, NB: tl.constexpr, KT: tl.constexpr):
    r = tl.arange(0, 16)
    for bt in range(NB):
        acc = tl.zeros((16, 16), dtype=tl.float32)
        for k in range(KT):
            a = tl.load(A + bt * 256 + r[:, None] * 16 + r[None, :])
            b = tl.load(B + r[:, None] * 16 + r[None, :])
            acc = tl.dot(a, b, acc)
        tl.store(C + bt * 256 + r[:, None] * 16 + r[None, :], acc)


@triton.jit
def _loaded_bound(X, Count, Y, N: tl.constexpr):
    c = tl.arange(0, N)
    n = tl.load(Count)
    acc = tl.zeros((N,), dtype=tl.float32)
    for i in range(n):
        acc += tl.load(X + i * N + c)
    tl.store(Y + c, acc)


SCALE = tl.constexpr(2.0)


@triton.jit
def _scaled(X, Y, N: tl.constexpr):
    c = tl.arange(0, N)
    tl.store(Y + c, tl.load(X + c) * SCALE)


def check_refused():
    from triton.backends.amd_triton_npu.zero_config import gemm, slicer

    print("refused:")

    def refused(kernel):
        try:
            slicer.Sliced(kernel)
        except slicer.NotSliceable as e:
            return str(e)
        return ""

    check("inside another loop" in refused(_batched_dot), "a tl.dot chain in a loop")
    check("loaded data" in refused(_loaded_bound), "a loop bound loaded from memory")
    t = torch.zeros(1, 1, 64, 64, dtype=torch.int8)
    try:
        gemm.gemm_programs(t, t, (1, 1, 1))
        why = ""
    except ValueError as e:
        why = str(e)
    check("floating point" in why, "int8 GEMM operands")


def check_deps():
    from triton.backends.amd_triton_npu.zero_config import route, slicer

    print("kernel dependencies:")
    global SCALE
    k1 = slicer.kernel_deps(_scaled)
    s1 = route._sliced_for(_scaled)
    SCALE = tl.constexpr(3.0)
    try:
        check(slicer.kernel_deps(_scaled) != k1, "a changed global changes the key")
        check(route._sliced_for(_scaled) is not s1, "and the kernel is sliced again")
    finally:
        SCALE = tl.constexpr(2.0)


def check_attention_fingerprint():
    import copy

    from triton.backends.amd_triton_npu.driver_scope import driver_scope
    from triton.backends.amd_triton_npu.zero_config import attention, slicer

    print("attention fingerprint:")
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    with driver_scope("npu"):
        from fuzz.corpus.tutorials import _upstream_06 as up
    fdef = slicer.Sliced(up._attn_fwd.fn).fdef
    check(attention.fingerprint(fdef) in attention.KNOWN, "the tutorial's kernel")
    renamed = copy.deepcopy(fdef)
    local = next(
        n.id
        for n in ast.walk(renamed)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    )
    for n in ast.walk(renamed):
        if isinstance(n, ast.Name) and n.id == local:
            n.id = local + "_renamed"
    check(attention.fingerprint(renamed) in attention.KNOWN, "with a local renamed")
    check(
        attention.fingerprint(ast.parse(ast.unparse(fdef)).body[0])
        == attention.fingerprint(fdef),
        "the same after unparsing and parsing again",
    )
    bare = copy.deepcopy(fdef)
    for n in ast.walk(bare):
        for f in ("type_params", "type_comment"):
            if hasattr(n, f):
                delattr(n, f)
    padded = copy.deepcopy(fdef)
    for n in ast.walk(padded):
        if isinstance(n, ast.FunctionDef):
            n.type_params = []
    check(
        attention.fingerprint(bare) == attention.fingerprint(padded),
        "independent of the fields only some Python versions have",
    )
    changed = copy.deepcopy(fdef)
    for n in ast.walk(changed):
        if isinstance(n, ast.Constant) and n.value == 1.44269504:
            n.value = 1.5
    check(
        attention.fingerprint(changed) not in attention.KNOWN, "with a constant changed"
    )

    class S:
        def __init__(self):
            self._afp = "0" * 16

    check(attention.run(S(), (1, 1, 1), (), {}) is False, "an unknown kernel declined")


def check_threads():
    import threading
    import time as _time

    from triton.backends.amd_triton_npu.zero_config import route

    print("threads:")
    inside, overlap = [0], [False]
    real = route._launch

    def slow(fn, grid, args, kwargs, fp_fusion=True):
        inside[0] += 1
        overlap[0] |= inside[0] > 1
        _time.sleep(0.05)
        route._records.append({"route": "x", "kernel": "k"})
        inside[0] -= 1

    route._launch = slow
    try:
        out = []
        ts = [
            threading.Thread(
                target=lambda: out.append(route.launch(None, None, (), {}))
            )
            for _ in range(4)
        ]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        check(not overlap[0], "one launch at a time")
        check(all(len(r) == 1 for r in out), "each with its own records")
    finally:
        route._launch = real


def check_stack_retry():
    import subprocess

    from triton.backends.amd_triton_npu import fused_device
    from triton.backends.amd_triton_npu.zero_config import toolchain

    print("core stack:")
    built = []

    class Fake:
        def __init__(self, name, proj):
            pass

        def add_air(self, name, text):
            self.text = text

        def compile(self, stack_size, **kw):
            built.append(stack_size)
            if stack_size < self.need:
                raise subprocess.CalledProcessError(
                    1,
                    "aircc",
                    output=b"error: stack_size = %d is insufficient: this core "
                    b"needs %d bytes; increase stack_size to %d"
                    % (stack_size, self.need, self.need),
                )

    class Sk:
        def module_text(self, stack):
            return f"stack {stack}"

    real = fused_device.FusedDevice
    fused_device.FusedDevice = Fake
    try:
        Fake.need = 4224
        dev = toolchain.compile_device("l", Sk(), "", ())
        check(
            built == [4096, 4224] and dev.text == "stack 4224",
            "rebuilt once with the stack aircc measures",
        )
        built.clear()
        Fake.need = toolchain.STACK_MAX + 64
        try:
            toolchain.compile_device("l", Sk(), "", ())
            raised = False
        except subprocess.CalledProcessError:
            raised = True
        check(raised and built == [4096], "past STACK_MAX: the build fails")
    finally:
        fused_device.FusedDevice = real


def check_oracle():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from fuzz.oracle import compare
    from fuzz.case import Tol

    print("fuzz oracle:")
    ref = torch.tensor([1.0, float("nan")])
    check(not compare(torch.tensor([1.0, 2.0]), ref, Tol(0, 0))["ok"], "a lost NaN")
    check(
        not compare(torch.tensor([float("nan"), float("nan")]), ref, Tol(0, 0))["ok"],
        "an extra NaN",
    )
    check(compare(ref.clone(), ref, Tol(0, 0))["ok"], "the same NaNs")


def main():
    check_applies()
    check_launcher()
    check_overlap()
    check_fixups()
    check_options()
    check_build_key()
    check_route_cpu()
    check_lockacc_dtype()
    check_core_math()
    check_guard()
    check_session_pool()
    check_records()
    check_attention_check()
    check_oracle()
    check_refused()
    check_deps()
    check_attention_fingerprint()
    check_threads()
    check_stack_retry()
    if failures:
        print(f"{len(failures)} check(s) failed")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
