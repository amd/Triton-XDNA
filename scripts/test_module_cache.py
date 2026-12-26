# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""The in-process module cache and the XRT session bookkeeping beside it.

``compile_module``'s launch keeps loaded launcher modules by a key computed
before anything is compiled. Two kernels with the same IR, grid and name can
still need different launchers (a different signature) or different ELFs (a
different core stack size), so the key has to tell them apart: a shared entry
calls a launcher with the wrong arity, or runs the wrong ELF.

Several keys can also share one module (one .so; see ``_load_launcher``), and so
one XRT session. The session LRU has to count that module once: counted twice,
evicting one key releases the session the other key is using.

Launches stop where the fast path misses, before anything is lowered, and the
target is set explicitly, so this needs XRT and mlir-aie installed but no NPU.
"""

import sys

import triton.backends.amd_triton_npu.driver as drv
from triton.backends.amd_triton_npu.config import npu_config

failures = []


def check(ok, what):
    print(f"  {'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        failures.append(what)


class Miss(Exception):
    """Raised where a launch would start lowering: the fast path missed."""


class Lookups(dict):
    """The module cache, recording the keys the fast path looks up."""

    def __init__(self):
        super().__init__()
        self.asked = []

    def __contains__(self, key):
        self.asked.append(key)
        return super().__contains__(key)


# launch parses the IR it is given, which is triton-shared output (func, not tt).
ASM = b"module { func.func @k() { return } }"
PLACEHOLDER = "KERNEL_NAME_PLACEHOLDER"
METADATA = (None,) * 6 + ("k",)  # kernel_metadata[6] is the kernel name


def launch(launch_fn):
    """("hit", key) or ("miss", key) for one launch of ``ASM`` on a 1x1x1 grid."""
    cache = drv._global_module_cache
    try:
        launch_fn(1, 1, 1, None, ASM, METADATA, None, None, None)
    except Miss:
        return "miss", cache.asked[-1]
    return "hit", cache.asked[-1]


def test_cache_key():
    saved = (
        drv._global_module_cache,
        drv._ttshared_to_air,
        drv._launch_with_session,
        npu_config.target,
        npu_config._core_stack_size,
    )

    def no_lowering(*args, **kwargs):
        raise Miss

    drv._global_module_cache = Lookups()
    drv._ttshared_to_air = no_lowering
    drv._launch_with_session = lambda key, mod, *args: mod
    npu_config.target = "npu2"
    try:
        a = drv.compile_module(f"launcher a {PLACEHOLDER}(x)", PLACEHOLDER)
        b = drv.compile_module(f"launcher b {PLACEHOLDER}(x, y)", PLACEHOLDER)

        state, key_a = launch(a)
        check(state == "miss", "a cold cache misses")
        drv._global_module_cache[key_a] = "module a"
        check(launch(a) == ("hit", key_a), "the same kernel again hits")

        state, key_b = launch(b)
        check(
            state == "miss" and key_b != key_a,
            "the same IR with another launcher does not reuse its module",
        )

        # Shapes that differ only in their boundary tiles share IR and grid.
        c300 = drv.compile_module(
            f"launcher a {PLACEHOLDER}(x)", PLACEHOLDER, actual_sizes="300,64,1"
        )
        c310 = drv.compile_module(
            f"launcher a {PLACEHOLDER}(x)", PLACEHOLDER, actual_sizes="310,64,1"
        )
        _, key_300 = launch(c300)
        drv._global_module_cache[key_300] = "module 300"
        state, key_310 = launch(c310)
        check(
            state == "miss" and key_310 != key_300,
            "the same IR with other actual sizes does not reuse its module",
        )

        # npu2 and npu3 both compile to an ELF.
        npu_config.target = "npu3"
        state, key_t = launch(a)
        check(
            state == "miss" and key_t != key_a,
            "the same kernel for another target does not reuse its module",
        )
        npu_config.target = "npu2"

        # A default stack may grow to what aiecc measures; one set may not.
        check(not npu_config.core_stack_size_is_set, "the stack size starts unset")
        npu_config.core_stack_size = npu_config.core_stack_size
        state, key_d = launch(a)
        check(
            state == "miss" and key_d != key_a,
            "the default stack size set does not reuse the module of it unset",
        )

        npu_config.core_stack_size = npu_config.core_stack_size * 2
        state, key_s = launch(a)
        check(
            state == "miss" and key_s != key_a,
            "the same kernel with another stack size does not reuse its module",
        )
    finally:
        (
            drv._global_module_cache,
            drv._ttshared_to_air,
            drv._launch_with_session,
            npu_config.target,
            npu_config._core_stack_size,
        ) = saved


class Module:
    """A launcher holding an XRT session, counting how often it gives it back."""

    def __init__(self):
        self.released = 0

    def launch(self, *args):
        return "ran"

    def release_session(self):
        self.released += 1


def test_session_aliases():
    saved = drv._MAX_LIVE_SESSIONS, dict(drv._live_sessions)
    drv._live_sessions.clear()
    drv._MAX_LIVE_SESSIONS = 1
    try:
        shared, other = Module(), Module()
        for _ in range(3):
            drv._launch_with_session("alias 1", shared)
            drv._launch_with_session("alias 2", shared)
        check(
            shared.released == 0,
            "two keys of one module alternating keep its session "
            f"(released {shared.released}x)",
        )
        check(len(drv._live_sessions) == 1, "the module is listed once")

        drv._launch_with_session("other", other)
        check(
            shared.released == 1 and list(drv._live_sessions) == ["other"],
            "another module still evicts it at the cap",
        )
    finally:
        drv._MAX_LIVE_SESSIONS = saved[0]
        drv._live_sessions.clear()
        drv._live_sessions.update(saved[1])


def main():
    print("in-process cache key:")
    test_cache_key()
    print("session LRU:")
    test_session_aliases()
    if failures:
        print(f"FAIL: {len(failures)} check(s)")
        return 1
    print("PASS: module cache")
    return 0


if __name__ == "__main__":
    sys.exit(main())
