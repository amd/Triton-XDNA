# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""A launcher .so imported a second time leaves the other launchers alone.

Every NPU launcher is a single-phase extension module named __npu_dispatch, and
two kernels can share one cached .so. Importing such an extension again makes
CPython re-initialize the module it has under that name -- the launcher loaded
last -- with this .so's functions. driver._load_launcher imports each .so once.

Builds three such modules with the C compiler; needs no NPU.
"""

import os
import subprocess
import sys
import sysconfig
import tempfile

from triton.backends.amd_triton_npu.driver import _load_launcher

SRC = """
#include <Python.h>
static PyObject* which(PyObject* self, PyObject* args) { return PyLong_FromLong(%d); }
static PyMethodDef M[] = {{"which", which, METH_NOARGS, ""}, {NULL, NULL, 0, NULL}};
static struct PyModuleDef D = {PyModuleDef_HEAD_INIT, "__npu_dispatch", NULL, -1, M};
PyMODINIT_FUNC PyInit___npu_dispatch(void) { return PyModule_Create(&D); }
"""

failures = []


def check(ok, what):
    print(f"  {'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        failures.append(what)


def build(tmp, n):
    d = os.path.join(tmp, str(n))
    os.makedirs(d)
    c, so = os.path.join(d, "m.c"), os.path.join(d, "__npu_dispatch.so")
    with open(c, "w") as f:
        f.write(SRC % n)
    cc = os.environ.get("CC", "gcc")
    inc = sysconfig.get_paths()["include"]
    subprocess.run([cc, "-shared", "-fPIC", f"-I{inc}", c, "-o", so], check=True)
    return so


def main():
    with tempfile.TemporaryDirectory() as tmp:
        a, b, c = (build(tmp, n) for n in (1, 2, 3))
        ma = _load_launcher("__npu_dispatch", a)
        mb = _load_launcher("__npu_dispatch", b)
        ma2 = _load_launcher("__npu_dispatch", a)  # a's .so again
        mc = _load_launcher("__npu_dispatch", c)
        check(
            ma.which() == 1 and mb.which() == 2 and mc.which() == 3,
            "each module runs its own .so",
        )
        check(ma2 is ma, "a .so imported again is the same module")
        check(
            mb.which() == 2,
            "importing a .so again leaves the last-loaded launcher alone",
        )
    if failures:
        print(f"FAIL: {len(failures)} check(s)")
        return 1
    print("PASS: launcher load")
    return 0


if __name__ == "__main__":
    sys.exit(main())
