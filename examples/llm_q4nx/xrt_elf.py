# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""mlir-air's XRT full-ELF decode, with its scratchpad written through pyxrt.

mlir-air's `ElfDecode` writes the decode's scratchpad parameters through
mlir-aie's `ParameterScratchpad`, a C++ extension that links its own LLVM.
Imported after Triton, it aborts the process ("Option 'print-inst-addrs'
registered more than once!"). The parameters are a few 32-bit words in a buffer
pyxrt already exposes, so `install` swaps in the backend's writer
(`npu_runner.Scratchpad`), which needs nothing else.
"""

from triton.backends.amd_triton_npu.npu_runner import Scratchpad
from triton.backends.amd_triton_npu.npu_runner import parse_params as _parse_params


def parse(path):
    """params.txt as {name: (slot, kind, (min, max) or None)}."""
    return _parse_params(path)[0]


def install(air):
    """Make `air`'s full-ELF decoder write its scratchpad with `Scratchpad`.

    A no-op for a driver without one. Idempotent: the decode_elf module is
    shared by every model's driver.
    """
    load = getattr(air, "_load_elf_mod", None)
    if load is None:
        return
    elf = load()
    if getattr(elf.ElfDecode, "_pyxrt_scratchpad", False):
        return

    class ElfDecode(elf.ElfDecode):
        _pyxrt_scratchpad = True

        # Only the writer changes. `dispatch` computes the parameter values
        # and calls `write` and `sync`, which `Scratchpad` provides.
        def bind(self, bos):
            self.run = self.xrt.run(self.kern)
            for i, b in enumerate(bos):
                self.run.set_arg(i, b)
            self.params = Scratchpad(self.run, self.params_path)
            print(
                f"[xrt-elf] ONE full ELF: {self.elf_path.name}, L in "
                f"{len(self.params._params)} scratchpad words",
                flush=True,
            )

    elf.ElfDecode = ElfDecode
