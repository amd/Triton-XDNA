# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Llama-3.2-1B's prefill on one NPU device whose every op comes from Triton:
the GEMMs (`gemm.py`) and attention (`attention.py`) as superkernels on the
dataflow of mlir-air's fused prefill, linked into one device (`build.py`), and
the host side between them as Triton kernels on the CPU (`host.py`), byte for
byte as mlir-air's `hostops.c`. `prefill.py` runs it chunk by chunk."""
