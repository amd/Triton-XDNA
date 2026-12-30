# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Muse Glimmer 1.5 30B's prefill as a Triton program: the run-time shape bfp16 GEMMs (gemm.py) and the flash
attention variants (attention.py) as one-op superkernels, their cores calling mlir-air's generated microkernels
(air.generators) through `tl.extra.air.extern`; the host steps on triton-cpu (host.py); the model and its weights
(model.py), the builds (build.py) and the prefill over them (prefill.py), checked against a PyTorch reference
(reference.py)."""
