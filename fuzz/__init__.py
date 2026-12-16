# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""Fuzzing Triton-XDNA with unmodified Triton kernels.

A case is one kernel (or a short sequence of kernels)
with one set of arguments; the harness runs it on the NPU, on triton-cpu, and
against a torch reference, and classifies the outcome.
"""
