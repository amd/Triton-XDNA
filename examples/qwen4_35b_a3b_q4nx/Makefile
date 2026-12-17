# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Qwen4-35B-A3B Q4NX through the shared harness.
#
#   make run             One prompt, N_TOKENS of output  <-- start here
#   make prefill         Prefill only + the Paris gate
#
# Run these two lines FIRST, from the repo root, in a virtualenv:
#
#   source sandbox/bin/activate          # or however your venv is named
#   source /opt/xilinx/xrt/setup.sh && source utils/env_setup.sh
#
# There is no mlir-air decode to build, so `make compile-decode` and
# DECODE=npu do not apply.

MODEL_NAME := qwen4-35b-a3b
TITLE      := Qwen4-35B-A3B
PROMPT     ?= The capital of France is

include $(dir $(lastword $(MAKEFILE_LIST)))../llm_q4nx/q4nx.mk
