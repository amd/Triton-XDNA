# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Muse Glimmer 1.5 30B Q4NX through the shared harness: the prefill on the NPU,
# the decode on the iGPU.
#
#   make run             One prompt, N_TOKENS of output  <-- start here
#   make prefill         Prefill only + the first-token gate
#   make bench           Prefill timing at 1024, 2048 and 4096 tokens
#   make bench-igpu      The same for the iGPU prefill
#   make test            The host steps and the decode's pieces against PyTorch
#   make serve           An OpenAI-compatible endpoint (http://127.0.0.1:8000/v1) for OpenCode
#
#   make run ENGINE=igpu DECODE=gpu   the prefill on the iGPU as well
#
# Run these two lines FIRST, from the repo root, in a virtualenv:
#
#   source sandbox/bin/activate          # or however your venv is named
#   source /opt/xilinx/xrt/setup.sh && source utils/env_setup.sh
#
# The NPU devices are built from Triton on first use and cached. There is no
# mlir-air decode to build, so `make compile-decode` and DECODE=npu do not
# apply, and nothing reads mlir-air's sources.

MODEL_NAME := muse-glimmer15-30b
TITLE      := Muse Glimmer 1.5 30B
PROMPT     ?= The capital of France is
AIR_SRC    :=

include $(dir $(lastword $(MAKEFILE_LIST)))../llm_q4nx/q4nx.mk

.PHONY: bench bench-igpu test serve

bench: preflight
	@cd $(shared) && $(PYTHON) -m muse_superkernel.prefill bench --lengths 1024,2048,4096

bench-igpu: preflight
	@cd $(shared) && $(PYTHON) -m muse_superkernel.igpu_prefill bench --lengths 1024,2048,4096

test:
	@cd $(shared) && $(PYTHON) test_muse_superkernel_host.py && $(PYTHON) test_muse_superkernel_decode.py \
	  && $(PYTHON) test_muse_chat.py

serve: preflight
	@$(PYTHON) serve.py
