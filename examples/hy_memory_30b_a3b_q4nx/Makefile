# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# Hy-Memory-30B-A3B on NPU2, its decode as Triton superkernels: the 48 layers
# in one dispatch (12 waves of 4 per launch, the router choosing and fetching
# the experts on the device) and the LM head in a second; each is a full ELF.
# The weights are FastFlowLM's bundle (FastFlowLM/Hy-Memory-30B-A3B-NPU2, or
# Q4NX_MODEL_SOURCE). The CPU reference and the weight loader are mlir-air's
# (llms/hy_memory_30b_a3b_q4nx, `make air-src`).
#
#   make run       Greedy decode of PROMPT, each token checked against the CPU
#                  reference
#   make verify    The Q4_K GEMV, the LM head, a layer and a wave of four
#                  against the reference, then run
#   make profile   Decode time per token at context CTX
#   make air-src   Fetch mlir-air's sources at the pinned commit
#
# Run these first, from the repo root:
#
#   source sandbox/bin/activate
#   source /opt/xilinx/xrt/setup.sh && source utils/env_setup.sh

PYTHON  ?= python3
srcdir  := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))
DRIVER  := $(srcdir)/$(notdir $(srcdir))_inference.py
shared  := $(realpath $(srcdir)/../llm_q4nx)
root    := $(realpath $(srcdir)/../..)

PROMPT ?= The capital of France
GEN    ?= 8
MAXL   ?= 64
## make profile: the prompt repeated to CTX tokens, then GEN tokens timed
CTX    ?= 1024

.PHONY: help run verify profile air-src clean

help:
	@echo "Hy-Memory-30B-A3B -- Triton superkernel decode on NPU2"
	@echo ""
	@echo "  make run       Greedy decode of PROMPT, checked against the CPU reference"
	@echo "  make verify    Kernel tests against the reference, then run"
	@echo "  make profile   Decode time per token at context CTX=$(CTX)"
	@echo "  make air-src   Fetch mlir-air's sources at the pinned commit"

run:
	$(PYTHON) $(DRIVER) --prompt "$(PROMPT)" --gen $(GEN) --maxl $(MAXL)

verify:
	cd $(shared) && $(PYTHON) test_hy_q4k.py
	cd $(shared) && $(PYTHON) test_hy_lm_head.py
	cd $(shared) && $(PYTHON) test_hy_decode.py
	cd $(shared) && $(PYTHON) test_hy_decode.py --per-wave 4 --count 4
	$(MAKE) -f $(firstword $(MAKEFILE_LIST)) run

profile:
	$(PYTHON) $(DRIVER) --prompt "$(PROMPT)" --prompt-len $(CTX) --gen $(GEN) \
	  --maxl $$(( $(CTX) + $(GEN) )) --no-ref

air-src:
	@$(PYTHON) $(root)/utils/fetch_mlir_air_src.py

clean:
	rm -rf $(srcdir)/__pycache__
