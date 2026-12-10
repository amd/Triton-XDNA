# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# Hy-Memory-30B-A3B on NPU2 with Triton superkernels. The decode runs the 48
# layers in one dispatch (12 waves of 4 per launch, the router choosing and
# fetching the experts on the device) and the LM head in a second; each is a
# full ELF. The prompt is prefilled on the superkernel prefill device. The
# weights are FastFlowLM's bundle (FastFlowLM/Hy-Memory-30B-A3B-NPU2, or
# Q4NX_MODEL_SOURCE). The CPU reference and the weight loader are mlir-air's
# (llms/hy_memory_30b_a3b_q4nx, `make air-src`).
#
#   make compile   Build the prefill device into PREFILL_DIR
#   make run       Prefill and greedy decode of PROMPT, each token checked
#                  against the CPU reference
#   make verify    The Q4_K GEMV, the LM head, a layer and a wave of four, the
#                  router and the prefill against the reference, then run
#   make profile   TTFT of a CTX-token prompt and the decode time per token
#   make air-src   Fetch mlir-air's sources at the pinned commit
#
# With PREFILL_DIR= the prompt goes through the decode one token at a time.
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
PREFILL_DIR ?= $(srcdir)/build/prefill
PREFILL_DEP := $(if $(PREFILL_DIR),$(PREFILL_DIR)/manifest.json)
PREFILL_ARG := $(if $(PREFILL_DIR),--fused-dir $(PREFILL_DIR) --warm)

.PHONY: help compile run verify profile air-src clean

help:
	@echo "Hy-Memory-30B-A3B -- Triton superkernels on NPU2"
	@echo ""
	@echo "  make compile   Build the prefill device into PREFILL_DIR"
	@echo "  make run       Prefill and greedy decode of PROMPT, checked against the CPU reference"
	@echo "  make verify    Kernel, router and prefill tests against the reference, then run"
	@echo "  make profile   TTFT of a CTX=$(CTX)-token prompt and the decode time per token"
	@echo "  make air-src   Fetch mlir-air's sources at the pinned commit"

%/manifest.json:
	cd $(shared) && $(PYTHON) -m hy_superkernel.prefill build $*

compile: $(PREFILL_DEP)

run: $(PREFILL_DEP)
	$(PYTHON) $(DRIVER) --prompt "$(PROMPT)" --gen $(GEN) --maxl $(MAXL) $(PREFILL_ARG)

verify: $(PREFILL_DEP)
	cd $(shared) && $(PYTHON) test_hy_q4k.py
	cd $(shared) && $(PYTHON) test_hy_lm_head.py
	cd $(shared) && $(PYTHON) test_hy_decode.py
	cd $(shared) && $(PYTHON) test_hy_decode.py --per-wave 4 --count 4
	cd $(shared) && $(PYTHON) test_hy_router.py
	$(if $(PREFILL_DIR),cd $(shared) && $(PYTHON) test_hy_prefill.py $(PREFILL_DIR) --prompt-len 300)
	$(MAKE) -f $(firstword $(MAKEFILE_LIST)) run

profile: $(PREFILL_DEP)
	$(PYTHON) $(DRIVER) --prompt "$(PROMPT)" --prompt-len $(CTX) --gen $(GEN) \
	  --maxl $$(( $(CTX) + $(GEN) )) --no-ref $(PREFILL_ARG)

air-src:
	@$(PYTHON) $(root)/utils/fetch_mlir_air_src.py

clean:
	rm -rf $(srcdir)/__pycache__ $(srcdir)/build
