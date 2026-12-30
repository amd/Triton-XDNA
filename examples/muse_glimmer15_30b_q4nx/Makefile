# Muse Glimmer 1.5 30B Q4NX prefill on the NPU, every device build and host step from Triton.
#
#   make build      The NPU builds (the GEMMs, the flash attention variants) into FUSED_DIR
#   make prefill    300 tokens against the PyTorch reference (logits cosine, next token)
#   make profile    Prefill timing at 1024, 2048 and 4096 tokens ([bench] lines)
#   make test       The host steps against PyTorch (pytest; no NPU, no weights)
#
# From the repo root first (a virtualenv):
#
#   source sandbox/bin/activate
#   source /opt/xilinx/xrt/setup.sh && source utils/env_setup.sh

FUSED_DIR ?= $(CURDIR)/build
LLM_Q4NX  := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))../llm_q4nx)

.PHONY: build prefill profile test

build:
	cd $(LLM_Q4NX) && python -m muse_superkernel.prefill build $(FUSED_DIR)

prefill:
	cd $(LLM_Q4NX) && python -m muse_superkernel.prefill run $(FUSED_DIR) --prompt-len 300

profile:
	cd $(LLM_Q4NX) && python -m muse_superkernel.prefill run $(FUSED_DIR) --lengths 1024,2048,4096 --runs 3

test:
	cd $(LLM_Q4NX) && python test_muse_superkernel_host.py
