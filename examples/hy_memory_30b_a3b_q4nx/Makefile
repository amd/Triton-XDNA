# Hy-Memory-30B-A3B Q4NX on the NPU: a Triton superkernel prefill and decode.
#
#   make run             One prompt, N_TOKENS of output  <-- start here
#   make prefill         Prefill only + the Paris gate
#   make profile         Prefill timing, by phase
#
# Run these two lines FIRST, from the repo root. A virtualenv is required --
# `utils/env_setup.sh` pip-installs into whatever Python is active, and the
# system one is externally managed (PEP 668), so it fails there:
#
#   source sandbox/bin/activate          # or however your venv is named
#   source /opt/xilinx/xrt/setup.sh && source utils/env_setup.sh
#
# `make preflight` checks all of this and says what is missing.
#
# The decode is the superkernel only: there is no mlir-air decode to build, so
# `make compile-decode` and DECODE=npu do not apply. The prefill's device is
# built on first use and cached.

MODEL_NAME := hy-memory-30b-a3b
TITLE      := Hy-Memory-30B-A3B
PROMPT     ?= The capital of France is

include $(dir $(lastword $(MAKEFILE_LIST)))../llm_q4nx/q4nx.mk
