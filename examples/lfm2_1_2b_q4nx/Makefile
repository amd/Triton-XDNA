# LFM2-1.2B Q4_0 on the NPU, the iGPU, or both: Triton superkernels.
#
#   make run             One prompt, N_TOKENS of output  <-- start here
#   make prefill         Prefill only + the Paris gate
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
# The placement is ENGINE and DECODE: the default is the NPU for both
# (ENGINE=triton-fused DECODE=superkernel); ENGINE=igpu DECODE=gpu is the iGPU
# for both, ENGINE=igpu DECODE=superkernel the iGPU prefill and NPU decode.
# The driver's `--mode npu|igpu|hetero` names the same three. There is no
# mlir-air decode to build, so `make compile-decode` and DECODE=npu do not
# apply. The NPU devices are built on first use and cached.

MODEL_NAME := lfm2-1.2b
TITLE      := LFM2-1.2B
PROMPT     ?= The capital of France is

include $(dir $(lastword $(MAKEFILE_LIST)))../llm_q4nx/q4nx.mk
