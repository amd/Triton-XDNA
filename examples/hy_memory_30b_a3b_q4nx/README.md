# Hy-Memory-30B-A3B (Q4_K, superkernel decode)

Hy-Memory-30B-A3B is a mixture-of-experts model: 48 layers, each with
attention and a sigmoid router over 128 experts. This example decodes it
greedily on NPU2, with every NPU kernel written in Triton as `tl.extra.air`
superkernels in [`../llm_q4nx/hy_superkernel`](../llm_q4nx/hy_superkernel).
It follows mlir-air's `llms/hy_memory_30b_a3b_q4nx` design:

- The 48 layers run in one dispatch: 12 waves of 4 layers per launch, with the
  router picking and fetching each token's experts on the device. The LM head
  runs in a second dispatch.
- Both are full ELFs. Their buffers, including the KV cache, stay on the
  device, and the two hw_contexts take turns without an xclbin switch.
- The prompt is prefilled on the superkernel prefill device
  (`hy_superkernel/prefill.py`): the experts' GEMMs run on runs of expert
  blocks, the router runs on the CPU as a Triton kernel, and the prefill's K
  and V go into the decode's cache. The LM head on the prompt's last row
  gives the first token.
- Each token is checked against mlir-air's CPU reference, given the same
  tokens before it.

The weights are FastFlowLM's bundle (`FastFlowLM/Hy-Memory-30B-A3B-NPU2`, or a
local copy named by `Q4NX_MODEL_SOURCE`). The weight loader and the reference
come from mlir-air's sources at the pinned commit (`make air-src`).

```sh
source sandbox/bin/activate
source /opt/xilinx/xrt/setup.sh && source utils/env_setup.sh
cd examples/hy_memory_30b_a3b_q4nx
make air-src     # once: mlir-air's sources at the pinned commit
make compile     # once: the prefill device, into PREFILL_DIR (build/prefill)
make run         # prefill and greedy decode of PROMPT, checked against the CPU reference
make verify      # kernel, router and prefill tests against the reference, then run
make profile     # TTFT of a CTX-token prompt and the decode time per token
```

With `PREFILL_DIR=` the prompt goes through the decode one token at a time
instead.
