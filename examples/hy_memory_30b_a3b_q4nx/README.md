# Hy-Memory-30B-A3B (Q4_K, superkernel prefill and decode)

Hy-Memory-30B-A3B is a mixture-of-experts model: 48 layers, each with
attention and a sigmoid router over 128 experts, 8 a token. Both its prefill
and its decode run on NPU2 as Triton `tl.extra.air` superkernels, following
mlir-air's `llms/hy_memory_30b_a3b_q4nx` design.

- The prefill (`../llm_q4nx/hy_prefill.py`, on `hy_superkernel/prefill.py`)
  runs on a device built from Triton on first use and cached:
  - fp_superkernel's attention and q|k|v and o GEMMs;
  - the experts' GEMMs on runs of expert blocks (`xgemm`), their weights
    resident.
  The router, the experts' gathers and their weighted scatter-add are Triton
  CPU kernels.
- The decode (`hy_superkernel/decoder.py`) is the 48 layers in one dispatch,
  12 waves of 4 per launch, with the router choosing and fetching each
  token's experts on the device. The LM head runs in a second dispatch. Both
  are full ELFs whose buffers, including the KV cache, stay on the device.

It runs through the same harness as the other Q4NX examples, with one
difference: mlir-air's driver for this model has no `generate()`, and there is
no mlir-air decode to build. So the harness decodes it itself
(`registry.ModelSpec.driver_api` "superkernel"):

1. It builds the decoder first.
2. The prefill writes the prompt's K and V into the decoder's cache and takes
   the first token from the decoder's LM head, as mlir-air's driver does.
3. The decoder then generates the rest, one token at a time.

Decoding is greedy only. The gate is the canonical prompt's greedy
continuation (`config.EXPECT_IDS`), as mlir-air's CPU reference generates it.

```sh
source sandbox/bin/activate
source /opt/xilinx/xrt/setup.sh && source utils/env_setup.sh
cd examples/hy_memory_30b_a3b_q4nx
make run         # one prompt, N_TOKENS of output, gated on EXPECT_IDS
make prefill     # the prefill alone and the first-token gate
```

The kernel tests (`../llm_q4nx/test_hy_*.py`) are gated by
`scripts/run_llm_gates.py`:

- the decode's Q4_K GEMV, bit for bit against a model of mlir-air's kernel;
- the LM head, against the dequantized weights;
- a layer and a wave of four, against the reference;
- the prefill's router, against mlir-air's;
- the prefill's logits, against the reference.
