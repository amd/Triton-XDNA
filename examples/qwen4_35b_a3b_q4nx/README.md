# Qwen4-35B-A3B (Q4NX)

Qwen4-35B-A3B on NPU2 and the iGPU, from Triton. The model is a mixture of
experts with hyper-connection mixers: 40 layers (3 Gated DeltaNet layers, then
an attention layer whose keys a sparse indexer selects past position 2051),
256 experts, 8 a token, and an n-gram block at layer 1.

```bash
python3 qwen4_35b_a3b_q4nx_inference.py --max-tokens 10 --greedy
python3 qwen4_35b_a3b_q4nx_inference.py --max-tokens 10 --greedy --prefill-engine igpu --decode gpu
```

The default (`--backend npu`) runs on the NPU:

- **Prefill.** The prompt runs on a fused device built from Triton on first
  use and cached (`../llm_q4nx/qwen4_npu`): row-split GEMMs on bfp16
  activations, each layer's experts in one run. The mixers, the recurrence,
  the attention and the router are Triton CPU kernels (`../llm_q4nx/qwen4_host`).
- **Decode.** The 40 layers run in one dispatch, ten waves of four, the
  attention on the device; the LM head runs in a second dispatch
  (`../llm_q4nx/qwen4_superkernel/npu_decode.py`). The prefill's state seeds it.
- **Long contexts.** Up to position 2051 the indexer selects every key, so the
  device attention is the model's. When the prompt and the tokens to generate
  go past that, the decode follows mlir-air's schedule instead
  (`../llm_q4nx/qwen4_air_decode`): the host answers each attention layer with
  the keys the indexer selects, while the dispatch waits.

`--prefill-engine igpu --decode gpu` runs the prefill and the decode on the
iGPU (`../llm_q4nx/qwen4_igpu`, every operator a Triton kernel).

The other `--backend` placements keep the model on the host, as mlir-air's
float32 reference, and place its matrix products:

| `--backend` | Dense sites | Routed experts |
| --- | --- | --- |
| `cpu` | host | host |
| `npu-cpu` | NPU | NPU; experts of one or two rows on the host (Triton CPU kernels) |
| `gpu` | iGPU, `gpu_kernels.matmul` | iGPU, fused expert kernels |
| `hetero` | NPU | iGPU |

The gate is the float32 reference's 10-token greedy continuation
(`config.EXPECT_IDS`). The kernel tests (`../llm_q4nx/test_qwen4_*.py`) run in
`scripts/run_llm_gates.py`.

The weights are `FastFlowLM/Qwen4-35B-A3B-NPU2` (44 GB with the n-gram table).
The decode's packed experts are cached in the Triton cache, per weights file.
