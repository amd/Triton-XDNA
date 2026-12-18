# LFM2-1.2B (Q4_0) on the NPU, the iGPU, or both

LFM2-1.2B is a hybrid: of its 16 layers, 6 are attention (per-head QK-norm,
half-split RoPE, grouped queries) and 10 are a gated causal convolution
(`Lfm2ShortConv`); every layer ends in the same SwiGLU. A prefill therefore
hands a decode each ShortConv layer's carried state (the last two rows of its
gated signal) as well as the attention layers' K and V. The weights are the
Hugging Face checkpoint, quantized to Q4_0 on load as mlir-air's
`llms/lfm2_1_2b_q4nx` quantizes it.

```sh
source sandbox/bin/activate
source /opt/xilinx/xrt/setup.sh && source utils/env_setup.sh
cd examples/lfm2_1_2b_q4nx
make run                                               # NPU prefill and decode
python lfm2_1_2b_q4nx_inference.py --mode npu    --max-tokens 20 --greedy
python lfm2_1_2b_q4nx_inference.py --mode igpu   --max-tokens 20 --greedy
python lfm2_1_2b_q4nx_inference.py --mode hetero --max-tokens 20 --greedy
```

| `--mode` | Harness flags | Prefill | Decode |
| --- | --- | --- | --- |
| `npu` (default) | `--prefill-engine triton-fused --decode superkernel` | NPU | NPU |
| `igpu` | `--prefill-engine igpu --decode gpu` | iGPU | iGPU |
| `hetero` | `--prefill-engine igpu --decode superkernel` | iGPU | NPU |

`--prefill-engine triton-fused --decode gpu` (NPU prefill, iGPU decode) and
`--prefill-engine triton --backend cpu` (the float32 host reference) also run.
Decoding is greedy only.

## Engines

- **NPU prefill** (`../llm_q4nx/fp_superkernel/lfm2.py`): the dense models'
  one-device prefill of Triton superkernels, with one more GEMM op for the
  ShortConv in-projection. Attention layers run as a dense model's. A
  ShortConv layer's two projections run on the device; its gating and
  three-tap convolution run on the host in float32, as in mlir-air's fused
  prefill. The device is built on first use and cached.
- **NPU decode** (`../llm_q4nx/fd_superkernel/lfm2_1_2b.py`): all 16 layers
  and the LM head in one dispatch a token. A ShortConv layer is a third wave
  arm: its in-projection in the QKV phase and a conv core in place of
  attention, its state a ring of three rows the device keeps.
- **iGPU prefill and decode** (`../llm_q4nx/lfm2_prefill.py`
  `Lfm2GpuDecode`): Triton kernels over the packed Q4_0 codes, the KV slab and
  the ShortConv state resident on the iGPU.

The harness decodes this model itself (`registry.ModelSpec.driver_api`
"superkernel"): there is no mlir-air decode to build.

## Gates

`config.EXPECT_IDS` is the float32 host reference's greedy continuation of the
default prompt, which the iGPU reproduces. The NPU decode's bf16 arithmetic
moves one near-tie at the sixth token, so paths that decode on the NPU gate on
`EXPECT_IDS_SUPERKERNEL`. Both continuations are within the top 5 of the
unquantized checkpoint (`LiquidAI/LFM2-1.2B`) at every position, the worst at
rank 4.

`scripts/run_llm_gates.py --scope nightly -m lfm2_1_2b_q4nx` runs the three
placements and the stage tests against the host reference:
`../llm_q4nx/test_lfm2_decode.py` (the decode by layers and whole) and
`../llm_q4nx/test_lfm2_prefill.py` (the NPU prefill's logits and state).

## Limits

- The NPU prefill holds prompts up to 2048 tokens.
- A decode dispatch needs both kinds of layer among its waves; a stage test of
  attention layers alone does not build.
- A short run's aggregate milliseconds per token includes the first dispatch's
  weight upload and is not the decode rate.
