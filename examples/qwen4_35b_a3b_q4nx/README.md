# Qwen4-35B-A3B (Q4NX)

Qwen4-35B-A3B's forward with its matrix products placed per site on the NPU,
the iGPU or the host. The model itself (hyper-connection mixers, Gated
DeltaNet recurrence, attention, indexer, router, n-gram block) is mlir-air's
float32 reference and runs on the host.

```bash
python3 qwen4_35b_a3b_q4nx_inference.py --max-tokens 10 --greedy --backend hetero
```

| `--backend` | Dense sites | Routed experts |
| --- | --- | --- |
| `cpu` | host | host |
| `npu` | NPU, `fp_superkernel` GEMM | NPU, expert GEMMs |
| `npu-cpu` | NPU | NPU; experts of one or two rows on the host (Triton CPU kernels) |
| `gpu` | iGPU, `gpu_kernels.matmul` | iGPU, fused expert kernels |
| `hetero` | NPU | iGPU |

A token is decoded as a one-row forward on the state the prompt left, with the
same placement as the prefill. The gate is the float32 reference's 10-token
greedy continuation (`config.EXPECT_IDS`).

The weights are `FastFlowLM/Qwen4-35B-A3B-NPU2` (44 GB with the n-gram table).
