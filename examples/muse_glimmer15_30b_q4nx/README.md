# Muse Glimmer 1.5 30B (Q4NX prefill, Triton superkernels)

mlir-air's Muse Glimmer prefill as a Triton program: every NPU
build, every host step and the orchestration written in Triton.

- **The GEMMs** (`../llm_q4nx/muse_superkernel/gemm.py`): mlir-air's run-time shape bfp16 GEMM (`rt_gemm`), one
  `tl.extra.air` superkernel per row count. Each core's inner loop is the generated microkernel mlir-air links
  (`air.generators.g2`'s `gemm_stripe`), called through `air.extern`: an object an `air.objects` generator writes, linked with
  the core.
- **The flash attention** (`attention.py`): the variants mlir-air's prefill dispatches (causal, sliding window,
  chunked), two segment instances (`air.segment`, `air.segment_id`) of a 4 x 4 herd, each core's buffers its own
  (`per_core`), its softmax / rescale / pack sweeps the generated objects mlir-air links (`air.generators.fa`), built as ELFs
  with control-packet configuration.
- **The host steps** (`host.py`): partial-sum folds, the norms and packs into bfp16, SiLU-gating, the q / k norms and
  RoPE into the attention's operands, the output gate: Triton kernels on triton-cpu, over the device's buffers.
- **The prefill** (`prefill.py`): plain Python over a `FusedProgram` (`build.py` lists the builds as one program),
  as upstream Triton writes a model: each step a `kernel[grid](...)` call. NPU calls start without waiting; a buffer
  knows the runs writing it, so a host kernel (or `Buffer.host()`) waits only for those, and only the bytes they
  wrote are synced back. The schedule is mlir-air's run-time shape prefill's: the next GEMM's K pieces start before the host
  folds the last ones, and a half's attention runs while the other half's GEMMs do.

How it is checked:

- `make test` checks each host step against PyTorch (pytest; no NPU, no weights).
- `make prefill` runs a prompt and compares the last position's logits with `reference.py`, the model in PyTorch
  (float32, on the dequantized weights): their cosine and the next token.
- The devices follow mlir-air's designs at the commit `utils/mlir-air-hash.txt` pins; building both and comparing
  the device configuration, runtime sequence and core disassembly is how a change to either is checked against
  the other.

Everything comes from the installed wheels: the generated microkernels from mlir-air's `air.generators`, the
weights and tokenizer from the model's Hub repository; no mlir-air sources are needed.

```sh
source sandbox/bin/activate
source /opt/xilinx/xrt/setup.sh && source utils/env_setup.sh
cd examples/muse_glimmer15_30b_q4nx
make build      # the NPU builds into FUSED_DIR (default ./build)
make prefill    # 300 tokens vs the PyTorch reference
make profile    # [bench] lines at 1024, 2048, 4096 tokens
make test       # host steps vs PyTorch (pytest; no NPU, no weights)
```

The weights are FastFlowLM's `model.q4nx` (FastFlowLM/Muse-Glimmer-1.5-30B-NPU2, pinned revision), from the Hub or
`$Q4NX_MODEL_SOURCE` (`model.py`).
