# Muse Glimmer 1.5 30B (Q4NX: NPU prefill, iGPU decode)

mlir-air's Muse Glimmer prefill as a Triton program on the NPU, and the decode on the iGPU: every NPU build, every
host step, every iGPU kernel and the orchestration written in Triton.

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

- **The decode** (`decode.py`): one token at a time on the iGPU, every operator a Triton kernel of
  `../llm_q4nx/gpu_kernels.py`. The projections are GEMVs that read the GGUF's Q4_K blocks (kept on the iGPU by
  row, Codec M): q | k | v | gate as one matrix, the MLP's gate | up as another, SiLU(gate) * up taken in the down
  GEMV's load. The head norms, RoPE and the cache append are one launch; the attention reads the cache in place,
  from the window's first row on a sliding layer.
- **The KV cache** is `dense_kv_layout`'s slab in pages the host and the iGPU share
  (`triton.backends.amd_triton_npu.shared`): the prefill's host steps write each layer's K and V rows there, and
  the decode starts from them in place.

It runs through the Q4NX harness shared by the other examples (`../llm_q4nx/harness.py`, `muse_prefill.py`,
`muse_superkernel/decoder.py`); the NPU devices are built from Triton on first use and cached.

```sh
source sandbox/bin/activate
source /opt/xilinx/xrt/setup.sh && source utils/env_setup.sh
cd examples/muse_glimmer15_30b_q4nx
make run        # one prompt, N_TOKENS of output (prefill on the NPU, decode on the iGPU)
make prefill    # the prefill alone, gated on the first token
make bench      # prefill timing at 1024, 2048 and 4096 tokens
make test       # host steps (no NPU) and the decode's cache and attention (iGPU) vs PyTorch; no weights
make run ENGINE=igpu DECODE=gpu   # the prefill on the iGPU as well
make bench-igpu # the iGPU prefill's timing at 1024, 2048 and 4096 tokens
```

The iGPU prefill (`muse_superkernel/igpu_prefill.py`, the harness's `--prefill-engine igpu`) runs the prompt
through the decode's Codec M weights: `gpu_kernels`' bf16 GEMM decoding each Q4_K tile as it goes, its flash
attention, and the decode's head-norm / RoPE / cache-append launch over all the prompt's rows. It writes the same
cache the decode reads.

## Speculative decoding (DFlash-2)

`muse_superkernel/dflash.py` decodes with the DFlash-2 drafter Meta publishes beside the GGUF: a small model that
reads the target's hidden rows at five of its layers and drafts a few tokens a pass; the target checks them all in
one pass (`Decode.verify`) and keeps the drafts up to the first it would not have produced, sampling each position
as llama.cpp's speculative decoding does. The verification reads each weight once for all its rows: up to four
rows in `gpu_kernels`' multi-row GEMV, more (up to 16 a launch) on the iGPU's matrix cores in Gluon
(`../llm_q4nx/gluon_kernels.py`).

```sh
cd examples/llm_q4nx
python -m muse_superkernel.dflash check            # verification vs decode steps; speculative vs greedy decode
python -m muse_superkernel.dflash bench --drafts 3,4,6,7   # tokens/s on a code and a French prompt, sampled
```

## As a coding agent's model (OpenCode)

`make serve` puts the model behind an OpenAI-compatible endpoint, `http://127.0.0.1:8000/v1` (model
`muse-glimmer-1.5`): `/v1/chat/completions`, streamed or not, with tool calls (`serve.py`,
`../llm_q4nx/muse_superkernel/chat.py`). The conversation is rendered with the model's chat template; a new
conversation is prefilled on the NPU, and a request that continues the one in the KV cache prefills only its new
tokens, on the iGPU; the reply is sampled on the iGPU. One request runs at a time. A second, shorter cache
holds the agent's side requests (OpenCode's session title, with `small_model` at low reasoning effort), so that
they do not evict the conversation.

OpenCode takes it as a custom provider, in the project's `opencode.json`:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "muse": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Muse Glimmer on Ryzen AI (NPU + iGPU)",
      "options": { "baseURL": "http://127.0.0.1:8000/v1" },
      "models": {
        "muse-glimmer-1.5": { "name": "Muse Glimmer 1.5 30B" },
        "muse-glimmer-1.5-fast": { "name": "Muse Glimmer 1.5 30B (low reasoning)" }
      }
    }
  },
  "model": "muse/muse-glimmer-1.5",
  "small_model": "muse/muse-glimmer-1.5-fast"
}
```

How it is checked (`scripts/run_llm_gates.py`, nightly):

- `make run`'s 10-token greedy continuation of the canonical prompt against the PyTorch reference's
  (`config.EXPECT_IDS`; `reference.py` is the model in float32 on the dequantized weights).
- A 300-token prompt's prefill against the reference: the last position's logits, their cosine and the next
  token (`python -m muse_superkernel.prefill check --prompt-len 300`), and the same for the iGPU prefill
  (`muse_superkernel.igpu_prefill`).
- `make run ENGINE=igpu DECODE=gpu`'s continuation against `config.EXPECT_IDS_IGPU`.
- `make test`'s host steps, decode pieces and chat handling against PyTorch.
- The speculative decode: the verification's rows against as many decode steps, and greedy speculative decoding
  against greedy decoding (`python -m muse_superkernel.dflash check`).
- The devices follow mlir-air's designs at the commit `utils/mlir-air-hash.txt` pins; building both and comparing
  the device configuration, runtime sequence and core disassembly is how a change to either is checked against
  the other.

Everything comes from the installed wheels: the generated microkernels from mlir-air's `air.generators`, the
weights and tokenizer from the model's Hub repositories; no mlir-air sources are needed. The projections and the
LM head are Meta's Q4_K GGUF (meta-models/Muse-Glimmer-1.5-30B-GGUF, pinned revision, read with the `gguf`
package): the iGPU keeps their blocks, the NPU takes them dequantized to bfp16 at load. The norms, the embedding
and the tokenizer come from FastFlowLM's `model.q4nx` (FastFlowLM/Muse-Glimmer-1.5-30B-NPU2, pinned revision),
from the Hub or `$Q4NX_MODEL_SOURCE` (`muse_superkernel/model.py`).
