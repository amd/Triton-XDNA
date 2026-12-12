# Qwen3-Omni on Strix Halo: iGPU + NPU in pure Triton

A single-process serving runtime for
[Qwen3-Omni-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct)
(text, image and audio in; text and streaming speech out) on an AMD Ryzen AI
MAX ("Strix Halo") APU. Every kernel is written in Triton and compiled by
Triton-XDNA:

- the **iGPU** (Radeon 8060S, gfx1151) runs the Thinker (W4A16 MoE decoder),
  the Talker and its code predictor, attention and the rest of the encoders,
  through Triton-XDNA's AMD GPU backend;
- the **NPU** (XDNA 2) runs the four GEMMs of every vision encoder block as one
  bfp16 superkernel (`omni_rt/vision_gemm.py`), and Code2Wav's decoder
  convolutions as bf16 GEMMs, through Triton-XDNA's NPU backend. The two
  devices share memory: hand-off buffers are XRT buffers mapped into HIP, so
  nothing is copied between them.

PyTorch provides tensors and streams; the model math is in `omni_rt/` and
`omni_igpu/`.

## Layout

| Path | What |
|---|---|
| `qwen3_omni_inference.py` | one request end to end: image + audio + question in, text + speech out |
| `omni_rt/server.py` | the serving loop: admission, chunked Thinker prefill, batched decode, Talker frames, Code2Wav chunks, one scheduler for every session |
| `omni_rt/thinker.py`, `decoder.py`, `moe.py`, `engine.py` | the Thinker: Qwen3-MoE decoder with a paged KV cache, W4A16 experts, sessions |
| `omni_rt/talker.py`, `code2wav.py`, `cp_metadata.py` | speech out: Talker + code predictor -> codec frames -> 24 kHz waveform |
| `omni_rt/vision.py`, `audio.py`, `media.py`, `prompt.py` | encoders and input preprocessing |
| `omni_rt/vision_gemm.py`, `npu_vision.py` | the vision encoder's GEMMs on the NPU: the superkernel, and the encoder that feeds it |
| `omni_rt/npu_c2w.py` | Code2Wav's convolutions on the NPU |
| `transform_vision_gemm_aie2p.mlir`, `transform_conv_aie2p.mlir` | the NPU kernels' transform schedules |
| `omni_igpu/` | attention kernels: paged decode / prefill, fused decode block |
| `bench/sessions.py` | a concurrent multimodal workload (below) |
| `bench/*_bench.py`, `*_sweep.py` | kernel tile sweeps and microbenchmarks |
| `tests/` | correctness tests: kernels vs PyTorch, modules vs HF transformers, NPU paths vs the iGPU |

## Setup

Needs a Strix Halo machine with the amdgpu driver, the XDNA driver and XRT
(with its `pyxrt` Python binding). First set up this repository's Python
environment with triton-xdna installed (see the top-level README), using the
Python that `pyxrt` was built for. Then, with that environment active:

```bash
export MODEL_PATH=/scratch/$USER/Qwen3-Omni-30B-A3B-Instruct-AWQ-4bit  # 26 GB, local disk
examples/qwen3_omni/setup/install.sh     # ROCm torch, the other deps, checkpoint, sample inputs
source examples/qwen3_omni/setup/env.sh  # in every later shell
```

`install.sh` installs ROCm PyTorch for gfx1151 without its own Triton, so
triton-xdna stays as installed, and downloads:

- the checkpoint [cyankiwi/Qwen3-Omni-30B-A3B-Instruct-AWQ-4bit](https://huggingface.co/cyankiwi/Qwen3-Omni-30B-A3B-Instruct-AWQ-4bit)
  at a fixed revision (an AWQ 4-bit quantization of Qwen3-Omni-30B-A3B-Instruct;
  both model cards state Apache 2.0) into `$MODEL_PATH`, unless it is there already;
- the sample inputs into `examples/qwen3_omni/assets`: vLLM's public sample images and
  audio clip, and the documentation of
  [vLLM-Omni](https://github.com/vllm-project/vllm-omni) (Apache 2.0) at a
  fixed tag, the text the bench's prompts and histories are cut from.

The NPU kernels compile at first use (a few minutes) and are cached in
Triton's cache directory.

## Run

```bash
cd examples/qwen3_omni
python qwen3_omni_inference.py [--image IMG] [--audio CLIP] [--question Q] [--out DIR]
```

It answers a question about an image and an audio clip (by default the sample
image and clip), writes the spoken reply to `OUT/reply.wav`, and checks that
the model's own transcription of that speech contains the reply.

## Tests

Each test is a script; run from `examples/qwen3_omni` after sourcing
`setup/env.sh`. The tests that compare against HF transformers' modules
(`test_encoders.py`, `test_code2wav.py`) also need `pip install transformers`,
which the runtime does not use.

```bash
python tests/test_rt_kernels.py        # kernels vs PyTorch, random data
python tests/test_thinker.py           # Thinker vs a dense PyTorch reference
python tests/test_multimodal.py        # image and audio questions, batched decode
python tests/test_encoders.py          # vision / audio encoders vs HF transformers
python tests/test_npu_vision.py        # the NPU vision GEMMs vs the all-iGPU encoder
python tests/test_npu_c2w.py           # NPU Code2Wav vs the all-iGPU Code2Wav
```

## The workload

`bench/sessions.py` runs up to six closed-loop clients against one model
instance, by wall clock, in one process. Each client sends a request, waits for
the complete reply, waits 1 s and sends the next, for 30 s per round; client i
starts 0.5 i s into the round. `--sessions N` takes the first N of:

| Session | Per request |
|---|---|
| img1 | 4 images 800x600 + ~800 text tokens -> 128 reply tokens |
| voice1 | 32K-token resident history + 8 s audio clip + ~800 text tokens -> 128 reply tokens, spoken |
| img2 | 1 image 1280x720 + ~800 text tokens -> 128 reply tokens |
| voice2 | as voice1 |
| img3 | 2 images 800x600 + ~800 text tokens -> 128 reply tokens |
| voice3 | as voice1 |

No two requests are identical (different corpus text, a tag stamped on the
images, a different start in the audio clip). Per request it records the
latency, Thinker tokens per second and, for voices, first PCM, Talker frames
per second, playback stalls (gaps over 20 ms) and real-time factor.

```bash
python bench/sessions.py --out runs/sessions --sessions 6 --rounds 3 --npu-c2w --npu-vision
python bench/transcribe_run.py runs/sessions   # check the spoken replies
```

Run nothing else on the machine while benchmarking: the metrics are wall clock.

The model weights, sample assets and corpus are downloaded from their sources
under their own licenses.
