#!/usr/bin/env bash
# Install what the Qwen3-Omni example needs into the active Python environment
# (the one this repository's README sets up, with triton-xdna installed), and
# download the checkpoint to $MODEL_PATH (unless it is there already) and the
# sample inputs to examples/qwen3_omni/assets:
#
#   source <venv>/bin/activate
#   export MODEL_PATH=/scratch/$USER/Qwen3-Omni-30B-A3B-Instruct-AWQ-4bit
#   examples/qwen3_omni/setup/install.sh
#   source examples/qwen3_omni/setup/env.sh      # every later shell
#
# The Python must be the one XRT's pyxrt module was built for. The checkpoint
# is 26 GB; put it on a local disk.
set -euo pipefail
: "${MODEL_PATH:?set MODEL_PATH to where the checkpoint is or should go}"
: "${VIRTUAL_ENV:?activate the Python environment first}"
EXAMPLE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

[[ -f /opt/xilinx/xrt/setup.sh ]] && source /opt/xilinx/xrt/setup.sh >/dev/null
python -c "import pyxrt" 2>/dev/null || {
  echo "error: this Python cannot import pyxrt; use the Python your XRT was built for" >&2
  exit 1; }

# 1. ROCm PyTorch for gfx1151, with the ROCm runtime and SDK as wheels. torch
#    asks for a Triton of its own, which would overwrite triton-xdna's: torch
#    goes in without its dependencies, which are then installed but for Triton.
python -c "from triton.backends import backends; assert 'amd_triton_npu' in backends" || {
  echo "error: install triton-xdna first (see the repository's README)" >&2
  exit 1; }
ROCM_INDEX=https://rocm.nightlies.amd.com/whl-multi-arch/
ROCM=10.1.0a20260822
pip install --no-deps --index-url $ROCM_INDEX \
  "torch==2.13.0+rocm$ROCM" "torchaudio==2.11.0+rocm$ROCM" "amd-torch-device-gfx1151==2.13.0+rocm$ROCM"
pip install --index-url $ROCM_INDEX --extra-index-url https://pypi.org/simple \
  "rocm[libraries,devel]==$ROCM" rocm-bootstrap filelock "typing-extensions>=4.10.0" \
  "sympy>=1.13.3" "networkx>=2.5.1" jinja2 "fsspec>=0.8.5"

# 2. What the example imports besides torch and triton.
pip install numpy ml_dtypes safetensors tokenizers soundfile pillow huggingface_hub

# 3. The AWQ 4-bit checkpoint at the revision this was tested with.
if [[ ! -f "$MODEL_PATH/config.json" ]]; then
  python - <<EOF
from huggingface_hub import snapshot_download
snapshot_download("cyankiwi/Qwen3-Omni-30B-A3B-Instruct-AWQ-4bit",
                  revision="d6e1eff8d3414580a276744361d5b6d7d4798a56",
                  local_dir="$MODEL_PATH")
EOF
fi

# 4. Sample inputs: vLLM's public sample images and audio, and vLLM-Omni's
#    documentation (Apache 2.0) at a fixed tag as the text the bench's prompts
#    and histories are cut from.
ASSETS="$EXAMPLE/assets"
mkdir -p "$ASSETS"
S3=https://vllm-public-assets.s3.us-west-2.amazonaws.com
for f in vision_model_images/cherry_blossom.jpg vision_model_images/stop_sign.jpg \
         vision_model_images/hato.jpg multimodal_asset/mary_had_lamb.ogg; do
  [[ -f "$ASSETS/$(basename $f)" ]] || curl -fsSL -o "$ASSETS/$(basename $f)" "$S3/$f"
done
docs_tag=v0.34.0
if [[ ! -d "$ASSETS/vllm-omni-docs" ]]; then
  mkdir -p "$ASSETS/vllm-omni-docs"
  curl -fsSL "https://codeload.github.com/vllm-project/vllm-omni/tar.gz/refs/tags/$docs_tag" |
    tar -xz -C "$ASSETS/vllm-omni-docs" --strip-components=2 "vllm-omni-${docs_tag#v}/docs"
fi

# 5. Check: both Triton backends, the GPU and the NPU binding.
python - <<'EOF'
import torch
from triton.backends import backends
assert "amd" in backends and "amd_triton_npu" in backends, sorted(backends)
assert torch.cuda.is_available(), "no ROCm GPU visible (render group? amdgpu driver?)"
print("gpu:", torch.cuda.get_device_name(0), "| triton backends:", sorted(backends))
EOF
echo "done: source $(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
