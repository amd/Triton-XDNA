# Environment for the example, in the Python environment setup/install.sh
# installed into. Source it in every shell, with that environment active:
#
#   export MODEL_PATH=/scratch/$USER/Qwen3-Omni-30B-A3B-Instruct-AWQ-4bit
#   source examples/qwen3_omni/setup/env.sh
: "${MODEL_PATH:?set MODEL_PATH to the checkpoint (as for install.sh)}"
: "${VIRTUAL_ENV:?activate the Python environment first}"
_here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
_sp=$(python -c "import site; print(site.getsitepackages()[0])")

# ROCm: only the SDK shipped in the venv (rocm[devel] wheel), never /opt/rocm.
_no_opt_rocm() {
  local IFS=: keep=() p
  for p in ${1:-}; do [[ $p == /opt/rocm* ]] || keep+=("$p"); done
  echo "${keep[*]}"
}
export PATH="$(_no_opt_rocm "$PATH")" LD_LIBRARY_PATH="$(_no_opt_rocm "${LD_LIBRARY_PATH:-}")"
unset -f _no_opt_rocm
for _v in HIP_CLANG_PATH HIP_DEVICE_LIB_PATH HIP_ROCCLR_HOME HSA_PATH; do unset "$_v"; done
unset _v
if [[ -d "$_sp/_rocm_sdk_devel" ]]; then
  export ROCM_PATH="$_sp/_rocm_sdk_devel" ROCM_HOME="$_sp/_rocm_sdk_devel" HIP_PATH="$_sp/_rocm_sdk_devel"
  export PATH="$_sp/_rocm_sdk_devel/bin:$PATH"
fi

# NPU: XRT, and the AIE toolchain from the triton-xdna wheels. The NPU kernels
# (Code2Wav, vision) compile at first use through aircc, which needs Peano and
# shells out to aiecc by name.
[[ -f /opt/xilinx/xrt/setup.sh ]] && source /opt/xilinx/xrt/setup.sh >/dev/null
export PEANO_INSTALL_DIR="$_sp/llvm-aie" MLIR_AIE_INSTALL_DIR="$_sp/mlir_aie"
export PATH="$_sp/mlir_air/bin:$_sp/mlir_aie/bin:$PATH"

export MODEL_PATH
export PYTHONPATH="$_here${PYTHONPATH:+:$PYTHONPATH}"
# Keep BLAS thread pools from competing with the thread that feeds the NPU.
export OPENBLAS_NUM_THREADS=1
unset _here _sp
