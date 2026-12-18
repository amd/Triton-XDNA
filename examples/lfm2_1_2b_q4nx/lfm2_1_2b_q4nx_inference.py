# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""End to end: LFM2-1.2B's prefill and decode on the NPU, the iGPU, or both.

    python lfm2_1_2b_q4nx_inference.py --mode igpu --max-tokens 20 --greedy
    python lfm2_1_2b_q4nx_inference.py --mode hetero --max-tokens 20 --greedy
    python lfm2_1_2b_q4nx_inference.py --mode npu --max-tokens 20 --greedy

`--mode` names a placement and stands for the harness's own flags, which may
be given instead:

    npu     --prefill-engine triton-fused --decode superkernel: both Triton
            superkernels on the NPU (the default)
    igpu    --prefill-engine igpu --decode gpu: both in Triton on the iGPU
    hetero  --prefill-engine igpu --decode superkernel: the prompt on the
            iGPU, the tokens on the NPU

`--prefill-engine triton --backend cpu` is the float32 host reference.

LFM2 is a hybrid: ten of its sixteen layers are a gated causal convolution
(`../llm_q4nx/lfm2_prefill.py`), so a prefill hands a decode each of those
layers' carried state as well as the attention layers' K and V. Greedy only.

Prerequisite: mlir-air's sources, for the checkpoint reader and quantizer
(`make run` fetches them, or `make air-src`).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config  # noqa: E402

sys.path.insert(0, config._SHARED)

import harness  # noqa: E402
import registry  # noqa: E402

SKIP_EXIT_CODE = harness.SKIP_EXIT_CODE

#: `--mode`: the harness flags each placement stands for.
MODES = {
    "npu": ["--prefill-engine", "triton-fused", "--decode", "superkernel"],
    "igpu": ["--prefill-engine", "igpu", "--decode", "gpu"],
    "hetero": ["--prefill-engine", "igpu", "--decode", "superkernel"],
}


def expand_mode(argv):
    """`argv` with `--mode X` replaced by the flags it stands for."""
    argv = list(sys.argv[1:] if argv is None else argv)
    for i, a in enumerate(argv):
        if a == "--mode" or a.startswith("--mode="):
            n = 1 if "=" in a else 2
            mode = a.split("=", 1)[1] if "=" in a else "".join(argv[i + 1 : i + 2])
            if mode not in MODES:
                raise SystemExit(f"--mode: one of {', '.join(MODES)}")
            return argv[:i] + MODES[mode] + argv[i + n :]
    return argv


def main(argv=None):
    from lfm2_prefill import Lfm2Prefill

    return harness.run(
        registry.spec(config.MODEL_NAME),
        config,
        Lfm2Prefill,
        doc=__doc__,
        argv=expand_mode(argv),
    )


if __name__ == "__main__":
    raise SystemExit(main())
