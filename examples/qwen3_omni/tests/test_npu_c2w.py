"""Code2Wav with its decoder convolutions on the NPU vs the all-iGPU Code2Wav.

python tests/test_npu_c2w.py   (needs the NPU; source /opt/xilinx/xrt/setup.sh)
"""

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from omni_rt import npu_c2w  # noqa: E402

npu_c2w.open_npu_first()

import torch  # noqa: E402

from omni_rt.code2wav import Code2Wav  # noqa: E402
from omni_rt.weights import Checkpoint  # noqa: E402


def rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm())


def main():
    c2w = Code2Wav(Checkpoint(os.environ["MODEL_PATH"]))
    t = time.time()
    npu = npu_c2w.NpuCode2Wav(c2w)
    npu.warmup()
    print(f"NPU Code2Wav built + compiled in {time.time() - t:.0f} s", flush=True)
    torch.manual_seed(0)
    for n in (50, 37):
        codes = torch.randint(0, 2048, (16, n), device="cuda")
        ref = c2w(codes)
        got = npu(codes)
        torch.cuda.synchronize()
        e = rel(got, ref)
        print(
            f"{n} frames: {got.numel()} samples (ref {ref.numel()}), rel {e:.2e}",
            flush=True,
        )
        assert got.numel() == ref.numel() and e < 5e-2
    codes = torch.randint(0, 2048, (16, 50), device="cuda")
    for name, fn in (("iGPU", c2w), ("NPU", npu)):
        fn(codes)
        torch.cuda.synchronize()
        npu.npu_seconds, npu.npu_runs = 0.0, 0
        t = time.perf_counter()
        for _ in range(5):
            fn(codes)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t) / 5 * 1e3
        extra = (
            f" (NPU dispatches {npu.npu_seconds / 5 * 1e3:.1f} ms in {npu.npu_runs // 5})"
            if name == "NPU"
            else ""
        )
        print(f"{name}: {ms:.1f} ms per 50-frame chunk{extra}", flush=True)
    # iGPU busy time for one NPU chunk (kernels only)
    a, b = torch.cuda.Event(True), torch.cuda.Event(True)
    for name, fn in (("iGPU", c2w), ("NPU", npu)):
        prof = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA])
        with prof:
            fn(codes)
            torch.cuda.synchronize()
        gpu_us = sum(e.device_time_total for e in prof.key_averages())
        print(
            f"{name} path: iGPU kernel time {gpu_us / 1e3:.1f} ms per chunk", flush=True
        )


if __name__ == "__main__":
    main()
