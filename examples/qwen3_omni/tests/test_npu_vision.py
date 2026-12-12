"""Vision encoder with its linears on the NPU vs the all-iGPU encoder.

python tests/test_npu_vision.py   (needs the NPU; source /opt/xilinx/xrt/setup.sh)
"""

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from omni_rt import npu_c2w  # noqa: E402

npu_c2w.open_npu_first()

import torch  # noqa: E402
from PIL import Image  # noqa: E402

from omni_rt import media  # noqa: E402
from omni_rt.npu_vision import NpuVision  # noqa: E402
from omni_rt.vision import VisionEncoder  # noqa: E402
from omni_rt.weights import Checkpoint  # noqa: E402

ASSETS = media.ASSETS


def rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm())


def main():
    v = VisionEncoder(Checkpoint(os.environ["MODEL_PATH"]))
    t = time.time()
    nv = NpuVision(v)
    print(f"NPU vision built in {time.time() - t:.0f} s", flush=True)
    img = Image.open(os.path.join(ASSETS, "cherry_blossom.jpg"))
    for sizes in ([(1280, 720)], [(800, 600)] * 2, [(800, 600)] * 4):
        pp = [media.image_patches(img.resize(s)) for s in sizes]
        px = torch.cat([x for x, _ in pp]).cuda()
        grids = [g for _, g in pp]
        ref, rdeep = v(px, grids)
        got, gdeep = nv.submit(px, grids).result()
        torch.cuda.synchronize()
        e = rel(got, ref)
        ed = [rel(a, b) for a, b in zip(gdeep, rdeep)]
        times = []
        for fn in (lambda: v(px, grids), lambda: nv.submit(px, grids).result()):
            fn()
            torch.cuda.synchronize()
            t = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t) * 1e3)
        print(
            f"{len(sizes)} x {sizes[0]}: {px.shape[0]} patches, rel {e:.2e}, deepstack "
            f"{['%.1e' % x for x in ed]}; iGPU {times[0]:.0f} ms, NPU path {times[1]:.0f} ms",
            flush=True,
        )
        # bf16 activations on the NPU vs fp16 on the iGPU (vLLM runs this tower in bf16)
        assert e < 8e-2 and max(ed) < 8e-2


if __name__ == "__main__":
    main()
