"""Code2Wav vs HF transformers' module (fp32, same weights) on random codes.

python tests/test_code2wav.py
"""

import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from omni_rt.code2wav import Code2Wav  # noqa: E402
from omni_rt.weights import Checkpoint  # noqa: E402
from test_encoders import hf_module, rel  # noqa: E402


def main():
    from transformers import AutoConfig
    from transformers.models.qwen3_omni_moe import modeling_qwen3_omni_moe as M

    path = os.environ["MODEL_PATH"]
    ckpt = Checkpoint(path)
    c2w = Code2Wav(ckpt)
    torch.manual_seed(0)
    codes = torch.randint(0, 2048, (16, 50), device="cuda")
    wav = c2w(codes)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(3):
        wav = c2w(codes)
    torch.cuda.synchronize()
    ms = (time.time() - t0) / 3 * 1e3
    cfg = AutoConfig.from_pretrained(path).code2wav_config
    ref = hf_module(M.Qwen3OmniMoeCode2Wav, cfg, ckpt, "code2wav.")
    with torch.no_grad():
        r = ref(codes[None].long()).view(-1)
    e = rel(wav, r)
    print(
        f"code2wav: 50 frames -> {wav.numel()} samples ({wav.numel() / 24000:.2f} s) in "
        f"{ms:.0f} ms; ref {r.numel()} samples; rel {e:.2e}"
    )
    assert wav.numel() == r.numel() and e < 5e-2


if __name__ == "__main__":
    main()
