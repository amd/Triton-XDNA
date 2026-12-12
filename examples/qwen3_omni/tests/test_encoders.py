"""Vision and audio encoders vs HF transformers' modules (fp32, same weights).

transformers is a test-only reference here; the runtime does not import it.
  python tests/test_encoders.py
"""

import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from omni_rt import media  # noqa: E402
from omni_rt.audio import AudioEncoder  # noqa: E402
from omni_rt.vision import VisionEncoder  # noqa: E402
from omni_rt.weights import Checkpoint  # noqa: E402

ASSETS = media.ASSETS
dev = "cuda"


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def load_audio(path):
    import soundfile as sf

    a, sr = sf.read(path, dtype="float32")
    if a.ndim > 1:
        a = a.mean(1)
    if sr != media.SR:
        import torchaudio

        a = torchaudio.functional.resample(torch.from_numpy(a), sr, media.SR).numpy()
    return a


def hf_module(cls, cfg, ckpt, prefix):
    cfg._attn_implementation = "eager"
    m = (
        cls._from_config(cfg, torch_dtype=torch.float32)
        if hasattr(cls, "_from_config")
        else cls(cfg)
    )
    sd = {
        k[len(prefix) :]: ckpt.get(k, torch.float32, "cpu")
        for k in ckpt.map
        if k.startswith(prefix)
    }
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert not unexpected, unexpected
    return m.to(dev).eval()


def main():
    from PIL import Image
    from transformers import AutoConfig, WhisperFeatureExtractor
    from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import (
        Qwen2VLImageProcessorPil,
    )
    from transformers.models.qwen3_omni_moe import modeling_qwen3_omni_moe as M

    path = os.environ["MODEL_PATH"]
    ckpt = Checkpoint(path)
    cfg = AutoConfig.from_pretrained(path).thinker_config

    # --- preprocessing vs HF processors
    img = Image.open(os.path.join(ASSETS, "cherry_blossom.jpg")).resize((800, 600))
    patches, grid = media.image_patches(img)
    ip = Qwen2VLImageProcessorPil.from_pretrained(path)
    ref = ip(images=[img], return_tensors="pt")
    print(
        f"image grid {grid} vs {ref['image_grid_thw'].tolist()}, patches rel {rel(patches, ref['pixel_values']):.2e}"
    )
    assert list(grid) == ref["image_grid_thw"][0].tolist()
    wav = load_audio(os.path.join(ASSETS, "mary_had_lamb.ogg"))[: 6 * media.SR]
    mel = media.log_mel(wav)
    fe = WhisperFeatureExtractor.from_pretrained(path)
    fr = fe(
        wav,
        sampling_rate=media.SR,
        return_tensors="pt",
        return_attention_mask=True,
        padding="do_not_pad" if False else "longest",
    )
    n = int(fr["attention_mask"].sum())
    print(
        f"mel {tuple(mel.shape)} vs {n} frames, rel {rel(mel, fr['input_features'][0, :, :n]):.2e}"
    )

    # --- vision
    ve = VisionEncoder(ckpt)
    imgs = [img, Image.open(os.path.join(ASSETS, "stop_sign.jpg")).resize((1280, 720))]
    pp = [media.image_patches(i) for i in imgs]
    px = torch.cat([p for p, _ in pp]).to(dev)
    grids = [g for _, g in pp]
    torch.cuda.synchronize()
    t0 = time.time()
    emb, deep = ve(px, grids)
    torch.cuda.synchronize()
    print(
        f"vision: {px.shape[0]} patches -> {tuple(emb.shape)} in {1e3 * (time.time() - t0):.0f} ms (incl. compile)"
    )
    t0 = time.time()
    emb, deep = ve(px, grids)
    torch.cuda.synchronize()
    print(f"vision warm: {1e3 * (time.time() - t0):.0f} ms")
    hv = hf_module(
        M.Qwen3OmniMoeVisionEncoder, cfg.vision_config, ckpt, "thinker.visual."
    )
    with torch.no_grad():
        out = hv(px.float(), grid_thw=torch.tensor(grids, device=dev))
    e = rel(emb, out.pooler_output)
    ed = [rel(a, b) for a, b in zip(deep, out.deepstack_features)]
    print(f"vision rel {e:.2e}, deepstack {['%.2e' % x for x in ed]}")
    assert e < 3e-2 and max(ed) < 3e-2
    del hv

    # --- audio
    ae = AudioEncoder(ckpt)
    a_emb = ae(mel)
    torch.cuda.synchronize()
    t0 = time.time()
    a_emb = ae(mel)
    torch.cuda.synchronize()
    print(
        f"audio: {mel.shape[1]} frames -> {tuple(a_emb.shape)} (expect {media.audio_tokens(mel.shape[1])}) "
        f"in {1e3 * (time.time() - t0):.0f} ms"
    )
    ha = hf_module(
        M.Qwen3OmniMoeAudioEncoder, cfg.audio_config, ckpt, "thinker.audio_tower."
    )
    with torch.no_grad():
        out = ha(mel.to(dev), feature_lens=torch.tensor([mel.shape[1]], device=dev))
    e = rel(a_emb, out.last_hidden_state)
    print(f"audio rel {e:.2e}")
    assert a_emb.shape[0] == media.audio_tokens(mel.shape[1]) and e < 3e-2


if __name__ == "__main__":
    main()
