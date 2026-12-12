"""One request through the Qwen3-Omni runtime, end to end: an image, an audio
clip and a question in, a text and spoken reply out. The vision encoder's
GEMMs and Code2Wav's convolutions run on the NPU, the rest on the iGPU.

The spoken reply is written to OUT/reply.wav, then transcribed back with the
model's own audio encoder and Thinker; the run fails if the transcription
misses more than half of the reply's words.

  source setup/env.sh
  python qwen3_omni_inference.py [--image IMG] [--audio CLIP] [--question Q] [--out DIR]

Defaults: the sample image and audio clip that setup/install.sh downloads.
"""

import argparse
import os
import re
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "bench"))

from omni_rt import npu_c2w  # noqa: E402

npu_c2w.open_npu_first()  # the NPU device opens before ROCm initializes

import soundfile as sf  # noqa: E402
import torch  # noqa: E402
import torchaudio  # noqa: E402
from PIL import Image  # noqa: E402

import sessions as bench  # noqa: E402
from omni_rt import media  # noqa: E402
from omni_rt.engine import Sequence  # noqa: E402
from omni_rt.server import Request, Runtime, VoiceSession  # noqa: E402


def load_audio(path):
    wav, sr = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != media.SR:
        wav = torchaudio.functional.resample(
            torch.from_numpy(wav), sr, media.SR
        ).numpy()
    return wav


def transcribe(rt, wav, piece_s=10):
    """The words of `wav` (24 kHz) as the model hears them, 10 s at a time."""
    wav = torchaudio.functional.resample(torch.from_numpy(wav), 24000, media.SR).numpy()
    heard = []
    for c0 in range(0, len(wav), piece_s * media.SR):
        if len(wav) - c0 < media.SR // 2:
            break
        emb = rt.audio(media.log_mel(wav[c0 : c0 + piece_s * media.SR]))
        ids, pos, nx, md = rt.pb.build(
            rt.pb.user_turn([("audio", emb), ("text", "Transcribe the audio exactly.")])
        )
        s = Sequence(1 << 20)
        out = [rt.eng.prefill(s, ids, pos, nx, md)]
        while out[-1] not in rt.tok.stop_ids and len(out) < 300:
            out += rt.eng.decode([s])
        rt.eng.release(s)
        heard.append(rt.tok.decode(out))
    return " ".join(heard)


def words(t):
    return set(re.findall(r"[a-z']+", t.lower()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=os.path.join(media.ASSETS, "cherry_blossom.jpg"))
    ap.add_argument("--audio", default=os.path.join(media.ASSETS, "mary_had_lamb.ogg"))
    ap.add_argument(
        "--question",
        default="Describe the image in one sentence, then repeat what is said in the audio clip.",
    )
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or tempfile.mkdtemp(prefix="qwen3_omni_")
    os.makedirs(out, exist_ok=True)

    rt = Runtime(
        os.environ["MODEL_PATH"],
        system=bench.SYSTEM,
        npu_c2w=True,
        npu_vision=True,
    )
    parts = []
    if args.image:
        parts.append(("image", Image.open(args.image).convert("RGB")))
    if args.audio:
        parts.append(("audio", load_audio(args.audio)))
    parts.append(("text", args.question))
    # a spoken reply needs a voice session: its (short) history in Thinker and Talker
    vs = VoiceSession("demo", rt.tok.encode("No earlier notes."))
    rt.warm_history(vs)
    r = Request(
        "demo", "run", parts, history=vs, audio_out=True, max_tokens=200, min_tokens=1
    )
    with open(os.path.join(out, "requests.jsonl"), "w") as log:
        loop = bench.Loop(rt, log, bench.Path(out))
        loop.submit(r)
        bench.run_until_idle(loop)
    text = rt.tok.decode([t for t in r.reply if t not in rt.tok.stop_ids])
    wav = torch.cat(r.talk["wav"]).float().cpu().numpy()
    sf.write(os.path.join(out, "reply.wav"), wav, 24000)
    print(f"reply: {text!r}")
    print(f"speech: {len(wav) / 24000:.1f} s -> {os.path.join(out, 'reply.wav')}")
    heard = transcribe(rt, wav)
    overlap = len(words(text) & words(heard)) / max(1, len(words(text)))
    print(f"heard: {heard!r}")
    print(f"words of the reply heard in its speech: {overlap:.0%}")
    if overlap < 0.5:
        print("FAIL")
        sys.exit(1)
    print("PASS")


if __name__ == "__main__":
    main()
