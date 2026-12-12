"""Image and audio questions through encoders + Thinker, batched decode.

  python tests/test_multimodal.py
Checks the answers mention what the assets contain.
"""

import os
import sys
import time

import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from omni_rt import media  # noqa: E402
from omni_rt.audio import AudioEncoder  # noqa: E402
from omni_rt.engine import Engine, Sequence  # noqa: E402
from omni_rt.prompt import PromptBuilder  # noqa: E402
from omni_rt.thinker import Thinker  # noqa: E402
from omni_rt.tokenizer import Tokenizer  # noqa: E402
from omni_rt.vision import VisionEncoder  # noqa: E402
from omni_rt.weights import Checkpoint  # noqa: E402
from test_encoders import load_audio  # noqa: E402

ASSETS = media.ASSETS


def main():
    path = os.environ["MODEL_PATH"]
    ckpt = Checkpoint(path)
    tok = Tokenizer(path)
    th = Thinker(ckpt, max_tokens=2048, max_seqs=8, max_seq_len=16384)
    ve, ae = VisionEncoder(ckpt), AudioEncoder(ckpt)
    eng = Engine(th, th.new_cache(1024))
    pb = PromptBuilder(tok)

    def image(name, size):
        p, g = media.image_patches(Image.open(os.path.join(ASSETS, name)).resize(size))
        emb, deep = ve(p.cuda(), [g])
        return ("image", emb, deep, g)

    wav = load_audio(os.path.join(ASSETS, "mary_had_lamb.ogg"))
    cases = [
        (
            [
                image("cherry_blossom.jpg", (800, 600)),
                ("text", "Describe this image in one sentence."),
            ],
            ["blossom", "cherry", "flower", "pink", "tree"],
        ),
        (
            [image("stop_sign.jpg", (1280, 720)), ("text", "What does the sign say?")],
            ["stop"],
        ),
        (
            [
                ("audio", ae(media.log_mel(wav))),
                ("text", "Transcribe the audio exactly."),
            ],
            ["lamb"],
        ),
        (
            [
                image("hato.jpg", (800, 600)),
                image("stop_sign.jpg", (800, 600)),
                ("text", "What is in each of the two images? Be brief."),
            ],
            ["stop"],
        ),
    ]
    seqs, outs = [], []
    torch.cuda.synchronize()
    t0 = time.time()
    for i, (parts, _) in enumerate(cases):
        ids, pos, nxt, md = pb.build(pb.user_turn(parts))
        s = Sequence(i)
        outs.append([eng.prefill(s, ids, pos, nxt, md)])
        seqs.append(s)
    torch.cuda.synchronize()
    t1 = time.time()
    steps = 100
    for _ in range(steps - 1):
        for o, t in zip(outs, eng.decode(seqs)):
            o.append(t)
    torch.cuda.synchronize()
    t2 = time.time()
    print(
        f"prefill {sum(len(s) for s in seqs) - len(seqs)} tok {t1 - t0:.2f} s; "
        f"batch-{len(seqs)} decode {1e3 * (t2 - t1) / (steps - 1):.1f} ms/step"
    )
    ok = True
    for (parts, keys), o in zip(cases, outs):
        o = o[: next((i for i, t in enumerate(o) if t in tok.stop_ids), len(o))]
        text = tok.decode(o)
        hit = any(k in text.lower() for k in keys)
        ok &= hit
        print(f"{'ok  ' if hit else 'MISS'} {text!r}")
    assert ok


if __name__ == "__main__":
    main()
