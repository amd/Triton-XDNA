"""One varlen prefill over several prompts == separate prefills.

Covers text prompts and an image prompt (media rows, deepstack, layer capture).
  python tests/test_prefill_many.py
"""

import os
import sys

import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from omni_rt import media  # noqa: E402
from omni_rt.engine import Engine, Sequence  # noqa: E402
from omni_rt.prompt import PromptBuilder  # noqa: E402
from omni_rt.thinker import Thinker  # noqa: E402
from omni_rt.tokenizer import Tokenizer  # noqa: E402
from omni_rt.vision import VisionEncoder  # noqa: E402
from omni_rt.weights import Checkpoint  # noqa: E402


def main():
    path = os.environ["MODEL_PATH"]
    ckpt = Checkpoint(path)
    tok = Tokenizer(path)
    th = Thinker(ckpt, max_tokens=4096, max_seqs=8, max_seq_len=8192)
    ve = VisionEncoder(ckpt)
    eng = Engine(th, th.new_cache(1024))
    pb = PromptBuilder(tok)
    img = Image.open(os.path.join(media.ASSETS, "stop_sign.jpg")).resize((800, 600))
    p, g = media.image_patches(img)
    emb, deep = ve(p.cuda(), [g])
    prompts = [
        pb.build(pb.user_turn([("text", "What is 17 times 23?")])),
        pb.build(
            pb.user_turn([("image", emb, deep, g), ("text", "What does the sign say?")])
        ),
        pb.build(pb.user_turn([("text", "Name three rivers in Europe. " * 20)])),
    ]
    layer = 24
    solo_logits, solo_caps = [], []
    for ids, pos, nxt, md in prompts:
        s = Sequence(0)
        cap = None
        if md.rows:
            cap = (
                layer,
                md.rows,
                torch.empty(len(md.rows), th.H, dtype=torch.bfloat16, device="cuda"),
            )
        _, lg = eng.prefill_raw(
            s, ids, positions=pos, next_pos=nxt, media=md, capture=cap
        )
        solo_logits.append(lg[0].clone())
        solo_caps.append(cap[2].clone() if cap else None)
        eng.release(s)
    seqs = [Sequence(i) for i in range(len(prompts))]
    items, caps = [], []
    for s, (ids, pos, nxt, md) in zip(seqs, prompts):
        cap = None
        if md.rows:
            cap = (
                layer,
                md.rows,
                torch.empty(len(md.rows), th.H, dtype=torch.bfloat16, device="cuda"),
            )
        caps.append(cap)
        items.append(
            dict(seq=s, ids=ids, positions=pos, next_pos=nxt, media=md, capture=cap)
        )
    lg = eng.prefill_many(items)
    for i, (a, b) in enumerate(zip(lg, solo_logits)):
        e = ((a - b).norm() / b.norm()).item()
        print(
            f"prompt {i}: logits rel {e:.1e}, argmax {int(a.argmax())} vs {int(b.argmax())}"
        )
        assert e < 2e-2 and int(a.argmax()) == int(b.argmax())
        if caps[i] is not None:
            ce = (
                (caps[i][2].float() - solo_caps[i].float()).norm()
                / solo_caps[i].float().norm()
            ).item()
            print(f"  capture rel {ce:.1e}")
            assert ce < 2e-2
    print("ok")


if __name__ == "__main__":
    main()
