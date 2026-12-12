"""Transcribe a bench/sessions.py run's voice replies with the runtime's own
audio encoder + Thinker, and compare with the reply text (word overlap).

  python bench/transcribe_run.py runs/name
"""

import json
import os
import re
import sys

import soundfile as sf
import torch
import torchaudio

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from omni_rt import media  # noqa: E402
from omni_rt.audio import AudioEncoder  # noqa: E402
from omni_rt.engine import Engine, Sequence  # noqa: E402
from omni_rt.prompt import PromptBuilder  # noqa: E402
from omni_rt.thinker import Thinker  # noqa: E402
from omni_rt.tokenizer import Tokenizer  # noqa: E402
from omni_rt.weights import Checkpoint  # noqa: E402

# Seconds of audio per transcription. Asked to transcribe 30 s at once, the
# model sometimes returns only a sentence the reply quotes.
PIECE = 10


def words(t):
    return re.findall(r"[a-z']+", t.lower())


def main():
    run = sys.argv[1]
    path = os.environ["MODEL_PATH"]
    ckpt = Checkpoint(path)
    tok = Tokenizer(path)
    th = Thinker(ckpt, max_tokens=2048, max_seqs=2, max_seq_len=8192)
    eng = Engine(th, th.new_cache(512))
    ae = AudioEncoder(ckpt)
    pb = PromptBuilder(tok)
    scores = []
    reqs = os.path.join(run, "requests.jsonl")
    for line in open(reqs):
        r = json.loads(line)
        name = r.get("wav")
        if not name or not r.get("audio_s"):
            continue
        wav_path = os.path.join(run, name)
        if not os.path.exists(wav_path):
            continue
        if not r["phase"].startswith("timed"):
            continue
        w, sr = sf.read(wav_path, dtype="float32")
        if w.ndim > 1:
            w = w.mean(1)
        w = torchaudio.functional.resample(torch.from_numpy(w), sr, media.SR).numpy()
        heard = []
        for c0 in range(0, len(w), PIECE * media.SR):
            if len(w) - c0 < media.SR // 2:  # a sliver past a piece boundary
                break
            emb = ae(media.log_mel(w[c0 : c0 + PIECE * media.SR]))
            ids, pos, nx, md = pb.build(
                pb.user_turn(
                    [("audio", emb), ("text", "Transcribe the audio exactly.")]
                )
            )
            s = Sequence(0)
            out = [eng.prefill(s, ids, pos, nx, md)]
            while out[-1] not in tok.stop_ids and len(out) < 300:
                out += eng.decode([s])
            eng.release(s)
            heard.append(tok.decode(out))
        a, b = set(words(r["text"])), set(words(" ".join(heard)))
        ov = len(a & b) / max(1, len(a))
        scores.append(ov)
        print(
            f"{r['phase']} {r['session']}: {len(w) / media.SR:.1f} s, words heard {ov:.0%}"
        )
        if ov < 0.9:
            print(f"  heard: {' | '.join(heard)[:300]!r}")
    print(
        f"mean word overlap {sum(scores) / len(scores):.0%} over {len(scores)} replies"
    )


if __name__ == "__main__":
    main()
