"""Dual KV cache (decode reads the int8 copy) vs bf16: logits drift and greedy
text, short and 32K contexts.

python tests/test_kv_int8.py
"""

import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from omni_rt.engine import Engine, Sequence  # noqa: E402
from omni_rt.thinker import Thinker  # noqa: E402
from omni_rt.tokenizer import Tokenizer  # noqa: E402
from omni_rt.weights import Checkpoint  # noqa: E402


def run(eng, m, ids, n):
    s = Sequence(0)
    out = [eng.prefill(s, ids)]
    logits = [m.logits[0].clone()]
    for _ in range(n - 1):
        out += eng.decode([s])
        logits.append(m.logits[0].clone())
    eng.release(s)
    return out, logits


def main():
    path = os.environ["MODEL_PATH"]
    tok = Tokenizer(path)
    m = Thinker(Checkpoint(path), max_tokens=2048, max_seqs=8, max_seq_len=65536)
    bf = Engine(m, m.new_cache(3300))
    i8 = Engine(m, m.new_cache(3300, dual=True))
    for name, ids in [
        ("short", tok.chat("Give me a short introduction to large language models.")),
        (
            "32K",
            tok.chat(
                "Here is some reference text:\n"
                + open(
                    os.path.join(os.path.dirname(__file__), "..", "README.md")
                ).read()
                * 1
            ),
        ),
    ]:
        if name == "32K":
            body = (
                tok.encode(
                    open(
                        os.path.join(os.path.dirname(__file__), "..", "README.md")
                    ).read()
                )
                * 40
            )[:32768]
            ids = (
                tok.chat("x")[:3]
                + body
                + tok.encode(
                    "<|im_end|>\n<|im_start|>user\nSummarize the text above "
                    "in one sentence.<|im_end|>\n<|im_start|>assistant\n"
                )
            )
        a, la = run(bf, m, ids, 40)
        torch.cuda.synchronize()
        b, lb = run(i8, m, ids, 40)
        errs = [((x - y).norm() / y.norm()).item() for x, y in zip(lb[:5], la[:5])]
        same = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), len(a))
        print(
            f"{name}: first 5 steps rel L2 {['%.1e' % e for e in errs]}; tokens agree for {same}/{len(a)}"
        )
        print(f"  bf16: {tok.decode(a)!r}\n  int8: {tok.decode(b)!r}")
    s = Sequence(1)
    i8.prefill(s, ids)
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(10):
        i8.decode([s])
    torch.cuda.synchronize()
    print(f"int8 decode at {len(s)} ctx: {(time.time() - t) / 10 * 1e3:.1f} ms/token")


if __name__ == "__main__":
    main()
