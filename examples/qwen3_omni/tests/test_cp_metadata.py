"""Real-weight exact checks for persistent code-predictor metadata.

Source setup/env.sh (it sets MODEL_PATH), then run this file. No Thinker or
Talker decoder weights are loaded. The test covers batch transitions,
strided inputs, stream changes, all logits, RNG, codes and guarded KV pages.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=os.environ.get("MODEL_PATH"))
    args = p.parse_args()
    if not torch.cuda.is_available():
        print("SKIP: CUDA/HIP device unavailable")
        return
    if not args.model:
        p.error("Set MODEL_PATH or pass --model")
    from omni_rt.cp_metadata import install
    from omni_rt.decoder import Decoder
    from omni_rt.engine import Engine, Sequence
    from omni_rt.talker import Talker
    from omni_rt.weights import Checkpoint

    torch.manual_seed(20261105)
    ckpt = Checkpoint(args.model)
    tc = ckpt.config["talker_config"]
    # Only load the CP and codec embeddings; the Thinker and Talker decoder are
    # unnecessary for checking this interface on real model weights.
    tk = Talker.__new__(Talker)
    tk.ng, tk.device, tk.seed, tk.draws = tc["num_code_groups"], "cuda", 20261210, 0
    tk.cp = Decoder(
        ckpt,
        tc["code_predictor_config"],
        "talker.code_predictor.",
        "code_predictor",
        16,
        8,
        64,
    )
    tk.dec = SimpleNamespace(
        embed_w=ckpt.get("talker.model.codec_embedding.weight", torch.bfloat16)
    )
    tk.cp_emb = torch.stack(
        [
            ckpt.get(
                f"talker.code_predictor.model.codec_embedding.{i}.weight",
                torch.bfloat16,
                "cpu",
            )
            for i in range(tk.ng - 1)
        ]
    ).cuda()
    tk.cp_heads = [
        ckpt.get(f"talker.code_predictor.lm_head.{i}.weight", torch.bfloat16)
        for i in range(tk.ng - 1)
    ]
    tk.cp_cache = tk.cp.new_cache(18)
    tk.cp_eng = Engine(tk.cp, tk.cp_cache)
    tk.cp_seqs = [Sequence(i) for i in range(8)]
    original = tk.predict_codes
    workspace = install(tk)
    candidate = tk.predict_codes
    assert tk.persistent_cp is workspace
    try:
        install(tk)
    except ValueError as error:
        assert "already installed" in str(error)
    else:
        raise AssertionError("Duplicate installation must fail")
    cache = tk.cp_cache
    checks = []
    capture = []
    draw = tk._draw

    def capture_draw(logits, out, **kwargs):
        capture.append(logits.clone())
        return draw(logits, out, **kwargs)

    tk._draw = capture_draw
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    for index, batch in enumerate((1, 3, 2, 6, 1, 8, 3, 2)):
        target = torch.cuda.default_stream() if index % 2 == 0 else stream
        target.wait_stream(torch.cuda.current_stream())
        dtype = torch.bfloat16 if index in (1, 2, 4, 5) else torch.float32
        with torch.cuda.stream(target):
            hidden = torch.randn(batch, tk.cp.H + 32, device="cuda", dtype=dtype)[
                :, : tk.cp.H
            ]
            before_hidden = hidden.clone()
            codes = torch.zeros(batch, tk.ng, dtype=torch.int32, device="cuda")
            codes[:, 0] = torch.randint(
                0, 2048, (batch,), device="cuda", dtype=torch.int32
            )
            ref_codes = codes.clone()
            tk.draws = 101 + index * 999
            original(hidden, ref_codes)
            ref_logits = capture[:]
            capture.clear()
            ref_draws = tk.draws
            ref_blocks = torch.tensor(
                [s.blocks[0] for s in tk.cp_seqs[:batch]], device="cuda"
            )
            ref_k, ref_v = (c.index_select(1, ref_blocks) for c in (cache.k, cache.v))
            before_k, before_v = cache.k.clone(), cache.v.clone()
            tk.draws = 101 + index * 999
            candidate(hidden, codes)
            out_logits = capture[:]
            capture.clear()
            out_blocks = torch.tensor(workspace.blocks[:batch], device="cuda")
            outside = torch.tensor(
                [
                    i
                    for i in range(cache.num_blocks)
                    if i not in workspace.blocks[:batch]
                ],
                device="cuda",
            )
            assert torch.equal(hidden, before_hidden)
            assert torch.equal(ref_codes, codes), (batch, "sampled codes")
            assert tk.draws == ref_draws
            assert len(ref_logits) == len(out_logits) == 15
            assert all(torch.equal(a, b) for a, b in zip(ref_logits, out_logits)), (
                batch,
                "logits",
            )
            assert torch.equal(ref_k, cache.k.index_select(1, out_blocks)), (
                batch,
                "K cache",
            )
            assert torch.equal(ref_v, cache.v.index_select(1, out_blocks)), (
                batch,
                "V cache",
            )
            assert torch.equal(
                before_k.index_select(1, outside), cache.k.index_select(1, outside)
            ), (batch, "K guard")
            assert torch.equal(
                before_v.index_select(1, outside), cache.v.index_select(1, outside)
            ), (batch, "V guard")
        target.synchronize()
        checks.append(
            dict(
                batch=batch,
                hidden_dtype=str(dtype),
                strided_hidden=True,
                stream="default" if index % 2 == 0 else "separate",
                logits_exact=True,
                codes_exact=True,
                logical_kv_exact=True,
                guards_exact=True,
            )
        )
        print(
            f"PASS batch {batch}: all 15 logits, codes, RNG, logical KV and guards exact",
            flush=True,
        )
    tk._draw = draw
    assert sum(workspace.calls.values()) == len(checks)
    print(json.dumps(dict(checks=checks, status="passed"), indent=2))


if __name__ == "__main__":
    main()
