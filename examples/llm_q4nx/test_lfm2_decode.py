# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""LFM2's superkernel decode by stages, on the NPU, against the float32 host
reference (`lfm2_prefill.Lfm2Prefill`) on the same Q4_0 weights.

    python test_lfm2_decode.py --layers 2            # one attention layer
    python test_lfm2_decode.py --layers 0            # one ShortConv layer
    python test_lfm2_decode.py --layers 0,1,2 --steps 3
    python test_lfm2_decode.py --all                 # 16 layers and the LM head

The reference prefills the default prompt, then decodes `--steps` tokens of
its own greedy continuation. At each step the device runs the stage's waves
from the reference's input to the stage's first layer, seeded once with the
reference's state after the prompt, and its output is compared with the
reference's after the stage's last layer, as what the layers add to their
input: cosine at least `--cos`. With
`--all` the outputs are logits, and the device's argmax must be among the
reference's top `--topk`: bf16 and the Q4_0 LM head move this model's near-ties
(the reference's head is the unquantized embedding), so equality is not held.
The device is not re-seeded between steps, so a later step also checks the
state the device kept (appended K and V, the ShortConv ring).
"""

import argparse
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "lfm2_1_2b_q4nx"))

import config  # noqa: E402
from lfm2_prefill import Lfm2Prefill  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--layers", default="2", help="consecutive model layers")
    ap.add_argument("--all", action="store_true", help="every layer, and the LM head")
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--cos", type=float, default=0.995)
    ap.add_argument("--topk", type=int, default=5)
    args = ap.parse_args()
    layers = (
        list(range(config.N_LAYERS))
        if args.all
        else [int(t) for t in args.layers.split(",")]
    )
    if layers != list(range(layers[0], layers[-1] + 1)):
        raise SystemExit("--layers: consecutive layers")

    ref = Lfm2Prefill(max_seq=64)
    ref.load_weights()
    taps = []
    ref.tap = taps.append  # x before each layer, then after the last
    tok = int(ref.prefill(config.PROMPT).argmax())
    P = len(config.PROMPT)
    state = ref.state()

    from fd_superkernel.lfm2_1_2b import SuperkernelDecoder

    dec = SuperkernelDecoder(max_L=64, layers=layers, lm=args.all)
    dec.seed(*state, P)
    ok = True
    for step in range(args.steps):
        taps.clear()
        want = ref.step(tok, P + step)
        if args.all:
            got = dec.dispatch(tok, P + step)
        else:
            x = taps[layers[0]][0].numpy()
            want = taps[layers[-1] + 1][0].numpy()
            got = dec.dispatch_x(x, P + step)
            # what the layers add, without the residual stream they add it to
            got, want = got - x, want - x
        cos = float(got @ want / (np.linalg.norm(got) * np.linalg.norm(want) + 1e-30))
        line = f"step {step} pos {P + step}: cosine {cos:.5f}"
        good = cos >= args.cos
        if args.all:
            rank = int((want > want[int(got.argmax())]).sum())
            line += f", argmax {int(got.argmax())} (the reference's rank {rank})"
            good = good and rank < args.topk
        print(line + ("" if good else "  <-- FAIL"), flush=True)
        ok = ok and good
        tok = (
            int(want.argmax())
            if args.all
            else int(torch.from_numpy(ref.step_logits).argmax())
        )
    dec.close()
    print(
        f"test_lfm2_decode layers {layers[0]}..{layers[-1]}: {'PASS' if ok else 'FAIL'}"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
