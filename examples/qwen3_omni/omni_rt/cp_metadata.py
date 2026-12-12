"""Persistent code-predictor pages, batch metadata and embedding buffers.

install(talker) replaces talker.predict_codes with a version that reuses KV
pages and batch metadata built once per batch size; the decoder kernels, tensor
shapes, sampling order and precision are the same. Like the decoder's
workspaces, this one is single-stream and must not serve overlapping calls.
Install before serving starts.
"""

import collections

import torch


class CodePredictorWorkspace:
    def __init__(self, talker):
        from .decoder import BLOCK_SIZE
        from .engine import Sequence

        self.tk = talker
        cp = talker.cp
        self.max_seqs = cp.xl.shape[0]
        if (
            talker.ng != 16
            or BLOCK_SIZE != 16
            or talker.cp_cache.dual
            or cp.max_tokens < 2 * self.max_seqs
        ):
            raise ValueError(
                "Persistent metadata requires the BF16-cache 16-codebook predictor"
            )
        self.blocks = talker.cp_cache.alloc(self.max_seqs)
        seqs = [Sequence(f"persistent-cp-{i}") for i in range(self.max_seqs)]
        for seq, block in zip(seqs, self.blocks):
            seq.blocks = [block]
        device = talker.device
        self.inputs = torch.empty(
            2 * self.max_seqs, cp.H, dtype=torch.float32, device=device
        )
        self.embedding = torch.empty(
            self.max_seqs, cp.H, dtype=torch.float32, device=device
        )
        self.even = torch.arange(
            0, 2 * self.max_seqs, 2, dtype=torch.int32, device=device
        )
        self.odd = self.even + 1
        self.batches = {}
        for batch in range(1, self.max_seqs + 1):
            rows = seqs[:batch]
            metadata = [
                talker.cp_eng._batch(
                    rows, [0] * batch, [2] * batch, [[0, 1] * batch] * 3, decode=False
                )
            ]
            for position in range(2, talker.ng):
                metadata.append(
                    talker.cp_eng._batch(
                        rows,
                        [position] * batch,
                        [1] * batch,
                        [[position] * batch] * 3,
                        decode=True,
                    )
                )
            self.batches[batch] = metadata
        self.calls = collections.Counter()
        self.original = talker.predict_codes

    def predict(self, hidden, codes):
        from . import nn

        tk = self.tk
        batch = hidden.shape[0]
        if batch not in self.batches or codes.shape != (batch, tk.ng):
            raise ValueError("Unsupported code-predictor batch")
        self.calls[batch] += 1
        metadata = self.batches[batch]
        embedding = self.embedding[:batch]
        inp = self.inputs[: 2 * batch]
        nn.gather(tk.dec.embed_w, codes[:, 0], out=embedding)
        nn.scatter_rows(hidden, self.even[:batch], inp)
        nn.scatter_rows(embedding, self.odd[:batch], inp)
        _, logits = tk.cp.forward(
            None, metadata[0], tk.cp_cache, head=tk.cp_heads[0], inputs=inp
        )
        for group in range(1, tk.ng):
            tk._draw(logits, codes[:, group], top_k=50, top_p=0.8)
            if group == tk.ng - 1:
                break
            nn.gather(tk.cp_emb[group - 1], codes[:, group], out=embedding)
            _, logits = tk.cp.forward(
                None,
                metadata[group],
                tk.cp_cache,
                head=tk.cp_heads[group],
                inputs=embedding,
            )
        return codes


def install(talker):
    if hasattr(talker, "persistent_cp"):
        raise ValueError("Persistent code predictor already installed")
    workspace = CodePredictorWorkspace(talker)
    talker.predict_codes = workspace.predict
    talker.persistent_cp = workspace
    return workspace
