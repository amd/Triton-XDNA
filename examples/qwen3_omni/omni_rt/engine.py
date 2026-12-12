"""Sessions over a Decoder: chunked prefill, batched decode, paged KV blocks."""

import bisect

import numpy as np
import torch

from . import nn
from .decoder import BLOCK_SIZE, Batch


class Sequence:
    def __init__(self, sid):
        self.sid = sid
        self.tokens = (
            []
        )  # one entry per cached position (token id, or -1 for embeddings)
        self.blocks = []
        self.rope_delta = 0  # MRoPE position = index + rope_delta after media
        self.next_token = None
        self.marks = {}

    def __len__(self):
        return len(self.tokens)


class Engine:
    def __init__(self, model, cache, device="cuda"):
        self.m = model
        self.cache = cache
        self.device = device

    def _fits(self, lens):
        """Raise before anything is allocated if a length is past the decoder's."""
        for n in lens:
            if n > self.m.max_seq_len:
                raise ValueError(
                    f"a sequence of {n} tokens: the decoder takes at most "
                    f"{self.m.max_seq_len}"
                )

    def _reserve(self, seq, new_len):
        self._fits([new_len])
        need = -(-new_len // BLOCK_SIZE) - len(seq.blocks)
        if need > 0:
            seq.blocks += self.cache.alloc(need)

    def release(self, seq):
        self.cache.release(seq.blocks)
        seq.blocks = []
        seq.tokens = []
        seq.rope_delta = 0

    def mark(self, seq, name):
        """Remember the current end of seq (e.g. a shared history prefix)."""
        seq.marks[name] = (len(seq), seq.rope_delta)

    def truncate(self, seq, name):
        """Drop everything after mark `name`; its KV (the prefix) is kept as is."""
        n, delta = seq.marks[name]
        keep = -(-n // BLOCK_SIZE)
        self.cache.release(seq.blocks[keep:])
        seq.blocks = seq.blocks[:keep]
        seq.tokens = seq.tokens[:n]
        seq.rope_delta = delta

    def _batch(self, seqs, starts, counts, positions, decode):
        """starts[i]: cache index of seq i's first new token; counts[i]: new tokens.

        Built with numpy: torch.tensor() on nested Python lists is slow for long
        block tables, and the GPU waits for it every decode step."""
        slots = np.empty(sum(counts), dtype=np.int32)
        o = 0
        for s, st, n in zip(seqs, starts, counts):
            j = np.arange(st, st + n)
            slots[o : o + n] = (
                np.asarray(s.blocks, dtype=np.int32)[j // BLOCK_SIZE] * BLOCK_SIZE
                + j % BLOCK_SIZE
            )
            o += n
        nb = max(len(s.blocks) for s in seqs)
        bt = np.zeros((len(seqs), nb), dtype=np.int32)
        for i, s in enumerate(seqs):
            bt[i, : len(s.blocks)] = s.blocks
        cu = np.zeros(len(counts) + 1, dtype=np.int32)
        cu[1:] = np.cumsum(counts)
        dev = self.device

        def t(a):
            return nn.h2d(
                torch.from_numpy(np.ascontiguousarray(a, dtype=np.int32)), device=dev
            )

        return Batch(
            positions=t(np.asarray(positions, dtype=np.int32)),
            slots=t(slots),
            block_table=t(bt),
            seq_lens=t(
                np.asarray(starts, dtype=np.int32) + np.asarray(counts, dtype=np.int32)
            ),
            cu_seqlens_q=t(cu),
            last_rows=t(cu[1:] - 1),
            decode=decode,
        )

    def prefill_raw(
        self,
        seq,
        ids=None,
        inputs=None,
        positions=None,
        next_pos=None,
        media=None,
        capture=None,
        head=True,
        chunk=None,
    ):
        """Append n positions to seq: token ids, or embeddings inputs [n, H] (fp32).

        positions: [3, n] MRoPE positions relative to this input's start, next_pos
        the relative position after it (prompt.PromptBuilder.build); default text.
        media: prompt.Media. capture: (layer, rows ascending, out [R, H]) records
        the hidden state entering `layer` at those rows. Returns the last token's
        (normalized hidden [1, H], logits or None).
        """
        n = len(ids) if ids is not None else inputs.shape[0]
        chunk = chunk or self.m.max_tokens
        start = len(seq)
        if positions is None:
            positions = [list(range(n))] * 3
            next_pos = n
        base = start + seq.rope_delta
        self._reserve(seq, start + n)
        dev = self.device
        out = None
        for c0 in range(0, n, chunk):
            c1 = min(n, c0 + chunk)
            batch = self._batch(
                [seq],
                [start + c0],
                [c1 - c0],
                [[base + p for p in row[c0:c1]] for row in positions],
                decode=False,
            )
            ids_t = inp = None
            if ids is not None:
                ids_t = nn.h2d(ids[c0:c1], device=dev)
                seq.tokens += ids[c0:c1]
            else:
                inp = inputs[c0:c1]
                seq.tokens += [-1] * (c1 - c0)
            emb = deep = cap = None
            if media is not None:
                emb = self._rows(media.rows, media.embeds, c0, c1)
                deep = self._rows(media.deep_rows, media.deep, c0, c1, stacked=True)
            if capture is not None:
                r = self._rows(capture[1], [capture[2]], c0, c1)
                if r is not None:
                    cap = (capture[0], r[0], r[1])
            out = self.m.forward(
                ids_t, batch, self.cache, emb, deep, cap, head=head, inputs=inp
            )
        seq.rope_delta += next_pos - n
        return out

    def prefill_many(self, items, head=True):
        """One varlen prefill pass over chunks of several sequences, so the
        weights (all experts, for a few hundred tokens or more) stream once.

        items: dicts with seq, ids, positions ([3, n], relative to the chunk's
        first token), next_pos (relative position after the chunk), and optional
        media (prompt.Media, chunk-relative rows) and capture (layer, rows, out).
        Returns logits [S, V] (one row per item: its chunk's last token).
        """
        from .prompt import Media

        seqs = [it["seq"] for it in items]
        counts = [len(it["ids"]) for it in items]
        starts = [len(s) for s in seqs]
        self._fits([st + n for st, n in zip(starts, counts)])
        for s, st, n in zip(seqs, starts, counts):
            self._reserve(s, st + n)
        positions = [[], [], []]
        for it, s, st in zip(items, seqs, starts):
            base = st + s.rope_delta
            for a in range(3):
                positions[a] += [base + p for p in it["positions"][a]]
        batch = self._batch(seqs, starts, counts, positions, decode=False)
        ids = sum((list(it["ids"]) for it in items), [])
        ids_t = nn.h2d(ids, device=self.device)
        rows, embs, drows, deeps, caps = [], [], [], [], []
        off = 0
        for it, n in zip(items, counts):
            md = it.get("media")
            if md is not None and md.rows:
                rows += [off + r for r in md.rows]
                embs += md.embeds
            if md is not None and md.deep_rows:
                drows += [off + r for r in md.deep_rows]
                deeps += md.deep
            cap = it.get("capture")
            if cap is not None:
                caps.append(
                    (
                        cap[0],
                        nn.h2d([off + r for r in cap[1]], device=self.device),
                        cap[2],
                    )
                )
            off += n
        emb = deep = None
        dev = self.device
        if rows:
            emb = (
                nn.h2d(rows, device=dev),
                torch.cat(embs) if len(embs) > 1 else embs[0],
            )
        if drows:
            k = len(deeps[0])
            deep = (
                nn.h2d(drows, device=dev),
                [
                    torch.cat([d[i] for d in deeps]) if len(deeps) > 1 else deeps[0][i]
                    for i in range(k)
                ],
            )
        for it, s, n in zip(items, seqs, counts):
            s.tokens += list(it["ids"])
        _, logits = self.m.forward(
            ids_t, batch, self.cache, emb, deep, caps or None, head=head
        )
        for it, s, n in zip(items, seqs, counts):
            s.rope_delta += it["next_pos"] - n
        return logits

    def decode_raw(self, seqs, ids=None, inputs=None, head=True):
        """One step for each seq: ids [S] (list) or inputs [S, H] fp32."""
        starts = [len(s) for s in seqs]
        self._fits([st + 1 for st in starts])
        for s, st in zip(seqs, starts):
            self._reserve(s, st + 1)
        p = [st + s.rope_delta for s, st in zip(seqs, starts)]
        batch = self._batch(seqs, starts, [1] * len(seqs), [p, p, p], decode=True)
        ids_t = None
        if ids is not None:
            ids_t = nn.h2d(ids, device=self.device)
        for i, s in enumerate(seqs):
            s.tokens.append(ids[i] if ids is not None else -1)
        return self.m.forward(ids_t, batch, self.cache, head=head, inputs=inputs)

    def prefill(self, seq, ids, positions=None, next_pos=None, media=None, chunk=None):
        """Greedy text: prefill ids and return the next token (int)."""
        _, logits = self.prefill_raw(
            seq, ids, positions=positions, next_pos=next_pos, media=media, chunk=chunk
        )
        seq.next_token = int(self.m.greedy(logits)[0])
        return seq.next_token

    def decode(self, seqs):
        """Greedy text: feed each seq's next_token, returns the new tokens."""
        _, logits = self.decode_raw(seqs, ids=[s.next_token for s in seqs])
        nxt = self.m.greedy(logits).tolist()
        for s, t in zip(seqs, nxt):
            s.next_token = t
        return nxt

    def _rows(self, rows, values, c0, c1, stacked=False):
        """(chunk-relative rows, matching slice of values) for rows in [c0, c1).

        rows are ascending and values concatenate in the same order, so a chunk's
        rows map to one contiguous slice (a view; no copy)."""
        if not rows:
            return None
        a, b = bisect.bisect_left(rows, c0), bisect.bisect_left(rows, c1)
        if a == b:
            return None
        r = nn.h2d([x - c0 for x in rows[a:b]], device=self.device)
        if stacked:  # values: list over items of [k tensors]
            k = len(values[0])
            cat = [
                torch.cat([v[i] for v in values]) if len(values) > 1 else values[0][i]
                for i in range(k)
            ]
            return r, [c[a:b] for c in cat]
        cat = torch.cat(values) if len(values) > 1 else values[0]
        return r, cat[a:b]
