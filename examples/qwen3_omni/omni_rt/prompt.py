"""Build a Thinker input from text / image / audio parts.

Produces token ids with media placeholders, MRoPE positions (relative to the
start of this input), the media embeddings to place at the placeholder rows, and
the deepstack features of image rows. Position rules follow the model's
get_rope_index: text is consecutive; image tokens take (t * 13, h, w) grid
coordinates offset by the running position; audio is consecutive; after a media
item the next position is max + 1.
"""

import torch

from . import nn

POSITION_ID_PER_SECOND = 13


class Media:
    """Collected placeholder rows and their embeddings for one input."""

    def __init__(self):
        self.rows, self.embeds = [], []
        self.deep_rows, self.deep = [], []

    def tensors(self, device):
        rows = embeds = drows = deep = None
        if self.rows:
            rows = nn.h2d(self.rows, device=device)
            embeds = torch.cat(self.embeds)
        if self.deep_rows:
            drows = nn.h2d(self.deep_rows, device=device)
            deep = [
                torch.cat([d[i] for d in self.deep]) for i in range(len(self.deep[0]))
            ]
        return rows, embeds, drows, deep


class PromptBuilder:
    def __init__(self, tok):
        self.tok = tok
        t = tok.tok
        self.ids = {
            k: t.token_to_id(k)
            for k in (
                "<|vision_start|>",
                "<|vision_end|>",
                "<|image_pad|>",
                "<|audio_start|>",
                "<|audio_end|>",
                "<|audio_pad|>",
            )
        }

    def build(self, parts, merge=2):
        """parts: ("text", str) | ("image", emb [n, 2048], deep [3 x [n, 2048]], (t, h, w))
        | ("audio", emb [n, 2048]). Returns ids, positions [3, n], max position, Media.
        """
        ids, pos = [], [[], [], []]
        nxt = 0
        media = Media()

        def text(ids_):
            nonlocal nxt
            for i in ids_:
                ids.append(i)
                for a in range(3):
                    pos[a].append(nxt)
                nxt += 1

        for p in parts:
            if p[0] == "text":
                text(self.tok.encode(p[1]))
            elif p[0] == "image":
                _, emb, deep, (t, h, w) = p
                gh, gw = h // merge, w // merge
                text([self.ids["<|vision_start|>"]])
                start = len(ids)
                base = nxt
                mx = base
                for ti in range(t):
                    for hi in range(gh):
                        for wi in range(gw):
                            ids.append(self.ids["<|image_pad|>"])
                            tp = base + ti * POSITION_ID_PER_SECOND
                            pos[0].append(tp)
                            pos[1].append(base + hi)
                            pos[2].append(base + wi)
                            mx = max(mx, tp, base + hi, base + wi)
                assert len(ids) - start == emb.shape[0], "image tokens != embeddings"
                media.rows += range(start, len(ids))
                media.embeds.append(emb)
                media.deep_rows += range(start, len(ids))
                media.deep.append(deep)
                nxt = mx + 1
                text([self.ids["<|vision_end|>"]])
            elif p[0] == "audio":
                emb = p[1]
                text([self.ids["<|audio_start|>"]])
                start = len(ids)
                text([self.ids["<|audio_pad|>"]] * emb.shape[0])
                media.rows += range(start, len(ids))
                media.embeds.append(emb)
                text([self.ids["<|audio_end|>"]])
            else:
                raise ValueError(p[0])
        return ids, pos, nxt, media

    def user_turn(self, parts, system=None, first=True):
        """Wrap parts as a chat turn ending with the assistant header."""
        head = ""
        if system is not None:
            head += f"<|im_start|>system\n{system}<|im_end|>\n"
        if not first:
            head = "<|im_end|>\n" + head
        return (
            [("text", head + "<|im_start|>user\n")]
            + list(parts)
            + [("text", "<|im_end|>\n<|im_start|>assistant\n")]
        )
