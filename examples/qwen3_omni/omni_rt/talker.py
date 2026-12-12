"""Qwen3-Omni Talker + code predictor: Thinker text -> 16-codebook codec frames.

Talker input rows (as the reference's generate / vLLM-Omni's thinker2talker):
  user turns   text_projection(Thinker word embedding) per token; media rows take
               hidden_projection(Thinker hidden state entering layer 24) instead
  assistant    9 rows: text_projection of [<|im_start|>, assistant, \\n, tts_pad x4,
               tts_bos, first reply token] plus, on rows 3..8, the codec embeddings
               of [nothink, think_bos, think_eos, speaker, codec_pad, codec_bos]
Each frame: the Talker samples code 0 (temperature 0.9, top-k 50, repetition
penalty 1.05, codes >= 2048 suppressed except codec EOS); the code predictor
(5 dense layers, a fresh 2..16-token sequence per frame) samples codes 1..15
(top-k 50, top-p 0.8) from [Talker hidden, embed(code 0)]; the next Talker input
is the sum of the frame's 16 code embeddings plus the next reply token's text
row (then tts_eos, then tts_pad).
"""

import torch

from . import kernels as K
from . import nn
from .decoder import Decoder
from .engine import Engine, Sequence


class Talker:
    def __init__(
        self,
        ckpt,
        thinker,
        newline_id,
        max_tokens=2048,
        max_seqs=8,
        max_seq_len=65536,
        cache_blocks=4096,
        device="cuda",
        seed=20261210,
    ):
        cfg = ckpt.config
        tc = cfg["talker_config"]
        self.tc = tc
        self.thinker = thinker
        self.dec = Decoder(
            ckpt,
            tc["text_config"],
            "talker.",
            "talker",
            max_tokens,
            max_seqs,
            max_seq_len,
            device,
        )
        self.cp = Decoder(
            ckpt,
            tc["code_predictor_config"],
            "talker.code_predictor.",
            "code_predictor",
            2 * max_seqs,
            max_seqs,
            64,
            device,
        )
        bf = torch.bfloat16

        def mlp(p):
            return [
                ckpt.get(f"talker.{p}.linear_fc{i}.{t}", bf, device)
                for i in (1, 2)
                for t in ("weight", "bias")
            ]

        self.text_proj = mlp("text_projection")
        self.hidden_proj = mlp("hidden_projection")
        ng = tc["num_code_groups"]
        self.ng = ng
        self.cp_emb = torch.stack(
            [
                ckpt.get(
                    f"talker.code_predictor.model.codec_embedding.{i}.weight", bf, "cpu"
                )
                for i in range(ng - 1)
            ]
        ).to(device)
        self.cp_heads = [
            ckpt.get(f"talker.code_predictor.lm_head.{i}.weight", bf, device)
            for i in range(ng - 1)
        ]
        self.cache = self.dec.new_cache(cache_blocks, device, dual=True)
        self.eng = Engine(self.dec, self.cache, device)
        self.cp_cache = self.cp.new_cache(max_seqs * 2 + 2, device)
        self.cp_eng = Engine(self.cp, self.cp_cache, device)
        self.cp_seqs = [Sequence(i) for i in range(max_seqs)]
        self.device = device
        self.seed = seed
        self.draws = 0
        ids = {
            k: cfg[k]
            for k in (
                "tts_bos_token_id",
                "tts_eos_token_id",
                "tts_pad_token_id",
                "im_start_token_id",
                "assistant_token_id",
            )
        }
        self.ids = ids
        self.newline = newline_id
        self.eos = tc["codec_eos_token_id"]
        self.vocab = tc["text_config"]["vocab_size"]
        self.codec_special = [
            tc["codec_nothink_id"],
            tc["codec_think_bos_id"],
            tc["codec_think_eos_id"],
            None,
            tc["codec_pad_id"],
            tc["codec_bos_id"],
        ]
        self.speakers = tc["speaker_id"]
        pad = self.project_text([ids["tts_pad_token_id"], ids["tts_eos_token_id"]])
        self.tts_pad, self.tts_eos = pad[0:1], pad[1:2]

    # ---------------------------------------------------------------- projections

    def _mlp(self, x, w):
        h = nn.linear(x, w[0], w[1], act=nn.SILU, out_dtype=torch.bfloat16)
        return nn.linear(h, w[2], w[3], out_dtype=torch.float32)

    def project_text(self, ids):
        """Thinker token ids -> Talker text rows [n, 1024] fp32."""
        idx = nn.h2d(ids, device=self.device)
        e = nn.gather(self.thinker.embed_w, idx, out_dtype=torch.bfloat16)
        return self._mlp(e, self.text_proj)

    def project_hidden(self, h):
        """Thinker layer-24 hidden rows [n, 2048] -> Talker rows [n, 1024] fp32."""
        return self._mlp(
            h.to(torch.bfloat16) if h.dtype != torch.bfloat16 else h, self.hidden_proj
        )

    # ---------------------------------------------------------------- prompt

    def turn_inputs(self, ids, media_rows, h24):
        """One user turn (all of its tokens, <|im_start|> through <|im_end|>\\n) ->
        Talker input rows; media rows use the captured layer-24 hidden states."""
        rows = self.project_text(ids)
        if media_rows:
            r = nn.h2d(media_rows, device=self.device)
            nn.scatter_rows(self.project_hidden(h24), r, rows)
        return rows

    def assistant_inputs(self, first_token, speaker="ethan"):
        """The 9 assistant rows (needs only the Thinker's first reply token)."""
        i = self.ids
        tid = [i["im_start_token_id"], i["assistant_token_id"]]
        tid += (
            [self.newline]
            + [i["tts_pad_token_id"]] * 4
            + [i["tts_bos_token_id"], first_token]
        )
        rows = self.project_text(tid)
        codec = list(self.codec_special)
        codec[3] = self.speakers[speaker]
        e = nn.gather(self.dec.embed_w, nn.h2d(codec, device=self.device))
        nn.scatter_rows(
            e, torch.arange(3, 9, dtype=torch.int32, device=self.device), rows, add=True
        )
        return rows

    # ---------------------------------------------------------------- generation

    def _draw(self, logits, out, **kw):
        K.sample(logits, out, self.seed, self.draws, **kw)
        self.draws += logits.shape[0]
        return out

    def new_codes(self, S):
        return torch.empty(S, self.ng, dtype=torch.int32, device=self.device)

    def sample_code0(self, logits, seen, codes):
        """Talker logits [S, V] -> codes[:, 0]."""
        return self._draw(
            logits,
            codes[:, 0],
            temperature=0.9,
            top_k=50,
            top_p=1.0,
            penalty=1.05,
            seen=seen,
            suppress=(2048, self.vocab),
            keep_id=self.eos,
        )

    def predict_codes(self, hidden, codes):
        """Code predictor for S sessions: hidden [S, 1024] (Talker, normalized) and
        codes[:, 0] -> fills codes[:, 1:16]."""
        S = hidden.shape[0]
        code0 = codes[:, 0]
        seqs = self.cp_seqs[:S]
        for s in seqs:
            self.cp_eng.release(s)
        e0 = nn.gather(self.dec.embed_w, code0)  # [S, 1024] fp32
        inp = torch.empty(2 * S, self.cp.H, dtype=torch.float32, device=self.device)
        nn.scatter_rows(
            hidden,
            torch.arange(0, 2 * S, 2, dtype=torch.int32, device=self.device),
            inp,
        )
        nn.scatter_rows(
            e0, torch.arange(1, 2 * S, 2, dtype=torch.int32, device=self.device), inp
        )
        # one varlen prefill of 2 rows per session
        starts = [0] * S
        for s in seqs:
            self.cp_eng._reserve(s, 2)
            s.tokens += [-1, -1]
        batch = self.cp_eng._batch(
            seqs, starts, [2] * S, [[0, 1] * S] * 3, decode=False
        )
        _, logits = self.cp.forward(
            None, batch, self.cp_cache, head=self.cp_heads[0], inputs=inp
        )
        for g in range(1, self.ng):
            self._draw(logits, codes[:, g], top_k=50, top_p=0.8)
            if g == self.ng - 1:
                break
            x = nn.gather(self.cp_emb[g - 1], codes[:, g])
            _, logits = self.cp_eng.decode_raw(seqs, inputs=x, head=self.cp_heads[g])
        return codes

    def frame_inputs(self, codes, text_rows):
        """Next Talker input rows [S, 1024] fp32 from a frame's codes and text rows."""
        out = torch.empty(
            codes.shape[0], self.dec.H, dtype=torch.float32, device=self.device
        )
        return K.codec_input(codes, self.dec.embed_w, self.cp_emb, text_rows, out)
