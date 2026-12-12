"""Multi-session Qwen3-Omni serving loop: one process, one GPU stream, one scheduler.

Every model runs in this process (no inter-stage queues), and one loop decides
what the GPU does next. An iteration:
  1. admit arrived requests: preprocessing on the CPU, encoders on the GPU
  2. one Thinker prefill chunk (bounded, so frames keep flowing meanwhile)
  3. one batched Thinker decode step for every request generating text
  4. Talker prefill for a voice that has its first reply token
  5. one batched Talker frame (Talker + code predictor) for every voice whose
     next text row is available (one Thinker token per frame, as vLLM-Omni's
     streaming mode; after the reply: tts_eos, then tts_pad)
  6. Code2Wav for voices with CHUNK_FRAMES new frames (or finished), left context
     CHUNK_FRAMES, emitting PCM

Voice sessions keep their history resident: the Thinker sequence is truncated
back to the end of the fixed history exchange and the Talker sequence to the end
of the history user turn before each request (prefix caching in a serving
stack keeps both the same way).
"""

import time

import torch

from . import media, nn
from .audio import AudioEncoder
from .code2wav import Code2Wav
from .cp_metadata import install as install_cp_metadata
from .engine import Engine, Sequence
from .prompt import PromptBuilder
from .talker import Talker
from .thinker import Thinker
from .tokenizer import Tokenizer
from .vision import VisionEncoder
from .weights import Checkpoint

CHUNK_FRAMES = 25
# Prompt tokens per prefill pass (several requests share a pass). Every pass
# streams the Thinker's experts once, so larger passes are cheaper per token.
PREFILL_CHUNK = 4096
SAMPLE_RATE = 24000


class Request:
    def __init__(
        self,
        session,
        phase,
        parts,
        history=None,
        audio_out=False,
        max_tokens=100,
        min_tokens=100,
    ):
        self.session, self.phase = session, phase
        self.parts = (
            parts  # [("text", s) | ("image", PIL) | ("audio", waveform 16 kHz)]
        )
        self.history = history  # voice sessions: the VoiceSession
        self.audio_out = audio_out
        self.max_tokens, self.min_tokens = max_tokens, min_tokens
        self.start = None
        self.reply = []
        self.text_ts = []
        self.code_ts = []
        self.pcm_chunks = []
        self.events = {}  # name -> seconds since start (first occurrence)
        self.done = False
        self.text_done = False
        self.end = None
        self.error = ""
        # internal
        self.seq = None
        self.pending = None  # (ids, positions, next_pos, media, capture) for prefill
        self.offset = 0
        self.turn = None  # (ids, positions, next_pos, media rows) of the user turn
        self.h24 = None
        self.talk = None  # talker state


class VoiceSession:
    """A session whose history stays cached between requests."""

    def __init__(self, name, history_ids):
        self.name = name
        self.history_ids = history_ids
        self.thinker = Sequence(name)
        self.talker = Sequence(name)
        self.ready = False


class Runtime:
    def __init__(
        self,
        model_path,
        max_seq_len=65536,
        thinker_blocks=12000,
        talker_blocks=11000,
        system=None,
        npu_c2w=False,
        npu_vision=False,
    ):
        self.ckpt = Checkpoint(model_path)
        self.tok = Tokenizer(model_path)
        self.pb = PromptBuilder(self.tok)
        self.th = Thinker(
            self.ckpt, max_tokens=PREFILL_CHUNK, max_seqs=8, max_seq_len=max_seq_len
        )
        kv = self.th.new_cache(thinker_blocks, dual=True)
        self.eng = Engine(self.th, kv)
        self.vision = VisionEncoder(self.ckpt)
        self.audio = AudioEncoder(self.ckpt)
        self.tk = Talker(
            self.ckpt,
            self.th,
            self.tok.encode("\n")[0],
            max_tokens=PREFILL_CHUNK,
            max_seqs=8,
            max_seq_len=max_seq_len,
            cache_blocks=talker_blocks,
        )
        self.c2w = Code2Wav(self.ckpt)
        # Code2Wav's decoder convolutions on the NPU, on a worker thread (the
        # NPU must have been opened before ROCm: npu_c2w.open_npu_first)
        # The NPU keeps 16 hardware contexts (one per NPUChain): with the vision
        # encoder's chains alongside, Code2Wav keeps one block fewer on the NPU.
        self.c2w_npu = None
        if npu_c2w:
            from .npu_c2w import NpuCode2Wav

            self.c2w_npu = NpuCode2Wav(self.c2w, npu_blocks=2 if npu_vision else 3)
            self.c2w_npu.warmup()
        # vision encoder linears on the NPU, encoding on a worker thread
        self.vision_npu = None
        if npu_vision:
            from .npu_vision import NpuVision

            self.vision_npu = NpuVision(self.vision)
            self.vision_npu.warmup()
        # Talker, code predictor and Code2Wav run on their own high-priority
        # stream: their small, latency-bound kernels overlap the Thinker's
        # bandwidth- and compute-bound work on the default stream.
        lo, hi = torch.cuda.Stream.priority_range()
        self.talk_stream = torch.cuda.Stream(priority=hi)
        # Thinker prefill on a third stream with its own workspaces (same weights
        # and KV cache): decode steps keep producing the tokens the Talker needs
        # while a long, compute-bound prefill pass runs.
        self.pf_stream = torch.cuda.Stream(priority=lo)
        # Talker prefill (a voice's turn over its long Talker history) on a fourth
        # stream with its own workspaces: on the Talker stream it would hold up every
        # other voice's frames and Code2Wav chunks for its whole duration
        self.tp_stream = torch.cuda.Stream(priority=hi)
        self.tk_pf = Engine(self.tk.dec.fork(), self.tk.cache)
        self.th_pf = self.th.fork()
        self.eng_pf = Engine(self.th_pf, self.eng.cache)
        self.system = system
        self.stop = sorted(self.tok.stop_ids)
        self.header = self.tok.encode("<|im_start|>assistant\n")
        self.accept = self.ckpt.config["talker_config"]["accept_hidden_layer"]
        # the persistent CP buffers, after the weights and workspaces
        install_cp_metadata(self.tk)

    # ------------------------------------------------------------------ setup

    def warm_history(self, vs):
        """Prefill a voice session's history in Thinker and Talker; mark the ends."""
        sys_ids = self.tok.encode(f"<|im_start|>system\n{self.system}<|im_end|>\n")
        user = (
            self.tok.encode("<|im_start|>user\n")
            + vs.history_ids
            + self.tok.encode("<|im_end|>\n")
        )
        reply = self.tok.encode(
            "<|im_start|>assistant\nI have noted this reference context." "<|im_end|>\n"
        )
        self.eng.prefill_raw(vs.thinker, sys_ids + user + reply, head=False)
        self.eng.mark(vs.thinker, "history")
        rows_chunk = 4096
        for c0 in range(0, len(user), rows_chunk):  # projections in chunks (memory)
            rows = self.tk.project_text(user[c0 : c0 + rows_chunk])
            self.tk.eng.prefill_raw(
                vs.talker,
                inputs=rows,
                head=False,
                positions=[list(range(rows.shape[0]))] * 3,
                next_pos=rows.shape[0],
            )
        self.tk.eng.mark(vs.talker, "history")
        vs.ready = True
        torch.cuda.synchronize()

    # ------------------------------------------------------------------ requests

    def encode_issue(self, r):
        """Start r's image encoding on the NPU encoder's worker. None if r has no
        images, there is no NPU encoder or the images exceed its rows (admit then
        encodes them on the iGPU). Pass the handle to admit."""
        imgs = [p for p in r.parts if p[0] == "image"]
        if not imgs or self.vision_npu is None:
            return None
        pp = [media.image_patches(p[1]) for p in imgs]
        px = torch.cat([x for x, _ in pp])
        grids = [g for _, g in pp]
        if px.shape[0] > self.vision_npu.max_rows:
            return None

        def job():  # records when the encoding ran
            t0 = time.time()
            out = self.vision_npu._job(px, grids)
            r.encode = {"device": "npu", "start": t0, "end": time.time()}
            return out

        return pp, self.vision_npu.pool.submit(job)

    def _encode(self, r, vis=None):
        """CPU preprocessing + GPU encoders -> prompt parts for the PromptBuilder."""
        parts = []
        imgs = [p for p in r.parts if p[0] == "image"]
        if imgs:
            if vis is not None:
                pp = vis[0]
                emb, deep = vis[1].result()
            else:
                pp = [media.image_patches(p[1]) for p in imgs]
                emb, deep = self.vision(
                    torch.cat([x for x, _ in pp]).cuda(), [g for _, g in pp]
                )
            off = 0
            embs = []
            for _, (t, h, w) in pp:
                n = t * h * w // 4
                embs.append(
                    (emb[off : off + n], [d[off : off + n] for d in deep], (t, h, w))
                )
                off += n
        it = iter(embs) if imgs else None
        for p in r.parts:
            if p[0] == "text":
                parts.append(p)
            elif p[0] == "image":
                e, d, g = next(it)
                parts.append(("image", e, d, g))
            elif p[0] == "audio":
                parts.append(("audio", self.audio(media.log_mel(p[1]))))
        return parts

    def admit(self, r, arrival=None, vis=None):
        """arrival: when the client sent r (wall clock). Latencies count from it,
        not from admission, which waits for the current scheduler step.
        vis: the handle of encode_issue(r), if its images were encoded there."""
        r.start = arrival if arrival is not None else time.time()
        r.events["admitted"] = time.time() - r.start
        parts = self._encode(r, vis)
        turn = [("text", "<|im_start|>user\n")] + parts + [("text", "<|im_end|>\n")]
        ids, pos, nxt, md = self.pb.build(turn)
        r.turn = (ids, pos, nxt, md)
        if r.history is not None:
            vs = r.history
            self.eng.truncate(vs.thinker, "history")
            self.tk.eng.truncate(vs.talker, "history")
            r.seq = vs.thinker
            pre_ids = []
        else:
            r.seq = Sequence(r.session)
            pre_ids = self.tok.encode(f"<|im_start|>system\n{self.system}<|im_end|>\n")
        n0 = len(pre_ids)
        ids = pre_ids + ids + self.header
        pos = [
            list(range(n0))
            + [n0 + p for p in row]
            + list(range(n0 + nxt, n0 + nxt + 3))
            for row in pos
        ]
        md.rows = [n0 + x for x in md.rows]
        md.deep_rows = [n0 + x for x in md.deep_rows]
        capture = None
        if r.audio_out and md.rows:
            r.h24 = torch.empty(
                len(md.rows), self.th.H, dtype=torch.bfloat16, device="cuda"
            )
            capture = (self.accept, md.rows, r.h24)
        r.pending = (ids, pos, n0 + nxt + 3, md, capture)
        r.offset = 0

    # ------------------------------------------------------------------ steps

    def prefill_step(self, r):
        """One chunk of r's prompt; returns True when the prompt is done."""
        ids, pos, nxt, md, cap = r.pending
        c0 = r.offset
        c1 = min(len(ids), c0 + PREFILL_CHUNK)
        last = c1 == len(ids)
        sub_md = None
        if md is not None:
            sub_md = _slice_media(md, c0, c1)
        sub_cap = None
        if cap is not None:
            sub_cap = _slice_capture(cap, c0, c1)
        # positions are relative to the chunk's first token; rope_delta changes only
        # with the last chunk (by next_pos - prompt length overall)
        self.eng.prefill_raw(
            r.seq,
            ids[c0:c1],
            positions=[[p - c0 for p in row[c0:c1]] for row in pos],
            next_pos=(nxt - c0) if last else (c1 - c0),
            media=sub_md,
            capture=sub_cap,
            head=last,
        )
        if c0 == 0:
            r.events.setdefault("prefill_start", time.time() - r.start)
        if last:
            tok = int(self.th.greedy(self.th.logits[:1], self._bans([r]))[0])
            r.events["prefill_done"] = time.time() - r.start
            self._take(r, tok, time.time())
            r.pending = None
        r.offset = c1
        return last

    def prefill_step_many(self, rs, budget=None):
        """Next prompt chunks of several requests in one pass (up to `budget`
        tokens in total, in order); returns the requests whose prompt is done."""
        budget = budget or PREFILL_CHUNK
        items, metas = [], []
        for r in rs:
            if budget <= 0:
                break
            ids, pos, nxt, md, cap = r.pending
            c0 = r.offset
            c1 = min(len(ids), c0 + budget)
            last = c1 == len(ids)
            items.append(
                dict(
                    seq=r.seq,
                    ids=ids[c0:c1],
                    positions=[[p - c0 for p in row[c0:c1]] for row in pos],
                    next_pos=(nxt - c0) if last else (c1 - c0),
                    media=_slice_media(md, c0, c1) if md is not None else None,
                    capture=_slice_capture(cap, c0, c1) if cap is not None else None,
                )
            )
            metas.append((r, c0, c1, last))
            budget -= c1 - c0
        if not items:
            return []
        return self._prefill_collect(self._prefill_issue(items, metas))

    def prefill_issue(self, rs, budget=None):
        """Issue the next prefill pass (see prefill_step_many) without waiting for
        it; returns a handle for prefill_collect, or None if nothing to do."""
        budget = budget or PREFILL_CHUNK
        items, metas = [], []
        for r in rs:
            if budget <= 0:
                break
            ids, pos, nxt, md, cap = r.pending
            c0 = r.offset
            c1 = min(len(ids), c0 + budget)
            last = c1 == len(ids)
            items.append(
                dict(
                    seq=r.seq,
                    ids=ids[c0:c1],
                    positions=[[p - c0 for p in row[c0:c1]] for row in pos],
                    next_pos=(nxt - c0) if last else (c1 - c0),
                    media=_slice_media(md, c0, c1) if md is not None else None,
                    capture=_slice_capture(cap, c0, c1) if cap is not None else None,
                )
            )
            metas.append((r, c0, c1, last))
            budget -= c1 - c0
        if not items:
            return None
        return self._prefill_issue(items, metas)

    def _prefill_issue(self, items, metas):
        ps = self.pf_stream
        ps.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(ps):
            # Inputs made on the issuing stream (media slices, concatenated when
            # a turn has several) are freed when `items` goes: keep their memory
            # from being reused before this pass has read it.
            for it in items:
                cap = it.get("capture")
                if cap is not None:
                    cap[2].record_stream(ps)
                md = it.get("media")
                if md is not None:
                    for t in md.embeds + [x for d in md.deep for x in d]:
                        t.record_stream(ps)
            logits = self.eng_pf.prefill_many(items)
            done = [m for m in metas if m[3]]
            toks = None
            if done:
                idx = [i for i, m in enumerate(metas) if m[3]]
                toks = self.th_pf.greedy(
                    # (a list index would copy from pageable memory: blocking)
                    (
                        logits.index_select(0, nn.h2d(idx, torch.int64))
                        if len(idx) < len(metas)
                        else logits
                    ),
                    self._bans([m[0] for m in done]),
                )
            return self._mark(("prefill", metas, done, toks))

    def _mark(self, h):
        ev = torch.cuda.Event()
        ev.record()
        return h + (ev,)

    def ready(self, h):
        """True once the GPU work behind handle h has finished (no waiting)."""
        return h[-1].query()

    def prefill_collect(self, h):
        return self._prefill_collect(h)

    def _prefill_collect(self, h):
        _, metas, done, toks, ev = h
        ev.synchronize()
        # later decode steps (default stream) read the KV this pass wrote
        torch.cuda.current_stream().wait_event(ev)
        toks = toks.tolist() if done else []
        now = time.time()
        out = []
        for r, c0, c1, last in metas:
            if c0 == 0:
                r.events.setdefault("prefill_start", now - r.start)
            r.offset = c1
        for (r, c0, c1, last), tok in zip(done, toks):
            r.events["prefill_done"] = now - r.start
            self._take(r, tok, now)
            r.pending = None
            out.append(r)
        return out

    def _bans(self, rs):
        """Per-row stop ids to suppress until min_tokens (as vLLM's min_tokens)."""
        b = [self.stop[:2] if len(r.reply) < r.min_tokens else [-1, -1] for r in rs]
        return nn.h2d(b)

    def decode_step(self, rs):
        self.decode_collect(self.decode_issue(rs))

    def decode_issue(self, rs):
        _, logits = self.eng.decode_raw(
            [r.seq for r in rs], ids=[r.reply[-1] for r in rs]
        )
        return self._mark(("decode", rs, self.th.greedy(logits, self._bans(rs))))

    def decode_collect(self, h):
        _, rs, toks, ev = h
        toks = toks.tolist()
        now = time.time()
        for r, t in zip(rs, toks):
            self._take(r, t, now)

    def _take(self, r, t, now):
        """Append reply token t; the text is done at max_tokens or at a stop
        token once min_tokens are there (the first token included)."""
        r.reply.append(t)
        r.text_ts.append(now)
        if len(r.reply) >= r.max_tokens or (
            len(r.reply) >= r.min_tokens and t in self.stop
        ):
            r.text_done = True

    def talker_prefill(self, r):
        """Issued on the Talker stream after everything already issued on the
        Thinker stream (it reads r.h24, captured there)."""
        ts = self.tp_stream
        ts.wait_stream(torch.cuda.current_stream())
        if r.h24 is not None:
            r.h24.record_stream(ts)
        with torch.cuda.stream(ts):
            self._talker_prefill(r)
            t = r.talk
            for k in ("hidden", "codes", "seen"):  # read on the Talker stream
                t[k].record_stream(self.talk_stream)
            t["prefill_ev"] = torch.cuda.Event()
            t["prefill_ev"].record()

    def talker_ready(self, r):
        """r's Talker prefill has finished (frames can start without waiting)."""
        ev = r.talk.get("prefill_ev")
        if ev is not None and ev.query():
            r.talk["prefill_ev"] = None
        return r.talk.get("prefill_ev") is None

    def _talker_prefill(self, r):
        vs = r.history
        ids, pos, nxt, md = r.turn
        rows = torch.cat(
            [
                self.tk.turn_inputs(ids, md.rows, r.h24),
                self.tk.assistant_inputs(r.reply[0]),
            ]
        )
        p = [list(row) + list(range(nxt, nxt + 9)) for row in pos]
        hidden, logits = self.tk_pf.prefill_raw(
            vs.talker, inputs=rows, positions=p, next_pos=nxt + 9
        )
        t = r.talk = dict(
            seen=torch.zeros(1, self.tk.vocab, dtype=torch.int8, device="cuda"),
            hidden=hidden.clone(),
            codes=self.tk.new_codes(1),
            frames=[],
            emitted=0,
            k=0,
            eos=False,
            wav_frames=0,
        )
        self.tk.sample_code0(logits, t["seen"], t["codes"])

    def text_row(self, r):
        """The Talker's text input for r's next frame, or None if not produced yet."""
        k = r.talk["k"]  # frame k consumes reply token k + 1
        if k + 1 < len(r.reply):
            return ("tok", r.reply[k + 1])
        if getattr(r, "text_done", False):
            return ("eos",) if k + 1 == len(r.reply) else ("pad",)
        return None

    def frame_step(self, rs):
        self.frame_collect(self.frame_issue(rs))

    def frame_issue(self, rs):
        """One frame for each voice in rs (code 0 already sampled), issued on the
        Talker stream; text rows come from reply tokens already on the host."""
        with torch.cuda.stream(self.talk_stream):
            for r in rs:  # a Talker prefill still in flight (not normally)
                ev = r.talk.get("prefill_ev")
                if ev is not None:
                    self.talk_stream.wait_event(ev)
            S = len(rs)
            hidden = torch.cat([r.talk["hidden"] for r in rs])
            codes = torch.cat([r.talk["codes"] for r in rs])
            self.tk.predict_codes(hidden, codes)
            rows = []
            toks = [self.text_row(r) for r in rs]
            tok_ids = [t[1] for t in toks if t[0] == "tok"]
            proj = self.tk.project_text(tok_ids) if tok_ids else None
            j = 0
            for t in toks:
                if t[0] == "tok":
                    rows.append(proj[j : j + 1])
                    j += 1
                else:
                    rows.append(self.tk.tts_eos if t[0] == "eos" else self.tk.tts_pad)
            text = torch.cat(rows)
            hidden, logits = self.tk.eng.decode_raw(
                [r.history.talker for r in rs], inputs=self.tk.frame_inputs(codes, text)
            )
            seen = torch.cat([r.talk["seen"] for r in rs])
            nxt = self.tk.new_codes(S)
            self.tk.sample_code0(logits, seen, nxt)
            for i, r in enumerate(rs):
                t = r.talk
                t["frames"].append(codes[i : i + 1])
                t["k"] += 1
                t["hidden"] = hidden[i : i + 1].clone()
                t["codes"] = nxt[i : i + 1]
                t["seen"] = seen[i : i + 1]
            c0 = nxt[:, 0].to("cpu", non_blocking=True)
            ev = torch.cuda.Event()
            ev.record()
        return ("frame", rs, c0, ev)

    def frame_collect(self, h):
        _, rs, c0, ev = h
        ev.synchronize()
        c0 = c0.tolist()
        now = time.time()
        for i, r in enumerate(rs):
            t = r.talk
            r.code_ts.append(now)
            r.events.setdefault("first_frame", now - r.start)
            if c0[i] == self.tk.eos or t["k"] >= 1500:
                t["eos"] = True

    def wav_step(self, r, final=False):
        h = self.wav_issue(r)
        if h is not None:
            self.wav_collect(h)

    def wav_issue(self, r):
        """Code2Wav for the frames not yet decoded. On the iGPU (Talker stream)
        or, with npu_c2w, after the first chunk on the NPU worker: at most
        CHUNK_FRAMES new frames then, so a chunk fits its static shape."""
        t = r.talk
        n = len(t["frames"])
        start = t["wav_frames"]
        if n == start:
            return None
        issued = time.time()
        npu = self.c2w_npu is not None and start > 0
        if npu:
            n = min(n, start + CHUNK_FRAMES)
        with torch.cuda.stream(self.talk_stream):
            ctx = min(CHUNK_FRAMES, start)
            codes = torch.cat(t["frames"][start - ctx : n]).T.contiguous()
            ev = torch.cuda.Event()
            if npu:
                ev.record()
                fut = self.c2w_npu.submit(codes, ev)
            else:
                wav = self.c2w(codes)[ctx * self.c2w.total_upsample :]
                ev.record()
        t["wav_frames"] = n
        wavs = t.setdefault("wav", [])
        t["wav_pending"] = t.get("wav_pending", 0) + 1
        if npu:
            wavs.append(None)
            return ("npu", r, len(wavs) - 1, n - start, (fut, ctx))
        wavs.append(wav)
        return ("wav", r, wav.numel(), n - start, (ev, issued - r.start))

    def wav_ready(self, h):
        return h[-1][0].done() if h[0] == "npu" else h[-1][0].query()

    def wav_collect(self, h):
        kind, r, x, frames, w = h
        if kind == "npu":
            fut, ctx = w
            wav, t0, done = fut.result()
            wav = wav[ctx * self.c2w.total_upsample :]
            r.talk["wav"][x] = wav
            arrival, samples = done - r.start, wav.numel()
            start = t0 - r.start
        else:
            ev, start = w
            ev.synchronize()
            arrival, samples = time.time() - r.start, x
        r.talk["wav_pending"] -= 1
        r.pcm_chunks.append(
            {
                "arrival": arrival,
                "duration": samples / SAMPLE_RATE,
                "frames": frames,
                "device": "npu" if kind == "npu" else "igpu",
                "start": start,
            }
        )


def _slice_media(md, c0, c1):
    from .prompt import Media

    out = Media()
    sel = [(i, x) for i, x in enumerate(md.rows) if c0 <= x < c1]
    if sel:
        out.rows = [x - c0 for _, x in sel]
        a, b = sel[0][0], sel[-1][0] + 1
        cat = torch.cat(md.embeds) if len(md.embeds) > 1 else md.embeds[0]
        out.embeds = [cat[a:b]]
    dsel = [(i, x) for i, x in enumerate(md.deep_rows) if c0 <= x < c1]
    if dsel:
        out.deep_rows = [x - c0 for _, x in dsel]
        a, b = dsel[0][0], dsel[-1][0] + 1
        k = len(md.deep[0])
        cat = [
            torch.cat([d[i] for d in md.deep]) if len(md.deep) > 1 else md.deep[0][i]
            for i in range(k)
        ]
        out.deep = [[c[a:b] for c in cat]]
    return out


def _slice_capture(cap, c0, c1):
    layer, rows, outbuf = cap
    sel = [(i, x) for i, x in enumerate(rows) if c0 <= x < c1]
    if not sel:
        return None
    a, b = sel[0][0], sel[-1][0] + 1
    return (layer, [x - c0 for _, x in sel], outbuf[a:b])
