"""A concurrent multimodal workload on the pure-Triton runtime (omni_rt.server).

Up to six closed-loop clients share one model instance, driven in process by
wall clock. The first N of SESSIONS take part (--sessions N):
  img1..img3      image sessions: each request carries the images in SIZES
  voice1..voice3  voice sessions, each with a long resident history
                  (HISTORY_TOKENS, built from public vLLM-Omni documentation);
                  each request carries an audio clip and asks for a spoken reply
In a round, session i sends its first request ARRIVAL_STEP * i s after the
round starts; once a reply is complete it waits THINK_S s and sends the next,
until ROUND_S s have passed. The round ends when the last reply is complete.
Every request carries a text prompt of about QUESTION_TOKENS tokens and decodes
exactly REPLY_TOKENS tokens. Images are public sample images, resized to SIZES and
perturbed per request; the audio is a public sample clip, AUDIO_SECONDS long.
Metrics: Talker frames/s, first PCM, playback stalls, RTF, image request
completion, Thinker TPS.

  python bench/sessions.py --out runs/sessions [--sessions 6] [--rounds 3]
        [--npu-c2w]     (Code2Wav's decoder convolutions on the NPU, in parallel)
        [--npu-vision]  (vision encoder linears on the NPU, encoding asynchronously)
        (both need source /opt/xilinx/xrt/setup.sh)
"""

import argparse
import concurrent.futures
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

if {"--npu-c2w", "--npu-vision"} & set(sys.argv):  # open the NPU before ROCm
    from omni_rt import npu_c2w

    npu_c2w.open_npu_first()

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from omni_rt import media  # noqa: E402
from omni_rt.server import Request, Runtime, VoiceSession  # noqa: E402

SYSTEM = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable "
    "of perceiving auditory and visual inputs, as well as generating text and speech."
)
SESSIONS = ("img1", "voice1", "img2", "voice2", "img3", "voice3")
SIZES = {"img1": [(800, 600)] * 4, "img2": [(1280, 720)], "img3": [(800, 600)] * 2}
ROUND_S, ARRIVAL_STEP, THINK_S = 30.0, 0.5, 1.0
QUESTION_TOKENS, REPLY_TOKENS, AUDIO_SECONDS = 800, 128, 8
HISTORY_TOKENS = 32768
SEED = 20261210
# An image request's prefill waits while a voice has no audio yet, at most this long.
VISION_MAX_WAIT = 10.0
# Code2Wav chunking: a short first chunk, then codec_chunk_frames 25 (as
# vLLM-Omni's qwen3_omni_moe_async_chunk.yaml), left context 25.
FIRST_CHUNK_FRAMES, CHUNK_FRAMES = 4, 25


class Workload:
    """The requests of each session, from what setup/install.sh downloads into
    assets/: vLLM's public sample images and audio, and the
    documentation of vLLM-Omni (Apache 2.0) as the text corpus.

    Every request differs from the session's earlier ones: its text quotes a
    different stretch of the corpus, its images carry a stamped tag and its
    audio clip starts at a different point."""

    IMAGES = ("cherry_blossom.jpg", "stop_sign.jpg", "hato.jpg")

    def __init__(self, tok):
        self.tok = tok
        self.assets = Path(media.ASSETS)
        docs = sorted((self.assets / "vllm-omni-docs").rglob("*.md"))
        self.ids = tok.encode("\n".join(p.read_text(errors="ignore") for p in docs))
        self.rng = {s: random.Random(f"{SEED}/{s}") for s in SESSIONS}
        self.sent = dict.fromkeys(SESSIONS, 0)
        # voice histories: token ids, HISTORY_TOKENS long
        self.histories = {}
        for s in SESSIONS:
            if s not in SIZES:
                head = tok.encode(f"Notes kept by session {s}:\n")
                self.histories[s] = head + self.corpus(
                    HISTORY_TOKENS - len(head), random.Random(f"{SEED}/history/{s}")
                )
        clip, self.sr = sf.read(self.assets / "mary_had_lamb.ogg", dtype="float32")
        self.clip = clip.mean(axis=1) if clip.ndim > 1 else clip

    def corpus(self, n, rng):
        """n consecutive corpus tokens from a random point (wrapping around)."""
        at = rng.randrange(len(self.ids))
        return [self.ids[(at + j) % len(self.ids)] for j in range(max(n, 0))]

    def request(self, name, phase, sessions, warmup=False):
        rng = self.rng[name]
        self.sent[name] += 1
        tag = f"{name}#{self.sent[name]}-{rng.randrange(16**6):06x}"
        audio = name not in SIZES
        ask = (
            "Summarize what is said in the audio clip, as a spoken reply. "
            "The notes and the reference text are background only."
            if audio
            else "What do these images show? Answer in a few sentences."
        )
        head = f"Request {tag}. {ask}\nReference text:\n"
        # about QUESTION_TOKENS tokens in all (decode / encode may shift a few)
        text = head + self.tok.decode(
            self.corpus(QUESTION_TOKENS - len(self.tok.encode(head)), rng)
        )
        parts = []
        for i, size in enumerate(SIZES.get(name, [])):
            im = (
                Image.open(self.assets / self.IMAGES[i % 3]).convert("RGB").resize(size)
            )
            at = (rng.randrange(size[0] // 2), rng.randrange(size[1] - 16))
            ImageDraw.Draw(im).text(at, tag, fill=(255, 255, 255))
            parts.append(("image", im))
        if audio:
            n = self.sr * AUDIO_SECONDS
            loop = np.resize(self.clip, max(n, len(self.clip)) + n)
            at = rng.randrange(len(self.clip))
            wav = np.ascontiguousarray(loop[at : at + n])
            if self.sr != media.SR:
                import torchaudio

                wav = torchaudio.functional.resample(
                    torch.from_numpy(wav), self.sr, media.SR
                ).numpy()
            parts.append(("audio", wav))
        parts.append(("text", text))
        n = 1 if warmup else REPLY_TOKENS
        return Request(
            name,
            phase,
            parts,
            history=sessions.get(name),
            audio_out=audio and not warmup,
            max_tokens=n,
            min_tokens=n,
        )


def playback(chunks):
    if not chunks:
        return None
    cursor = chunks[0]["arrival"]
    stalls = seconds = 0
    for c in chunks:
        gap = c["arrival"] - cursor
        if gap > 0.02:  # a gap over 20 ms is audible
            stalls += 1
            seconds += gap
        cursor = max(cursor, c["arrival"]) + c["duration"]
    return {"stalls": stalls, "stall_s": seconds}


class Loop:
    """Drives requests through the runtime by wall clock."""

    def __init__(self, rt, log, out):
        self.out = out
        self.rt = rt
        self.log = log
        self.prefilling, self.decoding, self.talking, self.done = [], [], [], []
        self.inflight = None  # the prefill pass on its stream, if any
        self.waves = []  # Code2Wav chunks in flight (iGPU or NPU worker), oldest first
        self.encoding = []  # (request, arrival, handle): images on the NPU worker
        self.prof = {}  # phase -> [seconds, count], host time

    def _t(self, name, t0):
        t1 = time.time()
        p = self.prof.setdefault(name, [0.0, 0])
        p[0] += t1 - t0
        p[1] += 1
        return t1

    def submit(self, r, arrival=None):
        h = self.rt.encode_issue(r)
        if h is not None:  # admitted once the NPU worker has encoded its images
            self.encoding.append((r, arrival, h))
            return
        t = time.time()
        self.rt.admit(r, arrival)
        self._t("admit+encode", t)
        self.prefilling.append(r)

    def admit_encoded(self):
        for e in [e for e in self.encoding if e[2][1].done()]:
            self.encoding.remove(e)
            t = time.time()
            self.rt.admit(*e)
            self._t("admit (encoded)", t)
            self.prefilling.append(e[0])
        if self.encoding and not (self.prefilling or self.decoding or self.talking):
            # only encodes in flight: wait for one instead of spinning on the GIL
            concurrent.futures.wait([e[2][1] for e in self.encoding], timeout=0.002)

    def busy(self):
        return self.prefilling or self.decoding or self.talking or self.encoding

    def talker_round(self):
        """Talker-stream work: one frame for every voice whose next text row is
        known, then the Code2Wav chunks that are due, without waiting for those.
        Returns False if there was nothing to do."""
        rt = self.rt
        worked = False
        ready = [
            r
            for r in self.talking
            if r.talk is not None
            and not r.talk["eos"]
            and rt.talker_ready(r)
            and rt.text_row(r) is not None
        ]
        if ready:
            rt.frame_collect(rt.frame_issue(ready))
            worked = True
        waves = []
        for r in self.talking:
            t = r.talk
            if t is None:
                continue
            new = len(t["frames"]) - t["wav_frames"]
            k = len(t.get("wav", ()))  # chunks issued so far
            want = FIRST_CHUNK_FRAMES if k == 0 else CHUNK_FRAMES
            if new >= want or (t["eos"] and new > 0):
                h = rt.wav_issue(r)
                if h is not None:
                    waves.append(h)
        # collected in issue order once done: waiting here would hold the loop
        # (and the Thinker's next step) behind the Talker stream
        self.waves += waves
        if self.waves and not worked and not waves:
            # nothing else for this stream: give the NPU worker a moment
            h0 = self.waves[0]
            if h0[0] == "npu":
                concurrent.futures.wait([h0[-1][0]], timeout=0.002)
            else:
                time.sleep(0.001)
        while self.waves and rt.wav_ready(self.waves[0]):
            rt.wav_collect(self.waves.pop(0))
        return worked or bool(waves)

    def step(self):
        """One scheduler iteration on two streams: issue the Thinker's work
        (a prefill pass and/or a decode step) on the default stream, keep the
        Talker side (Talker prefill, frames, Code2Wav) going on its own stream
        until the Thinker's work completes, then collect the Thinker's tokens."""
        rt = self.rt
        t = time.time()
        self.admit_encoded()
        for r in self.talking:
            if r.talk is None:  # first reply token arrived last iteration
                rt.talker_prefill(r)
        # Prefill: voice prompts first (they gate the audio), one pass in flight
        # at a time on its own stream while decode and the Talker continue.
        # Image prompts wait while a voice has no audio yet, up to VISION_MAX_WAIT.
        hp = self.inflight
        if hp is None and self.prefilling:
            self.prefilling.sort(key=lambda r: (not r.audio_out, r.start))
            startup = any(
                v.audio_out and not v.pcm_chunks
                for v in self.decoding + self.prefilling
            )
            now = time.time()
            batch = [
                r
                for r in self.prefilling
                if r.audio_out or not startup or now - r.start > VISION_MAX_WAIT
            ]
            if batch:
                hp = self.inflight = rt.prefill_issue(batch)
        gen = [r for r in self.decoding if not r.text_done]
        # While a voice waits for its first PCM, text-only rows join every other
        # step: each first-PCM frame needs one Thinker token.
        self.iteration = getattr(self, "iteration", 0) + 1
        if self.iteration % 2 and any(r.audio_out and not r.pcm_chunks for r in gen):
            gen = [r for r in gen if r.audio_out]
        hd = rt.decode_issue(gen) if gen else None
        # Talker rounds while the Thinker's work runs
        while True:
            worked = self.talker_round()
            wait = hd if hd is not None else hp
            if wait is None or rt.ready(wait):
                break
            if not worked:
                wait[-1].synchronize()
                break
        if hd is not None:
            rt.decode_collect(hd)
        if hp is not None and rt.ready(hp):
            self.inflight = None
            for r in rt.prefill_collect(hp):
                self.prefilling.remove(r)
                self.decoding.append(r)
                if r.audio_out:
                    self.talking.append(r)
        t = self._t("iteration", t)
        now = time.time()
        for r in list(self.decoding):
            if r.text_done and (
                not r.audio_out
                or (
                    r.talk is not None
                    and r.talk["eos"]
                    and r.talk["wav_frames"] == len(r.talk["frames"])
                    and not r.talk.get("wav_pending")
                )
            ):
                self.decoding.remove(r)
                if r in self.talking:
                    self.talking.remove(r)
                r.end = now
                r.done = True
                if r.history is None:
                    rt.eng.release(r.seq)
                self.done.append(r)
                self.record(r)

    def record(self, r):
        d = dict(
            session=r.session,
            phase=r.phase,
            latency_s=r.end - r.start,
            text=r.rt_text if hasattr(r, "rt_text") else self.rt.tok.decode(r.reply),
            text_tokens=len(r.reply),
            ttft=r.text_ts[0] - r.start if r.text_ts else None,
            text_end=r.text_ts[-1] - r.start if r.text_ts else None,
            pcm_chunks=r.pcm_chunks,
            events=r.events,
            arrival=r.start - getattr(r, "round_start", r.start),
        )
        d["text_ts"] = [round(x - r.start, 3) for x in r.text_ts]
        enc = getattr(r, "encode", None)
        if enc is not None:
            d["encode"] = dict(
                device=enc["device"],
                start=enc["start"] - r.start,
                end=enc["end"] - r.start,
            )
        d["code_ts"] = [round(x - r.start, 2) for x in getattr(r, "code_ts", [])[:12]]
        if len(r.text_ts) > 1:
            d["thinker_tps"] = (len(r.text_ts) - 1) / (r.text_ts[-1] - r.text_ts[0])
        if r.pcm_chunks:
            d["first_pcm_s"] = r.pcm_chunks[0]["arrival"]
            d["audio_s"] = sum(c["duration"] for c in r.pcm_chunks)
            d["audio_end"] = r.pcm_chunks[-1]["arrival"]
            d["rtf"] = d["audio_end"] / d["audio_s"]
            d["frames"] = len(r.code_ts)
            if len(r.code_ts) > 1:
                d["talker_fps"] = (len(r.code_ts) - 1) / (r.code_ts[-1] - r.code_ts[0])
            d["playback"] = playback(r.pcm_chunks)
            if hasattr(r, "talk") and r.talk and r.talk.get("wav"):
                wav = torch.cat(r.talk["wav"]).float().cpu().numpy()
                d["wav_samples"] = int(wav.size)
                # a session can complete several requests in a round
                d["wav"] = f"{r.phase}-{r.session}-{len(self.done)}.wav"
                sf.write(str(self.out / d["wav"]), wav, 24000)
        self.log.write(json.dumps(d) + "\n")
        self.log.flush()
        print(
            f"{r.phase} {r.session} latency {d['latency_s']:.1f}s tokens {d['text_tokens']} "
            + (
                f"PCM {d['first_pcm_s']:.1f}s audio {d['audio_s']:.1f}s fps {d.get('talker_fps', 0):.1f} "
                f"stall {d['playback']['stall_s']:.1f}s"
                if r.pcm_chunks
                else ""
            ),
            flush=True,
        )


def run_until_idle(loop):
    while loop.busy():
        loop.step()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--sessions", type=int, choices=range(2, len(SESSIONS) + 1), default=6
    )
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument(
        "--npu-c2w",
        action="store_true",
        help="Code2Wav decoder convolutions on the NPU (worker thread, zero-copy)",
    )
    ap.add_argument(
        "--npu-vision",
        action="store_true",
        help="vision encoder linears on the NPU (worker thread, zero-copy)",
    )
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rt = Runtime(
        os.environ["MODEL_PATH"],
        system=SYSTEM,
        npu_c2w=args.npu_c2w,
        npu_vision=args.npu_vision,
    )
    print(
        f"loaded in {time.time() - t0:.0f} s, {torch.cuda.memory_allocated() / 2**30:.1f} GiB",
        flush=True,
    )
    w = Workload(rt.tok)
    names = SESSIONS[: args.sessions]
    voices = [s for s in names if s not in SIZES]
    sessions = {s: VoiceSession(s, w.histories[s]) for s in voices}
    log = (out / "requests.jsonl").open("a")
    loop = Loop(rt, log, out)
    for s in voices:  # history prefill (the client's prefix warm-up)
        t = time.time()
        rt.warm_history(sessions[s])
        print(
            f"history {s}: {len(sessions[s].history_ids)} tokens in {time.time() - t:.0f} s",
            flush=True,
        )
    for s in voices:
        loop.submit(w.request(s, "warmup-voice", sessions))
        run_until_idle(loop)
    for s in names:
        if s in SIZES:
            loop.submit(w.request(s, "warmup-image", sessions))
    run_until_idle(loop)

    for rnd in range(args.rounds):
        phase = f"timed{rnd}"
        start = time.time()
        next_at = {n: ARRIVAL_STEP * i for i, n in enumerate(names)}
        cur = {}
        while True:
            now = time.time() - start
            for n in names:
                r = cur.get(n)
                if r is not None and r.done:
                    next_at[n] = (r.end - start) + THINK_S
                    cur[n] = None
                if cur.get(n) is None and now >= next_at[n] and next_at[n] < ROUND_S:
                    r = w.request(n, phase, sessions)
                    loop.submit(r, start + next_at[n])
                    r.round_start = start
                    cur[n] = r
            if now >= ROUND_S and all(cur.get(n) is None for n in names):
                break
            if loop.busy():
                loop.step()
            else:
                time.sleep(0.005)
        print(f"{phase} done in {time.time() - start:.1f} s", flush=True)
    log.close()
    for k, (sec, n) in sorted(loop.prof.items(), key=lambda kv: -kv[1][0]):
        print(f"  {k:16s} {sec:7.1f} s  n={n:5d}  {1e3 * sec / n:7.1f} ms each")
    if rt.c2w_npu is not None:
        c = rt.c2w_npu
        print(
            f"  NPU Code2Wav: {c.npu_runs} dispatches, {c.npu_seconds:.1f} s NPU busy"
        )
    if rt.vision_npu is not None:
        c = rt.vision_npu
        print(f"  NPU vision: {c.npu_runs} dispatches, {c.npu_seconds:.1f} s NPU busy")
    summarize(out / "requests.jsonl")


def summarize(path):
    rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l]
    rows = [r for r in rows if r["phase"].startswith("timed")]

    def mean(vals):
        vals = list(filter(lambda v: v is not None, vals))
        return statistics.mean(vals) if vals else float("nan")

    print(
        "\n| session | n | latency s | Thinker TPS | first PCM s | Talker fps | stall s | RTF | audio s |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    for s in sorted({r["session"] for r in rows}):
        rs = [r for r in rows if r["session"] == s]
        print(
            f"| {s} | {len(rs)} | {mean([r['latency_s'] for r in rs]):.1f} | {mean([r.get('thinker_tps') for r in rs]):.1f} | "
            f"{mean([r.get('first_pcm_s') for r in rs]):.1f} | {mean([r.get('talker_fps') for r in rs]):.1f} | "
            f"{mean([(r.get('playback') or {}).get('stall_s') for r in rs]):.1f} | "
            f"{mean([r.get('rtf') for r in rs]):.2f} | {mean([r.get('audio_s') for r in rs]):.1f} |"
        )


if __name__ == "__main__":
    main()
