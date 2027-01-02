# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Muse Glimmer 1.5 30B as a chat model, for an OpenAI-compatible server
(`examples/muse_glimmer15_30b_q4nx/serve.py`).

`ChatFormat` renders a conversation with the model's own chat template (`chat_template.jinja` of the weights'
repository) and reads what the model generates back into messages. An assistant turn is a run of messages, each
`<|start|>assistant to=RECIPIENT<|message|>BODY` ended by `<|eom|>` (the turn goes on) or `<|eot|>` (it ends):
RECIPIENT "self" is reasoning, "commentary" and "user" text for the user, anything else a tool call, whose body is
an `<atem:function_calls>` block.

`Engine` keeps one conversation's K and V rows in the decode's cache. A request whose tokens begin with the ones
cached prefills only the rest, continuing from the cached rows: on the NPU when there are many, else on the iGPU.
The tokens are then sampled on the iGPU one at a time.
"""

import html
import json
import re
import time

import torch

from . import attention as TA
from . import decode as D
from . import model as W
from .igpu_prefill import IgpuPrefill

#: the sampling the model's generation_config.json gives
SAMPLING = dict(temperature=1.0, top_p=0.95, top_k=64)
BOS = 200000


def _template(text):
    """The chat template, compiled as transformers compiles one: a sandbox, `tojson` without HTML escaping, and
    `raise_exception` / `strftime_now`. The `{% generation %}` markers (which only mark the assistant's tokens
    for training) are dropped."""
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(msg):
        raise ValueError(msg)

    def tojson(x, indent=None, separators=None, sort_keys=False):
        return json.dumps(
            x,
            ensure_ascii=False,
            indent=indent,
            separators=separators,
            sort_keys=sort_keys,
        )

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = lambda fmt: time.strftime(fmt)
    text = re.sub(r"\{%-?\s*(end)?generation\s*-?%\}", "", text)
    return env.from_string(text)


def _arguments(args):
    """A tool call's arguments as the template takes them: a dict (OpenAI sends a JSON string)."""
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except json.JSONDecodeError:
            args = {"input": args}
    return args if isinstance(args, dict) else {"input": args}


class ChatFormat:
    """`render(messages, tools)` -> the prompt's token ids; `Turn` reads a generated turn back. `file(name)`
    gives the path of a file of the weights' repository (`model.Weights.file`; the pinned revision's by
    default)."""

    def __init__(self, file=None):
        from tokenizers import Tokenizer

        file = file or W.repo_file
        self.tok = Tokenizer.from_file(str(file("tokenizer.json")))
        with open(file("chat_template.jinja")) as f:
            self.template = _template(f.read())
        sid = self.tok.token_to_id
        self.start, self.message = sid("<|start|>"), sid("<|message|>")
        self.eom, self.eot = sid("<|eom|>"), sid("<|eot|>")
        self.end = sid("<|end_of_text|>")
        self.stop = {self.eot, self.end}
        self.bos = self.tok.id_to_token(BOS)

    def text(self, messages, tools=None, reasoning_effort=None):
        msgs = []
        for m in messages:
            m = dict(m)
            if m.get("tool_calls"):
                m["tool_calls"] = [
                    dict(
                        tc,
                        function=dict(
                            tc["function"],
                            arguments=_arguments(tc["function"].get("arguments")),
                        ),
                    )
                    for tc in m["tool_calls"]
                ]
            msgs.append(m)
        kw = dict(messages=msgs, add_generation_prompt=True, bos_token=self.bos)
        if tools:
            kw["tools"] = tools
        if reasoning_effort:
            kw["reasoning_effort"] = reasoning_effort
        return self.template.render(**kw)

    def render(self, messages, tools=None, reasoning_effort=None):
        text = self.text(messages, tools, reasoning_effort)
        return self.tok.encode(text, add_special_tokens=False).ids


def parse_calls(body, tools=None):
    """The tool calls of an `<atem:function_calls>` block: [(name, {parameter: value})]. A parameter the tool's
    schema types as a string is taken as written; any other is parsed as JSON where it parses.
    """
    types = {}
    for t in tools or ():
        fn = t.get("function", t)
        props = (fn.get("parameters") or {}).get("properties") or {}
        types[fn.get("name")] = {k: v.get("type") for k, v in props.items()}
    calls = []
    for name, inner in re.findall(
        r'<atem:invoke name="([^"]*)">(.*?)</atem:invoke>', body, re.S
    ):
        name = html.unescape(name)
        args = {}
        for k, v in re.findall(
            r'<atem:parameter name="([^"]*)">(.*?)</atem:parameter>', inner, re.S
        ):
            k = html.unescape(k)
            if types.get(name, {}).get(k) != "string":
                try:
                    v = json.loads(v)
                except json.JSONDecodeError:
                    pass
            args[k] = v
        calls.append((name, args))
    return calls


class Turn:
    """One generated assistant turn, a token at a time: `feed(id)` returns its events -- ("reasoning", text),
    ("content", text), ("tool_call", name, arguments) -- and `done` turns True at the turn's end.
    """

    def __init__(self, fmt, tools=None):
        self.f, self.tools = fmt, tools
        self.head, self.body = [], None  # the message's header, then its body
        self.sent, self.recipient, self.done = "", None, False
        self.wrote = False  # whether any text for the user came yet

    def _text(self):
        return self.f.tok.decode(self.body, skip_special_tokens=False)

    def _kind(self):
        r = self.recipient
        return (
            "reasoning"
            if r == "self"
            else "content" if r in ("user", "commentary") else None
        )

    def _stream(self, final=False):
        kind = self._kind()
        if kind is None:
            return []
        text = self._text()
        if not final and text.endswith("�"):
            return []  # a character split across tokens
        new, self.sent = text[len(self.sent) :], text
        self.wrote |= kind == "content" and bool(new)
        return [(kind, new)] if new else []

    def feed(self, t):
        f = self.f
        if t == f.message and self.body is None:
            head = f.tok.decode(self.head, skip_special_tokens=False)
            m = re.search(r"to=(\S+)", head)
            self.recipient = m[1] if m else "user"
            self.body, self.sent = [], ""
            if self.wrote and self._kind() == "content":
                return [("content", "\n\n")]  # between two messages' text
            return []
        if t in (f.eom, f.eot, f.end):
            ev = []
            if self.body is not None:
                ev = self._stream(final=True)
                if self._kind() is None:
                    calls = parse_calls(self._text(), self.tools)
                    ev += [("tool_call", n, a) for n, a in calls]
            self.head, self.body = [], None
            self.done = t != f.eom
            return ev
        if t == f.start:
            self.head, self.body = [], None
            return []
        if self.body is None:
            self.head.append(t)
            return []
        self.body.append(t)
        return self._stream()


def sample(logits, temperature, top_p, top_k, gen=None):
    """A token from logits [VOCAB] on the iGPU: argmax at temperature 0, else from the top_k most likely (all
    for 0), cut to the top_p of the probability."""
    if not temperature or temperature <= 0:
        return int(logits.argmax())
    z = logits.float() / temperature
    if top_k and top_k > 0:
        z, idx = torch.topk(z, min(int(top_k), z.numel()))
    else:
        z, idx = torch.sort(z, descending=True)
    p = torch.softmax(z, -1)
    if top_p is not None and 0 < top_p < 1:
        keep = torch.cumsum(p, -1) - p < top_p
        p = torch.where(keep, p, torch.zeros_like(p))
    k = torch.multinomial(p / p.sum(), 1, generator=gen)
    return int(idx[k])


class _Slot:
    """A conversation's place in the engine: its KV cache, its length, the tokens whose rows the cache holds,
    and whether the NPU prefill writes it."""

    def __init__(self, kv, max_len, npu):
        self.kv, self.max_len, self.npu, self.cached = kv, max_len, npu, []

    def hit(self, ids):
        """The tokens of `ids` the cache already holds (their common prefix)."""
        p = 0
        for a, b in zip(self.cached, ids):
            if a != b:
                break
            p += 1
        return p


class Engine:
    """The weights on the iGPU, the NPU prefill (`npu`), and two conversations' caches (slots): the main one,
    which the NPU prefill writes, and a shorter one the iGPU alone runs, so that a coding agent's side requests
    (a session title, a summary) do not evict its conversation. A prefill of at least NPU_ROWS new rows on the
    main slot runs on the NPU, a shorter one on the iGPU.
    """

    #: below this many new rows the NPU prefill's fixed cost outweighs its speed: it takes at least 1024 rows and
    #: recomputes from a multiple of its step, so its time hardly grows up to 512 new rows, where the iGPU's
    #: grows with each row
    NPU_ROWS = 192
    #: a prompt goes to the side slot only if it has fewer new rows than this: the iGPU prefills them
    SIDE_ROWS = 1024
    #: the side slot's length
    SIDE_LEN = 8192

    #: drafts a speculative pass verifies (DFlash-2, `dflash.py`)
    DRAFTS = 6

    def __init__(self, model=None, max_len=32768, npu=True, draft=True):
        self.w = W.Weights(model)
        self.fmt = ChatFormat(self.w.file)
        self.kv = D.KVCache(W.N_LAYERS, max_len)
        self.dec = D.Decode(self.w, self.kv)
        self.igpu = IgpuPrefill(self.dec)
        self.npu = None
        if npu:
            from . import build as B
            from . import prefill as P

            built = B.fused_prefill()
            self.npu = P.Prefill(built["build_dir"], self.w, kv=self.kv)
            # the process's first NPU prefill opens the devices, which takes seconds: not in a request
            self.npu.prefill([BOS] * self.NPU_ROWS)
            self.npu.invalidate(0)
        # the main slot's tokens are decoded speculatively: the drafter keeps its own rows of that conversation
        self.drafter = None
        if draft:
            from .dflash import Drafter

            self.drafter = Drafter(self.dec)
        side = min(max_len, self.SIDE_LEN)
        self.slots = [
            _Slot(self.kv, max_len, True),
            _Slot(D.KVCache(W.N_LAYERS, side), side, False),
        ]
        self.slot = self.slots[0]

    @property
    def cached(self):
        return self.slot.cached

    @property
    def max_len(self):
        return self.slot.max_len

    def _choose(self, ids):
        """The slot for a prompt: of those that hold it (and, but for the main one, whose new rows the iGPU
        prefills), the one that prefills the fewest rows and drops the fewest cached rows.
        """

        def cost(sl):
            hit = sl.hit(ids)
            return (len(ids) - hit) + (len(sl.cached) - hit)

        fit = [
            sl
            for sl in self.slots
            if len(ids) < sl.max_len
            and (sl.npu or self.npu is None or len(ids) - sl.hit(ids) < self.SIDE_ROWS)
        ]
        if not fit:
            raise ValueError(
                f"{len(ids)} tokens: the cache holds {self.slots[0].max_len}"
            )
        return min(fit, key=cost)

    def prefill(self, ids):
        """The next token's logits after `ids` in its slot (`_choose`), the cache's rows then those of `ids`.
        Returns (logits, the number of tokens taken from the cache, where it ran)."""
        sl = self._choose(ids)
        self.slot, self.dec.kv = sl, sl.kv
        p = min(sl.hit(ids), len(ids) - 1)
        sl.cached = []
        # the NPU continues at a multiple of its step, so it recomputes the rows from there
        s = p // TA.STEP * TA.STEP
        # the drafter reads the main slot's rows after its target layers
        taps = self.drafter.taps if sl.npu and self.drafter is not None else ()
        if sl.npu and self.npu is not None and len(ids) - p >= self.NPU_ROWS:
            pf, where = self.npu, "npu"
            pf.taps = taps
            try:
                x = pf.prefill(ids[s:], start=s)
            finally:
                pf.taps = ()
            logits = self.dec.head.logits(x[-1])
        else:
            pf, where = self.igpu, "igpu"
            pf.taps = taps
            try:
                logits = pf.logits(ids[p:], start=p)
            finally:
                pf.taps = ()
            if sl.npu and self.npu is not None:
                self.npu.invalidate(p)
        if taps:
            rows = pf.tapped
            self.drafter.inject(rows, len(ids) - rows.shape[0])
        sl.cached = list(ids)
        return logits, p, where

    def generate(self, ids, max_tokens, sampling, seed=None):
        """Yields the tokens sampled after the prompt `ids`, up to `max_tokens`, a stop token, or the cache's
        end; the stop token last if one came. On the main slot the drafter proposes DRAFTS tokens a pass and the
        target verifies them in one (`dflash.Speculative`'s rule: the target samples each position and keeps the
        draft while they agree, so the tokens are distributed as plain sampling's). `stats` then has the
        prefill's and decode's times and the drafts kept.
        """
        if max_tokens <= 0:
            raise ValueError(f"max_tokens {max_tokens}: must be positive")
        gen = None
        if seed is not None:
            gen = torch.Generator(device=D.DEV)
            gen.manual_seed(int(seed))
        t0 = time.perf_counter()
        logits, hit, where = self.prefill(ids)
        t = sample(logits, gen=gen, **sampling)
        self.stats = dict(
            prompt=len(ids),
            cached=hit,
            prefill_on=where,
            slot=self.slots.index(self.slot),
            drafted=0,
            kept=0,
        )
        self.stats["prefill_s"] = time.perf_counter() - t0
        t1, n = time.perf_counter(), 0
        spec = self.slot.npu and self.drafter is not None
        out = [t]
        while True:
            for t in out:
                n += 1
                yield t
                if t in self.fmt.stop or n >= max_tokens:
                    break
            else:
                pos = len(self.cached)
                if pos + 1 >= self.max_len:
                    break
                k = min(self.DRAFTS, max_tokens - n - 1, self.max_len - pos - 1)
                k = k if spec else 0
                out = self._step(t, pos, k, gen, sampling)
                continue
            break
        self.stats["tokens"] = n
        self.stats["decode_s"] = time.perf_counter() - t1

    def _step(self, t, pos, k, gen, sampling):
        """The tokens after token `t` at `pos`: on the main slot with a drafter, a verified pass of t and k
        drafts (k may be 0), whose rows the drafter keeps; elsewhere one decode step. The cache then holds t and
        the kept drafts; the last token returned is the next pass's to verify.
        """
        if not (self.slot.npu and self.drafter is not None):
            logits = self.dec.step(t, pos)
            out = [sample(logits, gen=gen, **sampling)]
            rows = None
        else:
            # a pass without drafts still verifies t with the taps, so the drafter holds t's row
            drafts = self.drafter.draft(t, pos, k) if k else []
            logits, rows = self.dec.verify([t] + drafts, pos, self.drafter.taps)
            out = []
            for i in range(k + 1):
                out.append(sample(logits[i], gen=gen, **sampling))
                if i == k or out[-1] != drafts[i] or out[-1] in self.fmt.stop:
                    break
            self.stats["drafted"] += k
            self.stats["kept"] += len(out) - 1
        if self.slot.npu and self.npu is not None:
            self.npu.invalidate(pos)
        if rows is not None:
            self.drafter.inject(rows[: len(out)], pos)
        self.cached.append(t)
        self.cached.extend(out[:-1])
        return out
