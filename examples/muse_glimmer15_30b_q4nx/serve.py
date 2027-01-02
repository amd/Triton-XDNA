# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Muse Glimmer 1.5 30B behind an OpenAI-compatible endpoint, for a coding agent such as OpenCode.

    python serve.py            # http://127.0.0.1:8000/v1, model "muse-glimmer-1.5"

`POST /v1/chat/completions` (streamed or not, with tools) and `GET /v1/models`. The prompt is rendered with the
model's chat template and prefilled on the NPU, or on the iGPU when it continues the conversation already in the
KV cache; the reply is sampled on the iGPU (`../llm_q4nx/muse_superkernel/chat.py`). One request runs at a time.

Sampling defaults to the model's (temperature 1.0, top_p 0.95, top_k 64); a request's `temperature`, `top_p`,
`top_k`, `seed`, `max_tokens` and `reasoning_effort` (low, medium, high, xhigh) take precedence. Model
"muse-glimmer-1.5-fast" is the same model at low reasoning effort by default, for a coding agent's side requests.
"""

import itertools
import json
import os
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config  # noqa: E402

sys.path.insert(0, config._SHARED)

HOST, PORT = "127.0.0.1", 8000
MODEL_ID = "muse-glimmer-1.5"
#: the same model at low reasoning effort (when a request names none): a coding agent's `small_model`, for its
#: side requests (a session title, a summary)
FAST_ID = "muse-glimmer-1.5-fast"
MAX_TOKENS = 8192


class Server:
    def __init__(self):
        import harness
        from muse_superkernel.chat import Engine

        harness.hold_npu()  # XRT opens the NPU before ROCm starts
        self.engine = Engine(config.MODEL_DEFAULT)
        self.lock = threading.Lock()

    def completion(self, req):
        """The request's reply as a stream of OpenAI chunk deltas, then the finish reason."""
        from muse_superkernel.chat import SAMPLING, Turn

        e = self.engine
        tools = req.get("tools") or None
        effort = req.get("reasoning_effort")
        if effort is None and req.get("model") == FAST_ID:
            effort = "low"
        ids = e.fmt.render(req["messages"], tools, effort)
        sampling = {k: req.get(k, v) for k, v in SAMPLING.items()}
        max_tokens = int(
            req.get("max_completion_tokens") or req.get("max_tokens") or MAX_TOKENS
        )
        turn, calls, n = Turn(e.fmt, tools), 0, 0
        for t in e.generate(ids, max_tokens, sampling, req.get("seed")):
            n += 1
            for ev in turn.feed(t):
                if ev[0] == "content":
                    yield {"content": ev[1]}
                elif ev[0] == "reasoning":
                    yield {"reasoning_content": ev[1]}
                else:
                    yield {
                        "tool_calls": [
                            {
                                "index": calls,
                                "id": f"call_{uuid.uuid4().hex[:24]}",
                                "type": "function",
                                "function": {
                                    "name": ev[1],
                                    "arguments": json.dumps(ev[2], ensure_ascii=False),
                                },
                            }
                        ]
                    }
                    calls += 1
        self.usage = dict(
            prompt_tokens=len(ids), completion_tokens=n, total_tokens=len(ids) + n
        )
        s = e.stats
        print(
            f"[serve] slot {s['slot']} prompt {s['prompt']} ({s['cached']} cached, prefill on "
            f"{s['prefill_on']} {s['prefill_s']:.2f}s), {s['tokens']} tokens in "
            f"{s['decode_s']:.2f}s ({s['kept']} of {s['drafted']} drafts kept), {calls} tool calls",
            flush=True,
        )
        yield "tool_calls" if calls else "stop" if turn.done else "length"


class Handler(BaseHTTPRequestHandler):
    server_version = "muse-serve"

    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/") in ("/v1/models", "/models"):
            self._json(
                200,
                {
                    "object": "list",
                    "data": [
                        {"id": m, "object": "model", "owned_by": "local"}
                        for m in (MODEL_ID, FAST_ID)
                    ],
                },
            )
        else:
            self._json(404, {"error": {"message": f"no {self.path}"}})

    def do_POST(self):
        if self.path.rstrip("/") not in ("/v1/chat/completions", "/chat/completions"):
            return self._json(404, {"error": {"message": f"no {self.path}"}})
        try:
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        except (TypeError, ValueError) as err:
            return self._json(400, {"error": {"message": f"bad request: {err}"}})
        if not isinstance(req, dict) or not isinstance(req.get("messages"), list):
            return self._json(400, {"error": {"message": "bad request: no messages"}})
        if not req["messages"]:
            return self._json(400, {"error": {"message": "bad request: no messages"}})
        srv = self.server.app
        cid, created = f"chatcmpl-{uuid.uuid4().hex[:24]}", int(time.time())
        with srv.lock:
            try:
                if req.get("stream"):
                    self._stream(srv, req, cid, created)
                else:
                    self._whole(srv, req, cid, created)
            except (BrokenPipeError, ConnectionResetError):
                print("[serve] the client went away", flush=True)
            except ValueError as err:
                self._json(400, {"error": {"message": str(err)}})

    def _whole(self, srv, req, cid, created):
        msg, content, reasoning, calls = {"role": "assistant"}, [], [], []
        for d in srv.completion(req):
            if isinstance(d, str):
                finish = d
            elif "content" in d:
                content.append(d["content"])
            elif "reasoning_content" in d:
                reasoning.append(d["reasoning_content"])
            else:
                calls += d["tool_calls"]
        msg["content"] = "".join(content) or None
        if reasoning:
            msg["reasoning_content"] = "".join(reasoning)
        if calls:
            msg["tool_calls"] = [
                {k: v for k, v in c.items() if k != "index"} for c in calls
            ]
        self._json(
            200,
            {
                "id": cid,
                "object": "chat.completion",
                "created": created,
                "model": MODEL_ID,
                "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                "usage": srv.usage,
            },
        )

    def _stream(self, srv, req, cid, created):
        # the prompt is rendered and prefilled at the first delta, so a request it rejects gets its 400 before
        # any of the stream is sent
        deltas = srv.completion(req)
        first = next(deltas)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        def send(delta, finish=None, **extra):
            chunk = {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": MODEL_ID,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                **extra,
            }
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.flush()

        send({"role": "assistant", "content": ""})
        try:
            for d in itertools.chain([first], deltas):
                if isinstance(d, str):
                    send({}, d)
                else:
                    send(d)
        except ValueError as err:
            # the stream has begun: the error is its last event, not a second response
            body = json.dumps({"error": {"message": str(err)}})
            self.wfile.write(f"data: {body}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return
        if (req.get("stream_options") or {}).get("include_usage"):
            chunk = {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": MODEL_ID,
                "choices": [],
                "usage": srv.usage,
            }
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def log_message(self, fmt, *args):
        pass


def main():
    app = Server()
    httpd = ThreadingHTTPServer((HOST, PORT), Handler)
    httpd.app = app
    print(f"[serve] {MODEL_ID} at http://{HOST}:{PORT}/v1", flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
