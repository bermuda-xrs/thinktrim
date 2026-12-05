"""OpenAI-compatible chat server (S11.2), standard library only, one request at a time (the model is single-stream).
POST /v1/chat/completions with {messages, max_tokens, temperature, stream}. Thinking text is returned as
`reasoning_content`, the answer as `content`. CPU-tested on a tiny random model only; NOT run on the real model."""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LOCK = threading.Lock()


def make_server(tok, runtime, host: str = "127.0.0.1", port: int = 8000, model_name: str = "thinktrim",
                api_key: str | None = None, max_tokens_cap: int | None = None, max_body: int = 1_000_000,
                prefill_ids: list | None = None) -> ThreadingHTTPServer:
    """Defaults are loopback-only. A browser page on another site cannot call it (foreign Origin is refused, JSON
    content type required). Set api_key to require `Authorization: Bearer <key>`. max_tokens is clamped to
    max_tokens_cap (default: the owner's thinking cap + answer cap from configs/generation.json); the request body is capped."""
    from tt.common import load, val
    gen = load("generation.json")
    cap = max_tokens_cap or val(gen, "thinking_max_tokens") + val(gen, "answer_max_tokens")
    think_end = runtime.ids["think_end"]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):          # no request logging: prompts stay out of logs (R9)
            pass

        def _json(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path != "/health":
                return self._json(404, {"error": "not found"})
            self._json(200, {"status": "ok", "model": model_name})

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                return self._json(404, {"error": "not found"})
            try:
                n = int(self.headers.get("Content-Length", 0))
            except ValueError:
                return self._json(400, {"error": "bad Content-Length"})
            raw, left = b"", min(max(n, 0), 10 * max_body)         # always consume (a bounded amount of) the body so the client gets our reply
            while left > 0:
                part = self.rfile.read(min(left, 65536))
                if not part:
                    break
                raw, left = (raw + part if len(raw) <= max_body else raw), left - len(part)
            if self.headers.get("Origin"):
                return self._json(403, {"error": "cross-origin requests are not allowed"})
            if api_key and self.headers.get("Authorization") != f"Bearer {api_key}":
                return self._json(401, {"error": "missing or wrong API key"})
            if not self.headers.get("Content-Type", "").lower().startswith("application/json"):
                return self._json(415, {"error": "Content-Type must be application/json"})
            if not 0 < n <= max_body:
                return self._json(413, {"error": f"body must be 1..{max_body} bytes"})
            try:
                req = json.loads(raw)
                msgs = req["messages"]
                if not isinstance(msgs, list) or not msgs:
                    raise ValueError("messages must be a non-empty list")
                max_t, temp = int(req.get("max_tokens", 1024)), float(req.get("temperature", 0.0))
                if max_t < 1 or not 0.0 <= temp <= 2.0:
                    raise ValueError("max_tokens must be >= 1 and temperature in [0, 2]")
                thinking = (req.get("chat_template_kwargs") or {}).get("enable_thinking", True) is not False
                text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **({} if thinking else {"enable_thinking": False}))
                rt = runtime.plain() if req.get("plain") else runtime
            except Exception as e:
                return self._json(400, {"error": str(e)})
            prompt = tok(text, add_special_tokens=False)["input_ids"] + (list(prefill_ids or []) if thinking else [])
            max_t, stream = min(max_t, cap), bool(req.get("stream"))
            cid, created = f"chatcmpl-{int(time.time() * 1000)}", int(time.time())
            state = {"phase": "reasoning_content" if rt._open(prompt) else "content", "ids": [], "sent": ""}

            def delta_for(token: int):
                if token == think_end:
                    state["phase"], state["ids"], state["sent"] = "content", [], ""
                    return None
                state["ids"].append(token)
                full = tok.decode(state["ids"], skip_special_tokens=True)
                if full.endswith("�"):                       # partial UTF-8 character: wait for the next token
                    return None
                piece, state["sent"] = full[len(state["sent"]):], full
                return {state["phase"]: piece} if piece else None

            def chunk(delta, finish=None):
                return {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

            with LOCK:
                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Connection", "close")
                    self.end_headers()

                    def on_token(t):
                        d = delta_for(t)
                        if d:
                            self.wfile.write(b"data: " + json.dumps(chunk(d)).encode() + b"\n\n")
                            self.wfile.flush()
                    rt.generate(prompt, max_t, temp, on_token=on_token)
                    self.wfile.write(b"data: " + json.dumps(chunk({}, "stop")).encode() + b"\n\ndata: [DONE]\n\n")
                    self.wfile.flush()
                    self.close_connection = True
                else:
                    parts = {"reasoning_content": "", "content": ""}

                    def on_token(t):
                        d = delta_for(t)
                        if d:
                            for k, v in d.items():
                                parts[k] += v
                    out = rt.generate(prompt, max_t, temp, on_token=on_token)
                    self._json(200, {"id": cid, "object": "chat.completion", "created": created, "model": model_name,
                                     "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", **parts}}],
                                     "thinktrim": {"early_exit": out["early_exit"], "gamma": out["gamma"], "p_hard": out["p_hard"]}})

    return ThreadingHTTPServer((host, port), Handler)
