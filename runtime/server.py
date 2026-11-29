"""OpenAI-compatible chat server (S11.2), standard library only, one request at a time (the model is single-stream).
POST /v1/chat/completions with {messages, max_tokens, temperature, stream}. Thinking text is returned as
`reasoning_content`, the answer as `content`. CPU-tested on a tiny random model only; NOT run on the real model."""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LOCK = threading.Lock()


def make_server(tok, runtime, host: str = "127.0.0.1", port: int = 8000, model_name: str = "thinktrim") -> ThreadingHTTPServer:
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

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                return self._json(404, {"error": "not found"})
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                text = tok.apply_chat_template(req["messages"], tokenize=False, add_generation_prompt=True)
            except Exception as e:
                return self._json(400, {"error": str(e)})
            prompt = tok(text, add_special_tokens=False)["input_ids"]
            max_t, temp, stream = int(req.get("max_tokens", 1024)), float(req.get("temperature", 0.0)), bool(req.get("stream"))
            cid, created = f"chatcmpl-{int(time.time() * 1000)}", int(time.time())
            state = {"phase": "reasoning_content", "ids": [], "sent": ""}

            def delta_for(token: int):
                if token == think_end:
                    state["phase"], state["ids"], state["sent"] = "content", [], ""
                    return None
                state["ids"].append(token)
                full = tok.decode(state["ids"])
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
                    runtime.generate(prompt, max_t, temp, on_token=on_token)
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
                    out = runtime.generate(prompt, max_t, temp, on_token=on_token)
                    self._json(200, {"id": cid, "object": "chat.completion", "created": created, "model": model_name,
                                     "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", **parts}}],
                                     "thinktrim": {"early_exit": out["early_exit"], "gamma": out["gamma"], "p_hard": out["p_hard"]}})

    return ThreadingHTTPServer((host, port), Handler)
