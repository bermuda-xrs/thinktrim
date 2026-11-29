"""llama.cpp server (official release, CPU) as a generation backend: fast enough on a laptop to run a small real model, and it applies
control vectors natively, so it runs the Lite tier exactly as a user would. Used by the small-model demo (scripts/demo_small.py)."""
from __future__ import annotations

import json
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tt.backends import Gen, sampling_kwargs
from tt.common import ROOT

SERVER_EXE = ROOT / ".tools/llama-bin/llama-server.exe"


class Server:
    def __init__(self, gguf, extra: list[str] | None = None, port: int = 8095, cwd=None, ctx: int = 256, parallel: int = 1, threads: int = 12):
        """ctx is the TOTAL context, shared by `parallel` slots (each slot gets ctx // parallel tokens)."""
        self.port = port
        # The log goes to a FILE. A pipe that nobody reads fills up (about 64 KB) and then BLOCKS the server: that stalled the first demo run.
        self.log_path = ROOT / ".tools/logs" / f"llama-server-{port}.log"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(self.log_path, "w", encoding="utf-8")
        self.p = subprocess.Popen([str(SERVER_EXE), "-m", str(gguf), "-c", str(ctx), "-np", str(parallel), "--port", str(port),
                                   "--threads", str(threads), "--no-warmup", *(extra or [])],
                                  stdout=self._log, stderr=subprocess.STDOUT, text=True, cwd=cwd)
        t0 = time.time()
        while time.time() - t0 < 300:
            try:
                if json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)).get("status") == "ok":
                    return
            except Exception:
                if self.p.poll() is not None:
                    raise RuntimeError("llama-server exited:\n" + (self.p.stdout.read() or "")[-2000:])
                time.sleep(1)
        raise RuntimeError("llama-server did not become ready")

    def post(self, path: str, body: dict, timeout: float = 3600) -> dict:
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", method="POST", headers={"Content-Type": "application/json"}, data=json.dumps(body).encode())
        return json.load(urllib.request.urlopen(req, timeout=timeout))

    def close(self):
        self.p.terminate()
        try:
            self.p.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.p.kill()
        self._log.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class LlamaBackend:
    """generate(prompts, sp): one /completion request per prompt, `parallel` at a time (match the server's -np). Prompts are token ids."""

    def __init__(self, server: Server, parallel: int = 6):
        self.server, self.parallel = server, parallel

    def generate(self, prompts, sp, steerer=None):
        assert steerer is None, "steering is applied by the server's control vector, not by a hook"
        out = [None] * len(prompts)
        for i, g in self.generate_iter(prompts, sp):
            out[i] = g
        return out

    def generate_iter(self, prompts, sp):
        """Yield (index, Gen) as each answer FINISHES, so callers can save and show progress per answer and no slot waits for a straggler batch."""
        kws = sampling_kwargs(sp, len(prompts))

        def one(i):
            kw = kws[i]
            r = self.server.post("/completion", {"prompt": prompts[i], "n_predict": kw["max_tokens"], "temperature": kw["temperature"],
                                                 "top_p": kw["top_p"], "top_k": kw["top_k"], "min_p": kw["min_p"], "seed": kw.get("seed", -1),
                                                 "cache_prompt": False, "return_tokens": True})
            return Gen(list(r["tokens"]), "length" if r.get("stop_type") == "limit" else "stop")
        with ThreadPoolExecutor(self.parallel) as ex:
            futs = {ex.submit(one, i): i for i in range(len(prompts))}
            for f in as_completed(futs):
                yield futs[f], f.result()
