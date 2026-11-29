"""S4.6/S4.7 on CPU with a TINY random model: does llama.cpp, loaded with our control-vector GGUF, give the same next-token
log-probabilities as the Python hook? Also checks that a wrong layer mapping is detected (negative control).
Needs the llama.cpp CPU release and its source at the same tag under .tools/ (see the downloads recorded in DECISIONS.md).
  python scripts/llama_parity.py [--workdir DIR]
Numbers printed here are about the tiny random model only; nothing is said about Qwen3.8-27B."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from export.cvec_gguf import LAYER_OFFSET, llama_args, write_cvec  # noqa: E402
from steer.hooks import Steerer  # noqa: E402
from tt.common import ROOT  # noqa: E402
from tt.modelutil import hidden_size, tiny_model  # noqa: E402

TOOLS = ROOT / ".tools"
SERVER = TOOLS / "llama-bin/llama-server.exe"
SRC = next((TOOLS / "llama-src").glob("llama.cpp-*"), None)
PROMPT = [248045, 846, 198, 3710, 369, 264, 1273, 2663, 13, 248046, 198, 248045, 74455, 198, 248068, 198]   # arbitrary valid ids (chat-like)
VOCAB = 248320


def available() -> bool:
    return SERVER.exists() and SRC is not None and (SRC / "convert_hf_to_gguf.py").exists() and (ROOT / "configs/upstream/tokenizer.json").exists()


def build_and_convert(work: Path, n_layers: int = 8) -> tuple[object, Path]:
    """Tiny random model with the real vocabulary size and tokenizer, saved as a Hugging Face model and converted to f32 GGUF."""
    model = tiny_model(n_layers=n_layers, hidden=64, vocab=VOCAB, seed=1)
    with torch.no_grad():
        model.lm_head.weight.mul_(30.0)                      # widen logit gaps so numeric noise cannot reorder the top tokens
    hf = work / "hf"
    if hf.exists():
        shutil.rmtree(hf)
    model.save_pretrained(hf)
    for f in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"):
        shutil.copy(ROOT / "configs/upstream" / f, hf / f)
    gguf = work / "tiny-f32.gguf"
    env = {**os.environ, "PYTHONPATH": str(SRC / "gguf-py")}
    r = subprocess.run([sys.executable, str(SRC / "convert_hf_to_gguf.py"), str(hf), "--outfile", str(gguf), "--outtype", "f32", "--no-mtp"],
                       env=env, capture_output=True, text=True, timeout=900)
    if r.returncode:
        raise RuntimeError("conversion failed:\n" + r.stderr[-2000:])
    return model, gguf


class Server:
    def __init__(self, gguf: Path, extra: list[str], port: int, cwd: Path | None = None):
        self.port = port
        self.p = subprocess.Popen([str(SERVER), "-m", str(gguf), "-c", "256", "--port", str(port), "--threads", "4", "--no-warmup", *extra],
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=cwd)
        t0 = time.time()
        while time.time() - t0 < 180:
            try:
                if json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)).get("status") == "ok":
                    return
            except Exception:
                if self.p.poll() is not None:
                    raise RuntimeError("llama-server exited:\n" + (self.p.stdout.read() or "")[-2000:])
                time.sleep(1)
        raise RuntimeError("llama-server did not become ready")

    def top_logprobs(self, prompt: list[int], k: int = 10) -> dict:
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/completion", method="POST", headers={"Content-Type": "application/json"},
                                     data=json.dumps({"prompt": prompt, "n_predict": 1, "temperature": 0, "n_probs": k, "cache_prompt": False}).encode())
        d = json.load(urllib.request.urlopen(req, timeout=300))
        top = d["completion_probabilities"][0].get("top_logprobs") or d["completion_probabilities"][0].get("top_probs")
        key = "logprob" if "logprob" in top[0] else "prob"
        return {t["id"]: (t[key] if key == "logprob" else float(np.log(t[key]))) for t in top}

    def close(self):
        self.p.terminate()
        try:
            self.p.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.p.kill()


def hf_logprobs(model, prompt: list[int], steer: dict | None = None, k: int = 10) -> dict:
    cm = Steerer(model, steer, gamma=1.0, mode="all", apply_to_prompt=True) if steer else None
    with torch.no_grad():
        if cm:
            cm.__enter__()
        try:
            lp = model(input_ids=torch.tensor([prompt])).logits[0, -1].float().log_softmax(-1)
        finally:
            if cm:
                cm.__exit__()
    v, i = lp.topk(k)
    return {int(a): float(b) for a, b in zip(i, v)}


def max_diff(a: dict, b: dict) -> float:
    common = set(a) & set(b)
    return max(abs(a[t] - b[t]) for t in common) if len(common) >= 5 else float("inf")


def run(workdir: Path, n_layers: int = 8, port: int = 8093) -> dict:
    workdir.mkdir(parents=True, exist_ok=True)
    model, gguf = build_and_convert(workdir, n_layers)
    D, rng = hidden_size(model), np.random.default_rng(0)
    la, lb, scale = 3, 6, 4.0                                # our 1-based layers 3..6, scale 4
    v = {l: rng.normal(size=D).astype(np.float32) for l in range(la, lb + 1)}
    cvec = workdir / "cv.gguf"
    write_cvec(cvec, v)
    out = {}
    s = Server(gguf, [], port)
    try:
        out["plain_diff"] = max_diff(s.top_logprobs(PROMPT), hf_logprobs(model, PROMPT))
    finally:
        s.close()
    s = Server(gguf, llama_args(cvec.name, scale, la, lb), port, cwd=workdir)       # relative name: llama.cpp splits FILE:SCALE at the first colon, which breaks C:\ paths
    try:
        ll = s.top_logprobs(PROMPT)
    finally:
        s.close()
    steer = lambda shift: {l + shift: torch.tensor(v[l]) * scale for l in v}
    out["steered_diff"] = max_diff(ll, hf_logprobs(model, PROMPT, steer(0)))
    out["steered_vs_plain_effect"] = max_diff(hf_logprobs(model, PROMPT, steer(0)), hf_logprobs(model, PROMPT))
    out["off_by_one_diff"] = max_diff(ll, hf_logprobs(model, PROMPT, steer(1)))           # negative controls: shifted layers must NOT match
    out["off_by_minus_one_diff"] = max_diff(ll, hf_logprobs(model, PROMPT, steer(-1)))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", default=str(TOOLS / "parity-work"))
    a = ap.parse_args()
    if not available():
        sys.exit("llama.cpp tools not found under .tools/ (see scripts/llama_parity.py header)")
    print(json.dumps(run(Path(a.workdir)), indent=1))
