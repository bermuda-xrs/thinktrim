"""Live view of the small-model demo while it runs: reads the result files the job appends to, so it adds almost no CPU load.
  python scripts/demo_watch.py                     # follows data/demo/fit_traces.jsonl (the trace-sampling stage)
  python scripts/demo_watch.py --file eval_rows.jsonl --total 48     # the evaluation stage, one block per configuration
Press Ctrl+C to stop watching (the job keeps running)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data/demo"


def rows(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")] if path.exists() else []


_last = {}


def server_state():
    """Is the llama.cpp server actually computing? A stall (no CPU use) is shown in red, not hidden behind 'no results yet'."""
    try:
        import psutil
    except ImportError:
        return ""
    ps = [p for p in psutil.process_iter(["name"]) if (p.info["name"] or "").lower().startswith("llama-server")]
    if not ps:
        return "server: not running"
    p = ps[0]
    t, c = time.time(), sum(p.cpu_times()[:2])
    prev = _last.get("v")
    _last["v"] = (t, c)
    if prev is None or t - prev[0] < 1:
        return "server: running"
    use = (c - prev[1]) / (t - prev[0]) / (psutil.cpu_count() or 1) * 100
    if use < 5:
        _last["idle"] = _last.get("idle", 0) + (t - prev[0])
        return f"server: STALLED? CPU use {use:.0f}% for {_last['idle']:.0f} s"
    _last["idle"] = 0
    return f"server: computing, CPU use {use:.0f}% of this machine"


def bar(done, total, width=40):
    k = int(width * done / max(total, 1))
    return "[" + "#" * k + "." * (width - k) + f"] {done}/{total}"


def render(path, total, tok, t0):
    rs = rows(path)
    log = DATA / "log_traces.txt"
    speed = ""
    if log.exists():
        lines = [l for l in open(log, encoding="utf-8").read().splitlines() if "tok/s" in l]
        speed = lines[-1] if lines else ""
    out = [f"ThinkTrim small-model demo (Qwen3-0.6B, laptop CPU)   {time.strftime('%H:%M:%S')}   watching {path.name}", server_state(), ""]
    by = {}
    for r in rs:
        by.setdefault(r.get("config", "?"), []).append(r)
    if not by:
        out.append("No finished answers yet: each answer is thousands of tokens, so the first usually takes 3 to 6 minutes. Check the server line above: it must say 'computing'.")
    for cfg, g in by.items():
        t = np.array([r["think_tokens"] for r in g])
        out += [f"{cfg:14s} {bar(len(g), total)}",
                f"   correct {100 * np.mean([r['correct'] for r in g]):.0f}%   mean thinking tokens {t.mean():.0f}   longest {t.max()}   cut off at the limit {100 * np.mean([r['finish'] == 'length' for r in g]):.0f}%"]
    if speed:
        out += ["", "server speed: " + speed]
    if rs and "think_ids" in rs[-1] and tok is not None:
        last = rs[-1]
        out += ["", f"latest finished answer ({last['think_tokens']} thinking tokens), start of its thinking:", "  " + tok.decode(last["think_ids"][:70]).replace("\n", " ")[:300]]
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="fit_traces.jsonl")
    ap.add_argument("--total", type=int, default=168)
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(Path(__file__).resolve().parents[1] / ".tools/qwen3-0.6b")
    t0 = time.time()
    while True:
        text = render(DATA / a.file, a.total, tok, t0)
        if a.once:
            print(text)
            sys.exit(0)
        print("\x1b[2J\x1b[H" + text, flush=True)          # ANSI clear screen + home (Windows Terminal and PowerShell 5+)
        time.sleep(5)
