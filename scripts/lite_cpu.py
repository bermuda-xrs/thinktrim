"""Baked Lite and Full Lite on Qwen3-0.6B on a laptop CPU (owner, 3 Dec 2026; DECISIONS D27). A 0.6B model and a small sample:
an indication only.

  python scripts/lite_cpu.py smoke       short measurements of both engines, estimated hours per stage, then STOP

Engines: llama.cpp (f16 GGUF) for Baked Lite and its baselines; Hugging Face with hooks for Full Lite and its baselines.
"""
from __future__ import annotations

import argparse
import gc
import json
import shutil
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval import checkers  # noqa: E402
from eval import prompts as P  # noqa: E402
from export import baked as B  # noqa: E402
from export import baked_to_gguf  # noqa: E402
from tt.common import ROOT  # noqa: E402
from tune import baked_lite as L  # noqa: E402
from tune import full_lite as F  # noqa: E402

MODEL_DIR = ROOT / ".tools/qwen3-0.6b"
TOOLS, WORK = ROOT / ".tools/lite-cpu", ROOT / "data/lite_cpu"
THREADS, SLOTS, CAP, ANSWER = 12, 4, 4096, 768      # smoke values; the run's values wait for the owner's approval


def config() -> dict:
    c = F.config()
    c.update(base_model="Qwen/Qwen3-0.6B", revision="local copy in .tools/qwen3-0.6b", thinking_cap={"value": CAP}, answer_cap={"value": ANSWER})
    c["sampling"] = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0,
                     "status": "Qwen3-0.6B card, thinking mode, and its generation_config.json"}
    return c


def facts(cfg) -> dict:
    return L.model_facts(MODEL_DIR, cfg)


def questions(n_dir: int) -> list[dict]:
    p = ROOT / "data/baked_lite/questions/direction.jsonl"
    if not p.exists():
        sys.exit("run `python -m tune.baked_lite data` first")
    return L.read(p)[:n_dir]


class PeakRSS:
    """Peak resident memory (GB) of a process while the block runs."""

    def __init__(self, pid=None):
        import psutil
        self.p, self.peak, self.stop = psutil.Process(pid), 0.0, False

    def __enter__(self):
        def poll():
            while not self.stop:
                self.peak = max(self.peak, self.p.memory_info().rss / 1e9)
                time.sleep(0.2)
        self.t = threading.Thread(target=poll, daemon=True)
        self.t.start()
        return self

    def __exit__(self, *e):
        self.stop = True
        self.t.join()


def load_hf(dtype):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(THREADS)
    return AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=dtype).eval(), AutoTokenizer.from_pretrained(MODEL_DIR)


def dummy_direction(hidden: int, n: int) -> dict:
    g = torch.Generator().manual_seed(0)
    return {"s_hat": torch.nn.functional.normalize(torch.randn(n, hidden, generator=g), dim=-1), "m": torch.full((n,), 20.0)}


def speed_hf(ctx, items, batch: int, max_new: int, rt=None) -> float:
    ps = [ctx.prompt(i) for i in items[:batch]]
    s, n = ctx.sampling, []
    t = time.perf_counter()
    if rt is None:
        ctx.gen.bs = batch
        ctx.gen.run(ps, s, max_new, 0, lambda i, ids, f, sec: n.append(len(ids)))
    else:
        n = [len(o["ids"]) for o in rt.generate_batch(ps, max_new, s["temperature"], s["top_p"], s["top_k"], 0)]
    return sum(n) / (time.perf_counter() - t)


def build_edited(ctx, out: Path) -> dict:
    """B1 edit with a random direction (speed and plumbing only), saved and converted to f16 GGUF; returns timings."""
    torch.save(dummy_direction(ctx.facts["hidden_size"], ctx.facts["num_layers"]), ctx.work / "smoke_direction.pt")
    d = torch.load(ctx.work / "smoke_direction.pt", weights_only=True)
    t = time.perf_counter()
    changed = B.b1_edit(L._CpuState(ctx.model), d["s_hat"], ctx.facts["edit_layers"], 0.5)
    if out.exists():
        shutil.rmtree(out)
    B.save_edit(MODEL_DIR, out, changed, {"method": "B1 smoke, random direction", "layers": ctx.facts["edit_layers"], "alpha": 0.5},
                ctx.work / "smoke_direction.pt", base_id=ctx.facts["model_id"], revision=ctx.facts["revision"])
    save_s = time.perf_counter() - t
    t = time.perf_counter()
    conv = baked_to_gguf.commands(out, TOOLS / "gguf", outtype="f16")[0]
    import os
    import subprocess
    (TOOLS / "gguf").mkdir(parents=True, exist_ok=True)
    r = subprocess.run(conv, env={**os.environ, "PYTHONPATH": str(baked_to_gguf.default_src() / "gguf-py")}, capture_output=True, text=True, errors="replace")
    if r.returncode:
        sys.exit("conversion failed:\n" + r.stderr[-1500:])
    return {"edit_and_save_s": save_s, "convert_s": time.perf_counter() - t, "gguf": str(TOOLS / "gguf/baked-f16.gguf")}


def speed_llama(ctx, gguf: str) -> dict:
    from tt.llama import LlamaBackend, Server
    slot = CAP + ANSWER + 256
    t = time.perf_counter()
    with Server(gguf, ctx=SLOTS * slot, parallel=SLOTS, threads=THREADS, port=8100) as s, PeakRSS(s.p.pid) as mem:
        load_s = time.perf_counter() - t
        be = LlamaBackend(s, SLOTS)
        sp = {**ctx.sampling, "seed": 0}
        items = questions(8)
        t = time.perf_counter()
        one = be.generate([ctx.prompt(items[0])], {**sp, "max_tokens": 200})
        single = len(one[0].ids) / (time.perf_counter() - t)
        t = time.perf_counter()
        gens = be.generate([ctx.prompt(i) for i in items], {**sp, "max_tokens": CAP + ANSWER})
        batched = sum(len(g.ids) for g in gens) / (time.perf_counter() - t)
        rows = []
        for it, g in zip(items, gens):
            think, ans, closed = P.split_response(ctx.tok, g.ids)
            text = P.decode_answer(ctx.tok, ans)
            rows.append({"qid": it["id"], "think_tokens": len(think), "total_tokens": len(g.ids), "closed": closed,
                         "correct": bool(closed and checkers.check("math", text, it)), "gold": it["gold"], "boxed": checkers.extract_boxed(text)})
        time.sleep(0.5)
    return {"load_s": load_s, "single_tok_per_s": single, "batched_tok_per_s": batched, "slots": SLOTS, "peak_rss_gb": mem.peak, "full_answers": rows}


def cmd_smoke() -> None:
    cfg = config()
    fx = facts(cfg)
    WORK.mkdir(parents=True, exist_ok=True)
    res: dict = {"facts": {k: fx[k] for k in ("model_id", "num_layers", "hidden_size", "edit_layers", "think_start_id", "think_end_id", "eos_ids", "prefill_ids", "kv_bytes_per_token")}}
    items = questions(8)

    print("[1/4] edit weights, save, convert to GGUF f16", flush=True)
    model, tok = load_hf(torch.float32)
    ctx = L.Ctx(model, tok, fx, cfg, WORK, 1)
    res["baked_build"] = build_edited(ctx, TOOLS / "edited")
    del ctx, model
    gc.collect()

    print("[2/4] llama.cpp: speed, memory, 8 full answers from the EDITED (random-direction) model", flush=True)
    shim = type("PromptsOnly", (), {})()
    shim.tok, shim.sampling = tok, cfg["sampling"]
    shim.prompt = lambda it: P.prompt_ids(tok, it["question"], it["domain"]) + fx["prefill_ids"]
    res["llama"] = speed_llama(shim, str(ROOT / ".tools/demo-work/qwen3-0.6b-f16.gguf"))            # unedited: real lengths and accuracy
    res["llama_edited"] = speed_llama(shim, res["baked_build"]["gguf"])

    print("[3/4] Hugging Face: speed and memory, float32 and bfloat16", flush=True)
    res["hf"] = {}
    for name, dtype in (("float32", torch.float32), ("bfloat16", torch.bfloat16)):
        model, tok = load_hf(dtype)
        ctx = L.Ctx(model, tok, fx, cfg, WORK, 1)
        with PeakRSS() as mem:
            d = dummy_direction(fx["hidden_size"], fx["num_layers"])
            probe = (np.zeros(fx["hidden_size"], np.float32), -50.0, fx["edit_layers"][-1])
            rt = F.runtime(ctx, 0.05, 0.5, probe=probe, direction=d)
            out = {f"plain_batch{b}": speed_hf(ctx, items, b, 48) for b in (1, 4, 8)}
            out.update({f"steered_batch{b}": speed_hf(ctx, items, b, 48, rt) for b in (1, 4, 8)})
            from steer.capture import hidden_at
            ids = torch.randint(100, 10000, (1, 1500))
            t = time.perf_counter()
            hidden_at(model, ids, [fx["edit_layers"][-1]], [1499])
            out["forward_tok_per_s"] = 1500 / (time.perf_counter() - t)
        out["peak_rss_gb"] = mem.peak
        res["hf"][name] = out
        print(name, {k: round(v, 1) for k, v in out.items()}, flush=True)
        if name == "float32":
            print("[4/4] greedy: batched vs one-prompt runtime", flush=True)
            res["greedy_match"] = F.greedy_match(ctx, [ctx.prompt(i) for i in items[:3]], 48)
        del ctx, model, rt
        gc.collect()
    L.write_json(WORK / "smoke.json", res)
    print(json.dumps({k: v for k, v in res.items() if k != "facts"}, indent=1))
    show_estimates(res, cfg)
    print("STOP: waiting for the owner's approval of question counts, samples and thinking cap.")


# ---------------- estimates ----------------
SIZES = {"planned": {"direction": 50, "traces": 4, "selection": 20, "test": 50, "boundaries": 10, "alphas": 4, "full_settings": 6, "latency": 10},
         "reduced": {"direction": 24, "traces": 3, "selection": 12, "test": 30, "boundaries": 4, "alphas": 3, "full_settings": 4, "latency": 6}}


def estimate(res: dict, n: dict) -> dict:
    rows = res["llama"]["full_answers"]
    think, total = float(np.mean([r["think_tokens"] for r in rows])), float(np.mean([r["total_tokens"] for r in rows]))
    ans = total - think
    lb, ls = res["llama"]["batched_tok_per_s"], res["llama"]["single_tok_per_s"]
    hf = max(res["hf"].values(), key=lambda o: o["steered_batch4"])
    plain = max(hf[f"plain_batch{b}"] for b in (1, 4, 8))
    steered = max(hf[f"steered_batch{b}"] for b in (1, 4, 8))
    fwd = hf["forward_tok_per_s"]
    build = (res["baked_build"]["edit_and_save_s"] + res["baked_build"]["convert_s"] + res["llama"]["load_s"]) / 3600
    h = lambda tok, rate: tok / rate / 3600
    traces = n["direction"] * n["traces"]
    out = {
        "shared: direction answers (llama.cpp)": h(traces * total, lb),
        "shared: labels and direction (HF forward)": h(traces * total, fwd),
        "baked: selection (llama.cpp)": n["alphas"] * build + h(n["selection"] * (1 + n["alphas"]) * total, lb),
        "baked: test and cap (llama.cpp)": h(n["test"] * (total + 0.8 * total + ans), lb),
        "baked: one-at-a-time timing (llama.cpp)": h(n["latency"] * (total + 0.8 * total + ans), ls),
        "full: forced-stop answers (HF)": h(traces * 0.8 * n["boundaries"] * 120, plain) + h(traces * 0.8 * n["boundaries"] * think / 2, fwd),
        "full: selection (HF)": h(n["selection"] * total, plain) + h(n["selection"] * n["full_settings"] * total, steered),
        "full: test, gated-only and cap (HF)": h(n["test"] * (total + ans), plain) + h(n["test"] * 1.8 * total, steered),
        "full: one-at-a-time timing (HF)": h(n["latency"] * (total + ans), hf["plain_batch1"]) + h(n["latency"] * 1.8 * total, hf["steered_batch1"]),
    }
    out["TOTAL"] = sum(out.values())
    return out


def show_estimates(res: dict, cfg: dict) -> None:
    rows = res["llama"]["full_answers"]
    print(f"\nmeasured on 8 direction questions (unedited, llama.cpp): mean thinking {np.mean([r['think_tokens'] for r in rows]):.0f} tokens, "
          f"max {max(r['think_tokens'] for r in rows)}, correct {sum(r['correct'] for r in rows)}/8, closed {sum(r['closed'] for r in rows)}/8")
    a, b = estimate(res, SIZES["planned"]), estimate(res, SIZES["reduced"])
    print(f"\n{'stage':46s} planned h   reduced h")
    for k in a:
        print(f"{k:46s} {a[k]:8.1f}   {b[k]:8.1f}")
    print("planned:", SIZES["planned"], "\nreduced:", SIZES["reduced"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["smoke"])
    ap.parse_args()
    cmd_smoke()
