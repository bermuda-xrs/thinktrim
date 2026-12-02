"""Baked Lite and Full Lite on Qwen3-0.6B on a laptop CPU (owner, 3 Dec 2026; DECISIONS D27). A 0.6B model and a small sample:
an indication only.

  python scripts/lite_cpu.py smoke       short measurements of both engines, estimated hours per stage, then STOP
  python scripts/lite_cpu.py data        the approved run's questions (MATH levels 1-3), fixed by seed
  python scripts/lite_cpu.py run         the approved run: Baked Lite (llama.cpp), then Full Lite (Hugging Face). Resumable.
  python scripts/lite_cpu.py report      chart and short report from whatever has finished
  python scripts/lite_watch.py           live progress and stall warning

Engines: llama.cpp (f16 GGUF) for Baked Lite and its baselines; Hugging Face with hooks for Full Lite and its baselines.
"""
from __future__ import annotations

import argparse
import contextlib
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


# ---------------- the approved run (owner, 3 Dec 2026): reduced sizes, MATH levels 1-3, cap 4,096 ----------------
LLAMA, HF = WORK / "llama", WORK / "hf"
UNEDITED = ROOT / ".tools/demo-work/qwen3-0.6b-f16.gguf"
SLOT_CTX, HF_BATCH, RUN_SLOTS = 4096 + 768 + 512, 4, 2          # 2 slots: as fast as 4 here (47.6 tok/s) with 1.2 GB less memory


def run_config() -> dict:
    c = config()
    c["questions"] = {"direction": 24, "selection": 12, "test": 30}
    c.update(traces_per_direction_question=3, thinking_cap={"value": 4096}, answer_cap={"value": 768}, latency_questions=6,
             alphas={"value": [0.25, 0.5, 1.0]})
    c["full_lite"]["gammas"] = {"value": [0.05, 0.1]}
    c["full_lite"]["taus"] = {"value": [0.7, 0.9]}
    c["full_lite"]["settled"]["boundaries_per_trace"] = 4
    c["estimate"]["rate_usd_per_h"] = {"value": 0.0, "status": "laptop CPU: no money is spent"}
    return c


def cmd_data() -> None:
    from prep.datasets import fetch_rows
    cfg = run_config()
    level = lambda x: int(str(x)[-1])
    bench = []
    for off in range(0, 500, 100):
        bench += fetch_rows("HuggingFaceH4/MATH-500", "default", "test", off)
    all_texts = [r["problem"] for r in bench]
    bench = [{"id": f"m500-{r['unique_id']}", "domain": "math", "question": r["problem"], "gold": r["answer"]} for r in bench if level(r["level"]) <= 3]
    train = []
    for sub_ in ("algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra", "precalculus"):
        for i, r in enumerate(fetch_rows("EleutherAI/hendrycks_math", sub_, "train", 0, 100)):
            gold = checkers.extract_boxed(r["solution"])
            if gold and level(r["level"]) <= 3:
                train.append({"id": f"mt-{sub_}-{i}", "domain": "math", "question": r["problem"], "gold": gold})
    from prep import splits
    kept, _ = splits.overlap_filter({r["id"]: r["question"] for r in train}, all_texts)          # against ALL benchmark questions
    sets = L.pick_questions([r for r in train if r["id"] in set(kept)], bench, cfg["questions"], cfg["seed"])
    import hashlib
    digest = {}
    for k, rows in sets.items():
        text = "".join(json.dumps(r) + "\n" for r in rows)
        (LLAMA / "questions").mkdir(parents=True, exist_ok=True)
        (LLAMA / f"questions/{k}.jsonl").write_text(text, encoding="utf-8")
        digest[k] = {"ids": [r["id"] for r in rows], "sha256": hashlib.sha256(text.encode()).hexdigest()}
    fixed = ROOT / "configs/lite_cpu_question_ids.json"
    if fixed.exists() and json.loads(fixed.read_text()) != digest:
        sys.exit("STOP: the fetched questions differ from configs/lite_cpu_question_ids.json")
    L.write_json(fixed, digest)
    print({k: len(v) for k, v in sets.items()})


class LlamaEngine:
    """The generator interface of tune.baked_lite on a llama.cpp server; switching GGUF restarts the server."""

    def __init__(self, gguf=UNEDITED, slots: int = 2):
        self.gguf, self.slots, self.bs, self.server, self.loaded = gguf, slots, slots, None, None

    def close(self):
        if self.server:
            self.server.close()
        self.server, self.loaded = None, None

    def run(self, prompts, sampling, max_new, seed, on_answer, steer_factory=None):
        from tt.llama import LlamaBackend, Server
        assert steer_factory is None, "llama.cpp runs weight edits only"
        if self.loaded != str(self.gguf):
            self.close()
            self.server = Server(self.gguf, ctx=self.slots * SLOT_CTX, parallel=self.slots, threads=THREADS, port=8101)
            self.loaded = str(self.gguf)
        sp = {**sampling, "max_tokens": max_new, "seed": seed}
        be = LlamaBackend(self.server, min(self.bs, self.slots))
        if self.bs == 1:                                   # one at a time: seconds = this answer's own wall-clock
            for i, p in enumerate(prompts):
                t = time.perf_counter()
                g = be.generate([p], {**sp, "seed": seed + i})[0]
                on_answer(i, g.ids, g.finish, time.perf_counter() - t)
            return
        t0 = time.perf_counter()
        for i, g in be.generate_iter(prompts, sp):
            on_answer(i, g.ids, g.finish, time.perf_counter() - t0)


def gguf_for(alpha: float) -> Path:
    return TOOLS / f"alpha{alpha}/gguf/baked-f16.gguf"


@contextlib.contextmanager
def llama_applied(ctx, setting):
    """llama.cpp version of tune.baked_lite.applied: point the server at the pre-built edited GGUF."""
    if setting is None:
        yield None
        return
    old = ctx.gen.gguf
    ctx.gen.gguf = gguf_for(setting["alpha"])
    try:
        yield None
    finally:
        ctx.gen.gguf = old


def build_ggufs(ctx) -> None:
    """One edited model per strength: save (with diff, manifest, licence) and convert to f16. Skips finished ones."""
    import os
    import subprocess
    for alpha in ctx.cfg["alphas"]["value"]:
        out = TOOLS / f"alpha{alpha}"
        if gguf_for(alpha).exists() and (out / "model" / B.MANIFEST).exists():
            continue
        changed = L.changed_tensors(ctx, {"kind": "b1", "alpha": alpha})
        B.save_edit(MODEL_DIR, out / "model", changed, {"method": "B1 directional ablation (Baked Lite)", "layers": ctx.facts["edit_layers"], "alpha": alpha},
                    ctx.work / "gated.pt", base_id=ctx.facts["model_id"], revision=ctx.facts["revision"])
        (out / "gguf").mkdir(parents=True, exist_ok=True)
        cmd = baked_to_gguf.commands(out / "model", out / "gguf", outtype="f16")[0]
        r = subprocess.run(cmd, env={**os.environ, "PYTHONPATH": str(baked_to_gguf.default_src() / "gguf-py")}, capture_output=True, text=True, errors="replace")
        if r.returncode:
            sys.exit("conversion failed:\n" + r.stderr[-1500:])
        print(f"built edited GGUF for alpha {alpha}", flush=True)


def session(work: Path, method: str, t0: float) -> None:
    L.append(work / "sessions.jsonl", {"method": method, "start": t0, "seconds": time.time() - t0})


def say(stage: str) -> None:
    print(f"== {time.strftime('%H:%M:%S')} {stage}", flush=True)
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "stage.txt").write_text(stage, encoding="utf-8")


def run_baked(cfg, fx) -> None:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    engine = LlamaEngine(slots=RUN_SLOTS)
    ctx = L.Ctx(None, tok, fx, cfg, LLAMA, RUN_SLOTS)
    ctx.gen = engine
    t0 = time.time()
    try:
        say("shared: direction answers (llama.cpp)")
        rows = L.stage_traces(ctx)
        engine.close()                                      # free the server's memory before loading the model in Hugging Face
        say("shared: labels, direction, edited GGUF files (Hugging Face)")
        model, _ = load_hf(torch.float32)
        hf = L.Ctx(model, tok, fx, cfg, LLAMA, 1)
        L.stage_direction(hf, rows)
        build_ggufs(hf)
        del hf, model
        gc.collect()
        L.applied = llama_applied
        say("baked: selection (llama.cpp)")
        chosen = L.stage_select(ctx, L.candidates(cfg, False, False))
        say("baked: test and token cap (llama.cpp)")
        L.stage_test(ctx, chosen)
        say("baked: one-at-a-time timing (llama.cpp)")
        L.stage_latency(ctx, chosen)
    finally:
        engine.close()
        session(LLAMA, "baked-lite", t0)
    L.stage_report(ctx, chosen)


def run_full(cfg, fx) -> None:
    (HF / "questions").mkdir(parents=True, exist_ok=True)
    for f in ("questions/direction.jsonl", "questions/selection.jsonl", "questions/test.jsonl", "direction_traces.jsonl", "gated.pt"):
        if not (HF / f).exists():
            shutil.copyfile(LLAMA / f, HF / f)              # shared work only; no unedited or cap results cross engines
    say("full: Hugging Face (forced-stop answers, probe, selection, test, timing)")
    model, tok = load_hf(torch.float32)
    F.pipeline(L.Ctx(model, tok, fx, cfg, HF, HF_BATCH))


def cmd_run() -> None:
    cfg = run_config()
    fx = facts(cfg)
    if not (LLAMA / "questions/test.jsonl").exists():
        cmd_data()
    if not (LLAMA / "baked_done").exists():
        run_baked(cfg, fx)
        (LLAMA / "baked_done").write_text("ok")
        cmd_report()
    run_full(cfg, fx)
    say("finished")
    cmd_report()


def cmd_report() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from eval import stats
    panels = [("Baked Lite, llama.cpp f16", LLAMA, "report.md"), ("Full Lite, Hugging Face float32", HF, "full_report.md")]
    ready = [(t, w, r) for t, w, r in panels if (w / r).exists()]
    if not ready:
        print("nothing finished yet")
        return
    text = ["# Lite methods on Qwen3-0.6B, laptop CPU (D27)", "",
            "A 0.6B model, a small sample (30 test questions, 1 sample each, MATH levels 1-3, thinking cap 4,096): **an indication only**. It says nothing about Qwen3.8-27B or the 8B. Each engine is compared only with its own unedited model and token cap.", ""]
    fig, axes = plt.subplots(1, len(ready), figsize=(6 * len(ready), 4.5), dpi=130, squeeze=False)
    for ax, (title, work, rep) in zip(axes[0], ready):
        rows, qids = L.read(work / "test.jsonl"), [q["id"] for q in L.read(work / "questions/test.jsonl")]
        for m in dict.fromkeys(r["method"] for r in rows):
            a, lo, hi = stats.ci(L.column(rows, m, "correct", qids))
            x = float(L.column(rows, m, "think_tokens", qids).mean())
            ax.errorbar(x, a, yerr=[[a - lo], [hi - a]], fmt="s" if m.startswith("cap~") else "o", capsize=3)
            ax.annotate(m, (x, a), textcoords="offset points", xytext=(5, 5), fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("mean thinking tokens")
        ax.set_ylabel("accuracy %, 95% interval")
        ax.grid(alpha=0.3)
        text += [(work / rep).read_text(encoding="utf-8").replace("# ", "## ", 1), ""]
    fig.suptitle("Qwen3-0.6B, laptop CPU: indication only", fontsize=10)
    fig.tight_layout()
    out = ROOT / "reports"
    fig.savefig(out / "lite_cpu_chart.png")
    text.insert(3, "![chart](lite_cpu_chart.png)\n")
    (out / "lite_cpu_report.md").write_text("\n".join(text), encoding="utf-8")
    print("report written: reports/lite_cpu_report.md")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["smoke", "data", "run", "report"])
    {"smoke": cmd_smoke, "data": cmd_data, "run": cmd_run, "report": cmd_report}[ap.parse_args().cmd]()
