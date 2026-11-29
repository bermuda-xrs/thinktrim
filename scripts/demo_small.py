"""Small real-model demo: does steering shorten a real reasoning model's thinking without hurting accuracy?
Model: Qwen/Qwen3-0.6B (NOT Qwen3.8-27B, different architecture, Apache-2.0), run on a laptop CPU through llama.cpp's server.
This is a deviation from the plan's D1/D2 approved by the owner on 29 Nov 2026 so there is something real to show. It says
nothing about Qwen3.8-27B. Everything below is small-sample; read the confidence intervals.

Stages (each can be re-run; outputs go to data/demo/):
  data       fetch questions from the public datasets server (fit = MATH train, eval = MATH-500, levels 1-3, kept disjoint)
  traces     sample full-thinking traces for the fit questions, verify them
  direction  constant direction v (shortest vs longest correct trace) and gated direction S, from the fit traces (HF, CPU)
  sweep      look at a few strengths on FIT questions only (coherence check, plan S4.4)
  eval       run the pre-registered configurations on the eval questions
  report     tables, chart, page
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval import checkers, stats  # noqa: E402
from eval import prompts as P  # noqa: E402
from export.cvec_gguf import llama_args, write_cvec  # noqa: E402
from prep import segment, splits  # noqa: E402
from tt.common import ROOT  # noqa: E402

TOOLS, DATA = ROOT / ".tools", ROOT / "data/demo"
MODEL_DIR, WORK = TOOLS / "qwen3-0.6b", TOOLS / "demo-work"
GGUF = WORK / "qwen3-0.6b-f16.gguf"
SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0}     # Qwen3 model card, thinking mode
MAX_TOKENS = 4500                      # thinking + answer; no </think> by then = truncated = wrong (for every method alike)
PARALLEL, SLOT = 6, 6400               # llama.cpp slots and tokens per slot
NLAYERS = 28
LAYERS = (11, 22)                      # our 1-based layer range for steering: about 40% to 80% of depth (plan S4.4)


def jl_read(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")] if Path(p).exists() else []


def jl_append(p, rows):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL_DIR)


def server(extra=None, cwd=None):
    from tt.llama import Server
    return Server(GGUF, extra, ctx=PARALLEL * SLOT, parallel=PARALLEL, cwd=cwd)


def sp(max_tokens=MAX_TOKENS, seed=0):
    return {**SAMPLING, "max_tokens": max_tokens, "seed": seed}


# ---------------- data ----------------
def fetch_rows(dataset: str, config: str, split: str, offset: int = 0, length: int = 100) -> list[dict]:
    q = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split, "offset": offset, "length": length})
    d = json.load(urllib.request.urlopen(f"https://datasets-server.huggingface.co/rows?{q}", timeout=60))
    return [r["row"] for r in d["rows"]]


def level_of(x) -> int:
    return int(str(x)[-1])


def cmd_data(n_eval=48, per_config=6):
    ev_pool = []
    for off in range(0, 500, 100):
        ev_pool += fetch_rows("HuggingFaceH4/MATH-500", "default", "test", off)
    easy = [r for r in ev_pool if level_of(r["level"]) <= 3]
    ev = random.Random(0).sample(easy, n_eval)
    jl_write(DATA / "eval.jsonl", [{"id": f"m500-{r['unique_id']}", "domain": "math", "question": r["problem"], "gold": r["answer"], "level": level_of(r["level"])} for r in ev])
    bench_texts = [r["problem"] for r in ev_pool]
    fit, subjects = [], ["algebra", "prealgebra", "number_theory", "counting_and_probability", "geometry", "intermediate_algebra", "precalculus"]
    for s in subjects:
        rows = [r for r in fetch_rows("EleutherAI/hendrycks_math", s, "train", 0, 100) if level_of(r["level"]) <= 3 and checkers.extract_boxed(r["solution"])]
        random.Random(1).shuffle(rows)
        cand = {f"mt-{s}-{i}": r for i, r in enumerate(rows)}
        kept, _ = splits.overlap_filter({k: v["problem"] for k, v in cand.items()}, bench_texts)          # S3.2: nothing from the benchmark
        fit += [{"id": k, "domain": "math", "question": cand[k]["problem"], "gold": checkers.extract_boxed(cand[k]["solution"]), "level": level_of(cand[k]["level"])} for k in kept[:per_config]]
    jl_write(DATA / "fit.jsonl", fit)
    print(f"eval questions {len(ev)}, fit questions {len(fit)}")


def jl_write(p, rows):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    open(p, "w", encoding="utf-8").write("".join(json.dumps(r) + "\n" for r in rows))


# ---------------- generation helper ----------------
def run_prompts(srv_extra, items, n_per, seed, label, out_path, cwd=None, chunk=12, resume=True):
    """Generate n_per samples for each item with a server started with srv_extra; append result rows to out_path."""
    from tt.llama import LlamaBackend
    tok = tokenizer()
    done = {(r["qid"], r["sample"], r.get("config")) for r in jl_read(out_path)} if resume else set()
    todo = [(it, j) for it in items for j in range(n_per) if (it["id"], j, label) not in done]
    if not todo:
        return
    with server(srv_extra, cwd) as s:
        be, t0, ntok = LlamaBackend(s, PARALLEL), time.time(), 0
        for i in range(0, len(todo), chunk):
            part = todo[i:i + chunk]
            prompts = [P.prompt_ids(tok, it["question"], "math") for it, _ in part]
            gens = be.generate(prompts, sp(seed=seed + i))
            rows = []
            for (it, j), pr, g in zip(part, prompts, gens):
                think, ans, closed = P.split_response(tok, g.ids)
                ok = closed and checkers.check("math", P.decode_answer(tok, ans), it)
                rows.append({"config": label, "qid": it["id"], "sample": j, "correct": bool(ok), "closed": closed, "finish": g.finish,
                             "think_tokens": len(think), "answer_tokens": len(ans), "prompt_ids": pr, "think_ids": think})
                ntok += len(g.ids)
            jl_append(out_path, rows)
            print(f"[{label}] {min(i + chunk, len(todo))}/{len(todo)} done, {ntok / (time.time() - t0):.0f} tok/s", flush=True)


def cmd_traces(n_per=4):
    run_prompts(None, jl_read(DATA / "fit.jsonl"), n_per, 100, "fit-full", DATA / "fit_traces.jsonl")
    rows = jl_read(DATA / "fit_traces.jsonl")
    print(f"{len(rows)} traces, {np.mean([r['correct'] for r in rows]) * 100:.0f}% correct, mean thinking tokens {np.mean([r['think_tokens'] for r in rows]):.0f}, "
          f"truncated {np.mean([r['finish'] == 'length' for r in rows]) * 100:.1f}%")


# ---------------- directions ----------------
def cmd_direction(max_gated_traces=80):
    import torch
    from transformers import AutoModelForCausalLM
    from steer import gated, s4_lite
    from steer.directions import select_pairs
    torch.set_num_threads(12)
    tok = tokenizer()
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.float32).eval()
    rows = jl_read(DATA / "fit_traces.jsonl")
    layers = list(range(1, NLAYERS + 1))
    by, look = {}, {}
    for r in rows:
        if r["correct"]:
            by.setdefault(r["qid"], []).append((r["think_tokens"], r["sample"]))
            look[(r["qid"], r["sample"])] = r
    pairs_idx = select_pairs(by)
    print(f"questions with a usable short/long correct pair: {len(pairs_idx)} of {len({r['qid'] for r in rows})}")
    if len(pairs_idx) < 5:
        sys.exit("STOP: fewer than 5 usable pairs; add more traces before computing the direction")
    pairs = [(look[(q, s)]["prompt_ids"], look[(q, s)]["think_ids"], look[(q, l)]["think_ids"]) for q, (s, l) in pairs_idx.items()]
    v = s4_lite.compute_v(model, pairs, layers)                                      # (L, D)
    boundary = [i for i in tok.get_vocab().values() if "\n\n" in tok.decode([i])]
    traces = []
    for r in random.Random(0).sample(rows, min(max_gated_traces, len(rows))):
        spans = segment.label_trace(tok, r["think_ids"], boundary)
        if spans:
            traces.append({"prompt_ids": r["prompt_ids"], "think_ids": r["think_ids"], "thoughts": [{"e": t["end"], "label": t["label"]} for t in spans]})
    shares = {k: sum(t["label"] == k for tr in traces for t in tr["thoughts"]) for k in ("execution", "reflection", "transition")}
    print("thought labels in the sampled traces:", shares)
    s_hat, m = gated.finish([gated.gated_stats(model, traces, layers)])
    torch.save({"v": v, "s_hat": s_hat, "m": m, "pairs": len(pairs_idx), "labels": shares}, DATA / "directions.pt")
    print("saved directions; ||v|| per layer (first 5):", v.norm(dim=-1)[:5].tolist(), "| m (first 5):", m[:5].tolist())


def make_cvec(kind: str, la: int, lb: int, path: Path) -> None:
    """Control-vector file for `kind` in {v, S}: per layer m_l * unit direction, so the server scale gamma is a fraction of the typical
    hidden-state size (plan Section 3C). v points from 'long' to 'short' traces; S from 'rechecking' to 'working' thoughts."""
    import torch
    d = torch.load(DATA / "directions.pt", weights_only=True)
    unit = d["v"] / d["v"].norm(dim=-1, keepdim=True) if kind == "v" else d["s_hat"]
    write_cvec(path, {l: (d["m"][l - 1] * unit[l - 1]).numpy() for l in range(la, lb + 1)}, model_hint="qwen3")


def steer_args(kind: str, gamma: float, la=LAYERS[0], lb=LAYERS[1]):
    path = WORK / f"cv-{kind}-{la}-{lb}.gguf"
    make_cvec(kind, la, lb, path)
    return llama_args(path.name, gamma, la, lb)


# ---------------- sweep (fit questions only) ----------------
def cmd_sweep(kinds=("v", "S"), gammas=(0.02, 0.05, 0.1, 0.2), n_q=6):
    items = jl_read(DATA / "fit.jsonl")[:n_q]
    for kind in kinds:
        for g in gammas:
            label = f"sweep-{kind}-{g}"
            run_prompts(steer_args(kind, g), items, 1, 700, label, DATA / "sweep_rows.jsonl", cwd=WORK, chunk=6)
            r = [x for x in jl_read(DATA / "sweep_rows.jsonl") if x["config"] == label]
            print(f"SWEEP {kind} gamma={g}: mean thinking tokens {np.mean([x['think_tokens'] for x in r]):.0f}, closed {np.mean([x['closed'] for x in r]) * 100:.0f}%, correct {np.mean([x['correct'] for x in r]) * 100:.0f}%", flush=True)
    base = [x for x in jl_read(DATA / "fit_traces.jsonl") if x["qid"] in {i["id"] for i in items}]
    print(f"SWEEP unsteered (fit traces of the same questions): mean thinking tokens {np.mean([x['think_tokens'] for x in base]):.0f}, correct {np.mean([x['correct'] for x in base]) * 100:.0f}%")


# ---------------- eval ----------------
CONFIGS = []        # filled from data/demo/preregistered.json (written BEFORE the eval, from the sweep)


def cmd_eval(n_samples=1):
    reg = json.load(open(DATA / "preregistered.json"))
    items = jl_read(DATA / "eval.jsonl")
    run_prompts(None, items, n_samples, 5000, "full", DATA / "eval_rows.jsonl")
    for c in reg["configs"]:
        run_prompts(steer_args(c["kind"], c["gamma"]), items, n_samples, 5000, c["name"], DATA / "eval_rows.jsonl", cwd=WORK)


def cmd_caps():
    """Token-cap baselines: cut each full-thinking trace at N thinking tokens, force the end of thinking, generate the answer only."""
    from tt.llama import LlamaBackend
    reg = json.load(open(DATA / "preregistered.json"))
    tok, items = tokenizer(), {i["id"]: i for i in jl_read(DATA / "eval.jsonl")}
    rows = jl_read(DATA / "eval_rows.jsonl")
    full = [r for r in rows if r["config"] == "full"]
    lens = [r["think_tokens"] for r in full]
    out_path = DATA / "cap_rows.jsonl"
    if Path(out_path).exists():
        Path(out_path).unlink()
    targets = {c["name"]: float(np.mean([r["think_tokens"] for r in rows if r["config"] == c["name"]])) for c in reg["configs"]}
    from eval import gates
    with server() as s:
        be = LlamaBackend(s, PARALLEL)
        for name, target in targets.items():
            n, got = gates.matched_cap(lens, target)
            todo = [r for r in full if r["think_tokens"] > n]
            gens = be.generate([P.cap_prompt(tok, r["prompt_ids"], r["think_ids"], n) for r in todo], sp(1500, 9000)) if todo else []
            res = {(r["qid"], r["sample"]): (bool(checkers.check("math", P.decode_answer(tok, g.ids), items[r["qid"]])), n) for r, g in zip(todo, gens)}
            jl_append(out_path, [{"config": f"cap~{name}", "qid": r["qid"], "sample": r["sample"], "think_tokens": min(r["think_tokens"], n),
                                  "correct": res[(r["qid"], r["sample"])][0] if (r["qid"], r["sample"]) in res else r["correct"], "closed": True, "finish": "stop",
                                  "cap": n, "target": target} for r in full])
            print(f"cap matched to {name}: N={n} (mean {got:.0f} vs target {target:.0f}), {len(todo)} traces cut", flush=True)


# ---------------- report ----------------
def per_q(rows, config):
    _, a = stats.per_question([r for r in rows if r["config"] == config])
    return a


def cmd_report():
    reg = json.load(open(DATA / "preregistered.json"))
    rows = jl_read(DATA / "eval_rows.jsonl") + jl_read(DATA / "cap_rows.jsonl")
    names = ["full"] + [c["name"] for c in reg["configs"]] + sorted({r["config"] for r in rows if r["config"].startswith("cap~")})
    out = {}
    for n in names:
        rs = [r for r in rows if r["config"] == n]
        if not rs:
            continue
        _, acc = stats.per_question(rs)
        _, tk = stats.per_question(rs, "think_tokens")
        out[n] = {"acc": stats.ci(acc), "tokens": float(np.mean(tk)), "trunc": float(np.mean([r["finish"] == "length" for r in rs])), "acc_q": acc, "tok_q": tk}
    full = out["full"]
    lines = ["| configuration | accuracy % (95% CI) | thinking tokens | tokens vs full (95% CI) | accuracy vs full, points (95% CI) | cut off % |", "|---|---|---|---|---|---|"]
    for n, o in out.items():
        a, lo, hi = o["acc"]
        if n == "full":
            lines.append(f"| {n} | {a:.1f} ({lo:.1f}-{hi:.1f}) | {o['tokens']:.0f} | 1.00 | - | {o['trunc'] * 100:.0f} |")
            continue
        rt = stats.ratio_ci(o["tok_q"], np.maximum(full["tok_q"], 1e-9))
        d = stats.paired_diff(o["acc_q"], full["acc_q"])
        lines.append(f"| {n} | {a:.1f} ({lo:.1f}-{hi:.1f}) | {o['tokens']:.0f} | {rt[0]:.2f} ({rt[1]:.2f}-{rt[2]:.2f}) | {d[0]:+.1f} ({d[1]:+.1f} to {d[2]:+.1f}) | {o['trunc'] * 100:.0f} |")
    table = "\n".join(lines)
    (DATA / "results_table.md").write_text(table + "\n", encoding="utf-8")
    json.dump({n: {"acc": o["acc"], "tokens": o["tokens"], "trunc": o["trunc"]} for n, o in out.items()}, open(DATA / "results.json", "w"))
    print(table)


COMMANDS = {"data": cmd_data, "traces": cmd_traces, "direction": cmd_direction, "sweep": cmd_sweep, "eval": cmd_eval, "caps": cmd_caps, "report": cmd_report}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=list(COMMANDS))
    COMMANDS[ap.parse_args().stage]()
