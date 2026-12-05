"""Full Lite: the Full tier with less data and fewer settings: steering only at paragraph breaks inside thinking with ONE fixed
strength (no difficulty probe), and early stop when the settled probe is confident twice in a row. Weights unchanged.
An INDICATION ONLY: it passes no gate (DECISIONS D26). Never run on a real model yet.

Shares with Baked Lite (same work directory, built once): questions, the 4 direction answers per question, thought labels, the
direction file, the unedited-model results and token-cap results. Configure the base model in configs/baked_lite.json.

  python -m tune.baked_lite facts | data          shared CPU steps
  python -m tune.full_lite smoke                  FIRST GPU step: batched == one-prompt runtime, speed, memory, estimate, STOP
  python -m tune.full_lite run --approved         after the owner approves the smoke report. Resumable; answers saved as they end.
  add --dry-run to print steps, hours and cost without a GPU.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from eval import checkers, stats
from eval import prompts as P
from probes.early_exit import early_exit_harm, sample_boundaries
from probes.features import boundary_features
from probes.train import fit_probe
from runtime.run import ThinkTrimRuntime
from steer.capture import hidden_at
from tt.common import ROOT, seed_all
from tune import baked_lite as L

NO_STOP = 2.0                 # a probability never reaches 2: gated steering without early stop
Cs = (0.001, 0.01, 0.1, 1.0)


def config() -> dict:
    c = L.config()
    c["full_lite"] = json.loads((ROOT / "configs/full_lite.json").read_text(encoding="utf-8"))
    return c


def setting_name(gamma: float, tau: float) -> str:
    return f"full-g{gamma}-t{tau}"


def load_probe(ctx) -> tuple:
    s = np.load(ctx.work / "settled.npz")
    return s["u"], float(s["c"]), int(s["layer"])


def runtime(ctx, gamma: float, tau: float, probe: tuple | None = None, direction: dict | None = None,
            gamma_max: float | None = None, difficulty: dict | None = None) -> ThinkTrimRuntime:
    """With `difficulty` ({w, b, layer}) and gamma_max this is the Full tier: strength set per question."""
    d = direction or L.directions(ctx)
    u, c, ls = probe or load_probe(ctx)
    layers = ctx.facts["edit_layers"]
    hidden = d["s_hat"].shape[1]
    t = {f"s_hat.{l}": d["s_hat"][l - 1].numpy() for l in layers}
    t.update({f"m.{l}": np.float32(d["m"][l - 1]) for l in layers})
    df = difficulty or {"w": np.zeros(hidden, np.float32), "b": 0.0, "layer": 1}
    t.update({"diff_w": df["w"], "diff_b": np.float32(df["b"]), "settled_u": u, "settled_c": np.float32(c)})
    ids = {"think_start": ctx.facts["think_start_id"], "think_end": ctx.facts["think_end_id"], "eos": ctx.facts["eos_ids"],
           "end_marker": ctx.tok(P.END_THINK_TEXT, add_special_tokens=False)["input_ids"]}
    theta = {"la": layers[0], "lb": layers[-1], "gamma_min": gamma, "gamma_max": gamma if gamma_max is None else gamma_max,
             "tau": tau, "k_min": ctx.cfg["full_lite"]["k_min"]}
    return ThinkTrimRuntime(ctx.model, ids, t, theta, df["layer"], ls, ctx.facts["boundary_ids"])


def runtime_answers(ctx, path: Path, method: str, items: list[dict], seed: int, rt: ThinkTrimRuntime) -> list[dict]:
    """One sample per question through the batched runtime. Chunks are FIXED by question order and seeded by position, also when
    resuming, so two methods run with the same seed and batch size share their random draws until an early exit."""
    done = {r["qid"] for r in L.read(path) if r["method"] == method}
    s, i = ctx.sampling, 0
    while i < len(items):
        bs = ctx.gen.bs
        chunk = items[i:i + bs]
        if all(it["id"] in done for it in chunk):
            i += len(chunk)
            continue
        ps = [ctx.prompt(it) for it in chunk]
        t0, new_tokens = time.time(), []

        def save(j, res):
            it = chunk[j]
            if it["id"] in done:
                return
            think, ans, closed = P.split_response(ctx.tok, res["ids"])
            finish = res["finish"]
            if len(think) > ctx.think_cap:
                closed, finish = False, "length"
            ok = closed and finish == "stop" and checkers.check(it["domain"], P.decode_answer(ctx.tok, ans), it)
            L.append(path, {"method": method, "qid": it["id"], "sample": 0, "correct": bool(ok), "finish": finish, "closed": closed,
                            "think_tokens": len(think), "total_tokens": len(res["ids"]), "seconds": time.time() - t0, "batch": len(chunk),
                            "seed": seed + i, "looping": L.looping(ctx.tok.decode(res["ids"])), "early_exit": res["early_exit"],
                            "thoughts": res["thoughts"], "think_ids": think})
            done.add(it["id"])
            new_tokens.append(len(res["ids"]))
        try:
            rt.generate_batch(ps, ctx.think_cap + ctx.answer_cap, s["temperature"], s["top_p"], s["top_k"], seed + i,
                              presence_penalty=s.get("presence_penalty", 0.0), on_answer=save)
        except torch.cuda.OutOfMemoryError:
            if bs == 1:
                raise
            ctx.gen.bs = bs // 2
            torch.cuda.empty_cache()
            print(f"out of memory: batch size -> {ctx.gen.bs}", flush=True)
            continue
        finally:
            if new_tokens:
                L.append(ctx.work / "timing.jsonl", {"file": path.name, "method": method, "seconds": time.time() - t0, "tokens": sum(new_tokens)})
        i += len(chunk)
    ids = {it["id"] for it in items}
    return [r for r in L.read(path) if r["method"] == method and r["qid"] in ids]


# ---------------- settled probe ----------------
def stage_settled_answers(ctx, direction_rows: list[dict]) -> list[dict]:
    """From CORRECT direction answers: up to k random boundaries each, force the end of thinking, answer greedily, label."""
    k, cap = ctx.cfg["full_lite"]["settled"]["boundaries_per_trace"], ctx.cfg["full_lite"]["settled"]["answer_cap"]
    items = {q["id"]: q for q in ctx.questions("direction")}
    path, todo, prompts = ctx.work / "settled_answers.jsonl", [], []
    done = {(r["qid"], r["sample"], r["end"]) for r in L.read(path)}
    for r in sorted((r for r in direction_rows if r["correct"]), key=lambda r: (r["qid"], r["sample"])):
        ends = [e for _, e in L.segment.split_thoughts(r["think_ids"], ctx.facts["boundary_ids"])]
        for j in sample_boundaries(len(ends), k, ctx.cfg["seed"] + zlib.crc32(f"{r['qid']}:{r['sample']}".encode()) % 1000) if ends else []:
            if (r["qid"], r["sample"], ends[j]) not in done:
                todo.append((r["qid"], r["sample"], ends[j]))
                prompts.append(P.cap_prompt(ctx.tok, r["prompt_ids"], r["think_ids"], ends[j] + 1))
    if todo:
        def save(i, ids, finish, seconds):
            q, sample, end = todo[i]
            ok = finish == "stop" and checkers.check(items[q]["domain"], P.decode_answer(ctx.tok, ids), items[q])
            L.append(path, {"qid": q, "sample": sample, "end": end, "y": int(ok), "finish": finish, "total_tokens": len(ids)})
        ctx.gen.run(prompts, {**ctx.sampling, "temperature": 0, "presence_penalty": 0.0}, cap, 1500, save)
    return L.read(path)


def probe_layers(ctx) -> list[int]:
    n, every = ctx.facts["num_layers"], ctx.cfg["full_lite"]["settled"]["probe_layer_every"]
    return [l for l in range(1, n + 1) if l % every == 0] or [n]


def train_settled(X: np.ndarray, y: np.ndarray, groups: np.ndarray, layers: list[int], cfg: dict, seed: int):
    """X (N, layers, D). Held-out questions are set aside first; layer and C are chosen by cross-validation on the other
    questions; the AUROC reported is on the held-out questions, with a bootstrap over those questions."""
    if len(set(y)) < 2:
        raise SystemExit(f"STOP: every forced-stop answer is {'correct' if y.all() else 'wrong'} (one class missing): tell the owner")
    qs = sorted(set(groups))
    random.Random(seed).shuffle(qs)
    n_held = max(3, round(len(qs) * cfg["held_out_question_frac"]))
    held = np.isin(groups, qs[:n_held])
    if len(qs) - n_held < 3 or len(set(y[held])) < 2 or len(set(y[~held])) < 2:
        raise SystemExit(f"STOP: too few questions ({len(qs)}) or a class missing in the training or held-out part: tell the owner")
    train_q = qs[n_held:]
    folds = [set(train_q[i::5]) for i in range(5)]
    best = None
    for li in range(len(layers)):
        for C in Cs:
            aucs = []
            for f in folds:
                val = ~held & np.isin(groups, list(f))
                fit = ~held & ~val
                if len(set(y[val])) == 2 and len(set(y[fit])) == 2:
                    aucs.append(fit_probe(X[fit, li], y[fit], X[val, li], y[val], C)["auroc"])
            if aucs and (best is None or np.mean(aucs) > best[0]):
                best = (float(np.mean(aucs)), li, C)
    if best is None:
        raise SystemExit("STOP: no cross-validation fold had both classes: tell the owner")
    cv, li, C = best
    probe = fit_probe(X[~held, li], y[~held], X[held, li], y[held], C)
    score, hy, hg = X[held, li] @ probe["w"] + probe["b"], y[held], groups[held]
    rng, boot, idx = np.random.default_rng(seed), [], {q: np.where(hg == q)[0] for q in set(hg)}
    names = sorted(idx)
    for _ in range(2000):
        pick = np.concatenate([idx[names[i]] for i in rng.integers(0, len(names), len(names))])
        if len(set(hy[pick])) == 2:
            boot.append(roc_auc_score(hy[pick], score[pick]))
    lo, hi = (float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))) if boot else (0.0, 1.0)
    info = {"auroc": probe["auroc"], "lo": lo, "hi": hi, "cv_auroc": cv, "layer": layers[li], "C": C, "examples": int(len(y)),
            "positive_share": float(y.mean()), "train_questions": len(train_q), "held_out_questions": n_held}
    return probe, info


def stage_probe(ctx, answers: list[dict], direction_rows: list[dict]) -> dict:
    if (ctx.work / "settled.npz").exists():
        return json.loads((ctx.work / "settled_report.json").read_text())
    cfg, layers = ctx.cfg["full_lite"]["settled"], probe_layers(ctx)
    look = {(r["qid"], r["sample"]): r for r in direction_rows}
    by: dict = {}
    for a in answers:
        by.setdefault((a["qid"], a["sample"]), []).append(a)
    if not by:
        raise SystemExit("STOP: no correct direction answer with a paragraph break: no settled-probe data")
    X, y, g = [], [], []
    for key, group in sorted(by.items()):
        r = look[key]
        X.append(boundary_features(ctx.model, r["prompt_ids"] + r["think_ids"], [len(r["prompt_ids"]) + a["end"] for a in group], layers))
        y += [a["y"] for a in group]
        g += [key[0]] * len(group)
    probe, info = train_settled(np.concatenate(X), np.array(y), np.array(g), layers, cfg, ctx.cfg["seed"])
    L.write_json(ctx.work / "settled_report.json", info)
    if info["auroc"] < cfg["min_auroc"] or info["lo"] <= cfg["min_lower_bound"]:
        raise SystemExit(f"STOP: settled probe AUROC {info['auroc']:.2f} (95% {info['lo']:.2f} to {info['hi']:.2f}) is near chance: tell the owner")
    np.savez(ctx.work / "settled.npz", u=probe["w"], c=probe["b"], layer=info["layer"])
    return info


# ---------------- selection, test, timing, report ----------------
def stage_select(ctx) -> dict | None:
    """Selection questions ONLY; the choice is written to full_chosen.json before any test question is read."""
    path = ctx.work / "full_chosen.json"
    if path.exists():
        return json.loads(path.read_text())
    items, rows, fl = ctx.questions("selection"), ctx.work / "selection.jsonl", ctx.cfg["full_lite"]
    base = L.answers(ctx, rows, "unedited", items, 1, 2000)                  # shared with Baked Lite
    settings = {setting_name(g, t): {"gamma": g, "tau": t} for g in fl["gammas"]["value"] for t in fl["taus"]["value"]}
    tried = {n: runtime_answers(ctx, rows, n, items, 2000, runtime(ctx, s["gamma"], s["tau"])) for n, s in settings.items()}
    best, table = L.choose(base, tried, ctx.cfg["selection_rule"])
    L.write_json(ctx.work / "full_selection_table.json", table)
    chosen = settings.get(best)
    L.write_json(path, chosen)
    return chosen


def stage_test(ctx, chosen: dict | None) -> None:
    if chosen is None:
        return
    items, rows = ctx.questions("test"), ctx.work / "test.jsonl"
    base = L.answers(ctx, rows, "unedited", items, 1, 3000)                  # shared with Baked Lite
    full = runtime_answers(ctx, rows, "full-lite", items, 3000, runtime(ctx, chosen["gamma"], chosen["tau"]))
    runtime_answers(ctx, rows, "gated-only", items, 3000, runtime(ctx, chosen["gamma"], NO_STOP))
    L.cap_answers(ctx, rows, items, base, "full-lite", "full", float(np.mean([r["think_tokens"] for r in full])))


def stage_latency(ctx, chosen: dict | None) -> None:
    """Wall-clock per answer at batch 1, the same test questions for every method."""
    if chosen is None:
        return
    items, path, bs = ctx.questions("test")[: ctx.cfg["latency_questions"]], ctx.work / "latency.jsonl", ctx.gen.bs
    ctx.gen.bs = 1
    try:
        base = L.answers(ctx, path, "unedited", items, 1, 4000)
        runtime_answers(ctx, path, "full-lite", items, 4000, runtime(ctx, chosen["gamma"], chosen["tau"]))
        runtime_answers(ctx, path, "gated-only", items, 4000, runtime(ctx, chosen["gamma"], NO_STOP))
        L.cap_latency(ctx, path, items, base, "full-lite", "full")
    finally:
        ctx.gen.bs = bs


def harm(rows: list[dict], qids: list[str]) -> dict:
    """Early-exit harm from the paired runs (gated steering without early stop vs Full Lite). `coupled` is the share of
    questions whose two answers are identical up to the stop: only there is the difference due to stopping alone."""
    full = {r["qid"]: r for r in rows if r["method"] == "full-lite"}
    gated = {r["qid"]: r for r in rows if r["method"] == "gated-only"}
    h = early_exit_harm([gated[q]["correct"] for q in qids], [full[q]["correct"] for q in qids])
    same = []
    for q in qids:
        f, g = full[q]["think_ids"], gated[q]["think_ids"]
        n = max(len(f) - 1, 0) if full[q].get("early_exit") else len(f)         # the forced marker adds one newline to the thinking
        same.append(f[:n] == g[:n] and (full[q].get("early_exit") or len(f) == len(g)))
    return {**h, "right_without": sum(gated[q]["correct"] for q in qids), "early_exits": sum(bool(full[q].get("early_exit")) for q in qids),
            "coupled": float(np.mean(same))}


def stage_report(ctx, chosen: dict | None) -> str:
    head = f"# Full Lite report: {ctx.facts['model_id']} (indication only; passes no gate)"
    probe = json.loads((ctx.work / "settled_report.json").read_text())
    pline = (f"Settled probe: held-out AUROC {probe['auroc']:.2f} (95% {probe['lo']:.2f} to {probe['hi']:.2f}), layer {probe['layer']}, "
             f"{probe['examples']} forced stops, {probe['held_out_questions']} held-out questions. Trained on unsteered answers and not re-checked under steering (plan S8.4).")
    if chosen is None:
        text = f"{head}\n\n**Verdict: NO USABLE SETTING.** No strength and threshold gave fewer thinking tokens without losing accuracy or breaking output on the selection questions, so nothing was tested. See full_selection_table.json.\n\n{pline}\n"
        (ctx.work / "full_report.md").write_text(text, encoding="utf-8")
        return text
    rows, lat, qids = L.read(ctx.work / "test.jsonl"), L.read(ctx.work / "latency.jsonl"), [q["id"] for q in ctx.questions("test")]
    arr = lambda m, k: L.column(rows, m, k, qids)
    methods = ["unedited", "full-lite", "gated-only", "cap~full-lite"]
    methods += [m for m in ("baked-lite", "cap~baked-lite") if any(r["method"] == m for r in rows)]
    acc = stats.paired_diff(arr("full-lite", "correct"), arr("unedited", "correct"))
    ratio = stats.ratio_ci(arr("full-lite", "think_tokens"), np.maximum(arr("unedited", "think_tokens"), 1))
    cap = stats.paired_diff(arr("full-lite", "correct"), arr("cap~full-lite", "correct"))
    lines = [head, "", f"**full-lite** (strength {chosen['gamma']}, tau {chosen['tau']}, k_min {ctx.cfg['full_lite']['k_min']}, layers {ctx.facts['edit_layers'][0]}-{ctx.facts['edit_layers'][-1]}): {L.verdict(acc, ratio, cap, len(qids))}", ""]
    for other in ("gated-only", "baked-lite"):
        if other in methods:
            d = stats.paired_diff(arr("full-lite", "correct"), arr(other, "correct"))
            t = stats.ratio_ci(arr("full-lite", "think_tokens"), np.maximum(arr(other, "think_tokens"), 1))
            lines.append(f"- full-lite against {other}: accuracy {d[0]:+.1f} points ({d[1]:+.1f} to {d[2]:+.1f}), thinking tokens ratio {t[0]:.2f} ({t[1]:.2f} to {t[2]:.2f}).")
    h = harm(rows, qids)
    lines += ["", f"Early exit: it stopped {h['early_exits']} of {len(qids)} answers. Harm: {h['broken']} of {h['right_without']} answers that were right without early stop were wrong with it "
              f"({100 * h['of_correct']:.1f}%); {h['fixed']} turned from wrong to right. {100 * h['coupled']:.0f}% of the pairs are identical up to the stop; in the others random sampling also differs.", "", pline, ""]
    lines += L.method_table(rows, lat, qids, methods)
    mine = lambda t: t["method"] in ("full-lite", "gated-only") or t["method"].startswith("full-g")
    timing = [t for t in L.read(ctx.work / "timing.jsonl") if t["file"] != "latency.jsonl" and mine(t)]
    secs, toks = sum(t["seconds"] for t in timing), sum(t["tokens"] for t in timing)
    hours = sum(s["seconds"] for s in L.read(ctx.work / "sessions.jsonl") if s.get("method") == "full-lite") / 3600
    rate = ctx.cfg["estimate"]["rate_usd_per_h"]
    lines += ["", f"Measured batched speed of the steered runtime {toks / max(secs, 1e-9):.0f} tokens/s. Actual Full Lite pipeline time {hours:.2f} h over all sessions "
              f"(shared work already done by Baked Lite is not in it; download and loading excluded), ${hours * rate['value']:.2f} at ${rate['value']}/h ({rate['status']}). Take the billed cost from the provider.", ""]
    text = "\n".join(lines)
    (ctx.work / "full_report.md").write_text(text, encoding="utf-8")
    return text


def pipeline(ctx) -> str:
    seed_all(ctx.cfg["seed"])
    t0 = time.time()
    try:
        rows = L.stage_traces(ctx)                                             # shared
        L.stage_direction(ctx, rows)                                           # shared
        stage_probe(ctx, stage_settled_answers(ctx, rows), rows)
        chosen = stage_select(ctx)
        stage_test(ctx, chosen)
        stage_latency(ctx, chosen)
    finally:
        L.append(ctx.work / "sessions.jsonl", {"method": "full-lite", "start": t0, "seconds": time.time() - t0})
    return stage_report(ctx, chosen)


# ---------------- estimate, smoke, CLI ----------------
def estimate(cfg: dict, batched: float | None = None, single: float | None = None, shared_done: bool = False) -> dict:
    e, fe, q = cfg["estimate"], cfg["full_lite"]["estimate"], cfg["questions"]
    think = e["mean_think_tokens"]["value"]
    bt, st = batched or e["batched_tok_per_s"]["value"], single or e["single_tok_per_s"]["value"]
    n_settings = len(cfg["full_lite"]["gammas"]["value"]) * len(cfg["full_lite"]["taus"]["value"])
    forced = q["direction"] * cfg["traces_per_direction_question"] * fe["share_correct_direction_traces"]["value"] * cfg["full_lite"]["settled"]["boundaries_per_trace"]
    hours = {
        "direction answers (shared)": 0 if shared_done else q["direction"] * cfg["traces_per_direction_question"] * think / bt / 3600,
        "settled probe: forced-stop answers": forced * (fe["settled_answer_tokens"]["value"] / bt + think / 2 / fe["prefill_tok_per_s"]["value"]) / 3600,
        "selection": q["selection"] * ((0 if shared_done else 1) + n_settings) * think / bt / 3600,
        "test (full-lite, gated-only, cap, unedited)": q["test"] * ((0 if shared_done else 1) * think + 1.8 * think + 500) / bt / 3600,
        "batch-1 timing": cfg["latency_questions"] * (2.8 * think + 500) / st / 3600,
        "download, loading, capture": e["load_and_overhead_h"]["value"],
    }
    total = sum(hours.values())
    return {"hours": hours, "total_h": total, "cost_usd": total * e["rate_usd_per_h"]["value"]}


def show_estimate(cfg, **kw) -> None:
    est = estimate(cfg, **kw)
    for k, h in est["hours"].items():
        print(f"  {k:46s} {h:6.1f} h")
    print(f"  total {est['total_h']:.1f} h, about ${est['cost_usd']:.2f} at ${cfg['estimate']['rate_usd_per_h']['value']}/h")
    if "batched" not in kw:
        bare = [k for k, v in {**cfg["estimate"], **cfg["full_lite"]["estimate"]}.items() if "TODO" in v["status"]]
        print("  UNMEASURED GUESSES: " + ", ".join(bare))


STEPS = {"smoke": ["download the pinned revision (about 16.4 GB)", "load unquantised on one 24 GB card", "greedy: batched runtime must give the same tokens as the one-prompt runtime on 3 prompts, with and without early stop",
                   "measure tokens/s (batched and batch 1) and peak memory; one long forward pass", "print the revised estimate and STOP for the owner's approval"],
         "run": ["shared: 4 full-thinking answers per direction question; labels; direction", "forced-stop answers at up to 10 boundaries of each correct answer; train and check the settled probe (stop if near chance)",
                 "select strength and tau on the 20 selection questions only; write full_chosen.json", "test: full-lite, gated-only, unedited, matched token cap (and Baked Lite results if present)",
                 "batch-1 wall-clock on 10 questions, every method", "report with early-exit harm and a computed verdict"]}


def greedy_match(ctx, prompts: list[list[int]], max_new: int) -> list[dict]:
    """Batched vs one-prompt runtime, greedy, with a random direction; once never stopping, once always stopping early."""
    g = torch.Generator().manual_seed(0)
    hidden, n = ctx.model.config.get_text_config().hidden_size, ctx.facts["num_layers"]
    d = {"s_hat": torch.nn.functional.normalize(torch.randn(n, hidden, generator=g), dim=-1), "m": torch.full((n,), 10.0)}
    out = []
    for stop in (False, True):
        rt = runtime(ctx, 0.1, 0.5, probe=(np.zeros(hidden, np.float32), 50.0 if stop else -50.0, ctx.facts["edit_layers"][-1]), direction=d)
        solo = [rt.generate(p, max_new) for p in prompts]
        batch = rt.generate_batch(prompts, max_new)
        for i, (s, b) in enumerate(zip(solo, batch)):
            first = next((j for j, (x, y) in enumerate(zip(s["ids"], b["ids"])) if x != y), None)
            if first is None and len(s["ids"]) != len(b["ids"]):
                first = min(len(s["ids"]), len(b["ids"]))
            out.append({"prompt": i, "early_stop": stop, "same": first is None, "first_difference": first, "tokens": len(s["ids"]), "stopped": s["early_exit"]})
    return out


def cmd_smoke(ctx) -> int:
    items = ctx.questions("direction")[:3]
    match = greedy_match(ctx, [ctx.prompt(i) for i in items], 96)
    d = {"s_hat": torch.nn.functional.normalize(torch.ones(ctx.facts["num_layers"], ctx.model.config.get_text_config().hidden_size), dim=-1), "m": torch.full((ctx.facts["num_layers"],), 10.0)}
    never = (np.zeros(d["s_hat"].shape[1], np.float32), -50.0, ctx.facts["edit_layers"][-1])
    rt = runtime(ctx, 0.05, 0.5, probe=never, direction=d)
    bs = ctx.gen.bs
    torch.cuda.reset_peak_memory_stats()
    many = [ctx.prompt(i) for i in ctx.questions("direction")[: max(bs, 1)]]
    s = ctx.sampling
    t = time.time()
    out = rt.generate_batch(many, 256, s["temperature"], s["top_p"], s["top_k"], 0)
    batched = sum(len(o["ids"]) for o in out) / (time.time() - t)
    peak = torch.cuda.max_memory_allocated() / 1e9
    t = time.time()
    one = rt.generate(many[0], 128, s["temperature"], s["top_p"], s["top_k"], 0)
    single = len(one["ids"]) / (time.time() - t)
    torch.cuda.reset_peak_memory_stats()
    n = ctx.think_cap + 1024
    vocab = ctx.model.get_input_embeddings().num_embeddings
    hidden_at(ctx.model, torch.randint(100, min(10000, vocab), (1, n)), probe_layers(ctx), [n - 1])
    capture = torch.cuda.max_memory_allocated() / 1e9
    card = torch.cuda.mem_get_info()[1] / 1e9
    predicted = peak + bs * ctx.cfg["batch_plan_tokens"]["value"] * ctx.facts["kv_bytes_per_token"] / 1e9
    res = {"greedy_match": match, "all_match": all(m["same"] for m in match), "batch": bs, "batched_tok_per_s": batched, "single_tok_per_s": single,
           "peak_gb_short_generate": peak, "predicted_peak_gb_at_planned_length": predicted, "peak_gb_capture_pass": capture, "card_gb": card}
    L.write_json(ctx.work / "full_smoke.json", res)
    print(json.dumps(res, indent=1))
    print("Revised estimate (speeds measured on SHORT answers, so optimistic):")
    show_estimate(ctx.cfg, batched=batched, single=single, shared_done=(ctx.work / "direction_traces.jsonl").exists())
    if not res["all_match"]:
        print("STOP: the batched and one-prompt runtimes disagree (see first_difference; bf16 near-ties are one possible cause). Tell the owner before running.")
        return 1
    print("STOP: send this to the owner. Run the rest only after written approval: python -m tune.full_lite run --approved")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["smoke", "run"])
    ap.add_argument("--work", default=str(ROOT / "data/baked_lite"), help="shared with Baked Lite")
    ap.add_argument("--approved", action="store_true", help="the owner approved the smoke report in writing")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    cfg, work = config(), Path(a.work)
    if a.dry_run:
        print(f"== Full Lite {a.cmd}: {cfg['base_model']} on {cfg['gpu']} (dry run) ==")
        for i, s in enumerate(STEPS[a.cmd], 1):
            print(f"  {i}. {s}")
        if a.cmd == "smoke":
            print("  estimated GPU time 0.5 h (TODO_MEASURE, mostly the download), about $%.2f" % (0.5 * cfg["estimate"]["rate_usd_per_h"]["value"]))
            print("  then the whole run, estimated:")
        show_estimate(cfg)
        if a.cmd == "run":
            print(f"  if Baked Lite already ran (shared answers exist): {estimate(cfg, shared_done=True)['total_h']:.1f} h")
        return 0
    smoke = work / "full_smoke.json"
    if a.cmd == "run" and (not a.approved or not smoke.exists() or not json.loads(smoke.read_text())["all_match"]):
        print("STOP: run `smoke` first (it must pass), send its output to the owner, and pass --approved only after their written approval.")
        return 2
    facts = json.loads((ROOT / "configs/baked_lite_model.json").read_text())
    model, tok, _ = L.load_base(cfg)
    ctx = L.Ctx(model, tok, facts, cfg, work, L.batch_from_memory(cfg, facts, torch.cuda.mem_get_info()[0] / 1e9))
    if a.cmd == "smoke":
        return cmd_smoke(ctx)
    print(pipeline(ctx))
    return 0


if __name__ == "__main__":
    sys.exit(main())
