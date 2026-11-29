"""S2.4-S2.7: baselines (full thinking, thinking off, effort levels, token caps). GPU script, NOT RUN on the real model.

  python -m eval.run_baselines --dry-run
  python -m eval.run_baselines --model Qwen/Qwen3.8-27B --smoke        # R11 smoke test first
Token caps are derived from the full-thinking traces (see configs/generation.json: token_cap_method).
IFEval is not run here (it is only used for side-effect checks in S12.2).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from eval import checkers, stats
from eval import prompts as P
from tt.common import ROOT, Plan, add_dry_run, load, runlog, seed_all, show, val

BENCHES = ["math500", "aime", "lcb"]
MODES = ["full", "off", "medium", "low", "caps"]


def load_bench(name: str, limit: int | None = None, root: Path | None = None) -> list[dict]:
    path = (root or ROOT / "data/eval") / f"{name}.jsonl"
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    return rows[:limit] if limit else rows


def sampling(max_tokens: int, seed: int) -> dict:
    s = load("generation.json")["sampling"]
    return {**{k: s[k] for k in ("temperature", "top_p", "top_k", "min_p")}, "max_tokens": max_tokens, "seed": seed}


def n_samples(bench: str, smoke: bool = False) -> int:
    g = load("generation.json")["samples"]
    return 1 if smoke else (g["aime"] if bench == "aime" else g["default"])


def run_mode(backend, tok, items: list[dict], bench: str, mode: str, samples: int, max_tokens: int, seed: int):
    """Returns (rows, store). store[(qid, sample)] = (prompt_ids, think_ids) for deriving token caps."""
    meta, prompts = [], []
    for it in items:
        ids = P.prompt_ids(tok, it["question"], it["domain"], mode)
        for s in range(samples):
            meta.append((it, s, ids))
            prompts.append(ids)
    t0 = time.time()
    gens = backend.generate(prompts, sampling(max_tokens, seed))
    wall = time.time() - t0
    rows, store = [], {}
    for (it, s, ids), g in zip(meta, gens):
        think, ans, closed = ([], g.ids, True) if mode == "off" else P.split_response(tok, g.ids)
        ok = closed and checkers.check(it["domain"], P.decode_answer(tok, ans), it)
        rows.append({"qid": it["id"], "bench": bench, "mode": mode, "sample": s, "correct": bool(ok),
                     "think_tokens": len(think), "answer_tokens": len(ans), "finish": g.finish,
                     "wall_batch_s": wall, "batch_size": len(gens)})
        store[(it["id"], s)] = (ids, think)
    return rows, store


def run_caps(backend, tok, items, bench, full_rows, store, caps, ans_max, seed):
    """Token cap N by truncating full-thinking traces; only traces longer than N need a new (answer-only) generation."""
    by_q = {it["id"]: it for it in items}
    out = []
    for n in caps:
        todo, rows_by = [], {}
        for r in full_rows:
            key = (r["qid"], r["sample"])
            if r["think_tokens"] > n:
                prompt, think = store[key]
                todo.append((r, P.cap_prompt(tok, prompt, think, n)))
            else:
                rows_by[key] = {**r, "mode": f"cap{n}"}
        if todo:
            gens = backend.generate([p for _, p in todo], sampling(ans_max, seed))
            for (r, _), g in zip(todo, gens):
                it = by_q[r["qid"]]
                rows_by[(r["qid"], r["sample"])] = {
                    **r, "mode": f"cap{n}", "think_tokens": n, "answer_tokens": len(g.ids), "finish": g.finish,
                    "correct": bool(checkers.check(it["domain"], P.decode_answer(tok, g.ids), it))}
        out += list(rows_by.values())
    return out


def summarize(rows: list[dict]) -> tuple[str, list[str]]:
    """Markdown table (accuracy with 95% CI, mean thinking tokens, truncation) and D10 alerts."""
    alert_rate = val(load("generation.json"), "truncation_alert_rate")
    lines = ["| benchmark | mode | accuracy % (95% CI) | thinking tokens | truncated % |", "|---|---|---|---|---|"]
    alerts = []
    for b in sorted({r["bench"] for r in rows}):
        for m in sorted({r["mode"] for r in rows if r["bench"] == b}):
            rs = [r for r in rows if r["bench"] == b and r["mode"] == m]
            _, acc = stats.per_question(rs)
            mean, lo, hi = stats.ci(acc)
            tr = stats.truncation_rate(r["finish"] for r in rs)
            lines.append(f"| {b} | {m} | {mean:.1f} ({lo:.1f}-{hi:.1f}) | {sum(r['think_tokens'] for r in rs) / len(rs):.0f} | {tr * 100:.1f} |")
            if tr > alert_rate:
                alerts.append(f"D10 ALERT: {b} / {m} truncation {tr * 100:.1f}% > {alert_rate * 100:.0f}%: STOP and tell the owner")
    return "\n".join(lines), alerts


def plan(benches, modes, smoke=False) -> Plan:
    w, rel = load("workload.json"), load("workload.json")["relative_tokens"]
    toks, gens = 0.0, 0
    for b in benches:
        c = w["benchmarks"][b]
        g = c["questions"] * (1 if smoke else c["samples"]) if not smoke else 5
        full = g * c["mean_think_tokens"]
        for m in modes:
            if m == "full":
                toks += full
            elif m in ("medium", "low"):
                toks += full * rel[m]["value"]
            elif m == "off":
                toks += full * rel["off"]["value"]
            elif m == "caps":
                toks += g * rel["cap_answer_tokens"]["value"] * len(load("generation.json")["token_caps"])
        gens += g
    return Plan("S2 baselines", [f"load Qwen/Qwen3.8-27B in vLLM (bf16)", f"benchmarks: {', '.join(benches)}",
                f"modes: {', '.join(modes)} (caps derived from full traces; full is required for caps)",
                f"~{gens} generations per mode; sampling from configs/generation.json (D9)",
                "write rows.jsonl + summary.md; stop and tell owner if full-thinking truncation > 2% (D10)"],
                gen_tokens=toks, backend="vllm",
                notes=["thinking_max_tokens = 65,536 (owner decision); truncated answers count as wrong for every method"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--benchmarks", default=",".join(BENCHES))
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--out", default=str(ROOT / "results/s2"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="5 questions, 1 sample per benchmark (R11)")
    ap.add_argument("--max-model-len", type=int, default=None)
    add_dry_run(ap)
    a = ap.parse_args(argv)
    benches, modes = a.benchmarks.split(","), a.modes.split(",")
    if "caps" in modes and "full" not in modes:
        ap.error("caps are derived from full-thinking traces: include 'full'")
    if a.dry_run:
        show(plan(benches, modes, a.smoke))
        return 0
    from tt.backends import VLLMBackend                        # real run: NOT RUN yet
    from transformers import AutoTokenizer
    gen = load("generation.json")
    tok = AutoTokenizer.from_pretrained(a.model)
    max_think = val(gen, "thinking_max_tokens")
    backend = VLLMBackend(a.model, a.max_model_len or max_think + 10240)     # thinking cap + answer + room for long (code) prompts
    seed_all(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for b in benches:
        items = load_bench(b, 5 if a.smoke else None)
        s = n_samples(b, a.smoke)
        full_rows, store = [], {}
        for m in [m for m in modes if m != "caps"]:
            r, st = run_mode(backend, tok, items, b, m, s, max_think + 2048 if m != "off" else 4096, a.seed)
            rows += r
            if m == "full":
                full_rows, store = r, st
        if "caps" in modes:
            rows += run_caps(backend, tok, items, b, full_rows, store, gen["token_caps"], val(gen, "cap_answer_max_tokens"), a.seed)
    with open(out / "rows.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    table, alerts = summarize(rows)
    (out / "summary.md").write_text(table + "\n" + "\n".join(alerts) + "\n", encoding="utf-8")
    runlog("S2 baselines", vars(a), a.seed, {"rows": len(rows), "alerts": alerts})
    print(table)
    for al in alerts:
        print(al, file=sys.stderr)
    return 3 if alerts else 0


if __name__ == "__main__":
    sys.exit(main())
