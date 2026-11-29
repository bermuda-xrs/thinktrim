"""S3: splits, trace sampling, thought labels, data report.  Subcommands: split | sample | label | report.
`split`, `label`, `report` are CPU. `sample` is the GPU run (NOT RUN on the real model); all support --dry-run.

  python -m prep.s3_build sample --dry-run
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from eval import checkers
from eval import prompts as P
from eval.run_baselines import sampling
from prep import segment, splits
from tt.common import ROOT, Plan, add_dry_run, load, runlog, seed_all, show, val

DOMAINS = ["math", "code", "logic"]


def read(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def do_split(data: Path, seed: int) -> dict:
    """S3.2 overlap filter (all three domains) then S3.3 split per domain."""
    eval_texts = [r["question"] for f in sorted((data / "eval").glob("*.jsonl")) for r in read(f)]
    out = {}
    for d in DOMAINS:
        qs = {r["id"]: r for r in read(data / f"train/{d}_all.jsonl")}
        kept, dropped = splits.overlap_filter({k: v["question"] for k, v in qs.items()}, eval_texts)
        out[d] = {**splits.split_ids(kept, seed), "dropped_overlap": dropped}
    (data / "train/splits.json").write_text(json.dumps(out), encoding="utf-8")
    return out


def sample_traces(backend, tok, items: list[dict], n: int, max_tokens: int, seed: int) -> list[dict]:
    """S3.4/S3.5: n full-thinking traces per question, verified. Rows keep token ids (stay on the instance, not in git)."""
    prompts, meta = [], []
    for it in items:
        ids = P.prompt_ids(tok, it["question"], it["domain"], "full")
        for j in range(n):
            prompts.append(ids)
            meta.append((it, j))
    gens = backend.generate(prompts, sampling(max_tokens, seed))
    rows = []
    for p, (it, j), g in zip(prompts, meta, gens):
        think, ans, closed = P.split_response(tok, g.ids)
        ok = closed and checkers.check(it["domain"], P.decode_answer(tok, ans), it)
        rows.append({"qid": it["id"], "domain": it["domain"], "trace": j, "prompt_ids": p, "think_ids": think, "answer_ids": ans,
                     "think_tokens": len(think), "finish": g.finish, "correct": bool(ok)})
    return rows


def pass_rates(rows: list[dict]) -> dict:
    by: dict = {}
    for r in rows:
        by.setdefault(r["qid"], []).append(r["correct"])
    return {q: sum(v) / len(v) for q, v in by.items()}


def label_rows(tok, rows: list[dict], boundary_ids) -> list[dict]:
    out = []
    for r in rows:
        spans = segment.label_trace(tok, r["think_ids"], boundary_ids)
        out.append({"qid": r["qid"], "trace": r["trace"], "correct": r["correct"],
                    "thoughts": [{"s": t["start"], "e": t["end"], "label": t["label"]} for t in spans]})
    return out


def report(rows, labels, splits_json) -> str:
    pr = pass_rates(rows)
    two = {q for q in pr if sum(r["correct"] for r in rows if r["qid"] == q) >= 2}
    shares: dict = {}
    for l in labels:
        for t in l["thoughts"]:
            shares[t["label"]] = shares.get(t["label"], 0) + 1
    tot = max(sum(shares.values()), 1)
    lines = ["# S3 data report", "", f"questions with traces: {len(pr)}",
             f"questions with >= 2 correct traces: {len(two)} ({100 * len(two) / max(len(pr), 1):.0f}%)  [S3 stop rule: < 30% means stop and ask]",
             f"pass-rate quartiles: {np.percentile(list(pr.values()), [25, 50, 75]).tolist() if pr else []}",
             f"mean thinking tokens: {np.mean([r['think_tokens'] for r in rows]):.0f}" if rows else "",
             "thought shares: " + ", ".join(f"{k} {100 * v / tot:.0f}%" for k, v in sorted(shares.items())),
             "split sizes: " + json.dumps({d: {k: len(v) for k, v in s.items()} for d, s in splits_json.items()})]
    return "\n".join(lines)


def plan(n: int) -> Plan:
    w = load("workload.json")["train"]
    toks = sum(w[d]["questions"] * w[d]["mean_think_tokens"] for d in DOMAINS) * n
    return Plan("S3 trace sampling", [f"load Qwen/Qwen3.8-27B in vLLM", f"{sum(w[d]['questions'] for d in DOMAINS)} fit+dev questions x {n} traces",
                "sampling settings from configs/generation.json (D9)", "verify with S2 checkers; save rows with token ids on the instance",
                "then (CPU) label thoughts and write reports/S3_data.md; stop and ask if < 30% of questions have >= 2 correct traces"],
                gen_tokens=toks, backend="vllm",
                notes=["TODO D3: TACO loader not written; S3.2 overlap check runs in `split`", "thinking_max_tokens = 65,536 (owner decision)"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["split", "sample", "label", "report"])
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--traces", type=int, default=8)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    add_dry_run(ap)
    a = ap.parse_args(argv)
    data = Path(a.data)
    if a.dry_run:
        show(plan(a.traces)) if a.cmd == "sample" else print(f"S3 {a.cmd}: CPU only, no GPU cost")
        return 0
    seed_all(a.seed)
    if a.cmd == "split":
        out = do_split(data, a.seed)
        runlog("S3.2/S3.3 split", vars(a), a.seed, {d: {k: len(v) for k, v in s.items()} for d, s in out.items()})
    elif a.cmd == "sample":
        from tt.backends import VLLMBackend                           # NOT RUN
        from transformers import AutoTokenizer
        tok, gen = AutoTokenizer.from_pretrained(a.model), load("generation.json")
        sp = json.loads((data / "train/splits.json").read_text())
        backend = VLLMBackend(a.model, val(gen, "thinking_max_tokens") + 10240)
        with open(data / "train/traces.jsonl", "w", encoding="utf-8") as f:
            for d in DOMAINS:
                ids = set(sp[d]["fit"] + sp[d]["dev"])
                items = [r for r in read(data / f"train/{d}_all.jsonl") if r["id"] in ids][: (5 if a.smoke else None)]
                for r in sample_traces(backend, tok, items, 1 if a.smoke else a.traces, val(gen, "thinking_max_tokens") + 2048, a.seed):
                    f.write(json.dumps(r) + "\n")
    elif a.cmd == "label":
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.model)
        b = json.loads((ROOT / "configs/boundary_tokens.json").read_text())["ids"]
        labels = label_rows(tok, read(data / "train/traces.jsonl"), b)
        (data / "train/labels.jsonl").write_text("".join(json.dumps(l) + "\n" for l in labels), encoding="utf-8")
    else:
        text = report(read(data / "train/traces.jsonl"), read(data / "train/labels.jsonl"), json.loads((data / "train/splits.json").read_text()))
        (ROOT / "reports/S3_data.md").write_text(text + "\n", encoding="utf-8")
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
