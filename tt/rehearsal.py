"""CPU rehearsal: the whole chain S3 data -> S4 -> S6 -> S7 -> S8 -> pack -> runtime -> S10 -> gate report, on a tiny random
model with fake data. It proves the stages fit together (file formats, shapes, names). It measures NOTHING about Qwen3.8-27B.
Answer checking is replaced by a pseudo-random function of the answer text so every probe sees both classes.
  python -m tt.rehearsal [--kind lm|cg]"""
from __future__ import annotations

import argparse
import json
import random
import sys
import tempfile
import zlib
from pathlib import Path
from unittest import mock

import numpy as np

from eval import checkers, gates, stats
from eval import prompts as P
from prep import segment, splits
from probes.early_exit import early_exit_harm
from runtime import load as rload
from tt import stages
from tt.backends import HFBackend
from tt.modelutil import tiny_model
from tt.toy import ToyTok

BOUNDARY = [7, 8]


def fake_s3(work: Path, tok, seed: int = 0, per_domain: int = 24, n_traces: int = 4) -> None:
    """Questions, splits, traces (with prompt ids), thought labels, in the S3 file formats."""
    rng = random.Random(seed)
    (work / "train").mkdir(parents=True, exist_ok=True)
    sp, rows, labels = {}, [], []
    for d in ("math", "code", "logic"):
        qs = [{"id": f"{d}{i}", "domain": d, "question": f"question {d} number {i}", "gold": "4", "tests": [], "task": "x", "entry": {}} for i in range(per_domain)]
        (work / f"train/{d}_all.jsonl").write_text("".join(json.dumps(q) + "\n" for q in qs))
        sp[d] = splits.split_ids([q["id"] for q in qs], seed)
        for i, q in enumerate(qs):
            if q["id"] in sp[d]["fixed"]:
                continue
            p_ok = 0.9 if i % 2 == 0 else 0.1                        # both easy and hard questions exist
            prompt = P.prompt_ids(tok, q["question"], d)
            for j in range(n_traces):
                think = []
                for _ in range(rng.randint(3, 6)):                   # paragraphs of random tokens ending in a boundary token
                    think += [rng.randint(40, 290) for _ in range(rng.randint(3, 7))] + [rng.choice(BOUNDARY)]
                think = think[: rng.randint(len(think) // 2, len(think))] if j == 0 and len(think) > 12 else think
                rows.append({"qid": q["id"], "domain": d, "trace": j, "prompt_ids": prompt, "think_ids": think, "answer_ids": [40, 41],
                             "think_tokens": len(think), "finish": "stop", "correct": rng.random() < p_ok})
                spans = segment.split_thoughts(think, BOUNDARY)
                labels.append({"qid": q["id"], "trace": j, "correct": rows[-1]["correct"],
                               "thoughts": [{"s": s, "e": e, "label": ("execution", "reflection", "transition")[k % 3]} for k, (s, e) in enumerate(spans)]})
    (work / "train/splits.json").write_text(json.dumps(sp))
    (work / "train/traces.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (work / "train/labels.jsonl").write_text("".join(json.dumps(l) + "\n" for l in labels))


def run(work: Path | None = None, kind: str = "lm", seed: int = 0) -> dict:
    work = Path(work or tempfile.mkdtemp(prefix="tt_rehearsal_"))
    tok, model = ToyTok(), tiny_model(kind=kind, seed=seed)
    fake_s3(work, tok, seed)
    ctx = stages.Ctx(model, tok, HFBackend(model, eos_ids=[2], pad_id=0, batch_size=8), BOUNDARY, work, seed=seed, trials=4, dev_n=6,
                     max_tokens=14, answer_tokens=6)
    fake_check = lambda domain, text, item: zlib.crc32(text.encode()) % 2 == 0           # stands in for the real checkers
    out = {"work": work}
    with mock.patch.object(checkers, "check", fake_check):
        v = stages.s4_capture(ctx)
        out["s4_front"] = stages.s4_search(ctx, v)
        s_hat, m = stages.s6_stats(ctx)
        out["s6_front"] = stages.s6_search(ctx, s_hat, m)
        out["s7"] = stages.s7_difficulty(ctx)
        out["s8"] = stages.s8_settled(ctx)
        dev = list(stages.items(ctx, "dev").values())[:6]
        a_full, t_full = stages.eval_full(ctx, dev, 14, samples=2)
        s10 = stages.s10_run(ctx, 100 * float(a_full.mean()), max_new=12, n_items=4)
        out["s10"] = s10
        presets = {k: (v["theta"] if v else None) for k, v in s10["presets"].items()}
        theta = next((t for t in presets.values() if t), None)
        if theta is None:                                                        # random data may leave no preset: use any front point
            theta = s10["front"][0]["theta"]
            presets["balanced"] = theta
        out["pack"] = stages.build_pack(ctx, presets, "tiny-random")
        name = "balanced" if presets.get("balanced") else next(k for k, t in presets.items() if t)
        rt = rload.build_runtime(model, tok, out["pack"], name)
        a_sys, t_sys = stages.eval_runtime(ctx, rt, dev, 12, samples=2)
    g2 = stats.g2({"toy": a_sys}, {"toy": a_full})
    out["g2_report"] = gates.g2_markdown(g2, early_exit_harm(list(a_full > 0.5), list(a_sys > 0.5)), {"toy": 0.0})
    (work / "G2_rehearsal.md").write_text(out["g2_report"], encoding="utf-8")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="lm", choices=["lm", "cg"])
    r = run(kind=ap.parse_args().kind)
    print("rehearsal complete; artifacts in", r["work"])
    sys.exit(0)
