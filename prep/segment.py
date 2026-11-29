"""Thought segmentation and labelling (S3.6, S3.7; Component B)."""
from __future__ import annotations

import random
from pathlib import Path

from tt.common import load


def split_thoughts(ids: list[int], boundary_ids) -> list[tuple[int, int]]:
    """Spans (start, end) where `end` is the index of the boundary token that closes the thought.
    Trailing text after the last boundary has no boundary state and is dropped."""
    b, spans, s = set(boundary_ids), [], 0
    for i, t in enumerate(ids):
        if t in b:
            spans.append((s, i))
            s = i + 1
    return spans


def label_thought(text: str, rules: dict | None = None) -> str:
    rules = rules or load("thought_rules.json")
    low = text.strip().lower()
    for lab in ("reflection", "transition"):
        r = rules[lab]
        if any(low.startswith(p) for p in r["startswith"]) or any(c in low for c in r["contains"]):
            return lab
    return "execution"


def label_trace(tok, think_ids: list[int], boundary_ids, rules: dict | None = None) -> list[dict]:
    out = []
    for s, e in split_thoughts(think_ids, boundary_ids):
        text = tok.decode(think_ids[s:e + 1])
        out.append({"start": s, "end": e, "label": label_thought(text, rules), "text": text})
    return out


def handcheck_csv(labeled: list[dict], path: Path, n: int = 200, seed: int = 0) -> None:
    """S3.8: write a random sample for a human to confirm; the 'human_label' column is left blank (TODO owner/human)."""
    import csv
    rows = random.Random(seed).sample(labeled, min(n, len(labeled)))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rule_label", "human_label", "text"])
        for r in rows:
            w.writerow([r["label"], "", r["text"].strip()[:500]])


def agreement(path: Path) -> float:
    import csv
    rows = [r for r in csv.DictReader(open(path, encoding="utf-8")) if r["human_label"].strip()]
    return sum(r["rule_label"] == r["human_label"].strip() for r in rows) / max(len(rows), 1)
