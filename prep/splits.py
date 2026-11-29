"""Data splits and benchmark-overlap filter (S3.2, S3.3)."""
from __future__ import annotations

import random
import re


def split_ids(ids: list[str], seed: int = 0, frac=(0.7, 0.2, 0.1)) -> dict[str, list[str]]:
    """fit 70% / dev 20% / fixed 10% (S3.3). `fixed` is reserved for Endless (S13): do not use before then."""
    ids = sorted(ids)
    random.Random(seed).shuffle(ids)
    a, b = round(len(ids) * frac[0]), round(len(ids) * (frac[0] + frac[1]))
    return {"fit": ids[:a], "dev": ids[a:b], "fixed": ids[b:]}


def _words(s: str) -> list[str]:
    return re.findall(r"\w+", s.lower())


def _grams(s: str, n: int) -> set:
    w = _words(s)
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def overlap_filter(train: dict[str, str], eval_texts: list[str], n: int = 8, thresh: float = 0.5):
    """Drop a training question that exactly matches an eval question (normalised) or shares more than
    `thresh` of its n-word sequences with the eval texts. Returns (kept ids, dropped ids)."""
    exact = {" ".join(_words(t)) for t in eval_texts}
    ev = set().union(*[_grams(t, n) for t in eval_texts]) if eval_texts else set()
    kept, dropped = [], []
    for qid, text in train.items():
        g = _grams(text, n)
        shared = len(g & ev) / len(g) if g else 0.0
        (dropped if " ".join(_words(text)) in exact or shared > thresh else kept).append(qid)
    return kept, dropped
