"""Statistics (D11): paired bootstrap over questions, non-inferiority rules, truncation rate.
Inputs are per-question accuracies in [0,1] (mean over that question's samples), aligned by question.
Outputs are in percentage points."""
from __future__ import annotations

import numpy as np


def per_question(rows, key="correct") -> tuple[list, np.ndarray]:
    """rows: dicts with 'qid' and key. Returns (sorted qids, mean of key per qid)."""
    by: dict = {}
    for r in rows:
        by.setdefault(r["qid"], []).append(float(r[key]))
    qids = sorted(by)
    return qids, np.array([np.mean(by[q]) for q in qids])


def _boot(d: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    step = max(1, 4_000_000 // max(len(d), 1))
    for i in range(0, n_boot, step):
        k = min(step, n_boot - i)
        out[i:i + k] = d[rng.integers(0, len(d), (k, len(d)))].mean(1)
    return out


def ci(x, n_boot: int = 10000, seed: int = 0, scale: float = 100.0):
    """(mean, lo95, hi95) of the mean over questions, in points if values are accuracies."""
    x = np.asarray(x, dtype=float)
    b = _boot(x, n_boot, seed)
    return x.mean() * scale, np.percentile(b, 2.5) * scale, np.percentile(b, 97.5) * scale


def paired_diff(a, b, n_boot: int = 10000, seed: int = 0, scale: float = 100.0):
    """Paired bootstrap of mean(a - b) over the same questions."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape, "paired comparison needs the same questions in the same order"
    return ci(a - b, n_boot, seed, scale)


def pool(per_bench: dict[str, np.ndarray], how: str = "questions") -> np.ndarray:
    """Pool benchmarks. 'questions': concatenate (big benchmarks dominate). 'macro': resample each
    benchmark equally via per-benchmark weights (returned as weighted vector scaled to mean-equivalent).
    OWNER_QUESTION: which pooling the G2 gate means; default 'questions' (literal 'pooled')."""
    if how == "questions":
        return np.concatenate(list(per_bench.values()))
    if how == "macro":
        n = max(len(v) for v in per_bench.values())
        return np.concatenate([np.repeat(v, int(np.ceil(n / len(v))))[:n] for v in per_bench.values()])
    raise ValueError(how)


def non_inferior(point: float, lo: float, point_min: float, lo_min: float) -> bool:
    return point >= point_min and lo >= lo_min


def g2(method_by_bench: dict, full_by_bench: dict, how: str = "questions", seed: int = 0) -> dict:
    """G2 (D11): accuracy - full thinking: point >= -1 and lower 95% bound >= -2.5, pooled; also per benchmark."""
    keys = sorted(method_by_bench)
    pt, lo, hi = paired_diff(pool({k: method_by_bench[k] for k in keys}, how),
                             pool({k: full_by_bench[k] for k in keys}, how), seed=seed)
    per = {k: paired_diff(method_by_bench[k], full_by_bench[k], seed=seed) for k in keys}
    return {"pooled": (pt, lo, hi), "per_benchmark": per, "pass": non_inferior(pt, lo, -1.0, -2.5)}


def g1(lite, cap, effort, lite_tokens, effort_tokens, seed: int = 0) -> dict:
    """G1 (D11 = old rule with paired bootstrap), all arrays aligned per question on the pooled hard set.
    Go if: lite - cap >= +3 points with 95% CI excluding zero, AND lite >= effort in accuracy (point
    estimate) AND lite uses no more tokens than effort (CI lower bound of the token difference <= 0).
    The two 'at least as ... within the CI' clauses are my reading of the plan: OWNER_QUESTION."""
    d_cap = paired_diff(lite, cap, seed=seed)
    d_eff = paired_diff(lite, effort, seed=seed)
    d_tok = paired_diff(lite_tokens, effort_tokens, seed=seed, scale=1.0)
    beats_cap = d_cap[0] >= 3.0 and d_cap[1] > 0
    eff_ok = d_eff[0] >= 0.0
    tok_ok = d_tok[1] <= 0.0
    return {"vs_cap": d_cap, "vs_effort": d_eff, "token_diff_vs_effort": d_tok,
            "go": bool(beats_cap and eff_ok and tok_ok)}


def truncation_rate(finish_reasons) -> float:
    fr = list(finish_reasons)
    return sum(f == "length" for f in fr) / max(len(fr), 1)
