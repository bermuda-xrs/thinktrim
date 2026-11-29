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


def non_inferior(point: float, lo: float, point_min: float, lo_min: float) -> bool:
    return point >= point_min and lo >= lo_min


def ratio_ci(a, b, n_boot: int = 10000, seed: int = 0):
    """Paired bootstrap of mean(a) / mean(b) over the same questions: (point, lo95, hi95)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng, n = np.random.default_rng(seed), len(a)
    out = np.empty(n_boot)
    step = max(1, 4_000_000 // max(n, 1))
    for i in range(0, n_boot, step):
        idx = rng.integers(0, n, (min(step, n_boot - i), n))
        out[i:i + idx.shape[0]] = a[idx].mean(1) / b[idx].mean(1)
    return a.mean() / b.mean(), np.percentile(out, 2.5), np.percentile(out, 97.5)


def g2(method_by_bench: dict, full_by_bench: dict, seed: int = 0, flag_drop: float = 3.0) -> dict:
    """G2 (owner, 29 Nov 2026). Each test gets equal weight: the accuracy change is the average of the per-test
    changes (points), bootstrapped independently WITHIN each test. Pass if point >= -1 and lower 95% bound >= -2.5.
    Also reported: the merged-pile number, every test alone, and a flag for any single test that drops more than
    `flag_drop` points (even if G2 passes)."""
    keys = sorted(method_by_bench)
    boots = [_boot(np.asarray(method_by_bench[k], float) - np.asarray(full_by_bench[k], float), 10000, seed + i) * 100
             for i, k in enumerate(keys)]
    avg = np.mean(boots, axis=0)
    per = {k: paired_diff(method_by_bench[k], full_by_bench[k], seed=seed) for k in keys}
    pt = float(np.mean([v[0] for v in per.values()]))
    lo, hi = float(np.percentile(avg, 2.5)), float(np.percentile(avg, 97.5))
    merged = paired_diff(np.concatenate([method_by_bench[k] for k in keys]), np.concatenate([full_by_bench[k] for k in keys]), seed=seed)
    return {"equal_weight": (pt, lo, hi), "merged": merged, "per_benchmark": per,
            "flagged": [k for k, v in per.items() if v[0] < -flag_drop], "pass": non_inferior(pt, lo, -1.0, -2.5)}


def g1(lite, cap, effort, lite_tokens, effort_tokens, seed: int = 0) -> dict:
    """G1 (owner, 29 Nov 2026), arrays aligned per question on the pooled hard set (AIME + LiveCodeBench).
    Go only if ALL hold:
      1. lite - token cap >= +3 points with the 95% CI excluding zero (paired bootstrap);
      2. lite - effort setting is non-inferior: point >= -1 and lower 95% bound >= -2.5;
      3. tokens vs the effort setting: mean thinking tokens at or below it (point estimate, ratio <= 1) AND the
         upper 95% bound of the ratio is at most 1.05 (no more than 5% above)."""
    d_cap = paired_diff(lite, cap, seed=seed)
    d_eff = paired_diff(lite, effort, seed=seed)
    tok = ratio_ci(lite_tokens, effort_tokens, seed=seed)
    ok_cap = d_cap[0] >= 3.0 and d_cap[1] > 0
    ok_eff = non_inferior(d_eff[0], d_eff[1], -1.0, -2.5)
    ok_tok = tok[0] <= 1.0 and tok[2] <= 1.05
    return {"vs_cap": d_cap, "vs_effort": d_eff, "token_ratio_vs_effort": tok,
            "checks": {"beats_cap": bool(ok_cap), "effort_non_inferior": bool(ok_eff), "tokens_ok": bool(ok_tok)},
            "go": bool(ok_cap and ok_eff and ok_tok)}


def truncation_rate(finish_reasons) -> float:
    fr = list(finish_reasons)
    return sum(f == "length" for f in fr) / max(len(fr), 1)
