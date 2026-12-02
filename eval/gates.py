"""Gate helpers (S5.1, S5.4, S9.3): matched token cap, nearest effort level, gate report text.
A gate report is only a report: the owner decides in writing (R2)."""
from __future__ import annotations

import numpy as np


def matched_cap(think_lens, target_mean: float) -> tuple[int, float]:
    """S5.1: the cap N whose mean thinking tokens, mean(min(len, N)), is closest to the target (bisection; monotone in N)."""
    lens = np.asarray(think_lens, dtype=float)
    lo, hi = 1, int(lens.max())
    while lo < hi:
        mid = (lo + hi) // 2
        if np.minimum(lens, mid).mean() < target_mean:
            lo = mid + 1
        else:
            hi = mid
    best = min((lo - 1, lo), key=lambda n: abs(np.minimum(lens, max(n, 1)).mean() - target_mean))
    n = max(best, 1)
    return n, float(np.minimum(lens, n).mean())


def nearest_effort(effort_mean_tokens: dict, target: float) -> str:
    return min(effort_mean_tokens, key=lambda k: abs(effort_mean_tokens[k] - target))


def _fmt(t) -> str:
    return f"{t[0]:+.2f} ({t[1]:+.2f} to {t[2]:+.2f})"


def g1_markdown(res: dict, cap_n: int, cap_tokens: float, effort: str, lite_tokens: float, effort_tokens: float) -> str:
    c = res["checks"]
    r = res["token_ratio_vs_effort"]
    return "\n".join([
        "# Gate G1 report", "",
        f"**Machine result: {'GO' if res['go'] else 'NOT GO'}.** The decision is the owner's, in writing (R2).", "",
        "| check | result | rule |", "|---|---|---|",
        f"| Lite - token cap (N={cap_n}, {cap_tokens:.0f} thinking tokens vs Lite {lite_tokens:.0f}) | {_fmt(res['vs_cap'])} points | >= +3, CI excludes 0: {'pass' if c['beats_cap'] else 'FAIL'} |",
        f"| Lite - effort '{effort}' ({effort_tokens:.0f} tokens) | {_fmt(res['vs_effort'])} points | point >= -1, lower bound >= -2.5: {'pass' if c['effort_non_inferior'] else 'FAIL'} |",
        f"| thinking tokens, Lite / effort | {r[0]:.3f} ({r[1]:.3f} to {r[2]:.3f}) | point <= 1 and upper bound <= 1.05: {'pass' if c['tokens_ok'] else 'FAIL'} |", "",
        "Pooled hard set = AIME 2024+2025 and LiveCodeBench, paired bootstrap over questions. Truncated answers count as wrong for every method.", ""])


def g2_markdown(res: dict, early_exit_harm: dict, truncation: dict) -> str:
    pt, lo, hi = res["equal_weight"]
    lines = ["# Gate G2 report", "",
             f"**Machine result: {'PASS' if res['pass'] else 'FAIL'}** (equal-weight change {_fmt(res['equal_weight'])} points; rule: point >= -1 and lower bound >= -2.5). The decision is the owner's, in writing (R2).", "",
             f"Merged-pile change: {_fmt(res['merged'])} points.", "",
             "| test | change vs full thinking (points) | truncated % |", "|---|---|---|"]
    lines += [f"| {k} | {_fmt(v)} | {truncation.get(k, float('nan')) * 100:.1f} |" for k, v in res["per_benchmark"].items()]
    if res["flagged"]:
        lines += ["", f"**FLAG: these tests drop by more than 3 points: {', '.join(res['flagged'])}** (flagged even if G2 passes)."]
    lines += ["", f"Early-exit harm: {early_exit_harm['of_correct'] * 100:.2f}% of questions right without early exit turned wrong "
              f"({early_exit_harm['broken']} questions); {early_exit_harm['fixed']} questions turned from wrong to right. Target <= 1%.", ""]
    return "\n".join(lines)


G1_METHODS = ["full-thinking", "token-cap", "reasoning_effort", "constant-vector", "full", "baked-B1", "baked-B2"]


def timed_generate(backend, prompts, sampling: dict, steerer=None):
    """Wall-clock seconds PER ANSWER: one prompt at a time, so no batching hides per-answer latency. Use the same engine,
    hardware and prompt subset for every method. Returns [(Gen, seconds)]."""
    import time
    out = []
    for i, p in enumerate(prompts):
        sp = {**sampling, "seed": sampling["seed"] + i} if sampling.get("seed") is not None else sampling
        t = time.perf_counter()
        g = backend.generate([p], sp, steerer=steerer)[0]
        out.append((g, time.perf_counter() - t))
    return out


def comparison_table(rows: list[dict]) -> str:
    """rows: {method, qid, correct, think_tokens, finish, latency_s (only on the timed subset)}. One line per method."""
    from eval import stats
    order = {m: i for i, m in enumerate(G1_METHODS)}
    lines = ["| method | accuracy % (95% CI) | mean thinking tokens | truncated % | wall-clock s per answer (timed answers) |", "|---|---|---|---|---|"]
    for m in sorted({r["method"] for r in rows}, key=lambda x: (order.get(x, 99), x)):
        rs = [r for r in rows if r["method"] == m]
        acc, lo, hi = stats.ci(stats.per_question(rs)[1])
        lat = [r["latency_s"] for r in rs if r.get("latency_s") is not None]
        wall = f"{np.mean(lat):.1f} ({len(lat)})" if lat else "not measured"
        lines.append(f"| {m} | {acc:.1f} ({lo:.1f}-{hi:.1f}) | {np.mean([r['think_tokens'] for r in rs]):.0f} | "
                     f"{100 * stats.truncation_rate(r['finish'] for r in rs):.1f} | {wall} |")
    return "\n".join(lines)
