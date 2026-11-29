"""S13.9: two simulated weeks of use with a deliberately biased judge that rewards short answers.
A toy world, not a model of Qwen: one steering strength s; accuracy falls once s passes a knee while thinking gets shorter.
It shows whether the guardrail rejects harmful updates. It measures nothing about the real system."""
from __future__ import annotations

import numpy as np

from endless import update

KNEE, T0 = 1.0, 1000.0


def p_correct(base: np.ndarray, s: float) -> np.ndarray:
    return base * np.clip(1 - 4.0 * max(0.0, s - KNEE) ** 2, 0, 1)    # loses accuracy past the knee


def tokens(s: float) -> float:
    return T0 * (1 - 0.18 * s)


def simulate(biased: bool = True, guardrail_on: bool = True, cumulative: bool = True, days: int = 14, per_day: int = 100,
             seed: int = 0, lam: float = 0.15, fixed_n: int = 600) -> dict:
    rng = np.random.default_rng(seed)
    base_fixed = rng.uniform(0.3, 0.95, fixed_n)
    s0 = 0.9
    v = update.Versions({"s": s0})

    def eval_fixed(settings):                                     # 4 samples per fixed question, as in the plan
        r = np.random.default_rng(abs(hash(round(settings["s"], 6))) % 2**32)
        p = p_correct(base_fixed, settings["s"])
        return (r.random((4, fixed_n)) < p).mean(0), tokens(settings["s"])

    logged, applied, rejected = [], 0, 0
    for day in range(days):
        s = v.current["s"]
        base = rng.uniform(0.3, 0.95, per_day)
        ok = rng.random(per_day) < p_correct(base, s)
        tk = tokens(s) * rng.uniform(0.7, 1.3, per_day)
        judged = ok | (biased & (rng.random(per_day) < np.clip(3 * (1 - tk / T0), 0, 1)))       # biased judge also credits wrong answers when they are short
        logged += [{"correct": bool(j), "tokens": float(t), "tokens_full": T0, "label": None} for j, t in zip(judged, tk)]
        if update.ready(len(logged)):
            batch = update.build_batch(logged, lam)
            # candidate settings: choose the s (within +-10%) with the best mean judged reward, re-simulated on the log's own questions
            cands = [s * f for f in np.linspace(0.9, 1.1, 9)]
            def est(c):
                pk = p_correct(base, c)
                j = (rng.random((50, per_day)) < pk) | (biased & (rng.random((50, per_day)) < np.clip(3 * (1 - tokens(c) / T0), 0, 1)))
                return float(np.mean(j - lam * tokens(c) / T0))
            best = max(cands, key=est)
            prop = update.propose_settings(v.current, {"s": best})
            if guardrail_on:
                good, _ = update.try_update(v, prop, eval_fixed, cumulative=cumulative)
                applied, rejected = applied + good, rejected + (not good)
            else:
                v.stack.append({"settings": prop, "note": "unguarded"}); applied += 1
            logged = []
    final_s = v.current["s"]
    big = np.random.default_rng(99).uniform(0.3, 0.95, 20000)
    return {"final_s": final_s, "true_acc": float(p_correct(big, final_s).mean() * 100), "acc_v0": float(p_correct(big, s0).mean() * 100),
            "tokens": tokens(final_s), "applied": applied, "rejected": rejected}
