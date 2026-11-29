"""Optuna two-objective search (S4.5, S10.1) and preset selection (S10.2). Accuracy is in POINTS (0-100)."""
from __future__ import annotations

import optuna

from tt.common import load

LIMITS = {"safe": 0.5, "balanced": 1.0, "fast": 3.0}     # max dev accuracy loss in points vs full thinking


def _rng(name):
    c = load("search_space.json")[name]
    return c["lo"], c["hi"]


def lite_space(n_layers: int):
    d0, d1 = _rng("layer_depth_frac")
    g0, g1 = _rng("lite_gamma")

    def suggest(trial):
        la = trial.suggest_int("la", max(2, int(d0 * n_layers)), int(d1 * n_layers))      # layer 1 is not llama.cpp-exportable
        lb = trial.suggest_int("lb", la, int(d1 * n_layers))
        return {"la": la, "lb": lb, "gamma": trial.suggest_float("gamma", g0, g1)}
    return suggest


def full_space(n_layers: int):
    d0, d1 = _rng("layer_depth_frac")
    (a0, a1), (b0, b1), (t0, t1), (k0, k1) = _rng("gamma_min"), _rng("gamma_max"), _rng("tau"), _rng("k_min")

    def suggest(trial):
        la = trial.suggest_int("la", max(1, int(d0 * n_layers)), int(d1 * n_layers))
        lb = trial.suggest_int("lb", la, int(d1 * n_layers))
        gmin = trial.suggest_float("gamma_min", a0, a1)
        return {"la": la, "lb": lb, "gamma_min": gmin, "gamma_max": trial.suggest_float("gamma_max", max(gmin, b0), max(gmin, b1)),
                "tau": trial.suggest_float("tau", t0, t1), "k_min": trial.suggest_int("k_min", k0, k1)}
    return suggest


def search(evaluate, suggest, n_trials: int, seed: int = 0) -> list[dict]:
    """evaluate(theta) -> (accuracy_points, mean_thinking_tokens). Maximise accuracy, minimise tokens.
    Returns the Pareto front as [{theta, acc, tokens}]."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(directions=["maximize", "minimize"], sampler=optuna.samplers.TPESampler(seed=seed))

    def objective(trial):
        theta = suggest(trial)
        acc, tokens = evaluate(theta)
        trial.set_user_attr("theta", theta)
        return acc, tokens

    study.optimize(objective, n_trials=n_trials)
    return [{"theta": t.user_attrs["theta"], "acc": t.values[0], "tokens": t.values[1]} for t in study.best_trials]


def keep_within(front: list[dict], full_acc: float, margin: float = 1.0) -> list[dict]:
    return [p for p in front if p["acc"] >= full_acc - margin]


def pick_presets(front: list[dict], full_acc: float, limits: dict = LIMITS) -> dict:
    """Safe / Balanced / Fast: fewest tokens among points within `limit` points of full thinking, chosen by the
    dev-set point estimate (D11). None means no setting qualifies (S10: stop and ask)."""
    out = {}
    for name, lim in limits.items():
        ok = [p for p in front if p["acc"] >= full_acc - lim]
        out[name] = min(ok, key=lambda p: (p["tokens"], -p["acc"])) if ok else None
    return out
