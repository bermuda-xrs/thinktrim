"""Endless update pipeline (S13.6-S13.8, Section 5.1-5.2). Pure logic; no GPU. Shadow runs and fixed-set evaluation are supplied by the caller.

Guardrail (D11, owner): an update is applied only if the accuracy change on the FIXED set (paired bootstrap) has point >= -0.5,
lower 95% bound >= -2.5, and tokens do not rise. ADDITION (not in D11; owner to confirm): the same test is also run against
the ORIGINAL version (v0) with the looser G2 bounds (point >= -1, lower >= -2.5), because many small accepted steps can
add up to a large loss that no single step shows (see endless/simulate.py)."""
from __future__ import annotations

import numpy as np

from endless import guardrail
from eval import stats

MIN_NEW = 200          # labelled answers since the last update
MIN_DIRECTION = 1000   # labelled answers before the direction itself may change


def shadow_label(same: bool, checkable: bool, steered_ok: bool | None = None, reference_ok: bool | None = None) -> str:
    """Section 5.1 table."""
    if same:
        return "good"
    if not checkable:
        return "disagreement"
    if steered_ok and not reference_ok:
        return "steered_wins"
    if reference_ok and not steered_ok:
        return "reference_wins"
    return "both_wrong" if not steered_ok else "good"


def build_batch(records: list[dict], lam: float, disagreement_weight: float = 0.25) -> list[dict]:
    """records: {correct, tokens, tokens_full, label}. Drops both-wrong (knowledge problems); adds reward R and a weight."""
    out = []
    for r in records:
        if r.get("label") == "both_wrong":
            continue
        w = disagreement_weight if r.get("label") == "disagreement" else 1.0
        out.append({**r, "reward": guardrail.reward(bool(r["correct"]), r["tokens"], r["tokens_full"], lam), "weight": w})
    return out


def propose_settings(old: dict, candidate: dict, frac: float = 0.10) -> dict:
    """Each setting moves at most +-10% per update."""
    return {k: guardrail.clamp_step(old[k], candidate[k], frac) if isinstance(old[k], (int, float)) else old[k] for k in old}


def ready(n_new_labelled: int) -> bool:
    return n_new_labelled >= MIN_NEW


def direction_ready(n_total_labelled: int) -> bool:
    return n_total_labelled >= MIN_DIRECTION


class Versions:
    """Applied versions with one-click rollback. Each entry: {'settings': ..., 'note': ...}."""

    def __init__(self, settings: dict):
        self.stack = [{"settings": dict(settings), "note": "v0 original"}]
        self.log: list[str] = []

    @property
    def current(self) -> dict:
        return self.stack[-1]["settings"]

    def rollback(self) -> dict:
        if len(self.stack) > 1:
            self.stack.pop()
        return self.current


def try_update(v: Versions, proposal: dict, eval_fixed, cumulative: bool = True) -> tuple[bool, str]:
    """eval_fixed(settings) -> (per-question accuracy array in [0,1], mean thinking tokens), on the SAME fixed questions."""
    acc_old, tok_old = eval_fixed(v.current)
    acc_new, tok_new = eval_fixed(proposal)
    pt, lo, _ = stats.paired_diff(acc_new, acc_old)
    ok, why = guardrail.accept_update(pt, lo, tok_new, tok_old)
    if ok and cumulative and len(v.stack) > 1:
        acc0, _ = eval_fixed(v.stack[0]["settings"])
        pt0, lo0, _ = stats.paired_diff(acc_new, acc0)
        if not stats.non_inferior(pt0, lo0, -1.0, -2.5):
            ok, why = False, f"cumulative loss vs v0: {pt0:.2f} points (lower bound {lo0:.2f})"
    if ok:
        v.stack.append({"settings": dict(proposal), "note": f"v{len(v.stack)}"})
    v.log.append(("applied " if ok else "rejected ") + why)
    return ok, why
