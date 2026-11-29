"""Endless update rules (Section 5.2, 5.4, D11). Accuracy differences are in POINTS (new - old on the fixed test set)."""
from __future__ import annotations

import numpy as np


def accept_update(diff_point: float, diff_lo: float, tokens_new: float, tokens_old: float,
                  point_min: float = -0.5, lo_min: float = -2.5) -> tuple[bool, str]:
    """Apply only if point >= -0.5, lower 95% bound >= -2.5, and tokens do not rise (D11)."""
    if diff_point < point_min:
        return False, f"accuracy point estimate {diff_point:.2f} < {point_min}"
    if diff_lo < lo_min:
        return False, f"lower 95% bound {diff_lo:.2f} < {lo_min}"
    if tokens_new > tokens_old:
        return False, f"tokens rose {tokens_old:.0f} -> {tokens_new:.0f}"
    return True, "ok"


def reward(correct: bool, tokens: float, tokens_full: float, lam: float) -> float:
    """R = c - lambda * tokens / tokens_full. lambda is a TODO design value (tuned in S13)."""
    return float(correct) - lam * tokens / tokens_full


def clamp_step(old: float, new: float, frac: float = 0.10) -> float:
    """A setting changes by at most +-10% of its old value per update."""
    lo, hi = sorted((old * (1 - frac), old * (1 + frac)))
    return float(min(max(new, lo), hi))


def blend_direction(s_old, s_batch, eta: float = 0.1):
    s = (1 - eta) * np.asarray(s_old, dtype=np.float64) + eta * np.asarray(s_batch, dtype=np.float64)
    return s / np.linalg.norm(s)
