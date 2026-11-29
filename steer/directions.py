"""Steering directions (Component C)."""
from __future__ import annotations

import torch


def select_pairs(correct: dict, min_ratio: float = 1.5) -> dict:
    """S4.2. correct: qid -> list of (n_tokens, trace_id) for CORRECT traces only.
    Returns qid -> (shortest_trace_id, longest_trace_id) for questions with >= 2 correct traces
    whose lengths differ by min_ratio or more."""
    out = {}
    for q, tr in correct.items():
        if len(tr) < 2:
            continue
        lo, hi = min(tr), max(tr)
        if lo[0] > 0 and hi[0] / lo[0] >= min_ratio:
            out[q] = (lo[1], hi[1])
    return out


def constant_direction(mean_short: torch.Tensor, mean_long: torch.Tensor) -> torch.Tensor:
    """Lite tier: v(l) = mean h(q + shortest) - mean h(q + longest), shape (L, D)."""
    return mean_short - mean_long


def gated_direction(mean_exec: torch.Tensor, mean_refl: torch.Tensor):
    """Full tier: S(l) = exec - (reflection + transition); returns (unit s_hat (L,D), raw S)."""
    S = mean_exec - mean_refl
    return S / S.norm(dim=-1, keepdim=True).clamp_min(1e-12), S
