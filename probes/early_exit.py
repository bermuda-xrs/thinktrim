"""Settled-answer probe and stop rule (S8, Component F)."""
from __future__ import annotations

import random

import numpy as np

from probes.train import sigmoid


class EarlyExit:
    """Stop when the probe is confident at two consecutive boundaries and at least k_min thoughts have passed."""

    def __init__(self, u, c: float, tau: float, k_min: int):
        self.u, self.c, self.tau, self.k_min = np.asarray(u, dtype=np.float64), float(c), tau, k_min
        self.reset()

    def reset(self):
        self.k, self.prev = 0, False

    def update(self, h) -> bool:
        self.k += 1
        settled = bool(sigmoid(self.u @ np.asarray(h, dtype=np.float64) + self.c) >= self.tau)
        stop = settled and self.prev and self.k >= self.k_min
        self.prev = settled
        return stop


def sample_boundaries(n_thoughts: int, k: int = 10, seed: int = 0) -> list[int]:
    """S8.1: up to k random boundary indices from one trace."""
    return sorted(random.Random(seed).sample(range(n_thoughts), min(k, n_thoughts)))


def early_exit_harm(correct_without: list[bool], correct_with: list[bool]) -> dict:
    """S8.6. 'of_correct': share of questions correct without early exit that become wrong (my literal reading of the
    plan); 'of_all': the same count over all questions. OWNER_QUESTION which denominator the <=1% target means."""
    pairs = list(zip(correct_without, correct_with))
    broke = sum(1 for a, b in pairs if a and not b)
    n_ok = sum(1 for a, _ in pairs if a)
    return {"of_correct": broke / max(n_ok, 1), "of_all": broke / max(len(pairs), 1), "broken": broke}
