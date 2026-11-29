"""S6.1: gated-steering statistics from labelled traces: direction s_hat(l) and typical size m_l at thought boundaries."""
from __future__ import annotations

import torch

from steer.capture import BoundaryStats, hidden_at
from steer.directions import gated_direction


def gated_stats(model, traces: list[dict], layers: list[int]) -> BoundaryStats:
    """traces: {prompt_ids, think_ids, thoughts: [{'e': index of the boundary token inside think_ids, 'label': str}]}
    (the shape written by prep.s3_build.label_rows plus the ids). Running sums only; nothing is stored."""
    bs = BoundaryStats()
    for t in traces:
        if not t["thoughts"]:
            continue
        pos = [len(t["prompt_ids"]) + th["e"] for th in t["thoughts"]]
        ids = torch.tensor([t["prompt_ids"] + t["think_ids"]])
        bs.add(hidden_at(model, ids, layers, pos), [th["label"] for th in t["thoughts"]])
    return bs


def finish(bs_list: list[BoundaryStats]):
    """Pool domains with EQUAL weight (average of per-domain group means), then S(l) = exec - (reflection+transition).
    Returns (s_hat (L,D) unit vectors, m (L,) mean boundary norm)."""
    mean = lambda g: torch.stack([b.rm.mean(g) for b in bs_list]).mean(0)
    s_hat, _ = gated_direction(mean("exec"), mean("refl"))
    return s_hat, mean("norm")[:, 0]
