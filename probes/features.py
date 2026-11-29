"""Probe features (S7.1, S8.3): hidden states at the last prompt token and at thought boundaries."""
from __future__ import annotations

import numpy as np
import torch

from steer.capture import hidden_at


def prompt_features(model, prompts: list[list[int]], layers: list[int]) -> np.ndarray:
    """(N, len(layers), D): hidden state at the last prompt position (after the start-of-thinking marker)."""
    out = [hidden_at(model, torch.tensor([p]), layers, [len(p) - 1])[:, 0].numpy() for p in prompts]
    return np.stack(out)


def boundary_features(model, ids: list[int], positions: list[int], layers: list[int]) -> np.ndarray:
    """(P, len(layers), D) at the given token positions of one sequence."""
    return hidden_at(model, torch.tensor([ids]), layers, positions).permute(1, 0, 2).numpy()


def by_layer(feats: np.ndarray, layers: list[int]) -> dict:
    return {l: feats[:, i] for i, l in enumerate(layers)}
