"""Activation capture (S4.1): read layer outputs at chosen positions; keep running sums, never store everything."""
from __future__ import annotations

import torch

from tt.modelutil import decoder_layers


@torch.no_grad()
def hidden_at(model, ids: torch.Tensor, layers: list[int], positions: list[int]) -> torch.Tensor:
    """ids (1,T) -> float32 tensor (len(layers), len(positions), D); layer l = output of decoder layer l."""
    mods, got, handles = decoder_layers(model), {}, []
    pos = torch.as_tensor(positions, dtype=torch.long)

    def make(l):
        def hook(module, args, out):
            h = out[0] if isinstance(out, tuple) else out
            got[l] = h[0, pos.to(h.device)].float().cpu()
        return hook

    for l in layers:
        handles.append(mods[l - 1].register_forward_hook(make(l)))
    try:
        model(input_ids=ids.to(next(model.parameters()).device), use_cache=False, logits_to_keep=1)      # logits for ALL positions would be T x 248,320 values (32 GB at T=65k)
    finally:
        for h in handles:
            h.remove()
    return torch.stack([got[l] for l in layers])


class RunningMean:
    """Sums and counts per group; mean(group) -> (L, D). Float64 accumulation."""

    def __init__(self):
        self.sum, self.n = {}, {}

    def add(self, group: str, x: torch.Tensor) -> None:
        x = x.double()
        if x.dim() == 2:                      # (L, D) -> one position
            x = x.unsqueeze(1)
        s = x.sum(1)
        self.sum[group] = self.sum.get(group, 0) + s
        self.n[group] = self.n.get(group, 0) + x.shape[1]

    def mean(self, group: str) -> torch.Tensor:
        return (self.sum[group] / self.n[group]).float()

    def count(self, group: str) -> int:
        return self.n.get(group, 0)


class BoundaryStats:
    """S6.1 accumulator: boundary hidden states by thought label; also the mean norm m_l."""

    def __init__(self):
        self.rm = RunningMean()

    def add(self, h: torch.Tensor, labels: list[str]) -> None:
        """h (L, P, D) at P boundary positions; labels[i] in {execution, reflection, transition}."""
        for i, lab in enumerate(labels):
            self.rm.add("exec" if lab == "execution" else "refl", h[:, i])
            self.rm.add("norm", h[:, i].norm(dim=-1, keepdim=True))
