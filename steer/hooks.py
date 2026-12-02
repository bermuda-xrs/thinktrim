"""Steering hook: adds vectors to decoder-layer outputs.

mode="all"   Lite tier: add gamma * vectors[l] at every position (D12: whether prompt tokens are
             included must match llama.cpp; `apply_to_prompt` is TODO(S4.6) until confirmed there).
mode="gated" Full tier: add gamma * scales[l] * vectors[l] only at boundary tokens that are
             generated inside the thinking block (never the prompt, never the answer).

gamma may be a float or a (B,) tensor (per-row adaptive strength).
Layer index l is 1-based: output of decoder layer l == layers[l-1].
"""
from __future__ import annotations

import torch

from tt.modelutil import decoder_layers, input_module


def _cache_len(cache) -> int:
    try:
        return int(cache.get_seq_length())
    except Exception:
        return -1


class Steerer:
    def __init__(self, model, vectors: dict, gamma=1.0, mode: str = "all", scales: dict | None = None,
                 apply_to_prompt: bool = True, boundary_ids=(), think_start: int | None = None,
                 think_end: int | None = None):
        assert mode in ("all", "gated")
        self.model, self.mode = model, mode
        self.vec = {int(l): v for l, v in vectors.items()}
        self.scale = {int(l): float(s) for l, s in (scales or {}).items()}
        self.gamma, self.apply_to_prompt = gamma, apply_to_prompt
        self.boundary = torch.as_tensor(sorted(set(int(b) for b in boundary_ids)), dtype=torch.long)
        self.start, self.end = think_start, think_end
        self.steered_positions = 0           # for tests: positions that received a vector (layer-1 count)
        self._handles, self._mask, self._in_think = [], None, None

    # -- state ------------------------------------------------------------------------------
    def _scan(self, ids: torch.Tensor) -> torch.Tensor:
        """in_think per row after a prompt: last <think> comes after last </think>."""
        if self.start is None:
            return torch.zeros(ids.shape[0], dtype=torch.bool)
        ids = ids.cpu()
        idx = torch.arange(ids.shape[1]).expand_as(ids)
        ls = torch.where(ids == self.start, idx, torch.full_like(idx, -1)).max(1).values
        le = torch.where(ids == self.end, idx, torch.full_like(idx, -1)).max(1).values if self.end is not None \
            else torch.full_like(ls, -1)
        return ls > le

    def _pre(self, module, args, kwargs):
        ids = kwargs.get("input_ids", args[0] if args else None)
        if ids is None:
            raise ValueError("Steerer needs input_ids (not inputs_embeds)")
        n = _cache_len(kwargs.get("past_key_values", kwargs.get("cache")))  # HF 5 renames the kwarg to `cache`
        prefill = n == 0 or (n == -1 and ids.shape[1] > 1)
        B, T = ids.shape
        if prefill:
            self._in_think = self._scan(ids)
        if self.mode == "all":
            self._mask = torch.full((B, T), (not prefill) or self.apply_to_prompt, dtype=torch.bool)
        else:
            m = torch.zeros(B, T, dtype=torch.bool)
            if not prefill:
                for t in range(T):
                    tok = ids[:, t]
                    m[:, t] = torch.isin(tok, self.boundary.to(ids.device)).cpu() & self._in_think
                    if self.end is not None:
                        self._in_think = self._in_think & (tok != self.end).cpu()
                    if self.start is not None:
                        self._in_think = self._in_think | (tok == self.start).cpu()
            self._mask = m
        self.steered_positions += int(self._mask.sum())

    def _layer_hook(self, l):
        def hook(module, args, out):
            h = out[0] if isinstance(out, tuple) else out
            g = self.gamma
            if torch.is_tensor(g):
                g = g.to(h.device, h.dtype).view(-1, 1, 1)
            vec = (self.vec[l] * self.scale.get(l, 1.0)).to(h.device, h.dtype)
            delta = self._mask.to(h.device).unsqueeze(-1).to(h.dtype) * (g * vec)
            h2 = h + delta
            return (h2, *out[1:]) if isinstance(out, tuple) else h2
        return hook

    # -- context manager --------------------------------------------------------------------
    def __enter__(self):
        self._handles.append(input_module(self.model).register_forward_pre_hook(self._pre, with_kwargs=True))
        layers = decoder_layers(self.model)
        for l in self.vec:
            self._handles.append(layers[l - 1].register_forward_hook(self._layer_hook(l)))
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles.clear()
