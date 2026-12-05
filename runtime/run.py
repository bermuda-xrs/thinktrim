"""Full-tier runtime algorithm of plan Section 3 (batch size 1, Hugging Face + hooks).

difficulty probe at the last prompt token -> gamma(q); gated steering at boundary tokens inside <think>;
settled probe at boundaries -> early exit (append end-of-thinking); answer generated unsteered.
CPU-tested on a tiny random model only. The OpenAI-compatible server and the llama.cpp route (S11.2/S11.3, D6) are NOT written.
"""
from __future__ import annotations

import copy

import numpy as np
import torch

from probes.early_exit import EarlyExit
from probes.train import gamma_for, p_hard
from steer.hooks import Steerer
from tt.modelutil import decoder_layers, reset_state


def _scalar(x) -> float:
    """safetensors stores scalars as 1-element arrays."""
    return float(np.asarray(x).reshape(-1)[0])


class ThinkTrimRuntime:
    def __init__(self, model, ids: dict, tensors: dict, theta: dict, lp: int, ls: int, boundary_ids):
        """ids: think_start, think_end, end_marker (token ids of "\\n</think>\\n\\n"), eos (list).
        tensors: s_hat.{l}, m.{l}, diff_w, diff_b, settled_u, settled_c. theta: la, lb, gamma_min, gamma_max, tau, k_min.
        theta mode "all" (the Lite tier) instead adds gamma * vector at every position, with no probes and no early exit."""
        self.model, self.ids, self.theta, self.lp, self.ls = model, ids, theta, lp, ls
        self.boundary = set(int(b) for b in boundary_ids)
        la, lb = theta["la"], theta["lb"]
        self.vectors = {l: torch.as_tensor(tensors[f"s_hat.{l}"]) for l in range(la, lb + 1)}
        self.scales = {l: _scalar(tensors[f"m.{l}"]) for l in range(la, lb + 1)}
        self.diff = {"w": np.asarray(tensors["diff_w"]), "b": _scalar(tensors["diff_b"])}
        self.exit = EarlyExit(tensors["settled_u"], _scalar(tensors["settled_c"]), theta["tau"], theta["k_min"])

    @torch.no_grad()
    def generate(self, prompt: list[int], max_new_tokens: int, temperature: float = 0.0, top_p: float = 0.95,
                 top_k: int = 20, seed: int = 0, on_token=None) -> dict:
        m, ids = self.model, self.ids
        reset_state(m)                                  # see tt.modelutil.reset_state
        layers, cap = decoder_layers(m), {}
        gen = torch.Generator().manual_seed(seed)
        constant = self.theta.get("mode") == "all"
        steer = Steerer(m, self.vectors, gamma=self.theta["gamma"] if constant else 0.0, mode="all" if constant else "gated",
                        scales=self.scales, boundary_ids=self.boundary, think_start=ids["think_start"], think_end=ids["think_end"])
        self.exit.reset()
        with steer:                                     # registered first, so probes below see steered activations
            hs = [layers[self.lp - 1].register_forward_hook(lambda mod, a, o: cap.__setitem__("lp", (o[0] if isinstance(o, tuple) else o)[0, -1].float().cpu().numpy())),
                  layers[self.ls - 1].register_forward_hook(lambda mod, a, o: cap.__setitem__("ls", (o[0] if isinstance(o, tuple) else o)[0, -1].float().cpu().numpy()))]
            dev = next(m.parameters()).device
            try:
                out = m(input_ids=torch.tensor([prompt], device=dev), use_cache=True, logits_to_keep=1)   # prefill: never steered in gated mode
                ph = p_hard(cap["lp"], self.diff)
                if not constant:
                    steer.gamma = gamma_for(ph, self.theta["gamma_min"], self.theta["gamma_max"])
                past, logits = out.past_key_values, out.logits[0, -1]
                in_think = self._open(prompt)
                out_ids, forced, early, k = [], [], False, 0
                for _ in range(max_new_tokens):
                    tok = forced.pop(0) if forced else self._sample(logits.float().cpu(), temperature, top_p, top_k, gen)
                    out_ids.append(tok)
                    if on_token:
                        on_token(tok)
                    if tok in ids["eos"] or len(out_ids) == max_new_tokens:     # nothing follows: no decision left to take
                        break
                    out = m(input_ids=torch.tensor([[tok]], device=dev), past_key_values=past, use_cache=True)
                    past, logits = out.past_key_values, out.logits[0, -1]
                    if tok == ids["think_end"]:
                        in_think = False
                    elif in_think and tok in self.boundary and not early and not constant:
                        k += 1
                        if self.exit.update(cap["ls"]):
                            early, forced = True, list(ids["end_marker"])
            finally:
                for h in hs:
                    h.remove()
        return {"ids": out_ids, "early_exit": early, "gamma": steer.gamma, "p_hard": ph, "thoughts": k}

    def plain(self) -> "ThinkTrimRuntime":
        """The same model with the edition switched off: no steering, no early exit."""
        other = copy.copy(self)
        other.theta = {**self.theta, "mode": "gated", "gamma_min": 0.0, "gamma_max": 0.0}
        other.exit = EarlyExit(self.exit.u, self.exit.c, 2.0, self.exit.k_min)
        return other

    @torch.no_grad()
    def generate_batch(self, prompts: list[list[int]], max_new_tokens: int, temperature: float = 0.0, top_p: float = 0.95,
                       top_k: int = 20, seed: int = 0, presence_penalty: float = 0.0, on_answer=None) -> list[dict]:
        """The same algorithm for many prompts at once, through HF generate (left-padded). Per row: its own difficulty gamma,
        its own thought count and settled probe; an early exit forces that row's next tokens to the end-of-thinking marker.
        on_answer(row, result) is called the moment each row ends."""
        from transformers import LogitsProcessor, LogitsProcessorList
        m, ids, rt = self.model, self.ids, self
        reset_state(m)
        dev, layers, cap = next(m.parameters()).device, decoder_layers(m), {}
        T, pad = max(map(len, prompts)), ids["eos"][-1]
        if pad >= m.get_input_embeddings().num_embeddings:      # tiny test models: the real pad id is outside their vocabulary
            pad = 0
        x = torch.tensor([[pad] * (T - len(p)) + p for p in prompts], device=dev)
        att = torch.tensor([[0] * (T - len(p)) + [1] * len(p) for p in prompts], device=dev)
        steer = Steerer(m, self.vectors, gamma=0.0, mode="gated", scales=self.scales, boundary_ids=self.boundary,
                        think_start=ids["think_start"], think_end=ids["think_end"])
        rows = [{"exit": EarlyExit(rt.exit.u, rt.exit.c, rt.exit.tau, rt.exit.k_min), "in_think": rt._open(p), "forced": [],
                 "early": False, "k": 0} for p in prompts]

        sent: set = set()

        def result(i, g):
            r = rows[i]
            end = next((j for j, t in enumerate(g) if t in ids["eos"]), None)
            return {"ids": g if end is None else g[:end + 1], "finish": "length" if end is None else "stop",
                    "early_exit": r["early"], "gamma": r["gamma"], "p_hard": r["p_hard"], "thoughts": r["k"]}

        class Control(LogitsProcessor):
            first = True
            seen = None

            def __call__(self, input_ids, scores):
                if self.first:                                  # after the prefill: each row's strength from the difficulty probe
                    self.first = False
                    for r, h in zip(rows, cap["lp"]):
                        r["p_hard"] = p_hard(h, rt.diff)
                        r["gamma"] = gamma_for(r["p_hard"], rt.theta["gamma_min"], rt.theta["gamma_max"])
                    steer.gamma = torch.tensor([r["gamma"] for r in rows])
                else:                                           # input_ids[:, -1] is the token the last forward just processed
                    for i, (r, tok) in enumerate(zip(rows, input_ids[:, -1].tolist())):
                        if tok == ids["think_end"]:
                            r["in_think"] = False
                        elif r["in_think"] and tok in rt.boundary and not r["early"]:
                            r["k"] += 1
                            if r["exit"].update(cap["ls"][i]):
                                r["early"], r["forced"] = True, list(ids["end_marker"])
                if input_ids.shape[1] > T:
                    last = input_ids[:, -1:]
                    if presence_penalty:                        # -penalty on every token already generated in that answer
                        if self.seen is None:
                            self.seen = torch.zeros_like(scores, dtype=torch.bool)
                        self.seen.scatter_(1, last, True)
                        scores = scores - presence_penalty * self.seen.to(scores.dtype)
                    if on_answer:
                        for i, tok in enumerate(last[:, 0].tolist()):
                            if tok in ids["eos"] and i not in sent:
                                sent.add(i)
                                on_answer(i, result(i, input_ids[i, T:].tolist()))
                for i, r in enumerate(rows):
                    if r["forced"]:
                        t = r["forced"].pop(0)
                        scores[i] = float("-inf")
                        scores[i, t] = 0.0
                return scores

        def keep(name):
            def hook(mod, a, o):
                if name == "ls" or name not in cap:             # "lp" is read at the prefill only
                    cap[name] = (o[0] if isinstance(o, tuple) else o)[:, -1].float().cpu().numpy()
            return hook

        torch.manual_seed(seed)
        kw = dict(do_sample=temperature > 0, max_new_tokens=max_new_tokens, eos_token_id=ids["eos"], pad_token_id=pad,
                  logits_processor=LogitsProcessorList([Control()]))
        if temperature > 0:
            kw.update(temperature=temperature, top_p=top_p, top_k=top_k)
        with steer:                                             # registered first, so the probe hooks see steered activations
            hs = [layers[self.lp - 1].register_forward_hook(keep("lp")), layers[self.ls - 1].register_forward_hook(keep("ls"))]
            try:
                gen = m.generate(input_ids=x, attention_mask=att, **kw)[:, T:].tolist()
            finally:
                for h in hs:
                    h.remove()
        out = [result(i, g) for i, g in enumerate(gen)]
        if on_answer:
            for i, o in enumerate(out):
                if i not in sent:
                    on_answer(i, o)
        return out

    def _open(self, prompt):
        s, e = self.ids["think_start"], self.ids["think_end"]
        ls = max((i for i, t in enumerate(prompt) if t == s), default=-1)
        le = max((i for i, t in enumerate(prompt) if t == e), default=-1)
        return ls > le

    @staticmethod
    def _sample(logits, temperature, top_p, top_k, gen) -> int:
        if temperature <= 0:
            return int(logits.argmax())
        p = torch.softmax(logits / temperature, -1)
        v, i = p.topk(min(top_k, p.numel()))
        keep = (v.cumsum(0) - v) < top_p
        v = v * keep
        return int(i[torch.multinomial(v / v.sum(), 1, generator=gen)])
