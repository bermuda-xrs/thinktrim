"""Steered evaluation on a question subset: the `evaluate(theta)` used by the S4/S6/S10 searches.
Runs HF generate with a Steerer (D13a: measure its tokens/s before trusting a long search)."""
from __future__ import annotations

import time

from eval import checkers
from eval import prompts as P
from steer.hooks import Steerer
from tt.common import load


def steered_eval(model, backend, tok, items: list[dict], vectors: dict, theta: dict, *, mode: str = "all",
                 scales: dict | None = None, max_tokens: int | None = None, samples: int = 1, seed: int = 0,
                 boundary_ids=(), apply_to_prompt: bool = True) -> dict:
    """Returns {acc (points), tokens (mean thinking tokens), truncated, tok_per_s}. Lite: vectors scaled by theta['gamma'],
    layers la..lb. Gated: gamma from theta['gamma'] (a fixed gamma; adaptive gamma is added in S7)."""
    la, lb = theta["la"], theta["lb"]
    vec = {l: vectors[l] for l in range(la, lb + 1) if l in vectors}
    gen = load("generation.json")
    s = gen["sampling"]
    max_tokens = max_tokens or gen["search_thinking_max_tokens"]["value"] + 2048     # owner: 32,768 for dev-subset searches
    sp = {"temperature": s["temperature"], "top_p": s["top_p"], "top_k": s["top_k"], "max_tokens": max_tokens, "seed": seed}
    prompts, meta = [], []
    for it in items:
        ids = P.prompt_ids(tok, it["question"], it["domain"], "full")
        prompts += [ids] * samples
        meta += [it] * samples
    st = Steerer(model, vec, gamma=theta.get("gamma", 1.0), mode=mode, scales=scales, apply_to_prompt=apply_to_prompt,
                 boundary_ids=boundary_ids, think_start=tok.convert_tokens_to_ids("<think>"),
                 think_end=tok.convert_tokens_to_ids("</think>"))
    t0 = time.time()
    gens = backend.generate(prompts, sp, steerer=st)
    wall = max(time.time() - t0, 1e-9)
    ok, think_toks, trunc, total = [], [], 0, 0
    for it, g in zip(meta, gens):
        think, ans, closed = P.split_response(tok, g.ids)
        ok.append(closed and checkers.check(it["domain"], P.decode_answer(tok, ans), it))
        think_toks.append(len(think))
        trunc += g.finish == "length"
        total += len(g.ids)
    n = max(len(ok), 1)
    return {"acc": 100.0 * sum(ok) / n, "tokens": sum(think_toks) / n, "truncated": trunc / n, "tok_per_s": total / wall}
