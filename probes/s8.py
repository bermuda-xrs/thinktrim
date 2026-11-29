"""S8.1-S8.4: labels for the settled-answer probe. Needs a generation backend (GPU on the real model)."""
from __future__ import annotations

import zlib

from eval import checkers
from eval import prompts as P
from probes.early_exit import sample_boundaries


def forced_prompts(tok, prompt: list[int], think: list[int], ends: list[int]) -> list[list[int]]:
    """prompt + thinking up to and including each boundary + end-of-thinking marker (S8.2)."""
    return [P.cap_prompt(tok, prompt, think, e + 1) for e in ends]


def settled_rows(backend, tok, traces: list[dict], items: dict, k: int = 10, seed: int = 0, max_tokens: int | None = None) -> list[dict]:
    """traces: correct traces {qid, trace, prompt_ids, think_ids, thoughts:[{'e':..}]}; items: qid -> question dict.
    For up to k random boundaries per trace, force the end of thinking, decode the answer greedily (plan S8.2: up to 256
    tokens for maths, 2,048 for code; `max_tokens` overrides, for tests), and label y = 1 if the answer is correct."""
    by_domain: dict = {}
    for t in traces:
        sel = sample_boundaries(len(t["thoughts"]), k, seed + zlib.crc32(f"{t['qid']}:{t['trace']}".encode()) % 1000) if t["thoughts"] else []
        for j in sel:
            e = t["thoughts"][j]["e"]
            by_domain.setdefault(items[t["qid"]]["domain"], []).append((forced_prompts(tok, t["prompt_ids"], t["think_ids"], [e])[0], t, j, e))
    rows = []
    for dom, group in by_domain.items():
        n = max_tokens or (2048 if dom == "code" else 256)
        gens = backend.generate([g[0] for g in group], {"temperature": 0, "top_p": 1.0, "top_k": 1, "max_tokens": n, "seed": seed})
        for (_, t, j, e), g in zip(group, gens):
            it = items[t["qid"]]
            rows.append({"qid": t["qid"], "trace": t["trace"], "k": j, "pos": len(t["prompt_ids"]) + e,
                         "y": int(checkers.check(dom, P.decode_answer(tok, g.ids), it))})
    return rows


def retrain_needed(auroc_unsteered: float, auroc_steered: float, max_drop: float = 0.05) -> bool:
    """S8.4: retrain including steered traces if the probe loses more than 0.05 AUROC under steering."""
    return (auroc_unsteered - auroc_steered) > max_drop
