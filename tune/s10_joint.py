"""S10: joint search over theta = (la, lb, gamma_min, gamma_max, tau, k_min), presets, report cards.
`evaluate(theta) -> (accuracy points, mean thinking tokens)` is supplied by the caller (GPU on the real model).
NOTE (plan inconsistency): Component G says keep only settings within 1 point of full thinking, but the Fast preset
allows up to 3 points. Presets are picked from the whole Pareto front (dev-set point estimate, D11); the +-1 filter is
reported separately. Owner may rule on this."""
from __future__ import annotations

import json

from tune import search


def run(evaluate, n_layers: int, n_trials: int, full_acc: float, seed: int = 0) -> dict:
    front = search.search(evaluate, search.full_space(n_layers), n_trials, seed)
    return {"front": front, "within_1": search.keep_within(front, full_acc, 1.0), "presets": search.pick_presets(front, full_acc)}


def report_card(model_id: str, preset: str, p: dict | None, full_acc: float, full_tokens: float, test: dict | None = None) -> dict:
    """Report card for one preset. `test` (benchmark results incl. non-inferiority tests) is filled after the real evaluation."""
    if p is None:
        return {"model": model_id, "preset": preset, "status": "NO SETTING QUALIFIES (S10: stop and ask)"}
    return {"model": model_id, "preset": preset, "theta": p["theta"],
            "dev": {"accuracy": p["acc"], "tokens": p["tokens"], "full_accuracy": full_acc, "full_tokens": full_tokens,
                    "tokens_saved_pct": 100 * (1 - p["tokens"] / full_tokens)},
            "benchmarks": test or "TODO: run on the real model (S10.3); published accuracy claims need the non-inferiority test"}


def card_markdown(card: dict) -> str:
    if "dev" not in card:
        return f"# {card['model']} / {card['preset']}\n\n{card['status']}\n"
    d = card["dev"]
    return (f"# {card['model']} / {card['preset']}\n\ndev set: accuracy {d['accuracy']:.1f} (full thinking {d['full_accuracy']:.1f}), "
            f"thinking tokens {d['tokens']:.0f} (full {d['full_tokens']:.0f}, {d['tokens_saved_pct']:.0f}% fewer)\n\n"
            f"settings: `{json.dumps(card['theta'])}`\n\nbenchmarks: {card['benchmarks'] if isinstance(card['benchmarks'], str) else json.dumps(card['benchmarks'])}\n")
