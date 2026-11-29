"""S12.2 side-effect checks: instruction following (IFEval, via the maintained lm-eval implementation) and a human-read
chat sample. Compare the steered system with the unsteered model on the SAME prompts (paired). lm_eval is imported lazily
(it downloads NLTK data on first import). Row format: {prompt, instruction_id_list, kwargs, response}."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from eval import stats


def score(rows: list[dict]) -> dict:
    """Per-prompt strict and loose pass (0/1 arrays) plus instruction-level accuracy."""
    from lm_eval.tasks.ifeval import utils
    strict, loose, inst_s, inst_l = [], [], [], []
    for i, r in enumerate(rows):
        doc = {"key": r.get("key", i), "prompt": r["prompt"], "instruction_id_list": r["instruction_id_list"], "kwargs": r["kwargs"]}
        o = utils.process_results(doc, [r["response"]])
        strict.append(float(o["prompt_level_strict_acc"]))
        loose.append(float(o["prompt_level_loose_acc"]))
        inst_s += list(o["inst_level_strict_acc"])
        inst_l += list(o["inst_level_loose_acc"])
    return {"strict": np.array(strict), "loose": np.array(loose), "inst_strict": float(np.mean(inst_s)), "inst_loose": float(np.mean(inst_l))}


def side_effect_report(base_rows: list[dict], steered_rows: list[dict]) -> str:
    """Paired comparison on the same prompts, same non-inferiority rule as G2 (point >= -1, lower 95% bound >= -2.5)."""
    a, b = score(base_rows), score(steered_rows)
    lines = ["# IFEval side-effect check (S12.2)", "", "| measure | change, steered - unsteered (points) | rule |", "|---|---|---|"]
    for k in ("strict", "loose"):
        pt, lo, hi = stats.paired_diff(b[k], a[k])
        ok = stats.non_inferior(pt, lo, -1.0, -2.5)
        lines.append(f"| prompt-level {k} | {pt:+.2f} ({lo:+.2f} to {hi:+.2f}) | point >= -1 and lower bound >= -2.5: {'pass' if ok else 'FAIL'} |")
    lines += ["", f"Instruction-level strict: {100 * a['inst_strict']:.1f} -> {100 * b['inst_strict']:.1f}.", ""]
    return "\n".join(lines)


def chat_prompts(path: Path | None = None) -> list[str]:
    return json.loads((path or Path(__file__).resolve().parents[1] / "docs/chat_prompts.json").read_text(encoding="utf-8"))


def side_by_side(prompts: list[str], base: list[str], steered: list[str]) -> str:
    """Markdown for a person to read (S12.2: 50 general chat prompts). The reader notes anything worse in the steered column."""
    out = ["# Chat side-by-side (read by a person)", ""]
    for i, (p, x, y) in enumerate(zip(prompts, base, steered), 1):
        out += [f"## {i}. {p}", "", "**Unsteered:**", "", x.strip(), "", "**Steered:**", "", y.strip(), "", "Reader verdict (same / better / worse / unsure): ", ""]
    return "\n".join(out)
