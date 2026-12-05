"""Build a ThinkTrimRuntime from a model pack (S11.1). Manifest keys used: presets {name: theta}, lp, ls, and `model`
(think markers, stop tokens, paragraph tokens, prompt prefill) so a pack works with any supported model.
Checksums are verified by pack.load_pack (a mismatch refuses to load)."""
from __future__ import annotations

import json

from runtime import pack
from runtime.run import ThinkTrimRuntime
from tt.common import ROOT


def model_info(man: dict, tok) -> dict:
    """Packs written before `model` was stored were made for Qwen3.8-27B: read its files from configs/."""
    if "model" in man:
        return man["model"]
    info = json.loads((ROOT / "configs/model.json").read_text(encoding="utf-8"))
    boundary = json.loads((ROOT / "configs/boundary_tokens.json").read_text(encoding="utf-8"))["ids"]
    return {"think_start_id": tok.convert_tokens_to_ids("<think>"), "think_end_id": tok.convert_tokens_to_ids("</think>"),
            "eos_ids": info["eos_ids"], "boundary_ids": boundary, "prefill_ids": []}


def build_runtime(model, tok, pack_dir, preset: str = "balanced") -> ThinkTrimRuntime:
    man, tensors, _ = pack.load_pack(pack_dir)
    if man["presets"].get(preset) is None:
        raise ValueError(f"preset {preset!r} is not in this pack (available: {[k for k, v in man['presets'].items() if v]})")
    info = model_info(man, tok)
    ids = {"think_start": info["think_start_id"], "think_end": info["think_end_id"],
           "end_marker": tok("\n</think>\n\n", add_special_tokens=False)["input_ids"], "eos": info["eos_ids"]}
    rt = ThinkTrimRuntime(model, ids, tensors, man["presets"][preset], man["lp"], man["ls"], info["boundary_ids"])
    rt.prefill_ids = info["prefill_ids"]
    return rt
