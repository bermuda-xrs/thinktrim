"""Build a ThinkTrimRuntime from a model pack (S11.1). Manifest keys used: presets {name: theta}, lp, ls.
Checksums are verified by pack.load_pack (a mismatch refuses to load)."""
from __future__ import annotations

import json

from runtime import pack
from runtime.run import ThinkTrimRuntime
from tt.common import ROOT


def build_runtime(model, tok, pack_dir, preset: str = "balanced") -> ThinkTrimRuntime:
    man, tensors, _ = pack.load_pack(pack_dir)
    if man["presets"].get(preset) is None:
        raise ValueError(f"preset {preset!r} is not in this pack (available: {[k for k, v in man['presets'].items() if v]})")
    info = json.loads((ROOT / "configs/model.json").read_text(encoding="utf-8"))
    ids = {"think_start": tok.convert_tokens_to_ids("<think>"), "think_end": tok.convert_tokens_to_ids("</think>"),
           "end_marker": tok("\n</think>\n\n", add_special_tokens=False)["input_ids"], "eos": info["eos_ids"]}
    boundary = json.loads((ROOT / "configs/boundary_tokens.json").read_text(encoding="utf-8"))["ids"]
    return ThinkTrimRuntime(model, ids, tensors, man["presets"][preset], man["lp"], man["ls"], boundary)
