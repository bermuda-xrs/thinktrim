"""The whole chain on a tiny random model, for both wrapper classes (text-only and the real checkpoint's multimodal wrapper)."""
import json

import pytest

from runtime import pack
from tt import rehearsal


@pytest.mark.parametrize("kind", ["lm", "cg"])
def test_rehearsal_end_to_end(tmp_path, kind):
    r = rehearsal.run(tmp_path, kind=kind)
    res = tmp_path / "results"
    for f in ("s4/v.pt", "s4/front.json", "s6/gated.pt", "s6/front.json", "s7/difficulty.npz", "s8/settled.npz", "s10/presets.json"):
        assert (res / f).exists(), f
    man, tensors, _ = pack.load_pack(tmp_path / "pack")                      # checksums verify
    assert man["presets"] and "diff_w" in tensors and "settled_u" in tensors
    assert r["s7"]["auroc"] >= 0 and r["s8"]["auroc"] >= 0 and r["s4_front"] and r["s6_front"]
    assert "Gate G2 report" in r["g2_report"] and (tmp_path / "G2_rehearsal.md").exists()
