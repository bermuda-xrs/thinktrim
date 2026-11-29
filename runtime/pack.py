"""Model-pack format (S11.1): manifest.json + tensors.safetensors + report_card.json + checksums.json (SHA-256)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

FORMAT_VERSION = 1
FILES = ("manifest.json", "tensors.safetensors", "report_card.json")


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write_pack(d, manifest: dict, tensors: dict, report: dict) -> None:
    from safetensors.numpy import save_file
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    (d / "manifest.json").write_text(json.dumps({**manifest, "format_version": FORMAT_VERSION}, indent=1), encoding="utf-8")
    save_file({k: np.ascontiguousarray(v) for k, v in tensors.items()}, str(d / "tensors.safetensors"))
    (d / "report_card.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    (d / "checksums.json").write_text(json.dumps({f: _sha(d / f) for f in FILES}, indent=1), encoding="utf-8")


def load_pack(d):
    """Refuses a pack whose files do not match checksums.json."""
    from safetensors.numpy import load_file
    d = Path(d)
    sums = json.loads((d / "checksums.json").read_text(encoding="utf-8"))
    for f in FILES:
        if sums.get(f) != _sha(d / f):
            raise ValueError(f"checksum mismatch for {f}: refusing to load this model pack")
    return (json.loads((d / "manifest.json").read_text(encoding="utf-8")),
            load_file(str(d / "tensors.safetensors")), json.loads((d / "report_card.json").read_text(encoding="utf-8")))
