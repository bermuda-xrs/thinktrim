"""Convert an edited (Baked) model directory to GGUF with llama.cpp and quantise it to Q4_K_M.
Prints the commands only, unless --run is given (used by the tiny-model CPU test).
  python -m export.baked_to_gguf --model DIR --out DIR [--run] [--llama-src DIR] [--quantize EXE]"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from tt.common import ROOT


def default_src() -> Path:
    return next((ROOT / ".tools/llama-src").glob("llama.cpp-*"), ROOT / ".tools/llama-src/llama.cpp")


def commands(model, out, src=None, quantize=None, outtype: str = "bf16", no_mtp: bool = False) -> list[list[str]]:
    src = Path(src or default_src())
    quantize = str(quantize or ROOT / ".tools/llama-bin" / ("llama-quantize.exe" if os.name == "nt" else "llama-quantize"))
    full, q = Path(out) / f"baked-{outtype}.gguf", Path(out) / "baked-Q4_K_M.gguf"
    conv = [sys.executable, str(src / "convert_hf_to_gguf.py"), str(model), "--outfile", str(full), "--outtype", outtype]
    return [conv + (["--no-mtp"] if no_mtp else []), [quantize, str(full), str(q), "Q4_K_M"]]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--llama-src")
    ap.add_argument("--quantize")
    ap.add_argument("--outtype", default="bf16")
    ap.add_argument("--no-mtp", action="store_true", help="for a model without the multi-token-prediction head")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="the default: print the commands")
    a = ap.parse_args(argv)
    src = Path(a.llama_src or default_src())
    cmds = commands(a.model, a.out, src, a.quantize, a.outtype, a.no_mtp)
    if not a.run or a.dry_run:
        print("== Baked GGUF conversion (dry run; CPU only) ==")
        for c in cmds:
            print(" ".join(c))
        print("disk for the real model: about 55 GB (bf16 GGUF) + about 17 GB (Q4_K_M), estimates")
        return 0
    Path(a.out).mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONPATH": str(src / "gguf-py")}
    for c in cmds:
        r = subprocess.run(c, env=env, capture_output=True, text=True, errors="replace")
        if r.returncode:
            print((r.stdout + r.stderr)[-3000:], file=sys.stderr)
            return r.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
