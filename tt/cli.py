"""thinktrim command line (S11.4):  python -m tt.cli {prepare|serve|endless|tune|eval|export} ...
Thin dispatcher over the stage scripts. Real runs need the GPU instance; `tune --dry-run` works anywhere."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="thinktrim")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tune", help="run the whole pipeline for a model (S9); stops at the gates")
    t.add_argument("model")
    sub.add_parser("eval", help="baselines (S2); extra args go to eval.run_baselines")
    e = sub.add_parser("export", help="export a llama.cpp control vector (--lite)")
    e.add_argument("--lite", action="store_true", required=True)
    sub.add_parser("prepare", help="prepare an edition for a model; extra args go to tune.prepare")
    sub.add_parser("endless", help="update a prepared edition from rated answers; extra args go to tune.endless_update")
    s = sub.add_parser("serve", help="OpenAI-compatible server for a prepared edition (or a model + pack)")
    s.add_argument("--edition", help="folder written by `prepare`")
    s.add_argument("--model")
    s.add_argument("--pack")
    s.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    s.add_argument("--api-key", help="require this key; THINKTRIM_API_KEY in the environment does the same without showing it")
    s.add_argument("--preset", default="balanced", choices=["safe", "balanced", "fast"])
    s.add_argument("--port", type=int, default=8000)
    a, rest = ap.parse_known_args(argv)
    if a.cmd == "tune":
        from tt import pipeline
        return pipeline.main(["--model", a.model, *rest])
    if a.cmd == "eval":
        from eval import run_baselines
        return run_baselines.main(rest)
    if a.cmd == "export":
        from steer import s4_lite
        return s4_lite.main(["export", *rest])
    if a.cmd == "prepare":
        from tune import prepare
        return prepare.main(rest)
    if a.cmd == "endless":
        from tune import endless_update
        return endless_update.main(rest)
    from transformers import AutoTokenizer
    from runtime.load import build_runtime
    from runtime.server import make_server
    from tt.modelutil import load_any, snapshot
    four_bit, source, pack_dir, name, revision = False, a.model, a.pack, a.model, None
    if a.edition:
        d = Path(a.edition)
        e = json.loads((d / "edition.json").read_text(encoding="utf-8"))
        spec = e["presets"].get(a.preset)
        if spec is None:
            raise SystemExit(f"no {a.preset} preset in this edition")
        for rel in (spec["pack"], spec.get("model", ".")):            # an edition may come from someone else
            if Path(rel).drive or Path(rel).root or ".." in Path(rel).parts:
                raise SystemExit("this edition names a folder outside itself")
        four_bit, pack_dir, name = e["four_bit"], d / spec["pack"], f"{e['edition']} {e['model_id']}"
        if "model" in spec:                                     # Baked: the edited weights
            source = str(d / spec["model"])
        else:
            source, revision = e["model_id"], None if e["revision"] == "local" else e["revision"]
    if not source or not pack_dir:
        raise SystemExit("give --edition, or both --model and --pack")
    folder, _ = snapshot(source, revision)
    tok = AutoTokenizer.from_pretrained(folder)
    rt = build_runtime(load_any(folder, a.device, four_bit), tok, pack_dir, a.preset)
    srv = make_server(tok, rt, port=a.port, model_name=name, prefill_ids=rt.prefill_ids,
                      api_key=a.api_key or os.environ.get("THINKTRIM_API_KEY"))
    print(f"serving {name} ({a.preset}) on http://127.0.0.1:{a.port}/v1/chat/completions", flush=True)
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
