"""thinktrim command line (S11.4):  python -m tt.cli {tune|eval|export|serve} ...
Thin dispatcher over the stage scripts. Real runs need the GPU instance; `tune --dry-run` works anywhere."""
from __future__ import annotations

import argparse
import sys


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="thinktrim")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tune", help="run the whole pipeline for a model (S9); stops at the gates")
    t.add_argument("model")
    sub.add_parser("eval", help="baselines (S2); extra args go to eval.run_baselines")
    e = sub.add_parser("export", help="export a llama.cpp control vector (--lite)")
    e.add_argument("--lite", action="store_true", required=True)
    s = sub.add_parser("serve", help="OpenAI-compatible server for a model + pack")
    s.add_argument("--model", required=True)
    s.add_argument("--pack", required=True)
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
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from runtime.load import build_runtime
    from runtime.server import make_server
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="auto").eval()
    srv = make_server(tok, build_runtime(model, tok, a.pack, a.preset), port=a.port, model_name=a.model)
    print(f"serving {a.model} ({a.preset}) on http://127.0.0.1:{a.port}/v1/chat/completions")
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
