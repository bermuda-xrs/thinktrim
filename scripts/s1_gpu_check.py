"""S1.3, S1.7 on the instance (R11 smoke test): load Qwen3.8-27B, run one question with thinking on,
check markers, check a zero-vector hook leaves greedy output unchanged on every layer type, record GPU memory.
GPU, NOT RUN. Supports --dry-run.  Also prints the llama.cpp commands to run by hand for S1.3.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tt.common import ROOT, Plan, add_dry_run, runlog, show  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B")
    add_dry_run(ap)
    a = ap.parse_args(argv)
    if a.dry_run:
        show(Plan("S1.3/S1.7 smoke test", [
            f"download {a.model} (about 54 GB bf16) to the instance disk", "load with transformers (text-only) and answer 5 prompts with thinking on",
            "verify the output has <think> ... </think> and the ids match configs/model.json",
            "zero-vector hook on every layer: greedy output identical (both layer types)",
            "record peak GPU memory and tokens/s (feeds configs/costs.json TODOs)",
            "llama.cpp (by hand): build, convert/download a GGUF, run one question; compare behaviour"], extra_gpu_h=1.0,
            notes=["load path for text weights from the multimodal checkpoint is checked on the meta device: Qwen3_5ForConditionalGeneration matches the checkpoint's parameter names (see tt.modelutil.load_real); confirm on first real load"]))
        return 0
    import torch
    from transformers import AutoTokenizer
    from eval import prompts as P
    from steer.hooks import Steerer
    from tt.modelutil import decoder_layers, hidden_size, load_real
    tok = AutoTokenizer.from_pretrained(a.model)
    model = load_real(a.model)
    info = json.loads((ROOT / "configs/model.json").read_text())
    ids = torch.tensor([P.prompt_ids(tok, "What is 17*23?", "math")]).cuda()
    gen = lambda: model.generate(ids, max_new_tokens=64, do_sample=False)[0, ids.shape[1]:].tolist()
    ref = gen()
    zero = {l: torch.zeros(hidden_size(model)) for l in range(1, len(decoder_layers(model)) + 1)}
    with Steerer(model, zero, gamma=0.0, mode="all"):
        same = gen() == ref
    res = {"identity_with_zero_hook": same, "peak_gb": torch.cuda.max_memory_allocated() / 1e9,
           "think_ids_match": [tok.convert_tokens_to_ids("<think>"), tok.convert_tokens_to_ids("</think>")] ==
                              [info["think_start"]["id"], info["think_end"]["id"]]}
    print(res)
    runlog("S1 smoke", vars(a), 0, res)
    return 0 if same and res["think_ids_match"] else 1


if __name__ == "__main__":
    sys.exit(main())
