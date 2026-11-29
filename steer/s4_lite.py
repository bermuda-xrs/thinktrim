"""S4 Lite tier. Subcommands: capture | sweep | search | export | parity | eval.   GPU, NOT RUN on the real model; all have --dry-run.

capture  S4.1/S4.2  constant direction v(l) from shortest/longest correct trace pairs (HF forward passes, running means)
sweep    S4.4       quick grid on ~100 dev questions
search   S4.5       Optuna, two objectives, then re-run the best few on the full dev set
export   S4.6       v -> llama.cpp control-vector GGUF (see export/cvec_gguf.py for what was read from llama.cpp source)
parity   S4.7/S4.8  Python hook vs llama.cpp (50 questions, greedy): tokens within 5%, accuracy difference CI contains 0
eval     S4.9       Lite on all benchmarks vs the S2 baselines
D12: the Lite hook adds to ALL positions incl. the prompt (matches llama.cpp as read from source; confirm in S4.6/S4.7).
D13a: measure HF steered tokens/s first and report before the search.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from eval import stats
from steer.capture import RunningMean, hidden_at
from steer.directions import constant_direction, select_pairs
from tt.common import ROOT, Plan, add_dry_run, load, runlog, seed_all, show


def compute_v(model, pairs: list[tuple[list[int], list[int], list[int]]], layers: list[int]) -> torch.Tensor:
    """pairs: (prompt_ids, shortest_think_ids, longest_think_ids). Returns v (L, D) at the final token of prompt+trace."""
    rm = RunningMean()
    for prompt, short, long in pairs:
        for name, t in (("short", short), ("long", long)):
            ids = torch.tensor([prompt + t])
            rm.add(name, hidden_at(model, ids, layers, [ids.shape[1] - 1])[:, 0])
    return constant_direction(rm.mean("short"), rm.mean("long"))


def parity_ok(tokens_a, tokens_b, correct_a, correct_b) -> dict:
    """S4.7: mean thinking tokens within 5% and the paired accuracy-difference CI contains 0."""
    ta, tb = float(sum(tokens_a) / len(tokens_a)), float(sum(tokens_b) / len(tokens_b))
    pt, lo, hi = stats.paired_diff(correct_a, correct_b)
    return {"tokens_rel_diff": abs(ta - tb) / max(ta, 1e-9), "acc_diff": (pt, lo, hi),
            "pass": abs(ta - tb) / max(ta, 1e-9) <= 0.05 and lo <= 0 <= hi}


def llama_server_cmd(gguf: str, cvec: str, scale: float, la: int, lb: int, ctx: int = 65536) -> list[str]:
    from export.cvec_gguf import llama_args
    return ["llama-server", "-m", gguf, "-c", str(ctx), "-ngl", "99"] + llama_args(cvec, scale, la, lb)


def plan(cmd: str) -> Plan:
    s, c = load("search_space.json")["search"], load("costs.json")
    w = load("workload.json")
    full = sum(b["questions"] * b["samples"] * b["mean_think_tokens"] for k, b in w["benchmarks"].items() if k != "ifeval")
    if cmd == "capture":
        return Plan("S4.1/S4.2 capture constant direction", ["load model (HF, bf16)", "select pairs from S3 traces (>=2 correct, length ratio >= 1.5)",
                    "forward pass over prompt+short and prompt+long for each pair (running means, nothing stored)", "write results/s4/v.pt"],
                    extra_gpu_h=1.0, notes=["forward-pass time is a guess (TODO_MEASURE)"])
    if cmd == "sweep":
        return Plan("S4.4 quick sweep", ["100 dev questions, ~12 (layer range, gamma) settings, 1 sample, HF steered generate", "read some outputs for coherence"],
                    gen_tokens=100 * 12 * 5000, backend="hf", notes=["steered HF speed is the D13a unknown"])
    if cmd == "search":
        n, q = s["trials"], s["dev_questions"]
        return Plan("S4.5 Optuna search + re-run", [f"{n} trials x {q} dev questions x {s['samples']} sample (reduced subsets/cap allowed, D13d)",
                    f"re-run best {s['rerun_top']} on the full dev set with {s['rerun_samples']} samples"],
                    gen_tokens=n * q * 4000 + s["rerun_top"] * 540 * s["rerun_samples"] * 4000, backend="hf",
                    notes=["measure HF steered tokens/s first (D13a) and send the revised estimate; vLLM steering only after owner approval (D13c)"])
    if cmd == "eval":
        return Plan("S4.9 Lite evaluation", ["all benchmarks, S2 sample counts, steered HF generate"], gen_tokens=0.6 * full, backend="hf")
    if cmd == "parity":
        return Plan("S4.7/S4.8 parity", ["50 questions greedy: Python hook vs llama.cpp f16, Q8_0, Q4_K_M"], gen_tokens=4 * 50 * 5000, backend="hf",
                    notes=["llama.cpp must be built on the instance first; see export/cvec_gguf.py header for the layer mapping"])
    return Plan("S4.6 export", ["write control-vector GGUF", "read llama.cpp source and record findings (done once from master, re-check on the built version)"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["capture", "sweep", "search", "export", "parity", "eval"])
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--out", default=str(ROOT / "results/s4"))
    ap.add_argument("--seed", type=int, default=0)
    add_dry_run(ap)
    a = ap.parse_args(argv)
    if a.dry_run:
        show(plan(a.cmd))
        return 0
    seed_all(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "export":
        import numpy as np
        from export.cvec_gguf import write_cvec
        v = torch.load(out / "v.pt", weights_only=True)
        write_cvec(out / "lite.gguf", {l + 1: v[l].numpy() for l in range(1, v.shape[0])})     # TODO: pass the tuned layer list/scale
        return 0
    raise SystemExit(f"NOT RUN: `{a.cmd}` needs the real model and S3 data on a GPU instance; the building blocks "
                     "(compute_v, tune.search, tune.evaluate.steered_eval, parity_ok) are tested on CPU in tests/")


if __name__ == "__main__":
    sys.exit(main())
