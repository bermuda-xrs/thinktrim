"""Shared helpers: config loading, seeding, RUNLOG (R6), dry-run planner, BUDGET log."""
from __future__ import annotations

import datetime as dt
import os
import importlib.metadata as md
import json
import random
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(os.environ.get("THINKTRIM_HOME") or Path(__file__).resolve().parents[1])   # configs/ and docs/ live in the source checkout: install with `pip install -e .`


def load(name: str) -> dict:
    if not (ROOT / "configs").is_dir():
        raise FileNotFoundError(f"no configs/ under {ROOT}: run from a source checkout (pip install -e .) or set THINKTRIM_HOME")
    return json.loads((ROOT / "configs" / name).read_text(encoding="utf-8"))


def val(cfg: dict, key: str):
    v = cfg[key]
    return v["value"] if isinstance(v, dict) and "value" in v else v


def seed_all(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def _git_rev() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def _versions() -> str:
    out = []
    for p in ("torch", "transformers", "vllm", "numpy", "optuna", "scikit-learn"):
        try:
            out.append(f"{p}={md.version(p)}")
        except md.PackageNotFoundError:
            pass
    return ", ".join(out)


def runlog(title: str, config: dict, seed: int, results: dict, path: Path | None = None) -> None:
    """R6: append one entry (date, code version, config, seed, library versions, results)."""
    path = path or ROOT / "RUNLOG.md"
    entry = (f"\n## {dt.datetime.now().isoformat(timespec='seconds')} — {title}\n"
             f"- code: {_git_rev()}\n- seed: {seed}\n- libs: {_versions()}\n"
             f"- config: `{json.dumps(config, sort_keys=True, default=str)}`\n"
             f"- results: `{json.dumps(results, sort_keys=True, default=str)}`\n")
    with open(path, "a", encoding="utf-8") as f:
        f.write(entry)


def log_session(stage: str, gpu_h: float, rate: float, notes: str = "", path: Path | None = None) -> float:
    """Append a row to the BUDGET.md session table; returns the session cost."""
    path = path or ROOT / "BUDGET.md"
    cost = gpu_h * rate
    row = f"| {dt.date.today()} | | {stage} | {rate}/h | {gpu_h:.2f} | {cost:.2f} | | {notes} |\n"
    with open(path, "a", encoding="utf-8") as f:
        f.write(row)
    return cost


@dataclass
class Plan:
    name: str
    steps: list[str]
    gen_tokens: float = 0.0          # decoded tokens
    backend: str = "vllm"            # "vllm" or "hf" (steered HF generate)
    extra_gpu_h: float = 0.0         # non-decoding time (loading, forward passes)
    notes: list[str] = field(default_factory=list)


def estimate(plan: Plan) -> dict:
    c = load("costs.json")
    key = "vllm_tok_per_s" if plan.backend == "vllm" else "hf_steered_tok_per_s"
    hours = plan.gen_tokens / val(c, key) * val(c, "straggler_factor") / 3600 + plan.extra_gpu_h
    cost = hours * val(c, "rate_usd_per_gpu_h")
    unmeasured = [k for k in (key, "straggler_factor", "rate_usd_per_gpu_h")
                  if "TODO" in str(c[k].get("status", ""))]
    cap = c["limits"]["session_usd"]
    return {"gpu_hours": hours, "cost_usd": cost, "session_cap_usd": cap,
            "over_session_cap": cost > cap, "unmeasured": unmeasured}


def add_dry_run(parser) -> None:
    parser.add_argument("--dry-run", action="store_true",
                        help="print the plan, estimated time and cost, then exit (no GPU, no spend)")


def show(plan: Plan) -> dict:
    e = estimate(plan)
    print(f"== {plan.name} ==")
    for i, s in enumerate(plan.steps, 1):
        print(f"  {i}. {s}")
    print(f"decoded tokens : {plan.gen_tokens:,.0f}  (backend: {plan.backend})")
    print(f"est. GPU time  : {e['gpu_hours']:.1f} h")
    print(f"est. cost      : ${e['cost_usd']:.0f}   (session cap ${e['session_cap_usd']})")
    if e["over_session_cap"]:
        print("WARNING: estimate exceeds the per-session cap: split into several sessions.")
    print("UNMEASURED GUESSES (see configs/costs.json, workload.json): " + ", ".join(e["unmeasured"] or ["none"]))
    for n in plan.notes:
        print(f"note: {n}")
    return e
