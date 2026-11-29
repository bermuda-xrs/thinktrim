"""S9.1: the whole pipeline in one script. `--dry-run` prints every stage with its estimated GPU-hours and cost, cumulative,
against the budget. `--run` executes stage commands in order and STOPS at each gate until the owner approves it in
writing (R2): pass `--approved G1` only after the owner's written approval. Stages without a command are building
blocks that are tested on CPU but have no end-to-end CLI yet: --run refuses to continue past them.
Nothing here has been run on the real model."""
from __future__ import annotations

import argparse
import subprocess
import sys

from eval import run_baselines
from steer import s4_lite
from tt.common import Plan, add_dry_run, estimate, load

PY = sys.executable
S3_PLAN = None  # filled lazily to avoid importing GPU-only modules at import time


def _stage_plans():
    from prep import s3_build
    w = load("workload.json")
    return [
        ("S1", "setup, model download, smoke test", [[PY, "scripts/s1_gpu_check.py"]], Plan("S1", [], extra_gpu_h=8.0, notes=["TODO_MEASURE: 8 h is the S0 guess"])),
        ("S2", "baselines", [[PY, "-m", "eval.run_baselines"]], run_baselines.plan(run_baselines.BENCHES, run_baselines.MODES)),
        ("S3", "datasets, split, trace sampling, labels",
         [[PY, "-m", "prep.datasets"], [PY, "-m", "prep.s3_build", "split"], [PY, "-m", "prep.s3_build", "sample"],
          [PY, "-m", "prep.s3_build", "label"], [PY, "-m", "prep.s3_build", "report"]], s3_build.plan(8)),
        ("S4", "Lite tier: capture, sweep, search, export, parity, eval",
         [[PY, "-m", "steer.s4_lite", c] for c in ("capture", "sweep", "search", "export", "parity", "eval")],
         Plan("S4 (sum)", [], gen_tokens=sum(s4_lite.plan(c).gen_tokens for c in ("sweep", "search", "eval", "parity")), backend="hf",
              extra_gpu_h=sum(s4_lite.plan(c).extra_gpu_h for c in ("capture",)) + 3.0)),
        ("G1", "GATE: owner decides in writing", None, None),
        ("S6", "gated steering", [[PY, "-m", "tt.stages", "s6-stats"], [PY, "-m", "tt.stages", "s6-search"]], Plan("S6", [], gen_tokens=75 * 200 * 4000 + 0.6 * 28e6 * 0.5, backend="hf", extra_gpu_h=2.0, notes=["TODO_MEASURE"])),
        ("S7", "difficulty probe", [[PY, "-m", "tt.stages", "s7"]], Plan("S7", [], gen_tokens=40 * 100 * 4000, backend="hf", extra_gpu_h=1.0, notes=["TODO_MEASURE"])),
        ("S8", "early exit", [[PY, "-m", "tt.stages", "s8"]], Plan("S8", [], gen_tokens=1350 * 0.7 * 10 * 300 + 30 * 100 * 4000, backend="hf", extra_gpu_h=2.0, notes=["TODO_MEASURE"])),
        ("G2", "GATE: owner decides in writing", None, Plan("G2 full evaluation", [], gen_tokens=0.5 * 28e6, backend="hf", notes=["TODO_MEASURE"])),
        ("S10", "joint tuning and presets", None, Plan("S10", [], gen_tokens=75 * 200 * 4000, backend="hf", extra_gpu_h=1.0, notes=["TODO_MEASURE"])),
    ]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--approved", default="", help="comma list of gates the owner approved in writing, e.g. G1")
    add_dry_run(ap)
    a = ap.parse_args(argv)
    stages, lim = _stage_plans(), load("costs.json")["limits"]
    if a.dry_run or not a.run:
        total, h_total = 0.0, 0.0
        print(f"{'stage':6} {'GPU-h':>7} {'$':>7} {'cum $':>7}  what")
        for sid, name, cmds, plan in stages:
            e = estimate(plan) if plan else {"gpu_hours": 0.0, "cost_usd": 0.0}
            total, h_total = total + e["cost_usd"], h_total + e["gpu_hours"]
            flag = "" if cmds or sid.startswith("G") else "   (no CLI yet: needs numbers from earlier stages, see tt/rehearsal.py)"
            print(f"{sid:6} {e['gpu_hours']:7.1f} {e['cost_usd']:7.0f} {total:7.0f}  {name}{flag}")
        g1 = sum(estimate(p)["cost_usd"] for sid, _, _, p in stages[:stages.index(next(s for s in stages if s[0] == 'G1'))] if p)
        print(f"through G1: ${g1:.0f} of ${lim['through_g1_usd']} budget; session cap ${lim['session_usd']}. All numbers are unmeasured guesses (configs/*.json TODO).")
        return 0
    approved = set(filter(None, a.approved.split(",")))
    for sid, name, cmds, plan in stages:
        if sid.startswith("G"):
            if sid not in approved:
                print(f"STOP at {sid}: write reports/{sid}.md, send it to the owner, and wait for written approval (R2).")
                return 2
            continue
        if not cmds:
            print(f"STOP at {sid}: no end-to-end CLI yet ({name}); only building blocks exist.")
            return 2
        for c in cmds:
            print("$", " ".join(c))
            r = subprocess.run(c + (["--model", a.model] if "--model" not in c and c[1:3] == ["-m", "eval.run_baselines"] else []))
            if r.returncode:
                print(f"STOP: {' '.join(c)} exited {r.returncode} (3 = an owner-alert rule fired: read the output and tell the owner)")
                return r.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
