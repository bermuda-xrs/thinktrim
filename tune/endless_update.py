"""Endless for a prepared edition (S13.6-S13.8): turn rated answers into a small proposed change and apply it only if the
guardrail passes on the edition's fixed questions, against the previous version AND the original.

  python -m tune.endless_update --edition DIR --log log.sqlite --preset balanced [--device auto|cpu|cuda]
  python -m tune.endless_update --edition DIR --preset balanced --original        go back to the original

Applies to Lite, Full Lite and Full (settings, and for the gated editions the direction after 1,000 rated answers).
Baked editions have fixed weights. Resumable: answers on the fixed questions are saved as they end.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from endless import guardrail, update
from endless.logstore import LogStore
from eval import prompts as P
from prep import segment
from runtime import pack
from runtime.load import build_runtime
from steer import gated
from steer.hooks import Steerer
from tt.modelutil import load_any, pick_device, snapshot
from tune import baked_lite as L
from tune import full_lite as F
from tune import prepare

GAMMAS = ("gamma", "gamma_min", "gamma_max")


def candidate(theta: dict, rated: list[dict]) -> dict:
    """Answers mostly rated too long -> steer a little more; mostly too short or wrong -> a little less. At most 10%."""
    long = sum(r["length"] == "too long" for r in rated)
    bad = sum(r["length"] == "too short" or not r["correct"] for r in rated)
    step = 1.1 if long > bad else 0.9
    new = {**theta, **{k: theta[k] * step for k in GAMMAS if k in theta}}
    if "mode" not in theta:
        new["tau"] = theta["tau"] * (0.95 if step > 1 else 1.05)
    return update.propose_settings(theta, new)


def new_direction(model, tok, info: dict, tensors: dict, rated: list[dict]) -> dict:
    """Blend 10% of a direction recomputed from correct, rated answers into the current one."""
    traces = []
    for r in rated:
        if not r["correct"] or not r["thinking"]:
            continue
        think = tok(r["thinking"], add_special_tokens=False)["input_ids"]
        th = segment.label_trace(tok, think, info["boundary_ids"])
        if th:
            traces.append({"prompt_ids": P.prompt_ids(tok, r["question"], "math") + info["prefill_ids"], "think_ids": think,
                           "thoughts": [{"e": t["end"], "label": t["label"]} for t in th]})
    if len({t["label"] == "execution" for tr in traces for t in tr["thoughts"]}) < 2:
        return tensors
    layers = sorted(int(k.split(".")[1]) for k in tensors if k.startswith("s_hat."))
    s_hat, _ = gated.finish([gated.gated_stats(model, traces, layers)])
    out = dict(tensors)
    for i, l in enumerate(layers):
        out[f"s_hat.{l}"] = np.asarray(guardrail.blend_direction(tensors[f"s_hat.{l}"], s_hat[i].numpy()), np.float32)
    return out


def original(d: Path, preset: str) -> None:
    state_path = d / f"endless/{preset}.json"
    if not state_path.exists():
        print("already the original")
        return
    state = json.loads(state_path.read_text(encoding="utf-8"))
    apply(d, preset, state["stack"][0]["settings"])
    state["stack"] = state["stack"][:1]
    L.write_json(state_path, state)
    print("back to the original")


def apply(d: Path, preset: str, settings: dict) -> None:
    e = json.loads((d / "edition.json").read_text(encoding="utf-8"))
    spec = e["presets"][preset]
    spec["pack"] = settings["pack"]
    if "cvec" in spec:                                          # llama.cpp Lite: the strength is a command-line scale
        spec["scale"] = settings["theta"]["gamma"]
    L.write_json(d / "edition.json", e)


def run(a) -> int:
    d = Path(a.edition).resolve()
    if a.original:
        original(d, a.preset)
        return 0
    e = json.loads((d / "edition.json").read_text(encoding="utf-8"))
    if e["edition"] in prepare.BAKED:
        raise SystemExit("Endless does not change Baked editions: their weights are fixed")
    spec = e["presets"].get(a.preset)
    if spec is None:
        raise SystemExit(f"no {a.preset} preset in this edition")
    rated = LogStore(a.log).rated(a.preset)
    state_path = d / f"endless/{a.preset}.json"
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
    else:
        man = pack.load_pack(d / spec["pack"])[0]
        state = {"used": 0, "stack": [{"settings": {"theta": man["presets"][a.preset], "pack": spec["pack"]}, "note": "v0 original"}], "log": []}
    fresh = rated[state["used"]:]
    if not update.ready(len(fresh)):
        print(f"{len(fresh)} new rated answers; an update needs {update.MIN_NEW}")
        return 0

    work = (d / e["work"]).resolve()
    setup = json.loads((work / "setup.json").read_text(encoding="utf-8"))
    size, coding = setup["size"], setup.get("coding", False)
    if coding:
        prepare.ensure_sandbox()
    folder, _ = snapshot(e["model_id"], None if e["revision"] == "local" else e["revision"])
    cfg = prepare.config(e["model_id"], e["revision"], size, folder, coding)
    facts = L.model_facts(folder, cfg)
    device = pick_device(a.device)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(folder)
    model = load_any(folder, device, e["four_bit"])
    bs = L.batch_from_memory(cfg, facts, torch.cuda.mem_get_info()[0] / 1e9) if device == "cuda" else 2
    ctx = L.Ctx(model, tok, facts, cfg, work, bs)
    items = ctx.questions("test") + ctx.questions("selection")          # the fixed questions of this edition

    versions = update.Versions({})
    versions.stack = list(state["stack"])
    current = versions.current
    man, tensors, card = pack.load_pack(d / current["pack"])
    theta = candidate(current["theta"], fresh)
    if e["edition"] != "lite" and update.direction_ready(len(rated)):
        tensors = new_direction(model, tok, man["model"], tensors, rated)
    new_pack = f"endless/{a.preset}-v{len(state['log']) + 1}"
    pack.write_pack(d / new_pack, {**man, "presets": {a.preset: theta}}, tensors, card)

    def eval_fixed(s: dict):
        rt = build_runtime(model, tok, d / s["pack"], a.preset)
        name = "endless-" + hashlib.sha256((s["pack"] + json.dumps(s["theta"], sort_keys=True)).encode()).hexdigest()[:12]
        path = work / "endless.jsonl"
        if rt.theta.get("mode") == "all":
            rows = L.answers(ctx, path, name, items, 1, 5000,
                             lambda: Steerer(model, rt.vectors, gamma=rt.theta["gamma"], mode="all", scales=rt.scales))
        else:
            rows = F.runtime_answers(ctx, path, name, items, 5000, rt)
        by = {r["qid"]: r for r in rows}
        return (np.array([float(by[i["id"]]["correct"]) for i in items]), float(np.mean([by[i["id"]]["think_tokens"] for i in items])))

    ok, why = update.try_update(versions, {"theta": theta, "pack": new_pack}, eval_fixed)
    if ok:
        apply(d, a.preset, versions.current)
    L.write_json(state_path, {"used": len(rated), "stack": versions.stack, "log": state["log"] + [("applied: " if ok else "kept the old version: ") + why]})
    print(("update applied: " if ok else "update not applied: ") + why)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--edition", required=True)
    ap.add_argument("--preset", default="balanced", choices=["safe", "balanced", "fast"])
    ap.add_argument("--log")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--original", action="store_true")
    a = ap.parse_args(argv)
    if not a.original and not a.log:
        ap.error("--log is required")
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
