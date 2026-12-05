"""One command that prepares any edition for a supported (Qwen) model on this machine.

  python -m tune.prepare --model Qwen/Qwen3-0.6B --edition full --out editions/qwen3-0.6b [--size quick|standard]
                         [--device auto|cpu|cuda] [--four-bit] [--dry-run]

Editions: lite (one constant vector), baked-lite / baked (weights edited), full-lite (gated steering + early stop),
full (also a per-question strength). Every edition picks Safe / Balanced / Fast presets on the selection questions
(tune.search.pick_presets), measures them on the test questions, writes a report card, and saves an edition folder:
  <out>/<edition>/edition.json, packs/<preset>/ (Python engine), gguf/ (llama.cpp, Lite and Baked), models/ (Baked)
Shared steps (questions, full-thinking answers, direction) are built once in <out>/work and reused. Resumable.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from export import baked as B
from export import baked_to_gguf
from eval import checkers
from export.cvec_gguf import write_cvec
from probes.features import by_layer, prompt_features
from probes.train import best_probe
from runtime import pack
from steer.directions import select_pairs
from steer.hooks import Steerer
from steer.s4_lite import compute_v
from tt.common import ROOT, load, seed_all
from tt.modelutil import load_any, pick_device, snapshot
from tune import baked_lite as L
from tune import full_lite as F
from tune import s10_joint, search

EDITIONS = ("lite", "baked-lite", "baked", "full-lite", "full")
BAKED, PYTHON_ONLY = ("baked-lite", "baked"), ("full-lite", "full")
SIZES = {"quick": {"direction": 24, "selection": 12, "test": 20, "samples": 3, "think": 4096, "answer": 768, "latency": 0},
         "standard": {"direction": 60, "selection": 40, "test": 100, "samples": 4, "think": 16384, "answer": 2048, "latency": 0}}
LITE_GAMMAS = (0.25, 0.5, 1.0, 1.5)


def say(work: Path, edition: str, step: str) -> None:
    print(f"== {step}", flush=True)
    L.write_json(work / "progress.json", {"edition": edition, "step": step})


IMAGE = "thinktrim-sandbox"


def ensure_sandbox() -> None:
    """Coding questions run model-written programs: only inside a Docker container without network, or (Linux) in an
    unshared network namespace with a time limit. Never unprotected (R5)."""
    os.environ.pop("TT_ALLOW_UNSANDBOXED", None)
    os.environ.pop("TT_SANDBOX_IMAGE", None)
    if shutil.which("docker"):
        have = subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True).returncode == 0
        if not have:
            print("building the sandbox container (first time only)", flush=True)
            have = subprocess.run(["docker", "build", "-t", IMAGE, "-"], input=(ROOT / "Dockerfile.sandbox").read_bytes()).returncode == 0
        if have:
            os.environ["TT_SANDBOX_IMAGE"] = IMAGE
    if not (checkers.sandbox_ok() and checkers.check_code("```python\nprint(1)\n```", [{"type": "stdin", "input": "", "output": "1"}], timeout=60)):
        raise SystemExit("STOP: coding questions need a safe sandbox. On Windows install and start Docker Desktop; on Linux allow Docker "
                         "or 'unshare'. Or prepare without coding questions.")


def config(model: str, revision: str, size: str, model_dir: Path, coding: bool = False) -> dict:
    cfg, s = F.config(), SIZES[size]
    cfg.update(base_model=model, revision=revision, traces_per_direction_question=s["samples"], latency_questions=s["latency"],
               questions={**cfg["questions"], **{k: s[k] for k in ("direction", "selection", "test")}},
               thinking_cap={"value": s["think"]}, answer_cap={"value": s["answer"]})
    if coding:                                                  # programs are longer than a number
        cfg["answer_cap"] = {"value": max(s["answer"], 2048)}
        cfg["full_lite"]["settled"] = {**cfg["full_lite"]["settled"], "answer_cap": 1024}
    gen = model_dir / "generation_config.json"
    if gen.exists():
        g = json.loads(gen.read_text(encoding="utf-8"))
        cfg["sampling"] = {**cfg["sampling"], **{k: g[k] for k in ("temperature", "top_p", "top_k") if g.get(k) is not None}}
    return cfg


def add_code(work: Path, cfg: dict) -> None:
    """Coding problems with tests (TACO train split) added to all three question sets, none shared between them."""
    from prep.datasets import taco_train
    n = {k: max(4, cfg["questions"][k] // 4) for k in ("direction", "selection", "test")}
    rows = taco_train(limit=4 * sum(n.values()))
    random.Random(cfg["seed"]).shuffle(rows)
    if len(rows) < sum(n.values()):
        raise SystemExit("STOP: not enough coding problems could be read")
    i = 0
    for which, k in n.items():
        for r in rows[i:i + k]:
            L.append(work / f"questions/{which}.jsonl", r)
        i += k


def prepare_data(work: Path, cfg: dict, coding: bool = False) -> None:
    """Maths (MATH train / MATH-500), logic puzzles when Reasoning Gym is installed, and coding problems when asked."""
    if (work / "questions/ready").exists():
        return
    shutil.rmtree(work / "questions", ignore_errors=True)       # a half-built set from an interrupted start
    L.cmd_data(work, cfg)
    if coding:
        add_code(work, cfg)
    add_logic(work, cfg)
    (work / "questions/ready").write_text("ok", encoding="utf-8")


def add_logic(work: Path, cfg: dict) -> None:
    try:
        from prep.datasets import logic_train
        tasks = load("datasets.json")["train"]["logic"]["tasks"]
        n = {k: max(len(tasks), cfg["questions"][k] // 4) for k in ("direction", "selection")}
        rows = logic_train(sum(n.values()), tasks, cfg["seed"])
    except Exception as e:                                     # the package is optional on Windows (needs a compiler)
        print(f"logic puzzles skipped ({type(e).__name__})")
        return
    random.Random(cfg["seed"]).shuffle(rows)
    for which, part in (("direction", rows[:n["direction"]]), ("selection", rows[n["direction"]:n["direction"] + n["selection"]])):
        for r in part:
            L.append(work / f"questions/{which}.jsonl", r)


# ---------------- per-edition directions and settings ----------------
def lite_vector(ctx, rows: list[dict]) -> torch.Tensor:
    """Constant vector from the shortest and longest CORRECT answers of the same question (S4.2)."""
    path = ctx.work / "lite.pt"
    if not path.exists():
        correct: dict = {}
        look = {(r["qid"], r["sample"]): r for r in rows}
        for r in rows:
            if r["correct"]:
                correct.setdefault(r["qid"], []).append((len(r["think_ids"]), r["sample"]))
        pairs = [(look[(q, a)]["prompt_ids"], look[(q, a)]["think_ids"], look[(q, b)]["think_ids"]) for q, (a, b) in select_pairs(correct).items()]
        if not pairs:
            raise SystemExit("STOP: no question has two correct answers of clearly different length: Lite cannot be built for this model")
        torch.save(compute_v(ctx.model, pairs, list(range(1, ctx.facts["num_layers"] + 1))), path)
    return torch.load(path, map_location="cpu", weights_only=True)


def difficulty_probe(ctx, rows: list[dict]) -> dict:
    """Full tier: which questions are hard (pass rate under 50%), read from the last prompt token (S7)."""
    path = ctx.work / "difficulty.npz"
    if not path.exists():
        items = {q["id"]: q for q in ctx.questions("direction")}
        rate = {q: np.mean([r["correct"] for r in rows if r["qid"] == q]) for q in items if any(r["qid"] == q for r in rows)}
        parts: dict = {"fit": [], "dev": []}
        for hard in (True, False):                              # both classes in both parts
            qs = sorted(q for q, p in rate.items() if (p < 0.5) == hard)
            random.Random(ctx.cfg["seed"]).shuffle(qs)
            cut = round(0.7 * len(qs))
            parts["fit"] += qs[:cut]
            parts["dev"] += qs[cut:]
        y = {k: np.array([int(rate[q] < 0.5) for q in v]) for k, v in parts.items()}
        if any(len(set(v)) < 2 for v in y.values()):
            raise SystemExit("STOP: the practice questions are all easy or all hard for this model: Full cannot learn difficulty (try --size standard)")
        layers = F.probe_layers(ctx)
        X = {k: by_layer(prompt_features(ctx.model, [ctx.prompt(items[q]) for q in v], layers), layers) for k, v in parts.items()}
        layer, probe = best_probe({l: (X["fit"][l], X["dev"][l]) for l in layers}, y["fit"], y["dev"])
        if probe["auroc"] <= 0.5:
            raise SystemExit(f"STOP: the difficulty probe is no better than chance (AUROC {probe['auroc']:.2f})")
        np.savez(path, w=probe["w"], b=probe["b"], layer=layer)
    d = np.load(path)
    return {"w": d["w"], "b": float(d["b"]), "layer": int(d["layer"])}


def settings(edition: str, ctx) -> list[dict]:
    cfg, E = ctx.cfg, ctx.facts["edit_layers"]
    fl = cfg["full_lite"]
    if edition == "lite":
        return [{"kind": "lite", "gamma": g} for g in LITE_GAMMAS]
    if edition == "baked-lite":
        return L.candidates(cfg, False, False)["b1"]
    if edition == "baked":
        ranges = [E, E[:max(1, len(E) // 2)], E[len(E) // 2:]]
        return ([{"kind": "b1", "alpha": a, "layers": r} for r in ranges for a in (0.5, 1.0)]
                + [{"kind": "b2", **g} for g in cfg["b2_grid"]["value"]])
    g = fl["gammas"]["value"]
    if edition == "full-lite":
        return [{"kind": "full-lite", "gamma": x, "tau": t} for x in g for t in fl["taus"]["value"]]
    pairs = [(lo, hi) for lo in [0.0, *g] for hi in g if lo < hi]
    return [{"kind": "full", "gamma_min": lo, "gamma_max": hi, "tau": t} for lo, hi in pairs for t in fl["taus"]["value"]]


def runtime_for(ctx, s: dict, rows: list[dict]):
    if s["kind"] == "full-lite":
        return F.runtime(ctx, s["gamma"], s["tau"])
    return F.runtime(ctx, s["gamma_min"], s["tau"], gamma_max=s["gamma_max"], difficulty=difficulty_probe(ctx, rows))


def evaluate(ctx, s: dict, items: list[dict], path: Path, seed: int, rows: list[dict]) -> list[dict]:
    name = L.setting_name(s)
    if s["kind"] == "lite":
        v = lite_vector(ctx, rows)
        layers = [l for l in ctx.facts["edit_layers"] if l >= 2]            # llama.cpp cannot steer layer 1
        return L.answers(ctx, path, name, items, 1, seed, lambda: Steerer(ctx.model, {l: v[l - 1] for l in layers}, gamma=s["gamma"], mode="all"))
    if s["kind"] in ("b1", "b2"):
        with L.applied(ctx, s):
            return L.answers(ctx, path, name, items, 1, seed)
    return F.runtime_answers(ctx, path, name, items, seed, runtime_for(ctx, s, rows))


def summary(rs: list[dict]) -> tuple[float, float, int]:
    return (100 * float(np.mean([r["correct"] for r in rs])), float(np.mean([r["think_tokens"] for r in rs])),
            sum(r["finish"] == "length" or r["looping"] for r in rs))


def build_shared(ctx, edition: str) -> list[dict]:
    say(ctx.work, edition, "full-thinking practice answers")
    rows = L.stage_traces(ctx)
    if edition == "lite":
        say(ctx.work, edition, "computing the constant direction")
        lite_vector(ctx, rows)
    else:
        say(ctx.work, edition, "computing the direction")
        L.stage_direction(ctx, rows, b2=edition == "baked")
    if edition in PYTHON_ONLY:
        say(ctx.work, edition, "training the stop detector")
        F.stage_probe(ctx, F.stage_settled_answers(ctx, rows), rows)
    if edition == "full":
        say(ctx.work, edition, "training the difficulty detector")
        difficulty_probe(ctx, rows)
    return rows


def pick(ctx, edition: str, rows: list[dict]) -> dict:
    """Presets from the SELECTION questions only; saved before any test question is read."""
    saved = ctx.work / f"presets_{edition}.json"
    if saved.exists():
        return json.loads(saved.read_text(encoding="utf-8"))
    items, path = ctx.questions("selection"), ctx.work / "selection.jsonl"
    say(ctx.work, edition, "answering the selection questions without any change")
    base_acc, base_tok, base_broken = summary(L.answers(ctx, path, "unedited", items, 1, 2000))
    front = []
    todo = settings(edition, ctx)
    for i, s in enumerate(todo, 1):
        say(ctx.work, edition, f"trying setting {i} of {len(todo)}")
        acc, tok, broken = summary(evaluate(ctx, s, items, path, 2000, rows))
        if tok < base_tok and broken <= base_broken + ctx.cfg["selection_rule"]["max_extra_broken"]:
            front.append({"theta": s, "acc": acc, "tokens": tok})
    out = {"full_accuracy": base_acc, "full_tokens": base_tok, "presets": search.pick_presets(front, base_acc)}
    L.write_json(saved, out)
    return out


def report_cards(ctx, edition: str, chosen: dict, rows: list[dict]) -> dict:
    items, path = ctx.questions("test"), ctx.work / "test.jsonl"
    cards = {}
    for name, p in chosen["presets"].items():
        test = None
        if p is not None:
            say(ctx.work, edition, f"measuring the {name} preset on the test questions")
            a, t, _ = summary(evaluate(ctx, p["theta"], items, path, 3000, rows))
            a0, t0, _ = summary(L.answers(ctx, path, "unedited", items, 1, 3000))
            test = {"questions": len(items), "accuracy": round(a, 1), "accuracy_unchanged_model": round(a0, 1),
                    "thinking_tokens": round(t), "thinking_tokens_unchanged_model": round(t0)}
        cards[name] = s10_joint.report_card(ctx.facts["model_id"], name, p, chosen["full_accuracy"], chosen["full_tokens"], test)
    return cards


# ---------------- export ----------------
def gguf(model_dir: Path, out: Path, outtype: str = "q8_0") -> bool:
    """HF folder -> GGUF for llama.cpp. False (with a message) if the converter is not installed or fails."""
    if out.exists():
        return True
    src = baked_to_gguf.default_src()
    if not (src / "convert_hf_to_gguf.py").exists():
        print("llama.cpp converter not installed: no GGUF file (the Python engine still runs this edition)")
        return False
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_suffix(".part")
    r = subprocess.run([sys.executable, str(src / "convert_hf_to_gguf.py"), str(model_dir), "--outfile", str(part), "--outtype", outtype],
                       env={**os.environ, "PYTHONPATH": str(src / "gguf-py")}, capture_output=True, text=True, errors="replace")
    if r.returncode:
        print("GGUF conversion failed (the Python engine still runs this edition):\n" + r.stderr[-1500:])
        return False
    part.replace(out)
    return True


def pack_parts(ctx, s: dict, rows: list[dict]) -> tuple[dict, dict, int, int]:
    """(tensors, theta, lp, ls) of one setting, in the model-pack layout."""
    if s["kind"] in ("full-lite", "full"):
        rt = runtime_for(ctx, s, rows)
        layers, vec, scale = list(rt.vectors), rt.vectors, rt.scales
        diff, u, c, theta, lp, ls = rt.diff, rt.exit.u, rt.exit.c, rt.theta, rt.lp, rt.ls
    else:
        layers = [l for l in ctx.facts["edit_layers"] if l >= 2] or ctx.facts["edit_layers"]
        hidden = ctx.facts["hidden_size"]
        constant = s["kind"] == "lite"
        v = lite_vector(ctx, rows) if constant else None
        vec = {l: v[l - 1] if constant else torch.zeros(hidden) for l in layers}
        scale = {l: 1.0 for l in layers}
        diff, u, c, lp, ls = {"w": np.zeros(hidden, np.float32), "b": 0.0}, np.zeros(hidden, np.float32), 0.0, 1, 1
        theta = {"la": layers[0], "lb": layers[-1], "gamma_min": 0.0, "gamma_max": 0.0, "tau": 2.0, "k_min": 999}
        if constant:
            theta.update(mode="all", gamma=s["gamma"])
    t = {f"s_hat.{l}": np.asarray(vec[l].float(), np.float32) for l in layers}
    t.update({f"m.{l}": np.float32(scale[l]) for l in layers})
    t.update({"diff_w": np.asarray(diff["w"], np.float32), "diff_b": np.float32(diff["b"]), "settled_u": np.asarray(u, np.float32), "settled_c": np.float32(c)})
    return t, theta, lp, ls


def export(ctx, edition: str, chosen: dict, cards: dict, rows: list[dict], model_dir: Path, out: Path, four_bit: bool) -> None:
    say(ctx.work, edition, "saving the edition")
    f = ctx.facts
    info = {k: f[k] for k in ("think_start_id", "think_end_id", "eos_ids", "boundary_ids", "prefill_ids")}
    arch = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    hint = arch.get("text_config", arch)["model_type"].replace("_text", "").replace("_", "")
    presets, made = {}, {}
    for name, p in chosen["presets"].items():
        if p is None:
            presets[name] = None
            continue
        s = p["theta"]
        spec = {"pack": f"packs/{name}", "settings": s}
        t, theta, lp, ls = pack_parts(ctx, s, rows)
        pack.write_pack(out / spec["pack"], {"model_id": f["model_id"], "revision": f["revision"], "model": info,
                                             "presets": {name: theta}, "lp": lp, "ls": ls, "version": 1}, t, cards[name])
        if edition in BAKED:
            key = made.setdefault(json.dumps(s, sort_keys=True), name)          # presets with equal settings share one model
            spec["model"] = f"models/{key}"
            if not (out / spec["model"] / B.MANIFEST).exists():
                B.save_edit(model_dir, out / spec["model"], L.changed_tensors(ctx, s), {"method": f"{edition} {L.setting_name(s)}", "layers": s.get("layers") or f["edit_layers"]},
                            ctx.work / "gated.pt", ctx.work / "means.pt" if s["kind"] == "b2" else None, base_id=f["model_id"], revision=f["revision"])
            if gguf(out / spec["model"], out / f"gguf/{key}.gguf"):
                spec["gguf"] = f"gguf/{key}.gguf"
        if edition == "lite" and gguf(model_dir, out / "gguf/base.gguf"):
            v = lite_vector(ctx, rows)
            write_cvec(out / f"gguf/lite-{name}.gguf", {l: v[l - 1].float().numpy() for l in range(theta["la"], theta["lb"] + 1)}, model_hint=hint)
            spec.update(gguf="gguf/base.gguf", cvec=f"gguf/lite-{name}.gguf", scale=s["gamma"], la=theta["la"], lb=theta["lb"])
        presets[name] = spec
    plain = "gguf/base.gguf" if edition in (*BAKED, "lite") and any(presets.values()) and gguf(model_dir, out / "gguf/base.gguf") else None
    out.mkdir(parents=True, exist_ok=True)
    if (model_dir / "LICENSE").exists():
        shutil.copyfile(model_dir / "LICENSE", out / "LICENSE-model.txt")
    (out / "report_card.md").write_text("\n".join(s10_joint.card_markdown(c) for c in cards.values()), encoding="utf-8")
    L.write_json(out / "report_card.json", cards)
    L.write_json(out / "edition.json", {"format": 1, "edition": edition, "model_id": f["model_id"], "revision": f["revision"],
                                        "four_bit": four_bit, "work": os.path.relpath(ctx.work, out), "presets": presets, "plain_gguf": plain})


# ---------------- estimate and CLI ----------------
def billions(model: str) -> float:
    m = re.search(r"(\d+(?:\.\d+)?)\s*[Bb](?![a-z])", Path(model).name)
    return float(m.group(1)) if m else 8.0


def estimate(model: str, edition: str, size: str, device: str) -> str:
    s, B_ = SIZES[size], billions(model)
    n = {"lite": 4, "baked-lite": 4, "baked": 8, "full-lite": 6, "full": 12}[edition]
    think = 0.6 * s["think"]
    tokens = think * (s["direction"] * s["samples"] + s["selection"] * (1 + n) + s["test"] * 3)
    speed = (60 if device == "cuda" else 8 / max(1.0, B_ * 1.3))
    hours = tokens / speed / 3600
    return (f"{edition} for {model} ({size}) on {device}: about {tokens / 1e6:.1f} million tokens to generate, "
            f"roughly {hours:.0f} hours (a rough guess). The model needs about {B_ * (2 if device == 'cuda' else 4):.0f} GB of memory.")


def run(a) -> int:
    out = Path(a.out)
    work, target = out / "work", out / a.edition
    device = pick_device(a.device)
    if a.dry_run:
        print(estimate(a.model, a.edition, a.size, device))
        if a.coding:
            print("With coding questions: about 300 MB more to download, a quarter more questions, and a sandbox (Docker or Linux).")
        return 0
    if a.four_bit and a.edition in BAKED:
        raise SystemExit("STOP: Baked editions change the stored weights, which needs full precision: prepare without --four-bit")
    if a.coding:
        say(work, a.edition, "checking the code sandbox")
        ensure_sandbox()
    say(work, a.edition, "getting the model files")
    model_dir, revision = snapshot(a.model, a.revision)
    setup = work / "setup.json"
    if setup.exists():                                          # shared answers must come from the same model and size
        old = json.loads(setup.read_text(encoding="utf-8"))
        if (old["model"], old["size"], old["four_bit"], old.get("coding", False)) != (a.model, a.size, a.four_bit, a.coding):
            raise SystemExit(f"STOP: {out} was started for {old}: choose another folder")
    L.write_json(setup, {"model": a.model, "size": a.size, "four_bit": a.four_bit, "coding": a.coding})
    cfg = config(a.model, revision, a.size, model_dir, a.coding)
    facts = L.model_facts(model_dir, cfg)
    if facts["think_start_id"] is None or facts["think_end_id"] is None or not facts["boundary_ids"]:
        raise SystemExit("STOP: this model has no <think> markers: only Qwen reasoning models are supported")
    say(work, a.edition, "getting the questions")
    prepare_data(work, cfg, a.coding)
    seed_all(cfg["seed"])
    say(work, a.edition, "loading the model")
    from transformers import AutoTokenizer
    model = load_any(model_dir, device, a.four_bit)
    bs = L.batch_from_memory(cfg, facts, torch.cuda.mem_get_info()[0] / 1e9) if device == "cuda" else 2
    ctx = L.Ctx(model, AutoTokenizer.from_pretrained(model_dir), facts, cfg, work, bs)
    rows = build_shared(ctx, a.edition)
    chosen = pick(ctx, a.edition, rows)
    cards = report_cards(ctx, a.edition, chosen, rows)
    export(ctx, a.edition, chosen, cards, rows, model_dir, target, a.four_bit)
    say(work, a.edition, "finished" if any(chosen["presets"].values()) else "finished: no setting qualified for any preset")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision")
    ap.add_argument("--edition", required=True, choices=EDITIONS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", default="quick", choices=SIZES)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--four-bit", action="store_true")
    ap.add_argument("--coding", action="store_true", help="also prepare with coding problems (needs Docker, or Linux with unshare)")
    ap.add_argument("--dry-run", action="store_true")
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
