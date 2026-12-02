"""Stage runners S4-S10 on the S3 data files, plus a command line.  python -m tt.stages <stage> --work DIR [--dry-run]

Every runner takes a Ctx (model, tokenizer, generation backend, work directory) so the same code runs on the real model
(GPU, NOT RUN yet) and in the CPU rehearsal on a tiny random model (tt/rehearsal.py). Files under <work>:
  train/{math,code,logic}_all.jsonl, train/splits.json, train/traces.jsonl (with prompt_ids), train/labels.jsonl   (S3)
  results/s4/v.pt, s4/front.json, s6/gated.pt, s6/front.json, s7/difficulty.npz, s8/settled.npz, pack/                 (here)
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from eval import checkers
from eval import prompts as P
from eval.run_baselines import sampling
from probes import features, s8
from probes import train as ptrain
from prep.s3_build import DOMAINS, pass_rates, read
from runtime import pack
from runtime.run import ThinkTrimRuntime
from steer import gated, s4_lite
from steer.directions import select_pairs
from tt.common import Plan, add_dry_run, load, show, val
from tt.modelutil import decoder_layers
from tune import s10_joint, search
from tune.evaluate import steered_eval


@dataclass
class Ctx:
    model: object
    tok: object
    backend: object
    boundary: list
    work: Path
    seed: int = 0
    trials: int = 75
    dev_n: int = 200
    samples: int = 1
    max_tokens: int | None = None
    probe_every: int = 4
    answer_tokens: int | None = None   # S8 forced-answer length override (tests)

    @property
    def L(self) -> int:
        return len(decoder_layers(self.model))

    @property
    def probe_layers(self) -> list[int]:
        return [l for l in range(1, self.L + 1) if l % self.probe_every == 0] or [self.L]


# ---- data access ----
def items(ctx: Ctx, which: str) -> dict:
    sp = json.loads((ctx.work / "train/splits.json").read_text())
    out = {}
    for d in DOMAINS:
        ids = set(sp[d][which])
        out.update({r["id"]: r for r in read(ctx.work / f"train/{d}_all.jsonl") if r["id"] in ids})
    return out


def traces(ctx: Ctx) -> list[dict]:
    return read(ctx.work / "train/traces.jsonl")


def _thoughts(ctx: Ctx) -> dict:
    return {(l["qid"], l["trace"]): l["thoughts"] for l in read(ctx.work / "train/labels.jsonl")}


def _out(ctx: Ctx, sub: str) -> Path:
    p = ctx.work / "results" / sub
    p.mkdir(parents=True, exist_ok=True)
    return p


# ---- S4 ----
def s4_capture(ctx: Ctx) -> torch.Tensor:
    """S4.1/S4.2: constant direction v(l), all layers, from shortest vs longest correct trace pairs of fit questions."""
    fit = items(ctx, "fit")
    rows = [r for r in traces(ctx) if r["qid"] in fit and r["correct"]]
    by, look = {}, {}
    for r in rows:
        by.setdefault(r["qid"], []).append((r["think_tokens"], r["trace"]))
        look[(r["qid"], r["trace"])] = r
    pairs = [(look[(q, s)]["prompt_ids"], look[(q, s)]["think_ids"], look[(q, l)]["think_ids"]) for q, (s, l) in select_pairs(by).items()]
    if not pairs:
        raise SystemExit("S3/S4 stop rule: no question has >= 2 correct traces with lengths differing by 1.5x: tell the owner")
    v = s4_lite.compute_v(ctx.model, pairs, list(range(1, ctx.L + 1)))
    torch.save(v, _out(ctx, "s4") / "v.pt")
    return v


def s4_search(ctx: Ctx, v: torch.Tensor) -> list[dict]:
    dev = list(items(ctx, "dev").values())[: ctx.dev_n]
    vec = {l: v[l - 1] for l in range(1, ctx.L + 1)}

    def evaluate(th):
        r = steered_eval(ctx.model, ctx.backend, ctx.tok, dev, vec, th, mode="all", max_tokens=ctx.max_tokens, samples=ctx.samples, seed=ctx.seed)
        return r["acc"], r["tokens"]
    front = search.search(evaluate, search.lite_space(ctx.L), ctx.trials, ctx.seed)
    (_out(ctx, "s4") / "front.json").write_text(json.dumps(front))
    return front


# ---- S6 ----
def s6_stats(ctx: Ctx):
    """S6.1: gated direction s_hat(l) and boundary size m(l), domains pooled with equal weight."""
    th, fit, per_domain = _thoughts(ctx), items(ctx, "fit"), {}
    for r in traces(ctx):
        if r["qid"] in fit and th.get((r["qid"], r["trace"])):
            per_domain.setdefault(r["domain"], []).append({"prompt_ids": r["prompt_ids"], "think_ids": r["think_ids"], "thoughts": th[(r["qid"], r["trace"])]})
    L = list(range(1, ctx.L + 1))
    s_hat, m = gated.finish([gated.gated_stats(ctx.model, t, L) for t in per_domain.values()])
    torch.save({"s_hat": s_hat, "m": m}, _out(ctx, "s6") / "gated.pt")
    return s_hat, m


def s6_search(ctx: Ctx, s_hat, m) -> list[dict]:
    dev = list(items(ctx, "dev").values())[: ctx.dev_n]
    vec, sc = {l: s_hat[l - 1] for l in range(1, ctx.L + 1)}, {l: float(m[l - 1]) for l in range(1, ctx.L + 1)}

    def evaluate(th):
        r = steered_eval(ctx.model, ctx.backend, ctx.tok, dev, vec, th, mode="gated", scales=sc, max_tokens=ctx.max_tokens,
                         samples=ctx.samples, seed=ctx.seed, boundary_ids=ctx.boundary)
        return r["acc"], r["tokens"]
    front = search.search(evaluate, search.lite_space(ctx.L), ctx.trials, ctx.seed)
    (_out(ctx, "s6") / "front.json").write_text(json.dumps(front))
    return front


# ---- S7 ----
def s7_difficulty(ctx: Ctx) -> dict:
    """S7.1-S7.3: y = 1 if pass rate < 0.5; best layer and regularisation by dev AUROC."""
    pr, fit, dev = pass_rates([r for r in traces(ctx)]), items(ctx, "fit"), items(ctx, "dev")
    L = ctx.probe_layers

    def build(its):
        qs = [q for q in its if q in pr]
        X = features.prompt_features(ctx.model, [P.prompt_ids(ctx.tok, its[q]["question"], its[q]["domain"]) for q in qs], L)
        return features.by_layer(X, L), np.array([int(pr[q] < 0.5) for q in qs])
    (Xf, yf), (Xd, yd) = build(fit), build(dev)
    if len(set(yf)) < 2 or len(set(yd)) < 2:
        raise SystemExit("S7 stop: pass rates have only one class (all easy or all hard): the probe cannot be trained; tell the owner")
    layer, probe = ptrain.best_probe({l: (Xf[l], Xd[l]) for l in L}, yf, yd)
    np.savez(_out(ctx, "s7") / "difficulty.npz", w=probe["w"], b=probe["b"], layer=layer, auroc=probe["auroc"])
    return {"layer": layer, **probe}


# ---- S8 ----
def s8_settled(ctx: Ctx) -> dict:
    """S8.1-S8.3: forced-end labels at sampled boundaries of correct traces, probe trained on fit questions, layer chosen on dev."""
    th, fit, dev = _thoughts(ctx), items(ctx, "fit"), items(ctx, "dev")
    allq = {**fit, **dev}
    tr = [{**r, "thoughts": th[(r["qid"], r["trace"])]} for r in traces(ctx) if r["correct"] and r["qid"] in allq and th.get((r["qid"], r["trace"]))]
    rows = s8.settled_rows(ctx.backend, ctx.tok, tr, allq, k=10, seed=ctx.seed, max_tokens=ctx.answer_tokens)
    look = {(t["qid"], t["trace"]): t for t in tr}
    L = ctx.probe_layers
    X = {"fit": [], "dev": []}
    y = {"fit": [], "dev": []}
    for r in rows:
        t = look[(r["qid"], r["trace"])]
        part = "fit" if r["qid"] in fit else "dev"
        X[part].append(features.boundary_features(ctx.model, t["prompt_ids"] + t["think_ids"], [r["pos"]], L)[0])
        y[part].append(r["y"])
    if min(len(y["fit"]), len(y["dev"])) == 0 or any(len(set(v)) < 2 for v in y.values()):
        raise SystemExit("S8 stop: forced-end labels have too few examples or one class; tell the owner")
    f = {p: np.stack(X[p]) for p in X}
    layer, probe = ptrain.best_probe({l: (f["fit"][:, i], f["dev"][:, i]) for i, l in enumerate(L)}, np.array(y["fit"]), np.array(y["dev"]))
    np.savez(_out(ctx, "s8") / "settled.npz", u=probe["w"], c=probe["b"], layer=layer, auroc=probe["auroc"])
    return {"layer": layer, **probe}


# ---- pack and system evaluation (S9, S10, S11.1) ----
def build_pack(ctx: Ctx, presets: dict, model_id: str, report: dict | None = None) -> Path:
    g, d, s = torch.load(_out(ctx, "s6") / "gated.pt", weights_only=True), np.load(_out(ctx, "s7") / "difficulty.npz"), np.load(_out(ctx, "s8") / "settled.npz")
    t = {f"s_hat.{l}": g["s_hat"][l - 1].numpy() for l in range(1, ctx.L + 1)}
    t.update({f"m.{l}": np.float32(g["m"][l - 1]) for l in range(1, ctx.L + 1)})
    t.update({"diff_w": d["w"], "diff_b": np.float32(d["b"]), "settled_u": s["u"], "settled_c": np.float32(s["c"])})
    man = {"model_id": model_id, "revision": "TODO: exact model revision", "presets": presets, "lp": int(d["layer"]), "ls": int(s["layer"]), "version": 1}
    out = ctx.work / "pack"
    pack.write_pack(out, man, t, report or {"note": "TODO: filled by S10.3 on the real model"})
    return out


def runtime_for(ctx: Ctx, theta: dict) -> ThinkTrimRuntime:
    g, d, s = torch.load(_out(ctx, "s6") / "gated.pt", weights_only=True), np.load(_out(ctx, "s7") / "difficulty.npz"), np.load(_out(ctx, "s8") / "settled.npz")
    t = {f"s_hat.{l}": g["s_hat"][l - 1].numpy() for l in range(1, ctx.L + 1)}
    t.update({f"m.{l}": np.float32(g["m"][l - 1]) for l in range(1, ctx.L + 1)})
    t.update({"diff_w": d["w"], "diff_b": np.float32(d["b"]), "settled_u": s["u"], "settled_c": np.float32(s["c"])})
    info = json.loads((Path(__file__).resolve().parents[1] / "configs/model.json").read_text())
    tk = ctx.tok
    ids = {"think_start": tk.convert_tokens_to_ids("<think>"), "think_end": tk.convert_tokens_to_ids("</think>"),
           "end_marker": tk("\n</think>\n\n", add_special_tokens=False)["input_ids"], "eos": info["eos_ids"]}
    return ThinkTrimRuntime(ctx.model, ids, t, theta, int(d["layer"]), int(s["layer"]), ctx.boundary)


def eval_runtime(ctx: Ctx, rt: ThinkTrimRuntime, its: list[dict], max_new: int, samples: int = 1):
    """Per-question accuracy in [0,1] and mean thinking tokens for the full system, batched (the backend's batch size)."""
    sp, ok, tok_n = load("generation.json")["sampling"], [], []
    flat = [it for it in its for _ in range(samples)]
    prompts = [P.prompt_ids(ctx.tok, it["question"], it["domain"]) for it in flat]
    bs = getattr(ctx.backend, "bs", 1)
    for i in range(0, len(flat), bs):
        outs = rt.generate_batch(prompts[i:i + bs], max_new, sp["temperature"], sp["top_p"], sp["top_k"], ctx.seed + i)
        for it, out in zip(flat[i:i + bs], outs):
            think, ans, closed = P.split_response(ctx.tok, out["ids"])
            ok.append(closed and checkers.check(it["domain"], P.decode_answer(ctx.tok, ans), it))
            tok_n.append(len(think))
    return np.array(ok, float).reshape(len(its), samples).mean(1), float(np.mean(tok_n))


def eval_full(ctx: Ctx, its: list[dict], max_tokens: int, samples: int = 1):
    """Unsteered full-thinking baseline on the same questions (same backend, same sampling)."""
    prompts = [P.prompt_ids(ctx.tok, it["question"], it["domain"]) for it in its for _ in range(samples)]
    gens = ctx.backend.generate(prompts, sampling(max_tokens, ctx.seed))
    acc, toks = [], []
    for i, it in enumerate(its):
        ok = []
        for g in gens[i * samples:(i + 1) * samples]:
            think, ans, closed = P.split_response(ctx.tok, g.ids)
            ok.append(closed and checkers.check(it["domain"], P.decode_answer(ctx.tok, ans), it))
            toks.append(len(think))
        acc.append(float(np.mean(ok)))
    return np.array(acc), float(np.mean(toks))


def s10_run(ctx: Ctx, full_acc_points: float, max_new: int, n_items: int | None = None) -> dict:
    dev = list(items(ctx, "dev").values())[: n_items or ctx.dev_n]

    def evaluate(th):
        acc, tok_n = eval_runtime(ctx, runtime_for(ctx, th), dev, max_new)
        return 100 * float(acc.mean()), tok_n
    out = s10_joint.run(evaluate, ctx.L, ctx.trials, full_acc_points, ctx.seed)
    (_out(ctx, "s10") / "presets.json").write_text(json.dumps(out["presets"]))
    return out


# ---- command line (real model: GPU, NOT RUN yet) ----
STAGES = ["s4-capture", "s4-search", "s6-stats", "s6-search", "s7", "s8", "pack", "s10"]


def plan(stage: str) -> Plan:
    w = load("workload.json")["train"]
    nq = sum(w[d]["questions"] for d in DOMAINS)
    s = load("search_space.json")["search"]
    return {
        "s4-capture": Plan("S4.1/S4.2 capture v", ["HF forward passes over short/long trace pairs"], extra_gpu_h=1.0),
        "s4-search": s4_lite.plan("search"),
        "s6-stats": Plan("S6.1 gated statistics", ["HF forward passes over labelled fit traces, boundary positions only"], extra_gpu_h=2.0),
        "s6-search": Plan("S6.4 gated search", [f"{s['trials']} trials x {s['dev_questions']} dev questions, HF steered"], gen_tokens=s["trials"] * s["dev_questions"] * 4000, backend="hf"),
        "s7": Plan("S7 difficulty probe", [f"hidden state at the last prompt token for {nq} questions, every 4th layer", "logistic regression per layer"], extra_gpu_h=1.0),
        "s8": Plan("S8 settled probe", ["forced-end answers at <=10 boundaries per correct trace", "probe features, train, choose layer"], gen_tokens=nq * 0.7 * 10 * 300, extra_gpu_h=2.0),
        "pack": Plan("S11.1 write model pack", ["assemble tensors and manifest, checksums"]),
        "s10": Plan("S10 joint search", [f"{s['trials']} trials x {s['dev_questions']} dev questions with the full system (batched)"], gen_tokens=s["trials"] * s["dev_questions"] * 3000, backend="hf"),
    }[stage]


def _batch(model, max_total_tokens: int) -> int:
    """HF batch size from the GPU memory left after loading the model (see tt.backends.hf_batch_size)."""
    from tt.backends import hf_batch_size
    free, _ = torch.cuda.mem_get_info()
    return hf_batch_size(max_total_tokens, free / 1e9)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=STAGES)
    ap.add_argument("--work", default="work")
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--trials", type=int, default=load("search_space.json")["search"]["trials"])
    ap.add_argument("--seed", type=int, default=0)
    add_dry_run(ap)
    a = ap.parse_args(argv)
    if a.dry_run:
        show(plan(a.stage))
        return 0
    from transformers import AutoTokenizer
    from tt.backends import HFBackend
    from tt.modelutil import load_real
    tok = AutoTokenizer.from_pretrained(a.model)
    model = load_real(a.model)
    info = json.loads((Path(__file__).resolve().parents[1] / "configs/model.json").read_text())
    boundary = json.loads((Path(__file__).resolve().parents[1] / "configs/boundary_tokens.json").read_text())["ids"]
    ctx = Ctx(model, tok, HFBackend(model, info["eos_ids"], pad_id=info["eos_ids"][-1], batch_size=_batch(model, val(load("generation.json"), "search_thinking_max_tokens") + 2048 + 2048)), boundary, Path(a.work), a.seed, a.trials,
              max_tokens=val(load("generation.json"), "search_thinking_max_tokens") + 2048)
    if a.stage == "s4-capture":
        s4_capture(ctx)
    elif a.stage == "s4-search":
        s4_search(ctx, torch.load(_out(ctx, "s4") / "v.pt", weights_only=True))
    elif a.stage == "s6-stats":
        s6_stats(ctx)
    elif a.stage == "s6-search":
        g = torch.load(_out(ctx, "s6") / "gated.pt", weights_only=True)
        s6_search(ctx, g["s_hat"], g["m"])
    elif a.stage == "s7":
        s7_difficulty(ctx)
    elif a.stage == "s8":
        s8_settled(ctx)
    else:
        raise SystemExit(f"`{a.stage}` needs the full-thinking dev accuracy from S2/S3 and the presets from S10: run it from a script with those numbers (see tt/rehearsal.py)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
