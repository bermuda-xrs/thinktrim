"""Baked Lite: a fast, low-data B1 weight edit on a small base model, with a three-way test (unedited, edited, matched token cap).
An INDICATION ONLY: it passes no gate (DECISIONS D24). Never run on a real model yet.

  python -m tune.baked_lite facts                 read the base model's public files -> configs/baked_lite_model.json (CPU)
  python -m tune.baked_lite data                  fetch and fix the questions by seed (CPU, public datasets server)
  python -m tune.baked_lite smoke                 FIRST GPU step: speed and peak memory, revised estimate, then STOP
  python -m tune.baked_lite run --approved        after the owner approves the smoke report: traces -> direction -> select ->
                                                  test -> latency -> save -> report.  Resumable; each answer is saved as it ends.
  add --dry-run to smoke or run to print steps, hours and cost without a GPU.
  options: --runtime-steering (steer with the same direction at run time), --b2 (Steer2Edit edits); both off by default.

B1 edits come from export/baked.py; the direction from steer/gated.py (execution - (reflection + transition) at boundary tokens).
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import random
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch

from eval import checkers, gates, stats
from eval import prompts as P
from export import baked as B
from export import baked_to_gguf
from prep import segment, splits
from prep.datasets import fetch_rows
from steer import gated
from steer.hooks import Steerer
from tt.backends import hf_batch_size
from tt.common import ROOT, seed_all
from tt.modelutil import decoder_layers, hidden_size, input_module, reset_state

METHOD_NAMES = {"b1": "baked-lite", "runtime": "runtime-steering", "b2": "baked-b2"}


def config() -> dict:
    return json.loads((ROOT / "configs/baked_lite.json").read_text(encoding="utf-8"))


def read(p) -> list[dict]:
    p = Path(p)
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l] if p.exists() else []


def append(p, row: dict) -> None:
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def write_json(p, obj) -> None:
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(obj, indent=1), encoding="utf-8")


def edit_layers(n_layers: int, lo: float, hi: float) -> list[int]:
    return list(range(max(1, math.ceil(lo * n_layers)), min(n_layers, round(hi * n_layers)) + 1))


# ---------------- facts and data (CPU) ----------------
def model_facts(src: Path, cfg: dict) -> dict:
    """Everything token- or layer-specific, derived from THIS model's own files."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(src)
    conf = json.loads((src / "config.json").read_text(encoding="utf-8"))
    text = conf.get("text_config", conf)
    n = text["num_hidden_layers"]
    types = text.get("layer_types") or ["full_attention"] * n
    full = [i + 1 for i, t in enumerate(types) if t == "full_attention"]
    msgs = [{"role": "user", "content": "hi"}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    gen = src / "generation_config.json"
    eos = json.loads(gen.read_text(encoding="utf-8"))["eos_token_id"] if gen.exists() else [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]
    opens = prompt.endswith("<think>\n")
    return {
        "_status": "DERIVED from the public model files, not from running the model",
        "model_id": cfg["base_model"], "revision": cfg["revision"], "architecture": conf["architectures"][0],
        "num_layers": n, "hidden_size": text["hidden_size"], "full_attention_layers_1based": full, "linear_attention_layers": n - len(full),
        "think_start_id": tok.convert_tokens_to_ids("<think>"), "think_end_id": tok.convert_tokens_to_ids("</think>"),
        "eos_ids": eos if isinstance(eos, list) else [eos],
        "boundary_ids": sorted(i for i in tok.get_vocab().values() if "\n\n" in tok.decode([i])),
        "thinking_prompt_opens_think": opens,
        "prefill_ids": [] if opens else tok("<think>\n", add_special_tokens=False)["input_ids"],      # appended to every thinking prompt
        "has_reasoning_effort": "reasoning_effort" in (tok.chat_template or ""),
        "edit_layers": edit_layers(n, cfg["layer_depth_frac"]["lo"], cfg["layer_depth_frac"]["hi"]),
        "kv_bytes_per_token": len(full) * 2 * text["num_key_value_heads"] * text["head_dim"] * 2,
        "licence": "apache-2.0",
    }


def pick_questions(train_rows: list[dict], bench_rows: list[dict], n: dict, seed: int) -> dict:
    """train_rows / bench_rows: {id, question, gold}. S3.2 overlap filter of the training pool against ALL benchmark texts."""
    kept, _ = splits.overlap_filter({r["id"]: r["question"] for r in train_rows}, [r["question"] for r in bench_rows])
    pool = sorted((r for r in train_rows if r["id"] in set(kept)), key=lambda r: r["id"])
    rng = random.Random(seed)
    rng.shuffle(pool)
    bench = sorted(bench_rows, key=lambda r: r["id"])
    random.Random(seed + 1).shuffle(bench)
    if len(pool) < n["direction"] + n["selection"] or len(bench) < n["test"]:
        raise SystemExit("STOP: not enough questions after the overlap filter")
    return {"direction": pool[:n["direction"]], "selection": pool[n["direction"]:n["direction"] + n["selection"]], "test": bench[:n["test"]]}


def cmd_data(work: Path, cfg: dict) -> None:
    bench = []
    for off in range(0, 500, 100):
        bench += fetch_rows("HuggingFaceH4/MATH-500", "default", "test", off)
    bench = [{"id": f"m500-{r['unique_id']}", "domain": "math", "question": r["problem"], "gold": r["answer"]} for r in bench]
    train = []
    for s in ("algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra", "precalculus"):
        for i, r in enumerate(fetch_rows("EleutherAI/hendrycks_math", s, "train", 0, 100)):
            gold = checkers.extract_boxed(r["solution"])
            if gold:
                train.append({"id": f"mt-{s}-{i}", "domain": "math", "question": r["problem"], "gold": gold})
    sets = pick_questions(train, bench, cfg["questions"], cfg["seed"])
    digest = {}
    for k, rows in sets.items():
        text = "".join(json.dumps(r) + "\n" for r in rows)
        (work / "questions").mkdir(parents=True, exist_ok=True)
        (work / f"questions/{k}.jsonl").write_text(text, encoding="utf-8")
        digest[k] = {"ids": [r["id"] for r in rows], "sha256": hashlib.sha256(text.encode()).hexdigest()}
    fixed = ROOT / "configs/baked_lite_question_ids.json"
    if fixed.exists() and work == ROOT / "data/baked_lite" and json.loads(fixed.read_text()) != digest:
        raise SystemExit("STOP: the fetched questions differ from configs/baked_lite_question_ids.json: tell the owner")
    if work == ROOT / "data/baked_lite":
        write_json(fixed, digest)
    print({k: len(v) for k, v in sets.items()})


# ---------------- generation ----------------
class Generator:
    """HF generate on the loaded model. Calls on_answer(index, ids, finish, seconds) the moment EACH answer ends, applies the
    model card's presence penalty (HF has none built in: -penalty on every token already generated in that answer), and halves
    the batch if the card runs out of memory."""

    def __init__(self, model, eos_ids, batch_size: int = 1):
        self.model, self.eos, self.bs = model, list(eos_ids), batch_size

    def run(self, prompts: list[list[int]], sampling: dict, max_new: int, seed: int, on_answer, steer_factory=None) -> None:
        i, delivered = 0, set()

        def once(k, *args):
            if k not in delivered:                  # a retried batch must not deliver an answer twice
                delivered.add(k)
                on_answer(k, *args)
        while i < len(prompts):
            chunk = list(range(i, min(i + self.bs, len(prompts))))
            try:
                self._batch(prompts, chunk, sampling, max_new, seed + i, once, steer_factory)
                i += len(chunk)
            except torch.cuda.OutOfMemoryError:
                if self.bs == 1:
                    raise
                self.bs //= 2
                torch.cuda.empty_cache()
                print(f"out of memory: batch size -> {self.bs}", flush=True)

    @torch.no_grad()
    def _batch(self, prompts, chunk, sampling, max_new, seed, on_answer, steer_factory):
        from transformers import LogitsProcessor, LogitsProcessorList
        eos, penalty = self.eos, sampling.get("presence_penalty", 0.0)
        dev = next(self.model.parameters()).device
        vocab = self.model.get_input_embeddings().num_embeddings
        pad = eos[-1] if eos[-1] < vocab else 0
        T = max(len(prompts[k]) for k in chunk)
        x = torch.tensor([[pad] * (T - len(prompts[k])) + prompts[k] for k in chunk], device=dev)
        att = torch.tensor([[0] * (T - len(prompts[k])) + [1] * len(prompts[k]) for k in chunk], device=dev)
        sent, t0 = set(), time.perf_counter()

        class Watch(LogitsProcessor):
            seen = None

            def __call__(self, input_ids, scores):
                new = input_ids[:, T:]
                if new.shape[1]:
                    if penalty:
                        if self.seen is None:
                            self.seen = torch.zeros_like(scores, dtype=torch.bool)
                        last = new[:, -1:]
                        self.seen.scatter_(1, last, True)
                    for row, tok in enumerate(new[:, -1].tolist()):
                        if tok in eos and row not in sent:
                            sent.add(row)
                            on_answer(chunk[row], new[row].tolist(), "stop", time.perf_counter() - t0)
                if penalty and self.seen is not None:
                    scores = scores - penalty * self.seen.to(scores.dtype)
                return scores

        greedy = sampling.get("temperature", 1.0) == 0
        kw = dict(do_sample=not greedy, max_new_tokens=max_new, eos_token_id=eos, pad_token_id=pad, logits_processor=LogitsProcessorList([Watch()]))
        if not greedy:
            kw.update(temperature=sampling["temperature"], top_p=sampling["top_p"], top_k=sampling["top_k"])
        torch.manual_seed(seed)
        reset_state(self.model)
        with (steer_factory() if steer_factory else contextlib.nullcontext()):
            out = self.model.generate(input_ids=x, attention_mask=att, **kw)[:, T:].tolist()
        wall = time.perf_counter() - t0
        for row, g in enumerate(out):
            if row not in sent:
                end = next((j for j, t in enumerate(g) if t in eos), None)
                on_answer(chunk[row], g if end is None else g[:end + 1], "length" if end is None else "stop", wall)


def looping(text: str) -> bool:
    """Broken output: the last 2,000 characters compress to under 12% of their size (the same phrase over and over)."""
    tail = text[-2000:].encode()
    return len(tail) >= 600 and len(zlib.compress(tail)) < 0.12 * len(tail)


class Ctx:
    def __init__(self, model, tok, facts: dict, cfg: dict, work: Path, batch_size: int = 1):
        self.model, self.tok, self.facts, self.cfg, self.work = model, tok, facts, cfg, work
        self.gen = Generator(model, facts["eos_ids"], batch_size)

    @property
    def sampling(self) -> dict:
        return self.cfg["sampling"]

    @property
    def think_cap(self) -> int:
        return self.cfg["thinking_cap"]["value"]

    @property
    def answer_cap(self) -> int:
        return self.cfg["answer_cap"]["value"]

    def prompt(self, item: dict) -> list[int]:
        return P.prompt_ids(self.tok, item["question"], item["domain"]) + self.facts.get("prefill_ids", [])

    def questions(self, which: str) -> list[dict]:
        rows = read(self.work / f"questions/{which}.jsonl")
        if not rows:
            raise SystemExit(f"no {which} questions in {self.work}: run `python -m tune.baked_lite data` first")
        return rows


def answers(ctx: Ctx, path: Path, method: str, items: list[dict], n_samples: int, seed: int, steer_factory=None, prompts=None, cap: int = 0) -> list[dict]:
    """Generate the missing (question, sample) answers of `method`, appending each to `path` as it finishes; return all rows."""
    done = {(r["qid"], r["sample"]) for r in read(path) if r["method"] == method}
    todo = [(it, j) for it in items for j in range(n_samples) if (it["id"], j) not in done]
    if todo:
        ps = [prompts[(it["id"], j)] if prompts else ctx.prompt(it) for it, j in todo]
        max_new = ctx.answer_cap if prompts else ctx.think_cap + ctx.answer_cap

        def save(i, ids, finish, seconds):
            it, j = todo[i]
            if prompts:                                  # token-cap answers: the prompt already closes the thinking block
                think, ans, closed = [], ids, True
            else:
                think, ans, closed = P.split_response(ctx.tok, ids)
                if len(think) > ctx.think_cap:           # over the thinking cap = truncated = wrong
                    closed, finish = False, "length"
            text = P.decode_answer(ctx.tok, ans)
            ok = closed and finish == "stop" and checkers.check(it["domain"], text, it)
            append(path, {"method": method, "qid": it["id"], "sample": j, "correct": bool(ok), "finish": finish, "closed": closed,
                          "think_tokens": cap if prompts else len(think), "total_tokens": len(ids), "seconds": seconds, "batch": ctx.gen.bs,
                          "looping": looping(ctx.tok.decode(ids)), "prompt_ids": ps[i], "think_ids": think})
        t0 = time.time()
        ctx.gen.run(ps, ctx.sampling, max_new, seed, save, steer_factory)
        new = [r for r in read(path) if r["method"] == method and (r["qid"], r["sample"]) in {(i["id"], j) for i, j in todo}]
        append(ctx.work / "timing.jsonl", {"file": path.name, "method": method, "seconds": time.time() - t0, "tokens": sum(r["total_tokens"] for r in new)})
    ids = {i["id"] for i in items}
    return [r for r in read(path) if r["method"] == method and r["qid"] in ids]


# ---------------- settings: B1 edit in place, runtime steering, B2 ----------------
class _CpuState:
    """The model's tensors, read to the CPU one at a time (export.baked does its arithmetic there)."""

    def __init__(self, model):
        self.s = model.state_dict()

    def keys(self):
        return self.s.keys()

    def __getitem__(self, k):
        return self.s[k].detach().cpu()


def directions(ctx: Ctx) -> dict:
    return torch.load(ctx.work / "gated.pt", map_location="cpu", weights_only=True)


def changed_tensors(ctx: Ctx, setting: dict) -> dict:
    d, w, layers = directions(ctx), _CpuState(ctx.model), setting.get("layers") or ctx.facts["edit_layers"]
    if setting["kind"] == "b1":
        return B.b1_edit(w, d["s_hat"], layers, setting["alpha"])
    if setting["kind"] == "b2":
        means = torch.load(ctx.work / "means.pt", map_location="cpu", weights_only=True)
        text = getattr(ctx.model.config, "text_config", ctx.model.config).to_dict()
        return B.b2_edit(w, text, d["s_hat"], means, layers, setting["rho_attn"], setting["rho_mlp"], setting["alpha"])[0]
    return {}


@contextlib.contextmanager
def applied(ctx: Ctx, setting: dict | None):
    """Use a setting: weight edits are written into the loaded model and restored bit for bit afterwards. Yields a steer
    factory for runtime steering, else None."""
    if setting is None:
        yield None
        return
    if setting["kind"] == "runtime":
        d, layers = directions(ctx), ctx.facts["edit_layers"]
        yield lambda: Steerer(ctx.model, {l: d["s_hat"][l - 1] for l in layers}, gamma=setting["gamma"], mode="gated",
                              scales={l: float(d["m"][l - 1]) for l in layers}, boundary_ids=ctx.facts["boundary_ids"],
                              think_start=ctx.facts["think_start_id"], think_end=ctx.facts["think_end_id"])
        return
    new = changed_tensors(ctx, setting)
    state = ctx.model.state_dict()                       # references to the live tensors
    old = {k: state[k].detach().cpu().clone() for k in new}
    try:
        with torch.no_grad():
            for k, v in new.items():
                state[k].copy_(v)
        yield None
    finally:
        with torch.no_grad():
            for k, v in old.items():
                state[k].copy_(v)


def setting_name(s: dict) -> str:
    return s["kind"] + "-" + "-".join(f"{k}{v[0]}to{v[-1]}" if isinstance(v, list) else f"{k}{v}" for k, v in s.items() if k != "kind")


def candidates(cfg: dict, runtime: bool, b2: bool) -> dict:
    out = {"b1": [{"kind": "b1", "alpha": a} for a in cfg["alphas"]["value"]]}
    if runtime:
        out["runtime"] = [{"kind": "runtime", "gamma": g} for g in cfg["runtime_gammas"]["value"]]
    if b2:
        out["b2"] = [{"kind": "b2", **g} for g in cfg["b2_grid"]["value"]]
    return out


# ---------------- stages ----------------
def stage_traces(ctx: Ctx) -> list[dict]:
    rows = answers(ctx, ctx.work / "direction_traces.jsonl", "unedited", ctx.questions("direction"), ctx.cfg["traces_per_direction_question"], 1000)
    return rows


def stage_direction(ctx: Ctx, rows: list[dict], b2: bool = False) -> None:
    """Direction from ALL direction-question traces; thoughts labelled by the keyword rules."""
    if not (ctx.work / "gated.pt").exists():
        traces, domain = [], {q["id"]: q["domain"] for q in ctx.questions("direction")}
        for r in rows:
            th = segment.label_trace(ctx.tok, r["think_ids"], ctx.facts["boundary_ids"])
            if th:
                traces.append({"domain": domain.get(r["qid"], "math"), "prompt_ids": r["prompt_ids"], "think_ids": r["think_ids"], "thoughts": [{"e": t["end"], "label": t["label"]} for t in th]})
        shares = {k: sum(t["label"] == k for tr in traces for t in tr["thoughts"]) for k in ("execution", "reflection", "transition")}
        if not shares["execution"] or not shares["reflection"] + shares["transition"]:
            raise SystemExit(f"STOP: thought labels lack a class {shares}: no direction can be computed")
        layers = list(range(1, ctx.facts["num_layers"] + 1))
        groups = [[t for t in traces if t["domain"] == d] for d in sorted({t["domain"] for t in traces})]
        both = [g for g in groups if len({t["label"] == "execution" for tr in g for t in tr["thoughts"]}) == 2]
        s_hat, m = gated.finish([gated.gated_stats(ctx.model, g, layers) for g in both or [traces]])
        torch.save({"s_hat": s_hat, "m": m}, ctx.work / "gated.pt")
        write_json(ctx.work / "direction.json", {"traces": len(traces), "labels": shares})
        write_json(ctx.work / "label_traces.json", traces)
    if b2 and not (ctx.work / "means.pt").exists():
        traces = json.loads((ctx.work / "label_traces.json").read_text())
        torch.save(B.component_means(ctx.model, traces, ctx.facts["edit_layers"]), ctx.work / "means.pt")


def choose(base: list[dict], tried: dict, rule: dict) -> tuple[str | None, list[dict]]:
    """Fewest thinking tokens among settings without obvious accuracy loss or broken output; None if nothing qualifies."""
    broken = lambda rs: sum(r["finish"] == "length" or r["looping"] for r in rs)
    tokens = lambda rs: float(np.mean([r["think_tokens"] for r in rs]))
    table, ok = [], []
    for name, rs in tried.items():
        row = {"setting": name, "correct": sum(r["correct"] for r in rs), "broken": broken(rs), "think_tokens": tokens(rs)}
        row["passes"] = (row["correct"] >= sum(r["correct"] for r in base) - rule["max_questions_lost"]
                         and row["broken"] <= broken(base) + rule["max_extra_broken"] and row["think_tokens"] < tokens(base))
        table.append(row)
        if row["passes"]:
            ok.append(row)
    table.insert(0, {"setting": "unedited", "correct": sum(r["correct"] for r in base), "broken": broken(base), "think_tokens": tokens(base), "passes": None})
    return (min(ok, key=lambda r: r["think_tokens"])["setting"] if ok else None), table


def stage_select(ctx: Ctx, cands: dict) -> dict:
    """Selection questions ONLY. The chosen settings are written to chosen.json before any test question is read."""
    path = ctx.work / "chosen.json"
    if path.exists():
        return json.loads(path.read_text())
    items, rows = ctx.questions("selection"), ctx.work / "selection.jsonl"
    base = answers(ctx, rows, "unedited", items, 1, 2000)
    chosen, tables = {}, {}
    for kind, settings in cands.items():
        tried = {}
        for s in settings:
            with applied(ctx, s) as steer:
                tried[setting_name(s)] = answers(ctx, rows, setting_name(s), items, 1, 2000, steer)
        best, tables[kind] = choose(base, tried, ctx.cfg["selection_rule"])
        chosen[kind] = next((s for s in settings if setting_name(s) == best), None)
    write_json(ctx.work / "selection_table.json", tables)
    write_json(path, chosen)
    return chosen


def cap_answers(ctx: Ctx, rows: Path, items: list[dict], base: list[dict], name: str, key: str, target: float) -> int:
    """Token cap matched to `target` mean thinking tokens, derived from the unedited answers; stored as method cap~<name>.
    Cap answers already generated for another method with the same N are copied, not generated again."""
    n, _ = gates.matched_cap([max(r["think_tokens"], 1) for r in base], target)
    cap_name = f"cap~{name}"
    long = {(r["qid"], r["sample"]): r for r in base if r["think_tokens"] > n}
    have = {(r["qid"], r["sample"]) for r in read(rows) if r["method"] == cap_name}
    for other in ctx.work.glob("cap_*.json"):
        o = json.loads(other.read_text())
        if o["cap"] == n and o["name"] != name:
            for r in read(rows):
                k = (r["qid"], r["sample"])
                if r["method"] == f"cap~{o['name']}" and k in long and k not in have and not r.get("reused"):
                    append(rows, {**r, "method": cap_name})
                    have.add(k)
    if long:
        answers(ctx, rows, cap_name, [i for i in items if (i["id"], 0) in long], 1, 3000,
                prompts={k: P.cap_prompt(ctx.tok, r["prompt_ids"], r["think_ids"], n) for k, r in long.items()}, cap=n)
    have = {(r["qid"], r["sample"]) for r in read(rows) if r["method"] == cap_name}
    for r in base:                                    # answers shorter than the cap are unchanged by it
        if (r["qid"], r["sample"]) not in long and (r["qid"], r["sample"]) not in have:
            append(rows, {**r, "method": cap_name, "reused": True})
    write_json(ctx.work / f"cap_{key}.json", {"cap": n, "target": target, "cut": len(long), "name": name})
    return n


def cap_latency(ctx: Ctx, path: Path, items: list[dict], base: list[dict], name: str, key: str) -> None:
    n = json.loads((ctx.work / f"cap_{key}.json").read_text())["cap"]
    prompts = {(r["qid"], r["sample"]): P.cap_prompt(ctx.tok, r["prompt_ids"], r["think_ids"], n) for r in base}
    cut = answers(ctx, path, f"cap~{name}", items, 1, 4000, prompts=prompts, cap=n)
    have = {x["qid"] for x in read(path) if x["method"] == f"cap-total~{name}"}
    for r in (r for r in cut if r["qid"] not in have):  # cap latency = thinking up to the cap (from the unedited run) + the answer
        b = next(x for x in base if x["qid"] == r["qid"])
        append(path, {**r, "method": f"cap-total~{name}", "seconds": b["seconds"] * min(1.0, n / max(b["total_tokens"], 1)) + r["seconds"]})


def stage_test(ctx: Ctx, chosen: dict) -> None:
    if all(s is None for s in chosen.values()):
        return                                            # nothing to test: do not spend GPU time (or look at test questions)
    items, rows = ctx.questions("test"), ctx.work / "test.jsonl"
    base = answers(ctx, rows, "unedited", items, 1, 3000)
    for kind, s in chosen.items():
        if s is None:
            continue
        name = METHOD_NAMES[kind]
        with applied(ctx, s) as steer:
            mine = answers(ctx, rows, name, items, 1, 3000, steer)
        cap_answers(ctx, rows, items, base, name, kind, float(np.mean([r["think_tokens"] for r in mine])))


def stage_latency(ctx: Ctx, chosen: dict) -> None:
    """Wall-clock per answer at batch 1 on the first N test questions, same engine for every method."""
    if all(s is None for s in chosen.values()):
        return
    items = ctx.questions("test")[: ctx.cfg["latency_questions"]]
    path, bs = ctx.work / "latency.jsonl", ctx.gen.bs
    ctx.gen.bs = 1
    try:
        base = answers(ctx, path, "unedited", items, 1, 4000)
        for kind, s in chosen.items():
            if s is None:
                continue
            name = METHOD_NAMES[kind]
            with applied(ctx, s) as steer:
                answers(ctx, path, name, items, 1, 4000, steer)
            cap_latency(ctx, path, items, base, name, kind)
    finally:
        ctx.gen.bs = bs


def stage_save(ctx: Ctx, chosen: dict, base_dir: Path | None) -> None:
    if base_dir is None or chosen.get("b1") is None:
        return
    s, out = chosen["b1"], ctx.work / "edited-model"
    if (out / B.MANIFEST).exists():
        return
    B.save_edit(base_dir, out, changed_tensors(ctx, s), {"method": "B1 directional ablation (Baked Lite)", "layers": ctx.facts["edit_layers"], "alpha": s["alpha"]},
                ctx.work / "gated.pt", base_id=ctx.facts["model_id"], revision=ctx.facts["revision"])
    B.verify(out)
    cmds = baked_to_gguf.commands(out, ctx.work / "gguf")
    (ctx.work / "gguf_commands.txt").write_text("\n".join(" ".join(c) for c in cmds) + "\n", encoding="utf-8")


def verdict(acc: tuple, ratio: tuple, vs_cap: tuple | None, n: int) -> str:
    """acc: paired accuracy change (points, lo, hi); ratio: thinking tokens / unedited (point, lo, hi)."""
    if acc[2] < 0:
        text = f"WORSE: accuracy dropped ({acc[0]:+.1f} points, interval {acc[1]:+.1f} to {acc[2]:+.1f})."
    elif ratio[1] > 1:
        text = f"WORSE: it thinks longer ({ratio[0]:.2f} times the unedited tokens)."
    elif ratio[2] >= 1:
        text = f"NO EFFECT detected on thinking length (ratio {ratio[0]:.2f}, interval {ratio[1]:.2f} to {ratio[2]:.2f})."
    else:
        text = (f"FEWER TOKENS: {100 * (1 - ratio[0]):.0f}% less thinking (ratio interval {ratio[1]:.2f} to {ratio[2]:.2f}). Accuracy change {acc[0]:+.1f} points, "
                f"interval {acc[1]:+.1f} to {acc[2]:+.1f}: a drop as large as {max(0.0, -acc[1]):.0f} points is not ruled out.")
    if vs_cap is not None:
        cmp = "better than" if vs_cap[1] > 0 else "worse than" if vs_cap[2] < 0 else "not distinguishable from"
        text += f" Against a token cap of the same length it is {cmp} the cap ({vs_cap[0]:+.1f} points, {vs_cap[1]:+.1f} to {vs_cap[2]:+.1f})."
    return text + f" ({n} questions, 1 sample each: an indication only.)"


def column(rows: list[dict], method: str, key: str, qids: list[str]) -> np.ndarray:
    by = {r["qid"]: float(r[key]) for r in rows if r["method"] == method}
    return np.array([by[q] for q in qids])


def method_table(rows: list[dict], lat: list[dict], qids: list[str], methods: list[str]) -> list[str]:
    lines = ["| method | accuracy % (95% CI) | mean thinking tokens | tokens / unedited (95% CI) | truncated % | wall-clock s per answer, batch 1 (n) |", "|---|---|---|---|---|---|"]
    for m in methods:
        a, lo, hi = stats.ci(column(rows, m, "correct", qids))
        think = column(rows, m, "think_tokens", qids)
        r = "-" if m == "unedited" else "{:.2f} ({:.2f}-{:.2f})".format(*stats.ratio_ci(think, np.maximum(column(rows, "unedited", "think_tokens", qids), 1)))
        key = m.replace("cap~", "cap-total~") if m.startswith("cap~") else m
        w = [x["seconds"] for x in lat if x["method"] == key]
        cut = 100 * np.mean([x["finish"] == "length" for x in rows if x["method"] == m and x["qid"] in qids])
        lines.append(f"| {m} | {a:.1f} ({lo:.1f}-{hi:.1f}) | {think.mean():.0f} | {r} | {cut:.0f} | " + (f"{np.mean(w):.1f} ({len(w)}) |" if w else "not measured |"))
    return lines


def stage_report(ctx: Ctx, chosen: dict) -> str:
    rows, lat, timing = read(ctx.work / "test.jsonl"), read(ctx.work / "latency.jsonl"), read(ctx.work / "timing.jsonl")
    if all(s is None for s in chosen.values()):
        text = (f"# Baked Lite report: {ctx.facts['model_id']} (indication only; passes no gate)\n\n**Verdict: NO USABLE SETTING.** Nothing on the selection "
                "questions gave fewer thinking tokens without losing accuracy or breaking output, so no edited model was tested. See selection_table.json.\n")
        (ctx.work / "report.md").write_text(text, encoding="utf-8")
        return text
    qids = [q["id"] for q in ctx.questions("test")]
    arr = lambda m, key: column(rows, m, key, qids)
    batched = [t for t in timing if t["file"] != "latency.jsonl" and not t["method"].startswith(("full-", "gated-only"))]
    secs, toks = sum(t["seconds"] for t in batched), sum(t["total_tokens"] if "total_tokens" in t else t["tokens"] for t in batched)
    hours = sum(s["seconds"] for s in read(ctx.work / "sessions.jsonl") if s.get("method", "baked-lite") == "baked-lite") / 3600
    rate = ctx.cfg["estimate"]["rate_usd_per_h"]
    lines = [f"# Baked Lite report: {ctx.facts['model_id']} (indication only; passes no gate)", "",
             f"Actual pipeline time {hours:.2f} h over all sessions (a session killed outright is not counted; download and model loading are not included). "
             f"Measured batched generation speed {toks / max(secs, 1e-9):.0f} tokens/s. Cost of the pipeline time at ${rate['value']}/h: "
             f"${hours * rate['value']:.2f} ({rate['status']}). Take the billed cost from the provider.", ""]
    mine = ["unedited"] + [x for k in chosen if chosen[k] is not None for x in (METHOD_NAMES[k], f"cap~{METHOD_NAMES[k]}")]
    methods = [m for m in dict.fromkeys(r["method"] for r in rows) if m in mine]
    for kind, s in chosen.items():
        if s is None:
            lines.append(f"- {METHOD_NAMES[kind]}: no setting passed selection.")
            continue
        m = METHOD_NAMES[kind]
        acc = stats.paired_diff(arr(m, "correct"), arr("unedited", "correct"))
        ratio = stats.ratio_ci(arr(m, "think_tokens"), np.maximum(arr("unedited", "think_tokens"), 1))
        cap = stats.paired_diff(arr(m, "correct"), arr(f"cap~{m}", "correct"))
        lines += [f"**{m}** ({setting_name(s)}, layers {ctx.facts['edit_layers'][0]}-{ctx.facts['edit_layers'][-1]}): {verdict(acc, ratio, cap, len(qids))}", ""]
    lines += method_table(rows, lat, qids, methods)
    lines += ["", "Truncated answers count as wrong. The token cap reuses unedited answers shorter than the cap; its batch-1 wall-clock is estimated from the unedited timing plus the measured answer time.", ""]
    text = "\n".join(lines)
    (ctx.work / "report.md").write_text(text, encoding="utf-8")
    return text


def pipeline(ctx: Ctx, runtime: bool = False, b2: bool = False, base_dir: Path | None = None) -> str:
    seed_all(ctx.cfg["seed"])
    t0 = time.time()
    try:
        stage_direction(ctx, stage_traces(ctx), b2)
        chosen = stage_select(ctx, candidates(ctx.cfg, runtime, b2))
        stage_test(ctx, chosen)
        stage_latency(ctx, chosen)
        stage_save(ctx, chosen, base_dir)
    finally:
        append(ctx.work / "sessions.jsonl", {"method": "baked-lite", "start": t0, "seconds": time.time() - t0})
    return stage_report(ctx, chosen)


# ---------------- estimates, smoke, CLI ----------------
def estimate(cfg: dict, runtime: bool = False, b2: bool = False, batched: float | None = None, single: float | None = None) -> dict:
    e, q = cfg["estimate"], cfg["questions"]
    think = e["mean_think_tokens"]["value"]
    extra = (len(cfg["runtime_gammas"]["value"]) if runtime else 0) + (len(cfg["b2_grid"]["value"]) if b2 else 0)
    methods = 1 + runtime + b2
    items = {
        "direction traces": q["direction"] * cfg["traces_per_direction_question"] * think,
        "selection": q["selection"] * (1 + len(cfg["alphas"]["value"]) + extra) * think,
        "test (unedited, edited, cap answers)": q["test"] * (think + methods * (0.8 * think + 500)),
    }
    bt, st = batched or e["batched_tok_per_s"]["value"], single or e["single_tok_per_s"]["value"]
    hours = {k: v / bt / 3600 for k, v in items.items()}
    hours["batch-1 timing"] = cfg["latency_questions"] * (think + methods * (0.8 * think + 500)) / st / 3600
    hours["download, loading, capture"] = e["load_and_overhead_h"]["value"]
    total = sum(hours.values())
    return {"tokens": items, "hours": hours, "total_h": total, "cost_usd": total * e["rate_usd_per_h"]["value"]}


def show_estimate(cfg, runtime=False, b2=False, **speeds) -> None:
    est = estimate(cfg, runtime, b2, **speeds)
    for k, h in est["hours"].items():
        print(f"  {k:40s} {h:6.1f} h")
    print(f"  total {est['total_h']:.1f} h, about ${est['cost_usd']:.2f} at ${cfg['estimate']['rate_usd_per_h']['value']}/h")
    if not speeds:
        print("  UNMEASURED GUESSES: " + ", ".join(k for k, v in cfg["estimate"].items() if "TODO" in v["status"]))


STEPS = {"smoke": ["download the pinned revision (about 16.4 GB)", "load unquantised on one 24 GB card",
                   "batch size from free memory", "generate a short batch: measure tokens/s and peak memory", "one forward pass over a thinking-cap-long sequence (capture memory)",
                   "print the revised estimate and STOP for the owner's approval"],
         "run": ["4 full-thinking answers per direction question (about 200)", "label thoughts, compute the direction", "select alpha on the 20 selection questions only, write chosen.json",
                 "test: unedited, edited, matched token cap on 50 questions", "batch-1 wall-clock on 10 questions", "save the edited model, diff, manifest, licence; GGUF commands (dry run)", "report with a computed verdict"]}


def load_base(cfg: dict):
    """GPU only. Returns (model, tokenizer, local model directory)."""
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from tt.modelutil import load_real
    d = Path(snapshot_download(cfg["base_model"], revision=cfg["revision"]))
    arch = json.loads((d / "config.json").read_text(encoding="utf-8"))["architectures"][0]
    if arch.startswith("Qwen3_5"):                        # the multimodal wrapper class
        model = load_real(str(d))
    else:
        model = AutoModelForCausalLM.from_pretrained(d, dtype=torch.bfloat16, device_map="cuda").eval()
    visual = getattr(input_module(model), "visual", None)
    if visual is not None:
        visual.to("cpu")                                  # never called with text input; frees GPU memory
        torch.cuda.empty_cache()
    return model, AutoTokenizer.from_pretrained(d), d


def batch_from_memory(cfg: dict, facts: dict, free_gb: float) -> int:
    """Planned for `batch_plan_tokens` per sequence (never more than a full-length answer); out-of-memory halves it."""
    full = cfg["thinking_cap"]["value"] + cfg["answer_cap"]["value"] + 2048
    total = min(full, cfg.get("batch_plan_tokens", {}).get("value", full))
    state = 0.15 if facts.get("linear_attention_layers") else 0.0
    return hf_batch_size(total, free_gb, facts["kv_bytes_per_token"], per_seq_state_gb=state, reserve_gb=1.5)


def cmd_smoke(work: Path, cfg: dict, facts: dict) -> None:
    from steer.capture import hidden_at
    model, tok, _ = load_base(cfg)
    free = torch.cuda.mem_get_info()[0] / 1e9
    bs = batch_from_memory(cfg, facts, free)
    ctx = Ctx(model, tok, facts, cfg, work, bs)
    items = ctx.questions("direction")[: max(bs, 1)]
    got = []
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    ctx.gen.run([ctx.prompt(i) for i in items], ctx.sampling, 256, 0, lambda i, ids, f, s: got.append(len(ids)))
    speed, peak_gen, bs = sum(got) / (time.time() - t), torch.cuda.max_memory_allocated() / 1e9, ctx.gen.bs
    t = time.time()
    ctx.gen.bs = 1
    one = []
    ctx.gen.run([ctx.prompt(items[0])], ctx.sampling, 128, 0, lambda i, ids, f, s: one.append(len(ids)))
    single = sum(one) / (time.time() - t)
    torch.cuda.reset_peak_memory_stats()
    n = cfg["thinking_cap"]["value"] + 1024
    vocab = model.get_input_embeddings().num_embeddings
    hidden_at(model, torch.randint(100, min(10000, vocab), (1, n)), list(range(1, facts["num_layers"] + 1)), [n - 1])
    peak_cap = torch.cuda.max_memory_allocated() / 1e9
    full_len = cfg["thinking_cap"]["value"] + cfg["answer_cap"]["value"]
    predicted = peak_gen + bs * full_len * facts["kv_bytes_per_token"] / 1e9
    card = torch.cuda.mem_get_info()[1] / 1e9
    res = {"free_gb_after_load": free, "batch": bs, "batched_tok_per_s": speed, "single_tok_per_s": single, "peak_gb_short_generate": peak_gen,
           "peak_gb_capture_pass": peak_cap, "predicted_peak_gb_at_full_length": predicted, "card_gb": card}
    write_json(work / "smoke.json", res)
    print(json.dumps(res, indent=1))
    if predicted > 0.97 * card:
        print("WARNING: the predicted peak at full length does not fit: the batch will shrink on out-of-memory; tell the owner.")
    print("Revised estimate (speeds measured on SHORT answers, so optimistic):")
    show_estimate(cfg, batched=speed, single=single)
    print("STOP: send this to the owner. Run the rest only after written approval: python -m tune.baked_lite run --approved")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["facts", "data", "smoke", "run"])
    ap.add_argument("--work", default=str(ROOT / "data/baked_lite"))
    ap.add_argument("--runtime-steering", action="store_true")
    ap.add_argument("--b2", action="store_true")
    ap.add_argument("--approved", action="store_true", help="the owner approved the smoke report in writing")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    cfg, work, facts_path = config(), Path(a.work), ROOT / "configs/baked_lite_model.json"
    if a.dry_run:
        print(f"== Baked Lite {a.cmd}: {cfg['base_model']} on {cfg['gpu']} (dry run) ==")
        for i, s in enumerate(STEPS.get(a.cmd, [a.cmd + ": CPU only, no GPU cost"]), 1):
            print(f"  {i}. {s}")
        if a.cmd == "smoke":
            print("  estimated GPU time 0.5 h (TODO_MEASURE, mostly the download), about $%.2f" % (0.5 * cfg["estimate"]["rate_usd_per_h"]["value"]))
            print("  then the whole run, estimated:")
        if a.cmd in ("smoke", "run"):
            show_estimate(cfg, a.runtime_steering, a.b2)
        return 0
    if a.cmd == "facts":
        facts = model_facts(ROOT / cfg["upstream_dir"], cfg)
        write_json(facts_path, facts)
        print({k: v for k, v in facts.items() if k != "boundary_ids"}, "boundary tokens:", len(facts["boundary_ids"]))
        return 0
    if a.cmd == "data":
        cmd_data(work, cfg)
        return 0
    facts = json.loads(facts_path.read_text())
    if a.cmd == "smoke":
        cmd_smoke(work, cfg, facts)
        return 0
    if not a.approved or not (work / "smoke.json").exists():
        print("STOP: run `smoke` first, send its output to the owner, and pass --approved only after their written approval.")
        return 2
    model, tok, base_dir = load_base(cfg)
    ctx = Ctx(model, tok, facts, cfg, work, batch_from_memory(cfg, facts, torch.cuda.mem_get_info()[0] / 1e9))
    print(pipeline(ctx, a.runtime_steering, a.b2, base_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
