"""Full Lite end to end on tiny random models (hybrid text and multimodal wrappers, and plain Qwen3). Mechanics only."""
import json
import random

import numpy as np
import pytest
import torch

from eval import checkers
from tests.test_baked_lite import FACTS, fakes, keys  # noqa: F401  (fakes is an autouse fixture: fake checker and labels)
from tt.modelutil import tiny_model
from tt.toy import ToyTok
from tune import baked_lite as L
from tune import full_lite as F

KINDS = ["lm", "cg", "qwen3"]


def small_cfg():
    c = F.config()
    c.update(traces_per_direction_question=2, thinking_cap={"value": 12}, answer_cap={"value": 4}, latency_questions=2)
    c["full_lite"]["gammas"] = {"value": [0.1]}
    c["full_lite"]["taus"] = {"value": [0.5]}
    c["full_lite"]["k_min"] = 1
    c["full_lite"]["settled"].update(boundaries_per_trace=3, answer_cap=3, probe_layer_every=2, min_auroc=0.0, min_lower_bound=-1.0)
    return c


def make(tmp_path, kind="lm", batch=2):
    work = tmp_path / "work"
    (work / "questions").mkdir(parents=True)
    for which, n in (("direction", 30), ("selection", 2), ("test", 3)):
        (work / f"questions/{which}.jsonl").write_text("".join(json.dumps({"id": f"{which}{i}", "domain": "math", "question": f"{which} q {'x' * i}", "gold": "1"}) + "\n" for i in range(n)))
    return L.Ctx(tiny_model(n_layers=4, kind=kind), ToyTok(), FACTS, small_cfg(), work, batch)


def closes(monkeypatch):
    """The random model never writes </think>: pretend the first 8 tokens are thinking and the last is the answer.
    The fake checker draws seeded coin flips, so every part of the probe data has both classes."""
    coin = random.Random(0)
    monkeypatch.setattr(checkers, "check", lambda *a: coin.random() < 0.6)
    monkeypatch.setattr(L.P, "split_response", lambda tok, ids: (ids[:8], ids[-1:], True))
    original = L.Generator._batch

    def stop(self, prompts, chunk, sampling, max_new, seed, on_answer, steer_factory):
        return original(self, prompts, chunk, sampling, max_new, seed, lambda i, ids, f, s: on_answer(i, ids, "stop", s), steer_factory)
    monkeypatch.setattr(L.Generator, "_batch", stop)
    batch = F.ThinkTrimRuntime.generate_batch

    def stop_batch(self, *a, on_answer=None, **k):
        return batch(self, *a, on_answer=(lambda i, r: on_answer(i, {**r, "finish": "stop"})) if on_answer else None, **k)
    monkeypatch.setattr(F.ThinkTrimRuntime, "generate_batch", stop_batch)


def never(ctx):
    h = ctx.model.config.get_text_config().hidden_size
    s = torch.nn.functional.normalize(torch.randn(4, h), dim=-1)
    return {"s_hat": s, "m": torch.full((4,), 5.0)}, (np.zeros(h, np.float32), -50.0, 3)


@pytest.mark.parametrize("kind", KINDS)
def test_end_to_end_without_test_questions_until_after_selection(tmp_path, kind, monkeypatch):
    closes(monkeypatch)
    ctx = make(tmp_path, kind)
    test_file = ctx.work / "questions/test.jsonl"
    hidden = test_file.read_text()
    test_file.unlink()                                      # direction, probe training and selection must not need it
    rows = L.stage_traces(ctx)
    L.stage_direction(ctx, rows)
    answers = F.stage_settled_answers(ctx, rows)
    info = F.stage_probe(ctx, answers, rows)
    assert (ctx.work / "settled.npz").exists() and 0 <= info["lo"] <= info["hi"] <= 1 and info["held_out_questions"] >= 3
    F.stage_select(ctx)
    assert (ctx.work / "full_chosen.json").exists()
    assert {k[0] for k in keys(ctx.work / "selection.jsonl")} == {"unedited", "full-g0.1-t0.5"}
    test_file.write_text(hidden)
    chosen = {"gamma": 0.1, "tau": 0.5}                    # random weights rarely pass selection: force the test path
    F.stage_test(ctx, chosen)
    F.stage_latency(ctx, chosen)
    before = (L.read(ctx.work / "test.jsonl"), L.read(ctx.work / "latency.jsonl"))
    F.stage_test(ctx, chosen)
    F.stage_latency(ctx, chosen)
    assert (L.read(ctx.work / "test.jsonl"), L.read(ctx.work / "latency.jsonl")) == before      # resuming adds nothing
    methods = [k[0] for k in keys(ctx.work / "test.jsonl")]
    assert {m: methods.count(m) for m in set(methods)} == {"unedited": 3, "full-lite": 3, "gated-only": 3, "cap~full-lite": 3}
    report = F.stage_report(ctx, chosen)
    assert "indication only" in report and "Early exit" in report and "AUROC" in report and "| gated-only |" in report


@pytest.mark.parametrize("kind", KINDS)
def test_batched_equals_one_prompt_runtime_and_zero_strength_equals_plain_generation(tmp_path, kind):
    ctx = make(tmp_path, kind)
    ctx.facts = {**FACTS, "boundary_ids": [i for i in range(300) if i not in (2, 10, 11)]}     # every token ends a "paragraph", so the stop path runs
    prompts = [ctx.prompt(i) for i in ctx.questions("direction")[:3]]
    match = F.greedy_match(ctx, prompts, 12)
    assert len(match) == 6 and all(m["same"] for m in match), match
    assert any(m["stopped"] for m in match if m["early_stop"])
    d, probe = never(ctx)
    rt = F.runtime(ctx, 0.0, F.NO_STOP, probe=probe, direction=d)
    for p, out in zip(prompts, rt.generate_batch(prompts, 10)):
        x = torch.tensor([p])
        plain = ctx.model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=10, do_sample=False, eos_token_id=2, pad_token_id=0)[0, len(p):].tolist()
        assert out["ids"] == plain and not out["early_exit"]


def test_resume_after_interruption_and_same_chunks(tmp_path, monkeypatch):
    ctx = make(tmp_path)
    d, probe = never(ctx)
    rt = F.runtime(ctx, 0.1, F.NO_STOP, probe=probe, direction=d)
    items, path = ctx.questions("direction")[:5], ctx.work / "r.jsonl"
    whole = F.runtime_answers(ctx, ctx.work / "whole.jsonl", "m", items, 7, rt)
    real, n = L.looping, iter(range(100))

    def dies(text):
        if next(n) == 3:
            raise KeyboardInterrupt
        return real(text)
    monkeypatch.setattr(L, "looping", dies)
    with pytest.raises(KeyboardInterrupt):
        F.runtime_answers(ctx, path, "m", items, 7, rt)
    assert 0 < len(L.read(path)) < 5
    monkeypatch.setattr(L, "looping", real)
    rows = F.runtime_answers(ctx, path, "m", items, 7, rt)
    assert len(rows) == 5 == len({r["qid"] for r in L.read(path)}) == len(L.read(path))
    by = {r["qid"]: (r["think_ids"], r["seed"]) for r in whole}
    assert all(by[r["qid"]] == (r["think_ids"], r["seed"]) for r in rows)       # a resumed run draws the same samples


def test_settled_probe_training_and_stop_rules():
    cfg = {"held_out_question_frac": 0.3}
    rng = np.random.default_rng(0)
    groups = np.repeat([f"q{i}" for i in range(20)], 10)
    y = rng.integers(0, 2, 200)
    X = rng.normal(size=(200, 2, 8)).astype(np.float32)
    X[:, 1, 0] += 3 * y                                         # only the second layer carries the signal
    probe, info = F.train_settled(X, y, groups, [4, 8], cfg, 0)
    assert info["layer"] == 8 and info["auroc"] > 0.9 and info["lo"] > 0.5 and info["held_out_questions"] == 6
    with pytest.raises(SystemExit, match="class missing"):
        F.train_settled(X, np.ones(200, int), groups, [4, 8], cfg, 0)
    with pytest.raises(SystemExit, match="too few"):
        F.train_settled(X[:40], y[:40], groups[:40], [4, 8], cfg, 0)
    noise = F.train_settled(rng.normal(size=(200, 2, 8)).astype(np.float32), y, groups, [4, 8], cfg, 0)[1]
    assert noise["lo"] <= 0.65


def test_near_chance_probe_stops_the_run(tmp_path, monkeypatch):
    closes(monkeypatch)
    ctx = make(tmp_path)
    ctx.cfg["full_lite"]["settled"].update(min_auroc=1.01)
    rows = L.stage_traces(ctx)
    L.stage_direction(ctx, rows)
    with pytest.raises(SystemExit, match="near chance"):
        F.stage_probe(ctx, F.stage_settled_answers(ctx, rows), rows)
    assert not (ctx.work / "settled.npz").exists() and (ctx.work / "settled_report.json").exists()


def test_shared_work_is_not_redone_after_baked_lite(tmp_path, monkeypatch):
    closes(monkeypatch)
    ctx = make(tmp_path)
    rows = L.stage_traces(ctx)
    L.stage_direction(ctx, rows)
    L.stage_test(ctx, {"b1": {"kind": "b1", "alpha": 0.5}})
    n = len([k for k in keys(ctx.work / "test.jsonl") if k[0] == "unedited"])
    F.stage_probe(ctx, F.stage_settled_answers(ctx, rows), rows)
    F.stage_test(ctx, {"gamma": 0.1, "tau": 0.5})
    methods = [k[0] for k in keys(ctx.work / "test.jsonl")]
    assert methods.count("unedited") == n == 3 and methods.count("baked-lite") == 3 and methods.count("full-lite") == 3
    F.stage_latency(ctx, {"gamma": 0.1, "tau": 0.5})
    assert "against baked-lite" in F.stage_report(ctx, {"gamma": 0.1, "tau": 0.5})


def test_smoke_with_faked_cuda_and_cli(tmp_path, monkeypatch, capsys):
    ctx = make(tmp_path)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (6.9e9, 24e9))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *a: 18e9)
    assert F.cmd_smoke(ctx) == 0
    res = json.loads((ctx.work / "full_smoke.json").read_text())
    assert res["all_match"] and res["batched_tok_per_s"] > 0 and "STOP" in capsys.readouterr().out
    assert F.main(["smoke", "--dry-run"]) == 0 and F.main(["run", "--dry-run"]) == 0
    assert F.main(["run", "--work", str(tmp_path / "none"), "--approved"]) == 2
