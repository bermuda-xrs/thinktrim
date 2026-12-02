"""Baked Lite end to end on a tiny random model with both layer types (CPU). Mechanics only: the toy tokenizer and a fake checker
mean no number here says anything about any real model."""
import json
import random
import string
import zlib

import pytest
import torch

from eval import checkers
from export import baked as B
from prep import segment
from tt.modelutil import tiny_model
from tt.toy import ToyTok
from tune import baked_lite as L

FACTS = {"model_id": "tiny", "revision": "r0", "num_layers": 4, "edit_layers": [2, 3, 4], "boundary_ids": list(range(20, 300, 2)),
         "think_start_id": 10, "think_end_id": 11, "eos_ids": [2], "kv_bytes_per_token": 32768}
SETTINGS = {"b1": {"kind": "b1", "alpha": 1.0}, "runtime": {"kind": "runtime", "gamma": 1.0}, "b2": {"kind": "b2", "rho_attn": 0.1, "rho_mlp": 0.1, "alpha": 0.5}}


def small_cfg():
    c = L.config()
    c.update(traces_per_direction_question=2, thinking_cap={"value": 12}, answer_cap={"value": 4}, latency_questions=2,
             alphas={"value": [0.5, 1.0]}, runtime_gammas={"value": [1.0]}, b2_grid={"value": [{"rho_attn": 0.1, "rho_mlp": 0.1, "alpha": 0.5}]})
    return c


@pytest.fixture(autouse=True)
def fakes(monkeypatch):
    monkeypatch.setattr(checkers, "check", lambda d, text, item: zlib.crc32((text + item["id"]).encode()) % 2 == 0)
    count = iter(range(10**9))
    monkeypatch.setattr(segment, "label_thought", lambda text, rules=None: ("execution", "reflection", "transition")[next(count) % 3])


def make(tmp_path, kind="lm", batch=2):
    work = tmp_path / "work"
    (work / "questions").mkdir(parents=True)
    for which, n in (("direction", 3), ("selection", 2), ("test", 3)):
        (work / f"questions/{which}.jsonl").write_text("".join(json.dumps({"id": f"{which}{i}", "domain": "math", "question": f"{which} q {'x' * i}", "gold": "1"}) + "\n" for i in range(n)))
    model = tiny_model(n_layers=4, kind=kind)
    return L.Ctx(model, ToyTok(), FACTS, small_cfg(), work, batch)


def keys(path):
    return [(r["method"], r["qid"], r["sample"]) for r in L.read(path)]


@pytest.mark.parametrize("kind", ["lm", "cg", "qwen3"])
def test_end_to_end_without_test_questions_until_after_selection(tmp_path, kind):
    ctx = make(tmp_path, kind)
    test_file = ctx.work / "questions/test.jsonl"
    hidden = test_file.read_text()
    test_file.unlink()                                       # selection must not need, or be able to read, the test questions
    L.stage_direction(ctx, L.stage_traces(ctx), b2=True)
    chosen = L.stage_select(ctx, L.candidates(ctx.cfg, True, True))
    assert set(chosen) == {"b1", "runtime", "b2"} and (ctx.work / "chosen.json").exists()
    assert len(keys(ctx.work / "direction_traces.jsonl")) == 6
    assert {k[1] for k in keys(ctx.work / "selection.jsonl")} == {"selection0", "selection1"}
    test_file.write_text(hidden)
    # random weights rarely pass selection, so force all three kinds of setting through the test path
    base = tmp_path / "base"
    ctx.model.save_pretrained(base)
    before = {k: v.clone() for k, v in ctx.model.state_dict().items()}
    L.stage_test(ctx, SETTINGS)
    L.stage_latency(ctx, SETTINGS)
    L.stage_save(ctx, SETTINGS, base)
    report = L.stage_report(ctx, SETTINGS)
    assert all(torch.equal(v, ctx.model.state_dict()[k]) for k, v in before.items())           # every edit was undone bit for bit
    methods = {k[0] for k in keys(ctx.work / "test.jsonl")}
    assert methods == {"unedited"} | {m for n in ("baked-lite", "runtime-steering", "baked-b2") for m in (n, f"cap~{n}")}
    assert len(keys(ctx.work / "test.jsonl")) == len(set(keys(ctx.work / "test.jsonl"))) == 7 * 3
    rows = L.read(ctx.work / "test.jsonl")
    cap = json.loads((ctx.work / "cap_b1.json").read_text())["cap"]
    assert all(0 < r["think_tokens"] <= cap for r in rows if r["method"] == "cap~baked-lite")     # a cap answer counts the capped thinking
    n_latency = len(keys(ctx.work / "latency.jsonl"))
    L.stage_latency(ctx, SETTINGS)
    L.stage_test(ctx, SETTINGS)
    assert len(keys(ctx.work / "latency.jsonl")) == n_latency and L.read(ctx.work / "test.jsonl") == rows     # resuming adds nothing
    B.verify(ctx.work / "edited-model")
    assert "Q4_K_M" in (ctx.work / "gguf_commands.txt").read_text()
    assert "indication only" in report and "| baked-lite |" in report and "tokens/s" in report


def test_resume_after_interruption_never_repeats_an_answer(tmp_path, monkeypatch):
    ctx = make(tmp_path)
    real, n = checkers.check, iter(range(100))

    def dies(*a):
        if next(n) == 3:
            raise KeyboardInterrupt
        return real(*a)
    closed = lambda tok, ids: (ids[:5], ids[-1:], True)       # make every answer reach the checker
    monkeypatch.setattr(L.P, "split_response", closed)
    monkeypatch.setattr(L.Generator, "_batch", forced_stop(L.Generator._batch))
    monkeypatch.setattr(checkers, "check", dies)
    with pytest.raises(KeyboardInterrupt):
        L.stage_traces(ctx)
    saved = keys(ctx.work / "direction_traces.jsonl")
    assert 0 < len(saved) < 6                                # finished answers were already on disk
    monkeypatch.setattr(checkers, "check", real)
    rows = L.stage_traces(ctx)
    assert len(rows) == 6 and len(set(keys(ctx.work / "direction_traces.jsonl"))) == len(keys(ctx.work / "direction_traces.jsonl")) == 6
    assert keys(ctx.work / "direction_traces.jsonl")[: len(saved)] == saved


def forced_stop(original):
    def run(self, prompts, chunk, sampling, max_new, seed, on_answer, steer_factory):
        return original(self, prompts, chunk, sampling, max_new, seed, lambda i, ids, f, s: on_answer(i, ids, "stop", s), steer_factory)
    return run


def test_alpha_zero_is_bit_identical_and_alpha_one_is_undone(tmp_path):
    ctx = make(tmp_path)
    d = torch.nn.functional.normalize(torch.randn(4, 64), dim=-1)
    torch.save({"s_hat": d, "m": torch.ones(4)}, ctx.work / "gated.pt")
    before = {k: v.clone() for k, v in ctx.model.state_dict().items()}
    same = lambda: all(torch.equal(v, ctx.model.state_dict()[k]) for k, v in before.items())
    with L.applied(ctx, {"kind": "b1", "alpha": 0.0}):
        assert same()
    with pytest.raises(RuntimeError):
        with L.applied(ctx, {"kind": "b1", "alpha": 1.0}):
            assert not same()
            raise RuntimeError("interrupted while edited")
    assert same()


def test_generator_reports_each_answer_when_it_ends_and_applies_presence_penalty(tmp_path):
    ctx = make(tmp_path)
    prompts = [[30, 31, 10], [40, 41, 42, 43, 10]]
    greedy = {"temperature": 0, "presence_penalty": 0.0}
    plain, penal, early = {}, {}, {}
    ctx.gen.eos = [299999]
    ctx.gen.run(prompts, greedy, 8, 0, lambda i, ids, f, s: plain.__setitem__(i, (ids, f)))
    x = torch.tensor([prompts[1]])
    assert plain[1][0] == ctx.model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=8, do_sample=False, eos_token_id=299, pad_token_id=0)[0, 5:].tolist()[:len(plain[1][0])]
    ctx.gen.run(prompts, {**greedy, "presence_penalty": 1000.0}, 8, 0, lambda i, ids, f, s: penal.__setitem__(i, (ids, f)))
    assert all(len(set(v[0])) == 8 for v in penal.values())                  # a huge penalty forbids any repeat
    ctx.gen.eos = [plain[0][0][1]]                                            # row 0 now ends at its second token
    order = []
    ctx.gen.run(prompts, greedy, 8, 0, lambda i, ids, f, s: (order.append(i), early.__setitem__(i, (ids, f))))
    assert early[0] == (plain[0][0][:2], "stop") and order[0] == 0 and sorted(order) == [0, 1]


def test_selection_rule_questions_facts_and_verdicts():
    row = lambda c, t, f="stop", loop=False: {"correct": c, "think_tokens": t, "finish": f, "looping": loop}
    base = [row(True, 100), row(True, 100), row(True, 100)]
    tried = {"short-but-wrong": [row(False, 10), row(False, 10), row(True, 10)], "good": [row(True, 60), row(True, 60), row(False, 60)],
             "better-but-looping": [row(True, 40, loop=True), row(True, 40, loop=True), row(True, 40)], "longer": [row(True, 120)] * 3}
    best, table = L.choose(base, tried, {"max_questions_lost": 1, "max_extra_broken": 1})
    assert best == "good" and table[0]["setting"] == "unedited"
    assert L.looping("so wait. " * 400) and not L.looping("".join(random.Random(0).choices(string.printable, k=2000)))
    train = [{"id": f"t{i}", "question": f"train question number {i} about topic {i * 7}"} for i in range(80)]
    bench = [{"id": f"b{i}", "question": f"benchmark item {i} with different wording entirely {i}"} for i in range(60)]
    train.append({"id": "leak", "question": bench[0]["question"]})
    n = {"direction": 50, "selection": 20, "test": 50}
    s = L.pick_questions(train, bench, n, 0)
    assert s == L.pick_questions(train, bench, n, 0) and "leak" not in {r["id"] for r in s["direction"] + s["selection"]}
    assert not {r["id"] for r in s["direction"]} & {r["id"] for r in s["selection"]}
    assert L.verdict((-12, -20, -4), (0.5, 0.4, 0.6), None, 50).startswith("WORSE")
    assert L.verdict((0, -3, 3), (1.4, 1.2, 1.6), None, 50).startswith("WORSE")
    assert L.verdict((0, -3, 3), (0.97, 0.9, 1.05), None, 50).startswith("NO EFFECT")
    assert "not ruled out" in L.verdict((-2, -9, 5), (0.6, 0.5, 0.7), (1, -5, 7), 50)
    facts = json.loads((L.ROOT / "configs/baked_lite_model.json").read_text())
    assert facts["num_layers"] == 36 and facts["edit_layers"] == list(range(15, 30)) and not facts["has_reasoning_effort"]
    assert facts["prefill_ids"] and not facts["thinking_prompt_opens_think"] and facts["think_start_id"] == 151667
    assert L.estimate(L.config())["total_h"] > 0


def test_cli_dry_runs_and_run_refuses_without_approval(tmp_path, capsys):
    assert L.main(["smoke", "--dry-run"]) == 0 and L.main(["run", "--dry-run", "--b2"]) == 0
    assert "$" in capsys.readouterr().out
    assert L.main(["run", "--work", str(tmp_path)]) == 2 and L.main(["run", "--approved", "--work", str(tmp_path)]) == 2


def test_nothing_selected_means_the_test_questions_are_never_read(tmp_path):
    ctx = make(tmp_path)
    (ctx.work / "questions/test.jsonl").unlink()
    none = {"b1": None}
    L.stage_test(ctx, none)
    L.stage_latency(ctx, none)
    assert "NO USABLE SETTING" in L.stage_report(ctx, none)


def test_pipeline_runs_in_one_call_and_records_hours(tmp_path):
    ctx = make(tmp_path)
    report = L.pipeline(ctx)
    assert "Baked Lite report" in report and L.read(ctx.work / "sessions.jsonl")[0]["seconds"] > 0


def test_smoke_step_runs_with_the_gpu_calls_faked(tmp_path, monkeypatch, capsys):
    """The first paid step must not die on a coding error: run it on the tiny model with the CUDA queries replaced."""
    ctx = make(tmp_path)
    monkeypatch.setattr(L, "load_base", lambda cfg: (ctx.model, ctx.tok, None))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (4.3e9, 24e9))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *a: 20.5e9)
    L.cmd_smoke(ctx.work, ctx.cfg, FACTS)
    res = json.loads((ctx.work / "smoke.json").read_text())
    out = capsys.readouterr().out
    assert res["batch"] >= 1 and res["batched_tok_per_s"] > 0 and "STOP" in out and "Revised estimate" in out


def test_a_retried_batch_never_delivers_an_answer_twice(tmp_path, monkeypatch):
    ctx = make(tmp_path, batch=2)
    real, calls = L.Generator._batch, []

    def flaky(self, prompts, chunk, sampling, max_new, seed, on_answer, steer_factory):
        calls.append(len(chunk))
        if len(calls) == 1:
            on_answer(chunk[0], [5], "stop", 0.1)                # one answer ends, then the card runs out of memory
            raise torch.cuda.OutOfMemoryError("simulated")
        return real(self, prompts, chunk, sampling, max_new, seed, on_answer, steer_factory)
    monkeypatch.setattr(L.Generator, "_batch", flaky)
    got = []
    ctx.gen.run([[30, 10], [31, 10]], {"temperature": 0}, 4, 0, lambda i, *a: got.append(i))
    assert sorted(got) == [0, 1] and ctx.gen.bs == 1
