"""Tests for probes, early exit, tuning, export, pack, runtime, Endless. Synthetic data only."""
import datetime as dt
import random

import numpy as np
import pytest
import torch

from endless import guardrail, scheduler
from endless.logstore import LogStore
from export import cvec_gguf
from probes import early_exit, train
from runtime import pack
from runtime.run import ThinkTrimRuntime
from tune import search
from tt.modelutil import decoder_layers, hidden_size, tiny_model


# ---------- probes ----------
def test_probe_learns_and_folds_weights():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    X = rng.normal(size=(400, 16)) * 3 + 10
    X[:, 0] += y * 6
    p = train.fit_probe(X[:300], y[:300], X[300:], y[300:])
    assert p["auroc"] > 0.9
    sc_mean, sc_std = X[:300].mean(0), X[:300].std(0)               # folded weights give a sensible, ordered score
    s = X[300:] @ p["w"] + p["b"]
    assert s[y[300:] == 1].mean() > s[y[300:] == 0].mean()
    layer, best = train.best_probe({4: (X[:300], X[300:]), 8: (rng.normal(size=(300, 16)), rng.normal(size=(100, 16)))}, y[:300], y[300:])
    assert layer == 4 and best["auroc"] > 0.9


def test_gamma_easy_strong_hard_light():
    assert train.gamma_for(0.0, 0.2, 1.0) == 1.0 and train.gamma_for(1.0, 0.2, 1.0) == 0.2


def test_early_exit_rule():
    u, c = np.array([1.0]), 0.0
    ee = early_exit.EarlyExit(u, c, tau=0.6, k_min=3)
    stops = [ee.update(np.array([h])) for h in [5, 5, 5, 5]]           # confident from the start
    assert stops == [False, False, True, True]                           # needs 2 consecutive AND k >= 3
    ee.reset()
    assert [ee.update(np.array([h])) for h in [5, -5, 5, 5]] == [False, False, False, True]
    h = early_exit.early_exit_harm([True, True, True, False], [True, False, True, False])
    assert h["broken"] == 1 and h["fixed"] == 0 and h["of_all"] == 0.25 and abs(h["of_correct"] - 1 / 3) < 1e-9
    assert early_exit.early_exit_harm([False, True], [True, True])["fixed"] == 1


# ---------- tuning ----------
def test_search_and_presets():
    def evaluate(th):                       # synthetic trade-off: lower tokens cost accuracy
        return 80 - 10 * (1 - th["gamma"] / 3) ** 2 - 0.0 * th["la"], 1000 * (1 - th["gamma"] / 4)
    front = search.search(evaluate, search.lite_space(64), n_trials=25, seed=0)
    assert front and all(2 <= p["theta"]["la"] <= p["theta"]["lb"] for p in front)
    pres = search.pick_presets(front, full_acc=80.0)
    assert pres["fast"]["tokens"] <= pres["balanced"]["tokens"] <= pres["safe"]["tokens"] if all(pres.values()) else True
    assert search.pick_presets([{"acc": 50, "tokens": 1}], 80.0)["safe"] is None


# ---------- export ----------
def test_cvec_roundtrip(tmp_path):
    v = {l: np.random.default_rng(l).normal(size=8).astype(np.float32) for l in (5, 6, 7)}
    p = tmp_path / "cv.gguf"
    cvec_gguf.write_cvec(p, v, scale=2.0)
    back = cvec_gguf.read_cvec(p)
    assert set(back) == {5, 6, 7} and np.allclose(back[6], v[6] * 2.0)
    with pytest.raises(ValueError):
        cvec_gguf.write_cvec(tmp_path / "bad.gguf", {1: v[5]})            # our layer 1 maps to llama.cpp layer 0: not steerable
    assert cvec_gguf.llama_args("x.gguf", 1.5, 10, 20)[-2:] == ["9", "19"]


# ---------- pack ----------
def test_pack_checksum(tmp_path):
    t = {"w": np.arange(4, dtype=np.float32)}
    pack.write_pack(tmp_path, {"model_id": "m", "revision": "r"}, t, {"report": 1})
    man, ten, rep = pack.load_pack(tmp_path)
    assert man["model_id"] == "m" and np.array_equal(ten["w"], t["w"]) and rep == {"report": 1}
    (tmp_path / "report_card.json").write_text('{"report": 2}')
    with pytest.raises(ValueError, match="checksum"):
        pack.load_pack(tmp_path)


# ---------- runtime on the tiny model ----------
def _rt_inputs(model, never_exit=True):
    D = hidden_size(model)
    g = np.random.default_rng(0)
    L = len(decoder_layers(model))
    t = {f"s_hat.{l}": g.normal(size=D).astype(np.float32) for l in range(1, L + 1)}
    t.update({f"m.{l}": np.float32(1.0) for l in range(1, L + 1)})
    t.update({"diff_w": g.normal(size=D).astype(np.float32), "diff_b": np.float32(0), "settled_u": np.zeros(D, np.float32),
              "settled_c": np.float32(-50.0 if never_exit else 50.0)})
    return t


IDS = {"think_start": 10, "think_end": 11, "end_marker": [11, 12], "eos": [2]}


@pytest.mark.parametrize("kind", ["lm", "cg"])
def test_runtime_gamma_zero_matches_hf_generate(kind):
    m = tiny_model(kind=kind)
    th = {"la": 1, "lb": 3, "gamma_min": 0.0, "gamma_max": 0.0, "tau": 0.9, "k_min": 3}
    rt = ThinkTrimRuntime(m, IDS, _rt_inputs(m), th, lp=2, ls=3, boundary_ids=[7, 8])
    prompt = [30, 31, 10, 32]
    ref = m.generate(torch.tensor([prompt]), attention_mask=torch.ones(1, 4, dtype=torch.long), max_new_tokens=12,
                     do_sample=False, eos_token_id=[2], pad_token_id=0)[0, 4:].tolist()
    out = rt.generate(prompt, 12)
    assert out["ids"] == ref and not out["early_exit"]


@pytest.mark.parametrize("kind", ["lm", "cg"])
def test_runtime_early_exit_emits_end_marker(kind):
    m = tiny_model(kind=kind)
    th = {"la": 1, "lb": 3, "gamma_min": 0.5, "gamma_max": 1.0, "tau": 0.5, "k_min": 2}
    rt = ThinkTrimRuntime(m, IDS, _rt_inputs(m, never_exit=False), th, lp=2, ls=3, boundary_ids=list(range(20, 300)))
    out = rt.generate([30, 31, 10, 32], 40)
    ids = out["ids"]
    assert out["early_exit"] and any(ids[i:i + 2] == IDS["end_marker"] for i in range(len(ids) - 1))
    assert 0.0 <= out["p_hard"] <= 1.0 and 0.5 <= out["gamma"] <= 1.0


# ---------- Endless ----------
WIN = [scheduler.Window(["mon", "tue", "wed", "thu", "fri"], "01:00", "06:00"), scheduler.Window(["sat"], "22:00", "02:00")]


def test_scheduler_never_runs_outside_window_100pct():
    rules, rng = scheduler.Rules(), random.Random(0)
    t0, last = dt.datetime(2026, 12, 7, 0, 0), None                      # a Monday
    runs = 0
    for minute in range(14 * 24 * 60):                                    # two simulated weeks, minute ticks
        now = t0 + dt.timedelta(minutes=minute)
        if rng.random() < 0.01:
            last = now
        power = rng.random() < 0.9
        ok = scheduler.run_allowed(now, True, WIN, last, power, rules)
        if ok:
            runs += 1
            assert scheduler.in_window(now, WIN) and power and (last is None or now - last >= dt.timedelta(minutes=10))
        assert not scheduler.run_allowed(now, False, WIN, last, power, rules)          # disabled: never
        assert not scheduler.run_allowed(now, True, [], last, power, rules)            # no windows: never
    assert runs > 0


def test_scheduler_midnight_window_and_pause():
    sat_late = dt.datetime(2026, 12, 12, 23, 30)                          # Saturday 23:30
    sun_early = dt.datetime(2026, 12, 13, 1, 30)                          # still the Saturday window
    assert scheduler.in_window(sat_late, WIN) and scheduler.in_window(sun_early, WIN)
    assert not scheduler.in_window(dt.datetime(2026, 12, 13, 2, 0), WIN)
    s = scheduler.Scheduler(True, WIN)
    assert s.tick(sun_early, None, True) == "run"
    assert s.tick(sun_early + dt.timedelta(seconds=5), sun_early + dt.timedelta(seconds=3), True) == "pause"   # developer returned
    assert s.tick(sun_early, None, False) == "pause"                      # unplugged


def test_guardrail_and_logstore():
    assert guardrail.accept_update(-0.2, -1.0, 900, 1000)[0]
    assert not guardrail.accept_update(-0.6, -1.0, 900, 1000)[0]
    assert not guardrail.accept_update(0.0, -2.6, 900, 1000)[0]
    assert not guardrail.accept_update(0.0, 0.0, 1100, 1000)[0]
    assert guardrail.clamp_step(1.0, 2.0) == pytest.approx(1.1) and guardrail.clamp_step(1.0, 0.0) == pytest.approx(0.9)
    assert guardrail.reward(True, 500, 1000, 0.2) == pytest.approx(0.9)
    assert abs(np.linalg.norm(guardrail.blend_direction([1, 0], [0, 1])) - 1) < 1e-9
    ls = LogStore()
    i = ls.add("q", "a", 10, "balanced", "v1")
    ls.rate(i, True, "fine")
    assert ls.count() == 1
    ls.delete_all()
    assert ls.count() == 0 and LogStore(enabled=False).add("q", "a", 1, "p", "v") is None


def test_runtime_unaffected_by_stale_wrapper_state():
    """After a padded batched generate(), the multimodal wrapper keeps rope_deltas that would break a manual loop."""
    th = {"la": 1, "lb": 3, "gamma_min": 0.0, "gamma_max": 0.0, "tau": 0.9, "k_min": 3}
    prompt = [30, 31, 10, 32]
    outs = []
    for polluted in (False, True):
        m = tiny_model(kind="cg")
        if polluted:
            x = torch.randint(20, 300, (3, 7))
            att = torch.ones_like(x)
            att[1, :3] = 0
            m.generate(x, attention_mask=att, max_new_tokens=3, do_sample=False)
        rt = ThinkTrimRuntime(m, IDS, _rt_inputs(m), th, lp=2, ls=3, boundary_ids=[7, 8])
        outs.append(rt.generate(prompt, 10)["ids"])
    assert outs[0] == outs[1]


@pytest.mark.parametrize("kind", ["lm", "cg"])
@pytest.mark.parametrize("never_exit", [True, False])
def test_batched_runtime_equals_single_prompt_runtime(kind, never_exit):
    """Full tier batched: per-row strength, thought count and early exit match the one-prompt reference (greedy)."""
    m = tiny_model(kind=kind)
    th = {"la": 1, "lb": 3, "gamma_min": 0.5, "gamma_max": 2.0, "tau": 0.5, "k_min": 2}
    rt = ThinkTrimRuntime(m, IDS, _rt_inputs(m, never_exit=never_exit), th, lp=2, ls=3, boundary_ids=list(range(20, 300)))
    prompts = [[30, 31, 10, 32], [40, 41, 42, 43, 44, 10, 45], [50, 10, 51]]
    solo = [rt.generate(p, 16) for p in prompts]
    batch = rt.generate_batch(prompts, 16)
    for s, b in zip(solo, batch):
        assert b["ids"] == s["ids"] and b["early_exit"] == s["early_exit"] and b["thoughts"] == s["thoughts"]
        assert b["gamma"] == pytest.approx(s["gamma"], abs=1e-5)
    assert len({round(b["gamma"], 4) for b in batch}) > 1                     # rows really get different strengths
    assert all(b["early_exit"] != never_exit for b in batch)
