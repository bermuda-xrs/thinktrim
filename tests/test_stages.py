"""S5-S13 building blocks on CPU: gated stats, probe features, settled labels, gate reports, S10, pipeline, server, Endless update.
Tiny random model and fake generations only: nothing here measures Qwen3.8-27B."""
import http.client
import json
import threading

import numpy as np
import pytest
import torch

from endless import guardrail, simulate, update
from eval import gates, stats
from probes import features, s8
from runtime import load as rload
from runtime import pack, server
from steer import gated
from tests.test_pipeline import ToyTok, fake_backend, needs_tok  # noqa: F401
from tt import cli, pipeline
from tt.backends import FakeBackend, Gen
from tt.common import ROOT
from tt.modelutil import decoder_layers, hidden_size, tiny_model
from tune import s10_joint, search


@pytest.fixture(scope="module")
def model():
    return tiny_model()


# ---------- S6.1 / S7.1 / S8 ----------
def _trace(n_think=12, bounds=(3, 7, 11)):
    labs = ["execution", "reflection", "transition"]
    return {"prompt_ids": [30, 31, 10], "think_ids": [40 + i for i in range(n_think)],
            "thoughts": [{"e": e, "label": labs[i % 3]} for i, e in enumerate(bounds)]}


def test_gated_stats_and_pooling(model):
    L = [1, 2, 3, 4]
    a = gated.gated_stats(model, [_trace(), _trace(bounds=(2, 6, 10))], L)
    b = gated.gated_stats(model, [_trace(bounds=(4, 8, 9))], L)
    s_hat, m = gated.finish([a, b])
    D = hidden_size(model)
    assert s_hat.shape == (4, D) and torch.allclose(s_hat.norm(dim=-1), torch.ones(4), atol=1e-5)
    assert m.shape == (4,) and (m > 0).all()


def test_probe_features(model):
    f = features.prompt_features(model, [[30, 31, 10], [32, 33, 34, 10]], [2, 4])
    assert f.shape == (2, 2, hidden_size(model))
    bf = features.boundary_features(model, [30, 31, 32, 33, 34], [1, 3], [1, 2, 3])
    assert bf.shape == (2, 3, hidden_size(model))
    assert set(features.by_layer(f, [2, 4])) == {2, 4}


@needs_tok
def test_settled_rows_with_fake_backend():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(ROOT / "configs/upstream")
    ids = lambda t: tok(t, add_special_tokens=False)["input_ids"]
    be = FakeBackend(lambda p, sp, i: Gen(ids("\\boxed{4}" if i % 2 == 0 else "\\boxed{9}"), "stop"))
    tr = [{"qid": "q1", "trace": 0, "prompt_ids": ids("Q"), "think_ids": ids("a b c d e f g h"),
           "thoughts": [{"e": k} for k in range(1, 7)]}]
    rows = s8.settled_rows(be, tok, tr, {"q1": {"domain": "math", "gold": "4"}}, k=4)
    assert len(rows) == 4 and {r["y"] for r in rows} == {0, 1}
    assert rows == s8.settled_rows(be, tok, tr, {"q1": {"domain": "math", "gold": "4"}}, k=4)     # deterministic
    assert s8.retrain_needed(0.9, 0.8) and not s8.retrain_needed(0.9, 0.87)


# ---------- gates, S10 ----------
def test_matched_cap_and_effort():
    lens = [100, 200, 300, 400]
    n, mean = gates.matched_cap(lens, 175)
    assert abs(mean - 175) <= abs(np.minimum(lens, n + 5).mean() - 175) + 1e-9 and 100 < n < 300
    assert gates.nearest_effort({"low": 1000, "medium": 2500, "xhigh": 4000}, 2300) == "medium"


def test_gate_reports():
    n = 100
    r1 = stats.g1(np.full(n, 0.5), np.full(n, 0.4), np.full(n, 0.5), np.full(n, 3000.0), np.full(n, 3000.0))
    md = gates.g1_markdown(r1, 2500, 2990, "medium", 3000, 3000)
    assert "GO" in md and "owner" in md
    full = {"a": np.full(100, 0.7), "b": np.full(60, 0.5)}
    r2 = stats.g2({"a": full["a"] + 0.01, "b": full["b"] - 0.05}, full)
    md2 = gates.g2_markdown(r2, {"of_correct": 0.004, "broken": 3, "fixed": 5}, {"a": 0.0, "b": 0.01})
    assert "FLAG" in md2 and "b" in md2 and "turned from wrong to right" in md2


def test_s10_and_card():
    def evaluate(th):
        return 80 - 6 * (1 - th["gamma_max"] / 1.5) ** 2 - 0.1 * th["tau"], 1000 * (1 - 0.5 * th["gamma_min"])
    out = s10_joint.run(evaluate, 64, 20, full_acc=80.0)
    assert out["front"] and set(out["presets"]) == {"safe", "balanced", "fast"}
    p = out["presets"]["fast"]
    card = s10_joint.report_card("m", "fast", p, 80.0, 1000.0)
    assert "tokens_saved_pct" in card["dev"] and "fast" in s10_joint.card_markdown(card)
    assert "NO SETTING" in s10_joint.card_markdown(s10_joint.report_card("m", "safe", None, 80.0, 1000.0))


# ---------- pipeline (S9) and CLI (S11.4) ----------
def test_pipeline_dry_run_and_gates(capsys, monkeypatch):
    assert pipeline.main(["--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "through G1" in out and "G2" in out and "S10" in out
    py = "python"
    plans = [("S1", "a", [[py, "-c", "pass"]], None), ("G1", "gate", None, None), ("S6", "b", [[py, "-c", "pass"]], None), ("S7", "c", None, None)]
    monkeypatch.setattr(pipeline, "_stage_plans", lambda: plans)
    monkeypatch.setattr(pipeline.subprocess, "run", lambda c, **k: type("R", (), {"returncode": 0})())
    assert pipeline.main(["--run"]) == 2                             # stops at the gate: never passes it on its own
    assert pipeline.main(["--run", "--approved", "G1"]) == 2         # then stops at the stage with no CLI
    monkeypatch.setattr(pipeline.subprocess, "run", lambda c, **k: type("R", (), {"returncode": 3})())
    assert pipeline.main(["--run"]) == 3                             # an alert exit code stops everything


def test_cli_dispatch_dry_runs(capsys):
    assert cli.main(["tune", "Qwen/Qwen3.8-27B", "--dry-run"]) == 0
    assert cli.main(["eval", "--dry-run"]) == 0
    assert "est. cost" in capsys.readouterr().out


# ---------- runtime loader and server (S11.1, S11.2) ----------
def _pack(model, tmp_path):
    from tests.test_modules import _rt_inputs
    t = _rt_inputs(model)
    th = {"la": 1, "lb": 3, "gamma_min": 0.2, "gamma_max": 0.8, "tau": 0.9, "k_min": 3}
    pack.write_pack(tmp_path, {"model_id": "tiny", "revision": "x", "presets": {"safe": None, "balanced": th, "fast": th}, "lp": 2, "ls": 3},
                    t, {"note": "test"})
    return tmp_path


JSON = {"Content-Type": "application/json"}


def test_build_runtime_and_server(model, tmp_path):
    tok = ToyTok()
    rt = rload.build_runtime(model, tok, _pack(model, tmp_path))
    with pytest.raises(ValueError, match="not in this pack"):
        rload.build_runtime(model, tok, tmp_path, "safe")
    srv = server.make_server(tok, rt, port=0)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        body = json.dumps({"messages": [{"role": "user", "content": "hello"}], "max_tokens": 6})
        c.request("POST", "/v1/chat/completions", body, JSON)
        r = c.getresponse()
        j = json.loads(r.read())
        assert r.status == 200 and j["choices"][0]["message"]["role"] == "assistant" and "thinktrim" in j
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        c.request("POST", "/v1/chat/completions", json.dumps({"messages": [{"role": "user", "content": "hello"}], "max_tokens": 6, "stream": True}), JSON)
        text = c.getresponse().read().decode()
        assert text.rstrip().endswith("data: [DONE]") and "chat.completion.chunk" in text
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        c.request("POST", "/v1/chat/completions", "not json", JSON)
        assert c.getresponse().status == 400
    finally:
        srv.shutdown()


# ---------- Endless update logic (S13.6-S13.9) ----------
def test_shadow_labels_and_batch():
    L = update.shadow_label
    assert L(True, True) == "good" and L(False, False) == "disagreement"
    assert L(False, True, True, False) == "steered_wins" and L(False, True, False, True) == "reference_wins"
    assert L(False, True, False, False) == "both_wrong"
    recs = [{"correct": True, "tokens": 500, "tokens_full": 1000, "label": "good"},
            {"correct": False, "tokens": 500, "tokens_full": 1000, "label": "both_wrong"},
            {"correct": True, "tokens": 500, "tokens_full": 1000, "label": "disagreement"}]
    b = update.build_batch(recs, lam=0.2)
    assert len(b) == 2 and b[0]["reward"] == pytest.approx(0.9) and b[1]["weight"] == 0.25
    assert update.propose_settings({"a": 1.0, "n": "x"}, {"a": 5.0, "n": "y"}) == {"a": pytest.approx(1.1), "n": "x"}
    assert not update.ready(199) and update.ready(200) and not update.direction_ready(999) and update.direction_ready(1000)


def test_cumulative_check_and_rollback():
    def ev(s):                                    # each step costs 0.4 points: fine alone, too much together
        return np.full(300, 0.7 - 0.004 * s["k"]), 1000 - s["k"]
    v = update.Versions({"k": 0})
    assert update.try_update(v, {"k": 1}, ev)[0] and update.try_update(v, {"k": 2}, ev)[0]
    ok, why = update.try_update(v, {"k": 3}, ev)
    assert not ok and "cumulative" in why
    assert update.try_update(v, {"k": 3}, ev, cumulative=False)[0]            # without the added check it would pass
    assert v.rollback() == {"k": 2} and v.current == {"k": 2}


def test_simulated_two_weeks_with_biased_judge():
    seeds = range(4)
    loss_off = [r["acc_v0"] - r["true_acc"] for r in (simulate.simulate(biased=True, guardrail_on=False, seed=s) for s in seeds)]
    on = [simulate.simulate(biased=True, guardrail_on=True, seed=s) for s in seeds]
    assert np.mean(loss_off) > 3.0                                           # without the guardrail the biased judge does harm
    assert all(r["acc_v0"] - r["true_acc"] <= 1.0 for r in on)               # with it, no harmful update survives
    assert sum(r["rejected"] for r in on) >= len(on)                         # and it did reject some


def test_server_input_limits(model, tmp_path):
    tok = ToyTok()
    rt = rload.build_runtime(model, tok, _pack(model, tmp_path))
    seen = []
    real = rt.generate
    rt.generate = lambda prompt, max_t, *a, **k: (seen.append(max_t), real(prompt, 2, *a, **k))[1]
    srv = server.make_server(tok, rt, port=0, api_key="k", max_tokens_cap=3, max_body=500)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    ok = json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 999})

    def post(body, headers):
        c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=60)
        c.request("POST", "/v1/chat/completions", body, headers)
        r = c.getresponse()
        r.read()
        return r.status
    try:
        auth = {**JSON, "Authorization": "Bearer k"}
        assert post(ok, JSON) == 401                                         # no key
        assert post(ok, {**auth, "Origin": "http://evil.example"}) == 403    # a web page on another site
        assert post(ok, {"Authorization": "Bearer k", "Content-Type": "text/plain"}) == 415
        assert post("x" * 600, auth) == 413                                  # body cap
        for bad in ('{"messages": [], "max_tokens": 5}', '{"messages": [{"role": "user", "content": "a"}], "max_tokens": 0}',
                    '{"messages": [{"role": "user", "content": "a"}], "temperature": 9}'):
            assert post(bad, auth) == 400
        assert post(ok, auth) == 200 and seen == [3]                         # 999 clamped to the cap
    finally:
        srv.shutdown()
