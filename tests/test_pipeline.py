"""End-to-end plumbing on CPU with fake generations and a tiny random model: S1-S4 code paths run and fit together.
Nothing here measures anything about Qwen3.8-27B."""
import json
import subprocess
import sys

import numpy as np
import pytest
import torch

from eval import prompts as P
from eval import run_baselines as RB
from prep import s3_build, segment
from steer import s4_lite
from steer.capture import hidden_at
from tt.backends import Gen, FakeBackend, HFBackend
from tt.common import ROOT
from tt.modelutil import tiny_model
from tune.evaluate import steered_eval

REAL_TOK = (ROOT / "configs/upstream/tokenizer.json").exists()
needs_tok = pytest.mark.skipif(not REAL_TOK, reason="tokenizer.json not downloaded")


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(ROOT / "configs/upstream")


def fake_backend(tok):
    """Think text of a few paragraphs; correct iff the question text contains 'even' for sample parity, else wrong."""
    def fn(prompt, sp, i):
        text = ("Compute.\n\nWait, check.\n\nAlternatively, try.\n\nSo it is.\n</think>\n\n" + ("\\boxed{4}" if i % 2 == 0 else "\\boxed{5}"))
        ids = tok(text, add_special_tokens=False)["input_ids"]
        if "</think>" in tok.decode(prompt[-6:]):                   # thinking off: answer only
            ids = tok("\\boxed{4}", add_special_tokens=False)["input_ids"]
        if sp["max_tokens"] <= 2048 + 1 and sp["max_tokens"] == 2048:   # cap answer generation
            ids = tok("\\boxed{4}", add_special_tokens=False)["input_ids"]
        return Gen(ids + [248046], "stop")
    return FakeBackend(fn)


@needs_tok
def test_s2_flow_with_fake_backend(tok):
    items = [{"id": f"q{i}", "domain": "math", "question": f"What is 2+2? ({i})", "gold": "4"} for i in range(6)]
    be = fake_backend(tok)
    rows, store = RB.run_mode(be, tok, items, "math500", "full", 4, 4096, 0)
    assert len(rows) == 24 and all(r["finish"] == "stop" for r in rows)
    caps = RB.run_caps(be, tok, items, "math500", rows, store, [3, 10000], 2048, 0)
    assert len(caps) == 48
    c3 = [r for r in caps if r["mode"] == "cap3"]
    assert all(r["think_tokens"] == 3 for r in c3) and all(r["correct"] for r in c3)          # cut early -> fake answer \boxed{4}
    big = [r for r in caps if r["mode"] == "cap10000"]
    assert [r["correct"] for r in big] == [r["correct"] for r in rows]                       # shorter than the cap: unchanged
    off, _ = RB.run_mode(be, tok, items, "math500", "off", 1, 4096, 0)
    assert all(r["think_tokens"] == 0 for r in off)
    table, alerts = RB.summarize(rows + caps)
    assert "cap3" in table and not alerts


@needs_tok
def test_truncation_alert(tok):
    be = FakeBackend(lambda p, sp, i: Gen(tok("no end", add_special_tokens=False)["input_ids"], "length"))
    items = [{"id": "q", "domain": "math", "question": "x", "gold": "4"}]
    rows, _ = RB.run_mode(be, tok, items, "math500", "full", 4, 64, 0)
    _, alerts = RB.summarize(rows)
    assert alerts and "D10" in alerts[0] and not any(r["correct"] for r in rows)


@needs_tok
def test_s3_flow(tok, tmp_path):
    data = tmp_path
    (data / "eval").mkdir()
    (data / "train").mkdir()
    (data / "eval/m.jsonl").write_text(json.dumps({"id": "e", "domain": "math", "question": "benchmark question about primes and sums of squares " * 3}) + "\n")
    for d in s3_build.DOMAINS:
        rows = [{"id": f"{d}{i}", "domain": d, "question": f"unique {d} question number {i} " * 3, "gold": "4"} for i in range(20)]
        rows.append({"id": f"{d}-leak", "domain": d, "question": "benchmark question about primes and sums of squares " * 3, "gold": "4"})
        (data / f"train/{d}_all.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    sp = s3_build.do_split(data, 0)
    assert all(f"{d}-leak" in sp[d]["dropped_overlap"] for d in s3_build.DOMAINS)
    assert all(len(sp[d]["fit"]) == 14 and len(sp[d]["dev"]) == 4 and len(sp[d]["fixed"]) == 2 for d in s3_build.DOMAINS)
    items = [{"id": f"math{i}", "domain": "math", "question": f"q{i}", "gold": "4"} for i in range(5)]
    rows = s3_build.sample_traces(fake_backend(tok), tok, items, 4, 4096, 0)
    assert len(rows) == 20 and 0 < s3_build.pass_rates(rows)["math0"] < 1
    b = json.loads((ROOT / "configs/boundary_tokens.json").read_text())["ids"]
    labels = s3_build.label_rows(tok, rows, b)
    assert {t["label"] for t in labels[0]["thoughts"]} <= {"execution", "reflection", "transition"}
    assert "reflection" in {t["label"] for t in labels[0]["thoughts"]}
    text = s3_build.report(rows, labels, sp)
    assert "questions with traces: 5" in text


# ---- tiny-model paths: constant direction, steered evaluation, parity ----
class ToyTok:
    """Maps characters to ids 20..299 so a 300-token tiny model can run the real code paths."""
    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **kw):
        return msgs[0]["content"] + "<think>\n"
    def __call__(self, text, add_special_tokens=False):
        out, i = [], 0
        while i < len(text):
            if text.startswith("<think>", i):
                out.append(10); i += 7
            elif text.startswith("</think>", i):
                out.append(11); i += 8
            else:
                out.append(20 + ord(text[i]) % 270); i += 1
        return {"input_ids": out}
    def convert_tokens_to_ids(self, t):
        return {"<think>": 10, "</think>": 11}[t]
    def decode(self, ids, skip_special_tokens=False):
        return "".join("</think>" if i == 11 else "<think>" if i == 10 else chr(33 + (i % 90)) for i in ids)


def test_compute_v_and_steered_eval_on_tiny_model():
    m, tk = tiny_model(), ToyTok()
    pairs = [([30, 31, 10], [40, 41, 42], [43, 44, 45, 46, 47, 48]), ([32, 33, 10], [50, 51], [52, 53, 54, 55, 56])]
    v = s4_lite.compute_v(m, pairs, [1, 2, 3, 4])
    assert v.shape == (4, m.config.hidden_size) and torch.isfinite(v).all() and v.abs().sum() > 0
    be = HFBackend(m, eos_ids=[2], pad_id=0, batch_size=2)
    items = [{"id": f"q{i}", "domain": "math", "question": f"{i}+{i}", "gold": "4"} for i in range(3)]
    vec = {l: v[l - 1] for l in range(1, 5)}
    r = steered_eval(m, be, tk, items, vec, {"la": 2, "lb": 3, "gamma": 0.5}, max_tokens=8, samples=1)
    assert set(r) == {"acc", "tokens", "truncated", "tok_per_s"} and 0 <= r["acc"] <= 100 and r["tok_per_s"] > 0


def test_parity_rule():
    a = [100, 110, 90, 105]
    assert s4_lite.parity_ok(a, [x * 1.02 for x in a], [1, 0, 1, 1], [1, 0, 1, 1])["pass"]
    assert not s4_lite.parity_ok(a, [x * 1.2 for x in a], [1, 0, 1, 1], [1, 0, 1, 1])["pass"]
    cmd = s4_lite.llama_server_cmd("m.gguf", "cv.gguf", 1.0, 20, 40)
    assert "--control-vector-scaled" in cmd and cmd[-2:] == ["19", "39"]


# ---- dry-runs: every GPU script prints a plan with time and cost and exits 0 without a GPU or vLLM ----
@pytest.mark.parametrize("args", [
    ["-m", "eval.run_baselines", "--dry-run"], ["-m", "eval.run_baselines", "--dry-run", "--smoke"],
    ["-m", "prep.s3_build", "sample", "--dry-run"], ["-m", "prep.s3_build", "split", "--dry-run"],
    ["-m", "prep.datasets", "--dry-run"], ["scripts/s1_gpu_check.py", "--dry-run"],
    *[["-m", "steer.s4_lite", c, "--dry-run"] for c in ("capture", "sweep", "search", "export", "parity", "eval")],
])
def test_dry_runs(args):
    r = subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-500:]
    if "split" not in args:
        assert "UNMEASURED GUESSES" in r.stdout or "no GPU" in r.stdout or "est. cost" in r.stdout


def test_shell_scripts_dry_run():
    bash = "bash"
    r = subprocess.run([bash, "scripts/session.sh", "--dry-run"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0 and "BUDGET.md" in r.stdout
    r = subprocess.run([bash, "scripts/sync_back.sh", "--dry-run"], cwd=ROOT, capture_output=True, text=True,
                       env={**__import__("os").environ, "SSH_TARGET": "-p 1234 root@host"})
    assert r.returncode == 0 and "rsync" in r.stdout


# ---- pre-flight fixes (docs/PREFLIGHT.md) ----
def test_vllm_samples_get_different_seeds_and_batch_size_follows_memory():
    from tt.backends import hf_batch_size, sampling_kwargs
    kw = sampling_kwargs({"temperature": 1.0, "top_p": 0.95, "top_k": 20, "max_tokens": 10, "seed": 5}, 4)
    assert [k["seed"] for k in kw] == [5, 6, 7, 8] and kw[0]["top_k"] == 20          # identical seeds would give identical samples
    assert "seed" not in sampling_kwargs({"temperature": 1, "top_p": 1, "top_k": 1, "max_tokens": 1}, 1)[0]
    # real model on an 80 GB card with ~25 GB free after the weights: 65,536 + 2,048 tokens is about 4.4 GB (4.1 GiB) per sequence plus state
    assert hf_batch_size(67_584, 25) == 3 and hf_batch_size(34_816, 25) == 7 and hf_batch_size(67_584, 7) == 1
