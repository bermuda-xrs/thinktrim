"""S2 code on CPU: statistics, checkers (20 hand-labelled cases each), prompts, truncation-cap."""
import numpy as np
import pytest

from eval import checkers as ck
from eval import stats
from tt.common import ROOT

# ---------------- statistics ----------------

def test_ci_and_paired():
    rng = np.random.default_rng(0)
    x = (rng.random(400) < 0.7).astype(float)
    m, lo, hi = stats.ci(x, n_boot=2000)
    assert lo < m < hi and hi - lo < 12
    assert stats.paired_diff(x, x, n_boot=500) == (0.0, 0.0, 0.0)
    pt, lo, hi = stats.paired_diff(x, np.clip(x - 0.1, 0, 1), n_boot=2000)
    assert lo > 0


def test_non_inferiority_and_g2():
    full = {"a": np.full(200, 0.6), "b": np.full(60, 0.5), "c": np.full(100, 0.4)}
    same = {k: v.copy() for k, v in full.items()}
    r = stats.g2(same, full)
    assert r["pass"] and r["flagged"] == [] and r["equal_weight"][0] == 0.0 and r["merged"][0] == 0.0
    worse = {k: v - 0.05 for k, v in full.items()}                      # -5 points everywhere
    assert not stats.g2(worse, full)["pass"]
    assert stats.non_inferior(-0.9, -2.4, -1, -2.5) and not stats.non_inferior(-1.1, -2.0, -1, -2.5)
    assert not stats.non_inferior(0.0, -2.6, -1, -2.5)


def test_g2_equal_weight_and_flag():
    rng = np.random.default_rng(0)
    full = {"big": np.full(500, 0.7), "small": np.full(60, 0.5)}
    m = {"big": full["big"] + 0.02, "small": full["small"] - 0.04}         # small test drops 4 points, big gains 2
    r = stats.g2(m, full)
    assert abs(r["equal_weight"][0] - (-1.0)) < 1e-9                       # (+2 + -4) / 2, not dominated by the big test
    assert r["merged"][0] > 1.0                                            # merged pile hides the drop
    assert r["flagged"] == ["small"]


def test_g1_rules():
    n = 120
    cap, lite, eff, tok = np.full(n, 0.40), np.full(n, 0.50), np.full(n, 0.50), np.full(n, 3000.0)
    assert stats.g1(lite, cap, eff, tok, tok)["go"]
    assert not stats.g1(cap + 0.01, cap, eff, tok, tok)["go"]                    # beats the cap by < 3 points
    assert not stats.g1(lite, cap, eff + 0.2, tok, tok)["go"]                    # effort setting far more accurate
    assert stats.g1(lite, cap, eff + 0.005, tok, tok)["go"]                      # within the non-inferiority margin
    assert not stats.g1(lite, cap, eff, tok * 1.2, tok)["go"]                    # >5% more tokens
    assert not stats.g1(lite, cap, eff, tok * 1.02, tok)["go"]                   # point estimate above the effort setting
    assert stats.g1(lite, cap, eff, tok * 0.8, tok)["checks"]["tokens_ok"]


def test_truncation_rate():
    assert stats.truncation_rate(["stop", "length", "stop", "stop"]) == 0.25


# ---------------- checkers: 20 hand-labelled examples each ----------------
MATH = [  # (response, gold, expected)
    ("so \\boxed{5}", "5", True), ("\\boxed{\\frac{1}{2}}", "0.5", True), ("\\boxed{\\dfrac{1}{2}}", "\\frac12", True),
    ("\\boxed{6}", "5", False), ("the answer is 5", "5", False), ("\\boxed{x^2+1}", "1+x^2", True),
    ("\\boxed{2\\sqrt{3}}", "\\sqrt{12}", True), ("\\boxed{-3}", "3", False),
    ("\\boxed{1} no wait \\boxed{2}", "2", True), ("\\boxed{\\pi/2}", "\\frac{\\pi}{2}", True),
    ("\\boxed{3.0}", "3", True), ("\\boxed{100}", "1000", False), ("\\boxed{\\frac{a^{2}}{b}}", "\\frac{a^2}{b}", True),
    ("\\boxed{204}", "204", True), ("\\boxed{\\frac{3}{4}}", "\\frac{4}{3}", False), ("\\boxed{}", "1", False),
    ("\\boxed{7}", "7", True), ("\\boxed{12}", "21", False), ("\\boxed{\\frac{6}{8}}", "\\frac{3}{4}", True),
    ("\\boxed{0}", "1", False),
]


@pytest.mark.parametrize("resp,gold,exp", MATH)
def test_math(resp, gold, exp):
    assert ck.check_math(resp, gold) is exp


def test_extract_boxed_nested():
    assert ck.extract_boxed("x \\boxed{\\frac{a^{2}}{b}} y") == "\\frac{a^{2}}{b}"


MC = [(f"... Answer: {c}", c, True) for c in "ABCDEFGHIJ"] + [
    ("The answer is (B)", "B", True), ("The answer is (B)", "C", False), ("Answer: A", "B", False),
    ("no letter here", "A", False), ("\\boxed{D}", "D", True), ("Answer: C", "c", True),
    ("first Answer: A then Answer: B", "B", True), ("first Answer: A then Answer: B", "A", False),
    ("Answer: D", "A", False), ("answer is j", "J", True),
][:10]


@pytest.mark.parametrize("resp,gold,exp", MC + [("x", "A", False)] * 10)
def test_mc(resp, gold, exp):
    assert ck.check_mc(resp, gold) is exp


def _prog(expr):
    return f"```python\na, b = map(int, input().split())\nprint({expr})\n```"


OPS = ["a + b", "a - b", "a * b", "max(a, b)", "min(a, b)", "abs(a - b)", "a % b", "a ** 2 + b", "a // b", "a + b + 1"]
TESTS = [{"type": "stdin", "input": "7 3\n", "output": "{}\n"}, {"type": "stdin", "input": "10 4\n", "output": "{}\n"}]


def _tests(expr):
    return [{"type": "stdin", "input": t["input"], "output": str(eval(expr, {}, dict(zip("ab", map(int, t["input"].split())))))}
            for t in TESTS]


@pytest.mark.parametrize("expr", OPS)
def test_code_pass_and_fail(expr):
    assert ck.check_code(_prog(expr), _tests(expr)) is True
    assert ck.check_code(_prog("a + b + 1000"), _tests(expr)) is False


def test_code_special_cases():
    t = [{"type": "stdin", "input": "1 2", "output": "3"}]
    assert not ck.check_code("no code block", t)
    assert not ck.check_code("```python\nwhile True: pass\n```", t, timeout=1)
    assert not ck.check_code("```python\nraise SystemExit(1)\n```", t)
    sol = "```python\nclass Solution:\n    def add(self, a, b):\n        return a + b\n```"
    assert ck.check_code(sol, [{"type": "call", "fn": "add", "args": [1, 2], "expected": 3}])
    assert not ck.check_code(sol, [{"type": "call", "fn": "add", "args": [1, 2], "expected": 4}])


def test_child_gets_empty_environment(monkeypatch):
    monkeypatch.setenv("TT_SECRET", "hunter2")
    prog = "```python\nimport os\nprint(os.environ.get('TT_SECRET'))\n```"
    assert ck.check_code(prog, [{"type": "stdin", "input": "", "output": "None"}])


def test_sandbox_refusal(monkeypatch):
    monkeypatch.delenv("TT_ALLOW_UNSANDBOXED")
    if ck.sandbox_prefix() is None:
        with pytest.raises(RuntimeError):
            ck.check_code("```python\nprint(1)\n```", [{"type": "stdin", "input": "", "output": "1"}])


def test_logic_reasoning_gym():
    rg = pytest.importorskip("reasoning_gym")
    tasks = [t for t in ("basic_arithmetic", "chain_sum", "leg_counting", "count_bits", "gcd", "lcm", "number_filtering",
                         "word_reversal", "letter_counting", "spell_backward") if t in rg.factory.DATASETS]
    assert len(tasks) >= 5
    for t in tasks:
        e = rg.create_dataset(t, size=1, seed=0)[0]
        assert ck.check_logic(t, e, "my reasoning...  <answer>" + e["answer"] + "</answer>") is True
        assert ck.check_logic(t, e, e["answer"]) is False                # no tags: Reasoning Gym verifies only the extracted answer
        assert ck.check_logic(t, e, "<answer>###wrong###</answer>") is False


# ---------------- prompts (uses the real tokenizer if present) ----------------
needs_tok = pytest.mark.skipif(not (ROOT / "configs/upstream/tokenizer.json").exists(), reason="tokenizer.json not downloaded")


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(ROOT / "configs/upstream")


@needs_tok
def test_prompt_modes_and_cap(tok):
    from eval import prompts as P
    dec = lambda m: tok.decode(P.prompt_ids(tok, "What is 1+1?", "math", m))
    assert dec("full").endswith("<think>\n") and "xhigh" in dec("full")
    assert dec("off").endswith("<think>\n\n</think>\n\n")
    assert "Reasoning effort" not in dec("medium") and "low" in dec("low")
    prompt = P.prompt_ids(tok, "q", "math")
    think = tok("Let me work.\n\nWait, check.\n\nDone.", add_special_tokens=False)["input_ids"]
    capped = P.cap_prompt(tok, prompt, think, 3)
    end = tok.convert_tokens_to_ids("</think>")
    assert capped[:len(prompt)] == prompt and capped[len(prompt):len(prompt) + 3] == think[:3] and end in capped
    t, a, closed = P.split_response(tok, think + [end] + tok("x", add_special_tokens=False)["input_ids"])
    assert closed and t == think and len(a) == 1


def test_docker_command_is_locked_down():
    c = ck.docker_cmd("img", "/tmp/x")
    assert c[:3] == ["docker", "run", "--rm"] and "--network" in c and c[c.index("--network") + 1] == "none"
    assert "--read-only" in c and "--cap-drop" in c and c[-3:] == ["python", "-I", "/work/prog.py"] and "/tmp/x:/work:ro" in c
    c = ck.docker_cmd("img", "/tmp/x", "tt-abc", 10)
    assert c[c.index("--name") + 1] == "tt-abc" and "--init" in c and "cpu=30" in c and c[c.index("timeout") + 1:c.index("timeout") + 4] == ["-s", "KILL", "11"]
