import json

import pytest

from prep import segment, splits
from tt.common import ROOT


def test_split_sizes_disjoint_deterministic():
    ids = [f"q{i}" for i in range(1000)]
    s = splits.split_ids(ids, seed=1)
    assert (len(s["fit"]), len(s["dev"]), len(s["fixed"])) == (700, 200, 100)
    assert len(set(s["fit"]) | set(s["dev"]) | set(s["fixed"])) == 1000
    assert s == splits.split_ids(list(reversed(ids)), seed=1)


def test_overlap_filter():
    ev = ["Find the sum of all positive integers n such that n squared plus one divides n cubed minus three."]
    train = {
        "exact": ev[0].upper(),
        "near": "Find the sum of all positive integers n such that n squared plus one divides n cubed minus seven.",
        "far": "Compute the area of a triangle with sides three four and five using any method you like today.",
        "short": "What is 2+2?",
    }
    kept, dropped = splits.overlap_filter(train, ev)
    assert set(dropped) == {"exact", "near"} and set(kept) == {"far", "short"}


def test_label_thought_rules():
    L = segment.label_thought
    assert L("Wait, that is wrong.\n\n") == "reflection"
    assert L("I should make sure this holds.") == "reflection"
    assert L("Alternatively, use induction.") == "transition"
    assert L("There is another approach here.") == "transition"
    assert L("Compute 3 * 4 = 12.\n\n") == "execution"
    assert L("WAIT") == "reflection"


def test_split_thoughts():
    assert segment.split_thoughts([1, 2, 9, 3, 9, 4], {9}) == [(0, 2), (3, 4)]


@pytest.mark.skipif(not (ROOT / "configs/upstream/tokenizer.json").exists(), reason="no tokenizer")
def test_label_trace_with_real_tokenizer():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(ROOT / "configs/upstream")
    b = json.loads((ROOT / "configs/boundary_tokens.json").read_text())["ids"]
    ids = tok("Compute 2+2=4.\n\nWait, let me check that.\n\nAlternatively, count.\n\nDone", add_special_tokens=False)["input_ids"]
    out = segment.label_trace(tok, ids, b)
    assert [o["label"] for o in out] == ["execution", "reflection", "transition"]


def test_taco_row_conversion_real_rows_and_call_shape():
    from eval import checkers
    from prep.datasets import taco_row
    fx = json.loads((ROOT / "tests/fixtures/taco_rows.json").read_text(encoding="utf-8"))["rows"]
    assert len(fx) == 6
    for r in fx:                                                           # real rows: all stdin-style, string inputs and outputs
        row = taco_row(r)
        assert row and row["domain"] == "code" and 1 <= len(row["tests"]) <= 3
        assert all(t["type"] == "stdin" and isinstance(t["input"], str) and isinstance(t["output"], str) for t in row["tests"])
    # call style, shaped as TACO's own harness runs it: method(*inputs); result equals outputs or outputs[0]
    call = taco_row({"question": "Q", "starter_code": "class Solution:\n    def add(self, a, b): ...", "difficulty": "EASY",
                     "input_output": json.dumps({"inputs": [[1, 2], [5, 5]], "outputs": [[3], [10]], "fn_name": "add"})})
    assert call["tests"][0] == {"type": "call", "fn": "add", "args": [1, 2], "expected": [3], "alt": 3}
    sol = "```python\nclass Solution:\n    def add(self, a, b):\n        return a + b\n```"
    assert checkers.check_code(sol, call["tests"])
    bad = sol.replace("a + b", "a - b")
    assert not checkers.check_code(bad, call["tests"])
    assert taco_row({"question": "Q", "input_output": "not json"}) is None
    assert taco_row({"question": "Q", "input_output": json.dumps({"inputs": [], "outputs": []})}) is None
