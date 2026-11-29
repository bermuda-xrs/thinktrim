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


def test_taco_row_conversion():
    from prep.datasets import taco_row
    stdin = taco_row({"question": "Add.", "starter_code": "", "difficulty": "EASY",
                      "input_output": json.dumps({"inputs": ["1 2\n", ["3", "4"]], "outputs": ["3\n", ["7"]]})})
    assert stdin["tests"][0] == {"type": "stdin", "input": "1 2\n", "output": "3\n"}
    assert stdin["tests"][1] == {"type": "stdin", "input": "3\n4", "output": "7"}
    call = taco_row({"question": "Q", "starter_code": "def f(x): ...", "input_output": json.dumps({"inputs": [[1, 2]], "outputs": [[3]], "fn_name": "f"})})
    assert call["tests"] == [{"type": "call", "fn": "f", "args": [1, 2], "expected": 3}] and "Starter code:" in call["question"]
    assert taco_row({"question": "Q", "input_output": "not json"}) is None
    assert taco_row({"question": "Q", "input_output": json.dumps({"inputs": [], "outputs": []})}) is None
