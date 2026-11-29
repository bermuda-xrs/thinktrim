import numpy as np
import pytest

from eval import ifeval

pytest.importorskip("lm_eval")


def row(prompt, ids, kw, resp):
    return {"prompt": prompt, "instruction_id_list": ids, "kwargs": kw, "response": resp}


LOWER = ("Write a sentence about dogs, all in lowercase letters.", ["change_case:english_lowercase"], [{}])
WORDS = ("Write at least 5 words about cats.", ["length_constraints:number_words"], [{"relation": "at least", "num_words": 5}])


def test_score_strict_and_loose():
    rows = [row(*LOWER, "the quick brown fox jumps over the lazy dog and then runs away into the quiet green forest."), row(*LOWER, "Dogs Are Loyal."), row(*WORDS, "cats like to sleep all day"), row(*WORDS, "cats sleep")]
    s = ifeval.score(rows)
    assert s["strict"].tolist() == [1.0, 0.0, 1.0, 0.0]
    assert s["inst_strict"] == 0.5


def test_side_effect_report_and_chat_files():
    base = [row(*LOWER, "the quick brown fox jumps over the lazy dog and then runs away into the quiet green forest."), row(*WORDS, "cats like to sleep all day")] * 30
    bad = [row(*LOWER, "THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG AND THEN RUNS AWAY INTO THE QUIET GREEN FOREST."), row(*WORDS, "cats")] * 30
    assert "pass" in ifeval.side_effect_report(base, base)
    assert "FAIL" in ifeval.side_effect_report(base, bad)
    p = ifeval.chat_prompts()
    assert len(p) == 50 and len(set(p)) == 50
    md = ifeval.side_by_side(p[:2], ["a", "b"], ["c", "d"])
    assert "Reader verdict" in md and "1. " in md
