"""llama.cpp (official CPU release b12843, downloaded to .tools/) vs the Python steering hook, on a tiny random model with the
real tokenizer. Skipped when the tools are absent. Says nothing about Qwen3.8-27B."""
import sys

import pytest

sys.path.insert(0, "scripts")
import llama_parity  # noqa: E402


@pytest.mark.skipif(not llama_parity.available(), reason="llama.cpp tools not downloaded to .tools/")
def test_hook_matches_llama_cpp_and_wrong_mapping_is_detected(tmp_path):
    r = llama_parity.run(tmp_path, port=8094)
    assert r["plain_diff"] < 0.01                                  # conversion itself is faithful (f32)
    assert r["steered_diff"] < 0.01                                # our layer l <-> direction.{l-1}, prompt tokens steered
    assert r["off_by_one_diff"] > 5 * r["steered_diff"]            # the test can tell a one-layer shift apart
    assert r["off_by_minus_one_diff"] > 5 * r["steered_diff"]
