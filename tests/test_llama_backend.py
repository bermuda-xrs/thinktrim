"""llama.cpp server backend on a tiny random model (needs the downloaded CPU release under .tools/, skips otherwise).
Regression for the stall found 29 Nov 2026: the server's log used to go to an unread pipe, which fills up and BLOCKS the server
after a few minutes of real work. Here hundreds of requests make far more than 64 KB of log."""
import sys

import pytest

sys.path.insert(0, "scripts")
import llama_parity  # noqa: E402

pytestmark = pytest.mark.skipif(not llama_parity.available(), reason="llama.cpp tools not downloaded to .tools/")
PROMPT = llama_parity.PROMPT


@pytest.fixture(scope="module")
def gguf(tmp_path_factory):
    _, path = llama_parity.build_and_convert(tmp_path_factory.mktemp("lb"), n_layers=4)
    return path


def test_log_goes_to_a_file_and_a_long_run_does_not_stall(gguf):
    from tt.llama import LlamaBackend, Server
    with Server(gguf, ctx=512, parallel=2, port=8096, threads=4) as s:
        assert s.p.stdout is None                                          # not a pipe
        be = LlamaBackend(s, 2)
        sp = {"temperature": 1.0, "top_p": 1.0, "top_k": 50, "min_p": 0.0, "max_tokens": 2, "seed": 3}
        gens = be.generate([PROMPT] * 400, sp)                             # 400 requests: well over 64 KB of server log
        assert len(gens) == 400 and all(len(g.ids) == 2 and g.finish == "length" for g in gens)
        assert s.log_path.stat().st_size > 64_000
        assert len({tuple(g.ids) for g in gens}) > 1                       # seeds differ per request, so samples differ


def test_generate_iter_yields_every_index_once(gguf):
    from tt.llama import LlamaBackend, Server
    with Server(gguf, ctx=512, parallel=2, port=8097, threads=4) as s:
        sp = {"temperature": 0.0, "top_p": 1.0, "top_k": 1, "min_p": 0.0, "max_tokens": 3}
        got = sorted(i for i, _ in LlamaBackend(s, 2).generate_iter([PROMPT] * 7, sp))
    assert got == list(range(7))
