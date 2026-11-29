# S4.6 findings: llama.cpp control vectors (from reading source, 29 Nov 2026)

**Source reading only. Nothing was built or run.** Files read from `ggml-org/llama.cpp` master: `common/common.cpp` (loader), `src/llama-adapter.cpp`, `src/llama-graph.cpp` (`build_cvec`), `src/models/qwen35.cpp`. The instance's build may differ: re-check there.

| Question (S4.6) | Finding |
|---|---|
| Does the hybrid architecture support control vectors? | Yes in source: `qwen35.cpp` calls `build_cvec(cur, il)` at the end of every layer ("l_out"), in the shared layer loop (both layer types). Not run. |
| Tensor naming | GGUF arch `controlvector`, tensors `direction.N`, N = 1..n_layer, f32 `[n_embd]`; `direction.0` is rejected. |
| Layer numbering | The graph adds `direction.k` to the output of **0-based** layer `k`. So our 1-based layer `l` maps to `direction.{l-1}`. Our layer 1 (0-based 0) can never be steered; `direction.n_layer` is never applied. `export/cvec_gguf.py` uses `LAYER_OFFSET = -1` and refuses layer 1. |
| Prompt tokens too? | Yes: a plain `ggml_add` of the `[n_embd]` vector, broadcast over all tokens. Therefore (D12) the Python Lite hook uses `apply_to_prompt=True`. |
| CLI | `--control-vector-scaled FILE SCALE` (multiplies) and `--control-vector-layer-range START END` (default 1..n_layer, compared with the 0-based layer index). `export.cvec_gguf.llama_args` converts our `[la, lb]`. |
| `model_hint` string | Unknown: placeholder `qwen35` in the code. TODO(S4.6 on the instance). |

Consequences: the S4.7 parity test is a fair comparison only if the Python hook steers the prompt as well. Layer offsets are the most likely place for an off-by-one: the parity test must catch it (steer layers la..lb in both and compare logits on one short prompt before any long run).
