# S4.6 findings: llama.cpp control vectors

Two stages, 29 Nov 2026: (1) reading `ggml-org/llama.cpp` master source, then (2) **running** the official CPU release **b12843** on a tiny random model (`scripts/llama_parity.py`, `tests/test_llama_parity.py`). Not yet confirmed on the real Qwen3.8-27B or on a GPU build.

| Question (S4.6) | Finding | How known |
|---|---|---|
| Does the hybrid architecture support control vectors? | Yes. `qwen35.cpp` calls `build_cvec(cur, il)` after every layer. The tiny hybrid model loaded and a control vector changed its output. | source + run |
| Converting the model | `convert_hf_to_gguf.py` supports `Qwen3_5ForCausalLM` / `ConditionalGeneration`. It needs `--no-mtp` for a model without the multi-token-prediction head. | run |
| Tensor naming / file | GGUF arch `controlvector`, tensors `direction.N`, N = 1..n_layer, f32 `[n_embd]`. The server accepted our file with `model_hint = qwen35`. | source + run |
| Layer numbering | Our 1-based layer *l* maps to `direction.{l-1}` (the graph adds `direction.k` to the output of 0-based layer *k*); our layer 1 is not exportable. | source, **confirmed by run** |
| Prompt tokens too? | Yes, all tokens. The Python Lite hook therefore uses `apply_to_prompt=True` (D12). | source, **confirmed by run** |
| Command line | `--control-vector-scaled FILE:SCALE` (one argument; older docs show two). On Windows the first colon splits the argument, so a `C:\` path breaks: use a relative file name. `--control-vector-layer-range START END` is 0-based. | run |

## Parity result (tiny random model, 8 layers, real tokenizer, f32 GGUF, our layers 3 to 6, scale 4)

Max difference in next-token log-probability over the top-10 tokens (llama.cpp vs Python):

| comparison | max difference |
|---|---|
| no steering (conversion alone) | 0.0016 |
| steering, our layer mapping | 0.0002 |
| steering, Python layers shifted by +1 (negative control) | 0.024 |
| steering, Python layers shifted by -1 (negative control) | 0.043 |

The correct mapping is 100 to 180 times closer than either wrong mapping, so the test can tell a one-layer error apart, and ours is right. What this does not show: behaviour at 64 layers and 5120 dimensions, bf16/quantized GGUF files, or any accuracy effect.
