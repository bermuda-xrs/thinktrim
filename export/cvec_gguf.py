"""S4.6: write/read a llama.cpp control-vector GGUF.

Findings from reading llama.cpp master (common/common.cpp loader, src/llama-adapter.cpp, src/models/qwen35.cpp)
on 29 Nov 2026, then CONFIRMED by running llama.cpp release b12843 (CPU) on a tiny random model against the Python hook
(scripts/llama_parity.py, tests/test_llama_parity.py). Not yet confirmed on the real model or on a GPU build.
- File: GGUF arch "controlvector", key controlvector.model_hint, tensors "direction.N", N in 1..n_layer, f32 [n_embd].
- Semantics: llama.cpp adds direction.k to the output of 0-based layer k (build_cvec after every layer, incl. the
  qwen35 hybrid graph), for ALL tokens (prompt and generated). 0-based layer 0 can never be steered.
  So our 1-based layer l (output of layers[l-1]) <-> tensor "direction.{l-1}"; our layer 1 is not exportable.
- Python Lite hook therefore must use apply_to_prompt=True (D12).
- CLI (build b12843, run): `--control-vector-scaled FILE:SCALE` (one argument, colon-separated; older docs show two arguments) multiplies the vector; --control-vector-layer-range START END (0-based il).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

LAYER_OFFSET = -1          # tensor index = our 1-based layer + LAYER_OFFSET (source reading, see above)
MODEL_HINT = "qwen35"      # TODO(S4.6): confirm the hint string llama.cpp expects for this arch


def write_cvec(path, vectors: dict, scale: float = 1.0, model_hint: str = MODEL_HINT) -> None:
    import gguf
    bad = [l for l in vectors if l + LAYER_OFFSET < 1]
    if bad:
        raise ValueError(f"layers {bad} cannot be steered by llama.cpp control vectors (need our layer >= 2)")
    w = gguf.GGUFWriter(str(path), "controlvector")
    w.add_string("controlvector.model_hint", model_hint)
    w.add_uint32("controlvector.layer_count", max(l + LAYER_OFFSET for l in vectors))
    for l in sorted(vectors):
        w.add_tensor(f"direction.{l + LAYER_OFFSET}", (np.asarray(vectors[l], dtype=np.float32) * scale))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def read_cvec(path) -> dict:
    """Returns {our 1-based layer: float32 vector}."""
    import gguf
    r = gguf.GGUFReader(str(path))
    return {int(t.name.split(".")[1]) - LAYER_OFFSET: np.array(t.data, dtype=np.float32) for t in r.tensors}


def llama_args(path: Path | str, scale: float, la: int, lb: int) -> list[str]:
    """llama.cpp flags for our layer range [la, lb] (1-based, inclusive)."""
    return ["--control-vector-scaled", f"{path}:{scale}", "--control-vector-layer-range", str(la + LAYER_OFFSET), str(lb + LAYER_OFFSET)]
