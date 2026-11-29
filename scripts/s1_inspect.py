"""S1.4, S1.5, S1.7: record markers, token ids, effort levels, layer types, and boundary tokens.
CPU only. Reads the model's public files (default configs/upstream/, or a downloaded model dir on the instance).
Writes configs/model.json and configs/boundary_tokens.json."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tt.common import ROOT  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "configs/upstream"))
    ap.add_argument("--out", default=str(ROOT / "configs"))
    a = ap.parse_args(argv)
    from transformers import AutoTokenizer
    src, out = Path(a.src), Path(a.out)
    tok = AutoTokenizer.from_pretrained(src)
    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))["text_config"]
    gen = json.loads((src / "generation_config.json").read_text(encoding="utf-8"))
    msgs = [{"role": "user", "content": "hi"}]

    def render(**kw):
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)

    efforts = {}
    for lvl in ("xhigh", "medium", "low"):
        text = render(reasoning_effort=lvl)
        efforts[lvl] = {"adds_system_text": text.startswith("<|im_start|>system")}
    types = cfg["layer_types"]
    model = {
        "_status": "DERIVED from the public model files on 29 Nov 2026, not from running the model",
        "model_id": "Qwen/Qwen3.8-27B", "architecture": "Qwen3_5ForConditionalGeneration (text: qwen3_5_text)",
        "num_layers": cfg["num_hidden_layers"], "hidden_size": cfg["hidden_size"], "vocab_size": cfg["vocab_size"],
        "max_position_embeddings": cfg["max_position_embeddings"],
        "layer_types": types,
        "linear_attention_layers_1based": [i + 1 for i, t in enumerate(types) if t == "linear_attention"],
        "full_attention_layers_1based": [i + 1 for i, t in enumerate(types) if t == "full_attention"],
        "think_start": {"text": "<think>", "id": tok.convert_tokens_to_ids("<think>")},
        "think_end": {"text": "</think>", "id": tok.convert_tokens_to_ids("</think>")},
        "im_end_id": tok.convert_tokens_to_ids("<|im_end|>"),
        "eos_ids": gen["eos_token_id"] if isinstance(gen["eos_token_id"], list) else [gen["eos_token_id"]],
        "thinking_prompt_suffix": render()[-len("<think>\n"):],
        "thinking_off_prompt_suffix": render(enable_thinking=False)[-len("<think>\n\n</think>\n\n"):],
        "reasoning_effort": {"levels": efforts, "default": "xhigh"},
        "generation_config_sampling": {k: gen[k] for k in ("temperature", "top_p", "top_k")},
    }
    ids = sorted(i for i in tok.get_vocab().values() if "\n\n" in tok.decode([i]))
    (out / "model.json").write_text(json.dumps(model, indent=1), encoding="utf-8")
    (out / "boundary_tokens.json").write_text(json.dumps(
        {"ids": ids, "decoded": [tok.decode([i]) for i in ids]}, indent=1), encoding="utf-8")
    print(f"layers={model['num_layers']} hidden={model['hidden_size']} boundary_tokens={len(ids)} "
          f"think={model['think_start']['id']}/{model['think_end']['id']} efforts={efforts}")


if __name__ == "__main__":
    main()
