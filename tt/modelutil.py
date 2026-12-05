"""Model helpers: tiny CPU test model built from the real Qwen3.8-27B config, layer access.

Layer numbering used everywhere in this repo: l = 1..L, hidden state l = output of decoder
layer l = layers[l-1] (same as Hugging Face hidden_states[l] for l < L; hidden_states[L] is
post-final-norm there, so we capture with hooks instead).
"""
from __future__ import annotations

import json

import torch

from tt.common import ROOT


def real_text_config() -> dict:
    return json.loads((ROOT / "configs/upstream/config.json").read_text(encoding="utf-8"))["text_config"]


def load_real(model_id: str, device_map="cuda"):
    """Load the real checkpoint with the wrapper class whose parameter names match it. Checked on the meta device
    (no weights): Qwen3_5ForConditionalGeneration matches all 1184 parameter names in the checkpoint index, while
    AutoModelForCausalLM builds a text-only class whose 850 names (model.layers.*) differ from the checkpoint's
    (model.language_model.layers.*). Use text-only inputs; the vision tower just sits idle."""
    from transformers import Qwen3_5ForConditionalGeneration
    return Qwen3_5ForConditionalGeneration.from_pretrained(model_id, dtype=torch.bfloat16, device_map=device_map).eval()


def tiny_model(n_layers: int = 4, hidden: int = 64, vocab: int = 300, seed: int = 0, kind: str = "lm"):
    """Random-weight Qwen3_5 text model: same architecture family and the real 3:1
    linear/full layer pattern as Qwen3.8-27B. For code-runs-on-CPU tests only."""
    if kind == "qwen3":      # plain attention layers, the architecture of Qwen3-8B
        from transformers import Qwen3Config, Qwen3ForCausalLM
        torch.manual_seed(seed)
        return Qwen3ForCausalLM(Qwen3Config(vocab_size=vocab, hidden_size=hidden, intermediate_size=hidden * 2, num_hidden_layers=n_layers,
                                            num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=512,
                                            bos_token_id=1, eos_token_id=2, pad_token_id=0, tie_word_embeddings=False)).eval()
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    full = real_text_config()
    interval = full["full_attention_interval"]
    types = ["full_attention" if (i + 1) % interval == 0 else "linear_attention" for i in range(n_layers)]
    heads = 4
    cfg = text_cfg = Qwen3_5TextConfig(**{
        **full,
        "num_hidden_layers": n_layers, "layer_types": types, "hidden_size": hidden,
        "intermediate_size": hidden * 2, "num_attention_heads": heads, "num_key_value_heads": 2,
        "head_dim": 64, "linear_num_key_heads": 2, "linear_num_value_heads": 4,
        "linear_key_head_dim": hidden // heads, "linear_value_head_dim": hidden // heads,
        "vocab_size": vocab, "mtp_num_hidden_layers": 0, "max_position_embeddings": 512,
        "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 0,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000, "partial_rotary_factor": 1.0,
                            "mrope_interleaved": True, "mrope_section": [11, 11, 10]},     # rotary dim 64 = 2 * (11+11+10), as in the real model
    })
    torch.manual_seed(seed)
    if kind == "cg":        # same wrapper class as the real checkpoint: Qwen3_5ForConditionalGeneration (text + vision tower)
        from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration
        vis = {**json.loads((ROOT / "configs/upstream/config.json").read_text(encoding="utf-8"))["vision_config"],
               "depth": 1, "hidden_size": 32, "intermediate_size": 64, "num_heads": 2, "out_hidden_size": hidden}
        return Qwen3_5ForConditionalGeneration(Qwen3_5Config(text_config=text_cfg.to_dict(), vision_config=vis)).float().eval()
    return Qwen3_5ForCausalLM(cfg).eval()


def text_model(model):
    """The inner module whose forward receives input_ids (model.model, or the language model)."""
    inner = model.model
    return getattr(inner, "language_model", inner)


def input_module(model):
    """The outermost module that receives input_ids. For the multimodal wrapper this is model.model, NOT the language
    model: the wrapper embeds the ids itself and calls the language model with inputs_embeds only."""
    return model.model


def reset_state(model) -> None:
    """The multimodal wrapper caches `rope_deltas` from the last generate() call (batch-size and padding specific).
    A manual one-token-at-a-time loop afterwards would reuse it and get wrong or mismatched positions. Clear it first."""
    if hasattr(model.model, "rope_deltas"):
        model.model.rope_deltas = None


def decoder_layers(model):
    return text_model(model).layers


def layer_types(model) -> list[str]:
    cfg = model.config
    cfg = getattr(cfg, "text_config", cfg)
    return list(cfg.layer_types)


def hidden_size(model) -> int:
    cfg = model.config
    return getattr(cfg, "text_config", cfg).hidden_size


def pick_device(device: str = "auto") -> str:
    return device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")


def load_any(model_dir, device: str = "auto", four_bit: bool = False):
    """A model folder on any machine: an NVIDIA card (bf16, or 4-bit with bitsandbytes) or the CPU (float32)."""
    from pathlib import Path
    from transformers import AutoModelForCausalLM, Qwen3_5ForConditionalGeneration
    device = pick_device(device)
    arch = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))["architectures"][0]
    cls = Qwen3_5ForConditionalGeneration if arch == "Qwen3_5ForConditionalGeneration" else AutoModelForCausalLM
    kw = {"dtype": torch.bfloat16 if device == "cuda" else torch.float32, "device_map": device}
    if four_bit:
        if device != "cuda":
            raise SystemExit("STOP: 4-bit loading needs an NVIDIA card")
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    model = cls.from_pretrained(model_dir, **kw).eval()
    visual = getattr(input_module(model), "visual", None)
    if visual is not None and device == "cuda" and not four_bit:
        visual.to("cpu")                                  # never called with text input; frees GPU memory
        torch.cuda.empty_cache()
    return model


def snapshot(model: str, revision: str | None = None):
    """(local folder, revision) for a folder path or a Hugging Face model id (downloaded once, then reused)."""
    from pathlib import Path
    if Path(model).is_dir():
        return Path(model), revision or "local"
    from huggingface_hub import snapshot_download
    d = Path(snapshot_download(model, revision=revision or None, ignore_patterns=["*.bin", "*.pth", "*.gguf", "original/*"]))
    return d, d.name
