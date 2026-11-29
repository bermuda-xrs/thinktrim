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


def tiny_model(n_layers: int = 4, hidden: int = 64, vocab: int = 300, seed: int = 0):
    """Random-weight Qwen3_5 text model: same architecture family and the real 3:1
    linear/full layer pattern as Qwen3.8-27B. For code-runs-on-CPU tests only."""
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    full = real_text_config()
    interval = full["full_attention_interval"]
    types = ["full_attention" if (i + 1) % interval == 0 else "linear_attention" for i in range(n_layers)]
    heads = 4
    cfg = Qwen3_5TextConfig(**{
        **full,
        "num_hidden_layers": n_layers, "layer_types": types, "hidden_size": hidden,
        "intermediate_size": hidden * 2, "num_attention_heads": heads, "num_key_value_heads": 2,
        "head_dim": hidden // heads, "linear_num_key_heads": 2, "linear_num_value_heads": 4,
        "linear_key_head_dim": hidden // heads, "linear_value_head_dim": hidden // heads,
        "vocab_size": vocab, "mtp_num_hidden_layers": 0, "max_position_embeddings": 512,
        "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 0,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000, "partial_rotary_factor": 0.25},
    })
    torch.manual_seed(seed)
    return Qwen3_5ForCausalLM(cfg).eval()


def text_model(model):
    """The inner module whose forward receives input_ids (model.model, or the language model)."""
    inner = model.model
    return getattr(inner, "language_model", inner)


def decoder_layers(model):
    return text_model(model).layers


def layer_types(model) -> list[str]:
    cfg = model.config
    cfg = getattr(cfg, "text_config", cfg)
    return list(cfg.layer_types)


def hidden_size(model) -> int:
    cfg = model.config
    return getattr(cfg, "text_config", cfg).hidden_size
