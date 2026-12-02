"""Generation backends. Only FakeBackend and HFBackend run on CPU; VLLMBackend is NOT RUN anywhere yet."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Gen:
    ids: list[int]
    finish: str          # "stop" or "length" (length = hit max_tokens = truncated)


class FakeBackend:
    """Deterministic canned generations for pipeline tests: fn(prompt_ids, sp, i) -> Gen."""

    def __init__(self, fn):
        self.fn = fn

    def generate(self, prompts, sp, steerer=None):
        return [self.fn(p, sp, i) for i, p in enumerate(prompts)]


class VLLMBackend:
    """NOT RUN: needs the GPU instance. Unsteered sampling (baselines, S3 traces)."""

    def __init__(self, model: str, max_model_len: int, gpu_mem: float = 0.90, prefix_caching: bool | None = None):
        """prefix_caching=None lets vLLM decide: whether it supports prefix caching for hybrid (Gated DeltaNet) models in the
        pinned version is unchecked (docs/PREFLIGHT.md). limit_mm_per_prompt=0 skips vision profiling: we only send text."""
        from vllm import LLM
        extra = {} if prefix_caching is None else {"enable_prefix_caching": prefix_caching}
        self.llm = LLM(model=model, max_model_len=max_model_len, gpu_memory_utilization=gpu_mem, dtype="bfloat16",
                       limit_mm_per_prompt={"image": 0, "video": 0}, **extra)

    def generate(self, prompts, sp, steerer=None):
        from vllm import SamplingParams
        assert steerer is None, "vLLM backend has no steering (D13c: separate, time-boxed work)"
        params = [SamplingParams(**kw) for kw in sampling_kwargs(sp, len(prompts))]
        outs = self.llm.generate([{"prompt_token_ids": x} for x in prompts], params)
        return [Gen(list(o.outputs[0].token_ids), "length" if o.outputs[0].finish_reason == "length" else "stop")
                for o in outs]


def sampling_kwargs(sp: dict, n: int) -> list[dict]:
    """One kwargs dict per prompt. The seed differs per prompt (seed + index): with a single shared per-request seed, the 4 or
    16 samples of one question would be IDENTICAL, which would silently ruin every accuracy and CI number."""
    base = {"temperature": sp["temperature"], "top_p": sp["top_p"], "top_k": sp["top_k"], "min_p": sp.get("min_p", 0.0), "max_tokens": sp["max_tokens"]}
    seed = sp.get("seed")
    return [{**base, **({"seed": seed + i} if seed is not None else {})} for i in range(n)]


def hf_batch_size(max_total_tokens: int, free_gb: float, kv_bytes_per_token: int = 65_536, per_seq_state_gb: float = 0.4,
                  reserve_gb: float = 6.0, cap: int = 16) -> int:
    """Largest HF generate batch that fits: weights are already loaded, so `free_gb` is what is left. The real model's KV cache is
    64 KiB per token (16 full-attention layers x 2 x 4 KV heads x 256 dims x 2 bytes); the 48 DeltaNet layers add a fixed state per
    sequence (~0.15 GB in float32, 0.4 used as a margin). `reserve_gb` is for activations and the logits of one step."""
    per_seq = max_total_tokens * kv_bytes_per_token / 1e9 + per_seq_state_gb
    return max(1, min(cap, int((free_gb - reserve_gb) // per_seq)))


class HFBackend:
    """Hugging Face generate with optional steering (CPU-testable; slow on the real model, see D13a)."""

    def __init__(self, model, eos_ids, pad_id=0, batch_size=8):
        self.model, self.eos, self.pad, self.bs = model, list(eos_ids), pad_id, batch_size

    def generate(self, prompts, sp, steerer=None):
        import contextlib
        import torch
        out: list[Gen] = []
        if sp.get("seed") is not None:
            torch.manual_seed(sp["seed"])
        for i in range(0, len(prompts), self.bs):
            chunk = prompts[i:i + self.bs]
            T = max(map(len, chunk))
            ids = torch.tensor([[self.pad] * (T - len(p)) + p for p in chunk])          # left pad
            att = torch.tensor([[0] * (T - len(p)) + [1] * len(p) for p in chunk])
            greedy = sp.get("temperature", 1.0) == 0
            kw = dict(do_sample=not greedy, max_new_tokens=sp["max_tokens"], eos_token_id=self.eos, pad_token_id=self.pad)
            if not greedy:
                kw.update(temperature=sp["temperature"], top_p=sp["top_p"], top_k=sp["top_k"])
            dev = next(self.model.parameters()).device
            ids, att = ids.to(dev), att.to(dev)
            with torch.no_grad(), (steerer if steerer is not None else contextlib.nullcontext()):
                gen = self.model.generate(input_ids=ids, attention_mask=att, **kw)[:, T:].tolist()
            for g in gen:
                cut = next((j for j, t in enumerate(g) if t in self.eos), None)
                out.append(Gen(g[:cut + 1] if cut is not None else g, "stop" if cut is not None else "length"))
        return out
