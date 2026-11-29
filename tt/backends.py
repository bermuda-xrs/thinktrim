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

    def __init__(self, model: str, max_model_len: int, gpu_mem: float = 0.90):
        from vllm import LLM
        self.llm = LLM(model=model, max_model_len=max_model_len, gpu_memory_utilization=gpu_mem,
                       enable_prefix_caching=True, dtype="bfloat16")

    def generate(self, prompts, sp, steerer=None):
        from vllm import SamplingParams
        assert steerer is None, "vLLM backend has no steering (D13c: separate, time-boxed work)"
        p = SamplingParams(temperature=sp["temperature"], top_p=sp["top_p"], top_k=sp["top_k"],
                           min_p=sp.get("min_p", 0.0), max_tokens=sp["max_tokens"], seed=sp.get("seed"))
        outs = self.llm.generate([{"prompt_token_ids": x} for x in prompts], p)
        return [Gen(list(o.outputs[0].token_ids), "length" if o.outputs[0].finish_reason == "length" else "stop")
                for o in outs]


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
            with torch.no_grad(), (steerer if steerer is not None else contextlib.nullcontext()):
                gen = self.model.generate(input_ids=ids, attention_mask=att, **kw)[:, T:].tolist()
            for g in gen:
                cut = next((j for j, t in enumerate(g) if t in self.eos), None)
                out.append(Gen(g[:cut + 1] if cut is not None else g, "stop" if cut is not None else "length"))
        return out
