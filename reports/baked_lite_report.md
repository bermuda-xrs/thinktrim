# Baked Lite: build report, 2 Dec 2026

> **3 Dec 2026 (D25): the target model is now Qwen/Qwen3-8B.** The Qwen3.5-9B table and the estimate below are superseded; see reports/full_lite_report.md for the 8B facts and the current estimates. The pipeline description still holds.

**Summary:** the pipeline is built and passes CPU tests on a tiny random model with both layer types. It has not run on Qwen3.5-9B or any real model. It passes no gate.

## Qwen3.5-9B, from its public files (`configs/upstream_9b`, `configs/baked_lite_model.json`)

| item | finding |
|---|---|
| revision / licence | c202236235762e1c871ad0ccb60c8ee5ba337b9a / Apache 2.0 |
| class | `Qwen3_5ForConditionalGeneration` (multimodal wrapper), bf16, index total 19.3 GB |
| layers | 32: 24 Gated DeltaNet, 8 full attention (4, 8, ..., 32); hidden 4096; MTP head 1 |
| edited layers (40-80% depth) | 13-26 |
| think markers | `<think>` 248068, `</think>` 248069; the thinking prompt ends `<think>\n`. Derived from the 9B tokenizer; the numbers equal the 27B's |
| boundary tokens | 37 tokens contain a blank line (derived from the 9B tokenizer) |
| sampling | no `generation_config.json`. Card, thinking mode for general tasks: temperature 1.0, top-p 0.95, top-k 20, min-p 0, presence penalty 1.5. The card also lists a coding set (0.6, penalty 0) |
| reasoning_effort | not in the chat template: there is no built-in effort setting to compare with |
| stop tokens | 248046 `<|im_end|>`, 248044 |
| KV cache | 32 KiB per token |

## Pipeline (`tune/baked_lite.py`)
facts, data (done on the laptop: 50 direction + 20 selection from MATH train, 50 test from MATH-500, overlap-filtered, fixed in `configs/baked_lite_question_ids.json`), smoke, run. Each answer is appended as it ends; every stage resumes. Weight edits are made in memory and restored bit for bit. The edited model, diff, manifest, licence and notice are saved at the end; GGUF Q4_K_M commands are written, not run.

## Estimate (all guesses; RTX 4090 at $0.50/h, 60 tokens/s batched, 5,000 thinking tokens per answer)
About 10.7 h, $5.36. With `--runtime-steering --b2`: about 16 h, $8. Smoke test: about 0.5 h. The smoke test replaces the speed guesses.

## Test design limits
50 test questions with 1 sample each: accuracy intervals will be roughly plus or minus 10 points or wider. Only a large token saving can be seen; a small accuracy loss cannot be ruled out. Maths only.

## Not verified
- Loading the real 9B on 24 GB, its batch size, speed and peak memory (including the 16k-token capture pass).
- flash-linear-attention with transformers 5.22.2 on a GPU; out-of-memory batch halving.
- Presence penalty is my implementation for Hugging Face `generate`; not compared with vLLM's.
- Whether 4 traces on 50 questions give a usable direction, whether keyword labels fit this model's wording, and whether any alpha passes selection.
- Real shard editing and saving, the GGUF conversion of the 9B (with its MTP head) and quantisation.
