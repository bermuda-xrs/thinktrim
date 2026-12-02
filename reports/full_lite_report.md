# Full Lite: build report, 3 Dec 2026

**Summary:** Full Lite is built, shares its data with Baked Lite, and passes CPU tests on tiny random models. It has not run on Qwen3-8B or any real model. It passes no gate.

## Qwen3-8B, from its public files (`configs/upstream_q3_8b`, `configs/baked_lite_model.json`)

| item | finding |
|---|---|
| revision / licence | b968826d9c46dd6066d109eabc6255188de91218 / Apache 2.0 |
| layers | 36, all full attention (no Gated DeltaNet), hidden 4096, 32 heads, 8 KV heads of 128 |
| weights | 16.4 GB bf16 |
| KV cache | 144 KiB per token: 4.5 times the 3.5-9B. A full 18k-token answer needs about 2.7 GB |
| edited / steered layers (40-80% depth) | 15-29 |
| think markers | `<think>` 151667, `</think>` 151668. The generation prompt does NOT open `<think>`; it is appended (ids 151667, 198) |
| boundary tokens | 565 contain a blank line |
| stop tokens | 151645, 151643 |
| sampling | thinking mode: temperature 0.6, top-p 0.95, top-k 20, min-p 0, no presence penalty; the card says not to use greedy decoding |
| reasoning_effort | none |

## Pipeline (`tune/full_lite.py`)
shared traces and direction -> forced-stop answers at up to 10 boundaries of each correct direction answer -> settled probe (held-out AUROC with a question bootstrap; stops if near chance) -> selection of strength and tau on 20 questions -> test: full-lite, gated without early stop, unedited, matched token cap, Baked Lite if present -> batch-1 timing -> report with early-exit harm.

**Early-exit harm** compares full-lite with gated-only under the same seed and batches, so the two answers share their random draws until the stop. The report states how many pairs really are identical up to the stop; after an out-of-memory batch halving that share falls and harm mixes in sampling noise.

## Changes to Baked Lite made for this
Qwen3-8B facts and loading; the prompt prefill; token-cap and table code shared; a retried out-of-memory batch no longer saves an answer twice (it could before); batch size planned from memory at 8,192 tokens.

## Estimates (all guesses: RTX 4090 at $0.50/h, 70 tokens/s batched, 4,600 thinking tokens per answer)
| run | hours | dollars |
|---|---|---|
| Baked Lite | 8.7 | 4.4 |
| Full Lite alone | 12.2 | 6.1 |
| Full Lite after Baked Lite (shared work done) | 7.3 | 3.7 |
| each smoke test | about 0.5 | 0.25 |

## Not verified
- Loading Qwen3-8B on 24 GB; speed, batch size, memory, including worst-case lengths (planned batch of about 4 may halve).
- Greedy equality of the batched and one-prompt runtime in bf16 on a GPU (the smoke test checks it and stops if they differ).
- Whether the direction, the probe and any strength work at all; whether keyword thought labels fit this model's wording.
- The probe is trained on unsteered answers and used under steering; not re-checked (plan S8.4).
- 50 test questions: only large differences are detectable.
