# S0.4 / S0.5 — plan and cost estimate for S1–S5

> Update 29 Nov 2026 (D15): GPU work is paused; the code is written and CPU-tested first. The estimate below is still the one to use when GPU work starts. See reports/code_first_report.md.

29 Nov 2026. **Every number below is a planning guess, not a measurement.** Qwen3.8-27B is not yet inspected, and H100 throughput and the vast.ai rate are not yet known. I will replace the guesses with measurements during S1/S2 and report the changes.

## Assumptions (please correct)

| Item | Assumed | Basis |
|---|---|---|
| Rental rate | **$2.50 / GPU-hour** (H100 on-demand, incl. disk) | Guess. **Owner: please tell me the actual $/h.** |
| vLLM decode throughput, 27B bf16, large batch | **3,000 tokens/s** (range 2,000–4,500) | Guess; measured in S1/S2 |
| HF `generate` with steering hook, batched | **600 tokens/s** (range 300–1,000) | Guess; measured in S4 (D13a) |
| Straggler factor (long traces hold batches) | ×1.5 on decode time | Guess |
| Mean full-thinking tokens | MATH-500 ≈ 4k, AIME ≈ 15k, LiveCodeBench ≈ 10k | Guess from similar models |
| Benchmark sizes | MATH-500 ×4 samples, AIME 2024+2025 (60) ×16, LiveCodeBench (~150 assumed, D4 may change it) ×4 → about 3,560 generations per configuration | D4, D11 |
| Training questions | 3,000 total; fit+dev = 2,700 (90%) | S3.1, S3.3 |

## Estimate by stage

| Stage | What drives the cost | GPU-h central | Range | $ at $2.50/h (central) |
|---|---|---|---|---|
| S1 setup | Downloads, transformers + vLLM + llama.cpp builds, hybrid-layer hooks, debugging | 8 | 5–14 | 20 |
| S2 baselines | Full thinking ≈ 28M tokens, effort levels ≈ 21M, thinking-off ≈ 3.5M, token-cap answers ≈ 7M; ≈ 60M decode tokens plus prefill | 12 | 8–20 | 30 |
| S3 traces | 2,700 questions × 8 traces ≈ 130M tokens (maths 43M, code 72M, logic 14M) | 18 | 12–35 | 45 |
| S4 non-search | Hidden-state capture ≈ 1 h; llama.cpp export and parity tests (S4.6–S4.8) ≈ 3 h | 4 | 3–8 | 10 |
| **S4 search** | S4.4 sweep ≈ 3 h; S4.5 search (reduced subsets, D13d) ≈ 12 h; re-run of best 5 on dev ≈ 8 h; all on HF `generate` | 23 | 12–45 | 58 |
| S4.9 Lite evaluation | ≈ 17M tokens (about 40% fewer than full) on HF `generate` | 8 | 4–14 | 20 |
| S5 (G1) | Extra token-cap answers and analysis; mostly CPU | 1 | 0.5–2 | 2.50 |
| Contingency | 25% for restarts, smoke tests (R11), failed runs | 18 | — | 46 |
| **Total through G1** | | **≈ 92** | **≈ 55–172** | **≈ $230 (range $140–$430)** |

- Budget through G1 is $500, so the central case fits. The high case fits at $2.50/h but not above about $2.90/h.
- Each stage will stop for your decision if it is heading more than 30% over its row (D2). I will log every session in BUDGET.md.
- The S1 + S2 test runs fit inside the $60 setup budget (24 GPU-h at $2.50).
- The largest uncertainty is the S4 search. It depends on how fast steered HF generation is. Only a measurement in S4 (D13a) settles it; you then decide on the vLLM option (D13c).
- Cost levers, in order of cheapness: (1) fewer search trials or smaller dev subsets; (2) lower search thinking cap; (3) 4 instead of 8 traces for code in S3; (4) vLLM steering (one week of work, big saving on S4 search and S4.9).

## One change to the plan I will make unless you object

**Token-cap baselines by truncation (S2.4).** A token cap at N is statistically identical to taking a full-thinking trace, cutting it at N thinking tokens, inserting the end-of-thinking marker, and generating only the answer. I will generate the full-thinking traces once, then derive every cap (N = 1,000 / 2,000 / 4,000 / 8,000, and the matched N values for G1) from them. Same result, far less compute. If the model's cap behaviour needs a special case (e.g. a cut mid-word), I will log it.

## Step plan

| Stage | Steps (plan numbering) | Wall-clock | Notes |
|---|---|---|---|
| S1 | S1.1–S1.8 | 1–2 days | Waiting for SSH. Starts with a model-card check (D1/D11 item 11), then the smoke test and BUDGET.md. First action on the instance: record the GPU, driver, disk and the rate. |
| S2 | S2.1–S2.7 | 2–3 days | GPQA omitted (D4). Checkers tested on 20 hand-checked examples each, now also for Reasoning Gym (D14). Truncation rate reported on every run (D10): I stop and report if more than 2% of full-thinking answers on a benchmark are truncated. |
| S3 | S3.1–S3.9 | 3–4 days | D3 sets; S3.2 overlap check on all three; sampling uses the S2.3 settings (D9). Stop and ask if fewer than 30% of questions have ≥ 2 correct traces. |
| S4 | S4.1–S4.9 | about 2 weeks | Python Lite hook matches llama.cpp after S4.6 (D12). Search-speed measurement first (D13a); I send you the measured tokens/s and a revised search estimate before any vLLM work. |
| S5 | S5.1–S5.4 | 1–2 days | Gate G1 report, paired bootstrap (D11). Stop and wait for your written approval. |

## Working rules for the instance (from DECISIONS.md)

- After each work block, I copy reports, configs and small result files back to `C:\thinktrim` and commit.
- When idle, I tell you to stop the instance; I cannot do it myself.
- Each session starts with the smoke test (R11), and its cost goes in BUDGET.md. No session above $80.
