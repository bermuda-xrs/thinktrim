# G1 plan (including Baked)

Created 2 Dec 2026 (no earlier G1_PLAN.md existed). The decision rule is unchanged (DECISIONS D16.4: Lite against the token cap and the effort setting); Baked B1/B2 and the constant vector are baselines reported beside it. **Every hour and dollar here is a guess**: nothing has run on a GPU.

## Methods compared (pooled hard set: AIME 2024+2025 and LiveCodeBench)

| method | what it is | engine |
|---|---|---|
| full-thinking | unsteered | vLLM |
| token-cap | cap matched to the compared method's mean thinking tokens | vLLM |
| reasoning_effort | the level closest in mean thinking tokens | vLLM |
| constant-vector | Lite, internal baseline | HF hook (or llama.cpp) |
| full | gated, adaptive, early exit | ThinkTrim runtime (batch 1) |
| baked-B1 | weights edited by directional ablation | vLLM, stock |
| baked-B2 | weights edited per head and neuron (Steer2Edit) | vLLM, stock |

## Reported for each (`eval.gates.comparison_table`)
Accuracy with 95% CI, mean thinking tokens, truncation rate, and **wall-clock seconds per answer**. Wall-clock is measured one prompt at a time (`eval.gates.timed_generate`) on the same 20 hard questions, same card. Compare timings only within one engine: Baked, full thinking, cap and effort run in vLLM; to compare Baked with Full's hook overhead, also time the unedited and edited model in Hugging Face on those 20 questions.

## Order of work for Baked
1. S6.1 gated statistics (`python -m tt.stages s6-stats`): Baked and Full use this same direction file.
2. B2 only: component means (`export.baked.component_means`).
3. Search on dev questions only, before any benchmark is touched: B1 over layer range and alpha; B2 over layer range, rho_attn, rho_mlp, alpha. Selection: fewest thinking tokens among settings within 1 point of full thinking on dev. Record the chosen settings before G1.
4. Edit, verify checksums, evaluate on the hard set, time the 20-question subset.

No end-to-end Baked search script exists yet (only the edit, diff, verify and conversion tools).

## GPU-hour estimate for Baked (dollars in this table are at the old $2.50/h; at $1.00/h the dollar figure equals the hours)

Assumptions: dev trial = 100 questions x 5,000 thinking tokens; 5 min per trial to write the edited shards and reload vLLM; 30 B1 and 40 B2 trials; hard-set eval = 960 AIME answers x 9,000 tokens + 524 LiveCodeBench x 6,000; straggler factor 1.5; batch-1 speed 62 tokens/s.

| item | h at 3,000 tok/s (costs.json) | h at 1,200 tok/s (docs/PREFLIGHT.md B1, more likely) |
|---|---|---|
| S6.1 directions | 2.0 | 2.0 |
| component means (B2) | 1.0 | 1.0 |
| B1 search | 4.6 | 7.7 |
| B2 search | 6.1 | 10.3 |
| B1+B2 hard-set eval | 3.3 | 8.2 |
| B1+B2 batch-1 timing | 1.4 | 1.4 |
| **total** | **18.4 h, $46** | **30.6 h, $77** |
| with 25% contingency | 23.0 h, $58 | 38.3 h, $96 |

## Owner decision (D23): Full stays in G1

S6-S8 run before G1. Rate: under $1/h (owner; card not named), taken as $1.00. All hours are guesses; the slow column assumes memory-bound speeds (vLLM 1,200 tok/s, batched HF about 200 tok/s), the fast one the `costs.json` guesses (3,000 and 600).

| part | fast | slow |
|---|---|---|
| S1-S4 (data, baselines, traces, Lite) | about 128 h | about 375 h |
| S6-S8 (build and tune Full) | about 75 h | about 200 h |
| Full hard-set test, batched (11.8 M tokens) | about 8 h | about 25 h |
| Baked, B1 and B2 (search, test, timing) | about 18 h | about 31 h |
| **G1 total** | **about 230 h, about $230** | **about 630 h, about $630** |
| with 25% contingency | about $290 | about $790 |

The fast case fits $500; the slow case does not. S1 must measure both speeds first (PREFLIGHT B1, B3); then the owner sees a measured estimate. An A100 would be up to about 1.7 times slower than an H100. No session may cost more than $80 (about 80 h at $1/h).

Per method, test only: Baked B1 or B2 about 2-4 h each plus under 1 h of timing; Full about 8-25 h.
