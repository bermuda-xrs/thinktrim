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

## GPU-hour estimate for Baked (adds to the S0/pipeline estimate; $2.50/h assumed)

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

## Totals against the $500 budget (before contingency)

| scenario | estimate |
|---|---|
| old G1 (S1-S4, `python -m tt.pipeline --dry-run`) | $321 |
| + Baked | $367 at 3,000 tok/s; about $500 at 1,200 tok/s (S2/S3 also grow by about $104) |
| + Full in G1 as well (S6-S8 about $185, Full's batch-1 hard-set eval about 164 h, $409) | **about $990 to $1,090: about twice the budget** |

**Owner decision needed:** putting Full into G1 means building S6-S8 before G1, replacing the plan's order, and its current runtime is too slow (PREFLIGHT B2). Options: (a) G1 = Lite, cap, effort, Baked; Full joins at G2; (b) build a batched steered generator first and re-estimate; (c) raise the budget.
