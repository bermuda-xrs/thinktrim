# DECISIONS

Owner answers, recorded 29 Nov 2026. Source: owner's reply to reports/S0_questions.md. Where an entry differs from the build plan v0.4, this file wins (R7).

## Open decisions D1–D8

| ID | Decision | Answer |
|---|---|---|
| D1 | Model | Qwen/Qwen3.8-27B for dev and test. In S1.3 check the model card for: hybrid layers, `reasoning_effort` levels, recommended sampling, context length. Flag every mismatch; stop and ask if anything contradicts the plan (R1). The 2026 papers need not be verified. |
| D2 | Hardware | vast.ai, 1× H100 80 GB (A100 80 GB if no H100), on-demand (not interruptible), 500 GB disk. Owner holds the account and sends the SSH command; the agent runs everything on the instance. See "Spending and instance rules". |
| D3 | Training data | Maths: MATH train split. Code: TACO. Logic: Reasoning Gym. The S3.2 overlap check applies to all three. |
| D4 | Evaluation | LiveCodeBench: problems released after Qwen3.8-27B's training cutoff (model card / tech report); if no cutoff is stated, after the model's release date. **If fewer than ~100 problems remain: stop and tell the owner the count.** GPQA-Diamond dropped for now (omit from S2.1). Benchmarks: MATH-500, AIME 2024+2025, LiveCodeBench, IFEval. |
| D5 | Licence | Independent code; do not copy Heretic code. |
| D6 | Full-tier runtime route | Deferred to S11. Deliberate deviation from S0 ("all of D1–D8 answered"), approved. |
| D7 | Publishing | Deferred to S12. Same approval. |
| D8 | Product name | Deferred to S12. Same approval. "ThinkTrim" stays the working name. |

## Changes to the plan

| ID | Topic | Decision |
|---|---|---|
| D9 | Sampling | Use the S2.3 settings (model card's recommended thinking-mode values) everywhere, including trace sampling (S3.4). Component A's "temperature about 0.7" is outdated. |
| D10 | Token limit | If the model card recommends more than 32,768, use the card's value. Report the truncation rate (answers cut off before finishing) for every run. If more than 2% of full-thinking answers on any benchmark are truncated: tell the owner before continuing. |
| D11 | Statistics | Replace "≤ X points" checks with non-inferiority, below. |
| D12 | Lite parity | After S4.6 confirms what llama.cpp does, make the Python Lite hook match it. "Generated tokens only" applies to the Full tier only. |
| D13 | Search speed | (a) In S4 measure Hugging Face `generate` speed with steering (tokens/s, batched) and estimate the search cost. (b) For the Lite search, check llama.cpp server with `--control-vector-scaled` if S4.6 shows it works on this architecture. (c) vLLM steering is in scope, time-boxed to one week, only after the owner approves the (a) estimate. (d) Smaller dev subsets and a lower thinking cap during search are allowed; record them in RUNLOG.md. |
| D14 | Logic checker | Use Reasoning Gym's built-in verifiers (training data only, S3.5). Add them to the S2.2 checker tests with 20 hand-checked examples. |

### D11 statistics

- Compare methods on the same questions with a **paired bootstrap over questions**. Samples per question: **16 for AIME, 4 for the rest** (replaces the plan's 8 for AIME in S2.6).
- **G1:** rule unchanged (Lite beats token cap by ≥ 3 points with CI excluding zero on the pooled hard set, and Lite at least equals the effort level at no more tokens), computed with the paired bootstrap. Pooled hard set = AIME 2024+2025 and LiveCodeBench.
- **G2:** pass if (accuracy − full thinking) has point estimate ≥ −1 point **and** lower 95% bound ≥ −2.5 points, on all three benchmarks pooled. Also report each benchmark separately. Early-exit harm ≤ 1% still applies.
- **Endless guardrail:** apply an update only if point estimate ≥ −0.5 point, lower 95% bound ≥ −2.5 points, and tokens do not rise. In S13, propose a larger fixed set if 300 questions is too few.
- **Presets (S10):** chosen by dev-set point estimate. Published accuracy claims need the non-inferiority test.

## Spending and instance rules (R4, R11)

- **Setup budget: $60**, usable immediately for S1 and S2 test runs, while the S0.5 estimate is written. **Send the estimate before spending beyond $60.**
- **Budget through G1: $500 total** (includes the $60). **No session over $80.** Stop and ask if any stage is heading more than 30% over its estimate. Anything after G1 needs new approval.
- Estimate is broken down by stage (S2, S3, S4 search, S5) in GPU-hours. Every session is logged in BUDGET.md.
- **Data loss:** instance disk is lost if the instance is destroyed. After each work block, copy reports, configs and small result files back to the laptop. Never hold the only copy of anything important on the instance.
- **Idle:** when idle, stop the instance, or tell the owner to (the agent has no vast.ai account access).

## Repo and storage

- Repo: `C:\thinktrim` (outside OneDrive), git. In git: code, configs, reports, small summary files only. Traces, checkpoints and model weights stay on the instance; `.gitignore` covers the rest.

## D16 Owner answers to the code-first questions (29 Nov 2026) — these override D4, D10 and D11 where they differ

1. **Thinking cap:** 65,536 tokens for G1 and G2 runs; searches on dev subsets may use 32,768 (record in RUNLOG). Truncated answers count as wrong for every method alike. Report how many are cut off per method and per test. **If a baseline's cut-off rate is above 2% on any test: stop and tell the owner.** (Replaces D10's card value 262,144. `configs/generation.json`.)
2. **LiveCodeBench window:** problems after **2026-08-05**. Report the count; **if under 100, stop and ask.** (`prep/datasets.py` exits with that message.)
3. **G2 pooling:** each test gets equal weight: the accuracy change is the average of the per-test changes, bootstrapped within each test. Pass if point >= -1 and lower 95% bound >= -2.5. Also report the merged-pile number and each test alone. **Flag any single test that drops more than 3 points, even if G2 passes.** (`eval/stats.py: g2`.)
4. **G1 wording:** (a) lite - token cap >= +3 points with CI excluding zero; (b) lite vs the effort setting is non-inferior: point >= -1 and lower 95% bound >= -2.5; (c) tokens: mean thinking tokens at or below the effort setting (point estimate), and the upper 95% bound of the token ratio at most 5% above it. (`eval/stats.py: g1`.)
5. **Early-exit harm:** 1% of the questions that were right without early exit. Also report how many questions early exit turned from wrong to right. (`probes/early_exit.py`.)
6. **Answer prompts:** the model card's wording wherever it has one; mine only where it has none; same prompt text for every method. Exact text in use (from `configs/generation.json`):
   - math (card wording, "Please reason step by step, and put your final answer within \boxed{}."): `{question}` + blank line + `Please reason step by step, and put your final answer within \boxed{}.` The blank-line layout is mine; the card gives only the sentence.
   - code (mine, the card has none): `{question}` + blank line + `Write a complete Python 3 solution. Put the final program in a single ```python code block.`
   - logic (mine, the card has none): `{question}` unchanged.
   - multiple choice: unused (GPQA dropped).
7. **GitHub:** push, repo stays public.

## D15 Code-first mode (owner, 29 Nov 2026) — supersedes the GPU workflow for now

- No GPU rented, nothing spent. Write all code for S1-S4 (and later stages where it needs no results); test on CPU with a tiny random-weight model built from the real Qwen3.8-27B config (4 layers, hidden 64, same 3:1 linear/full pattern). Those tests check that code runs; they measure nothing.
- Every GPU run is one script with `--dry-run` (prints plan, estimated time, cost).
- Any number that needs real results stays a marked TODO in configs/ (`status` starts with TODO). Nothing is claimed to work until it has run on the real model.
- The vast.ai terms in D2 (budgets, session cap, backups, idle stop) stay in force for when the GPU work starts. The instance and SSH command are no longer expected now.
- No push to GitHub yet (the public repo `bermuda-xrs/thinktrim` exists and is empty).

## D17 GPU unavailable (owner, 29 Nov 2026)

The vast.ai rental failed (card password forgotten), so no GPU for now. Continue code-first: finish everything that can be written and CPU-tested, test on the real model later. D15 and the D2 spending rules still apply when GPU work starts.

## D18 Endless guardrail: extra check kept (owner, 29 Nov 2026)

Besides the D11 rule against the previous version, every update is also tested against the ORIGINAL version (v0): point >= -1 and lower 95% bound >= -2.5 (endless/update.py try_update, cumulative=True). Reason: many small accepted steps can add up to a loss no single step shows.

## D19 Downloads made for CPU testing (owner approved the llama.cpp download, 29 Nov 2026)

- `llama-b12843-bin-win-cpu-x64.zip`, 25,413,702 bytes, from github.com/ggml-org/llama.cpp release b12843; SHA-256 matched the value GitHub lists (53cc9a5e...b44c). Extracted into `.tools/llama-bin/` (git-ignored).
- `llama.cpp` source archive for the same tag (39.9 MB), extracted into `.tools/llama-src/` for `convert_hf_to_gguf.py`.
- Side effect: importing `lm_eval` for IFEval downloaded NLTK's `punkt_tab` data pack on first use (small, public). Packages installed into the local venv: lm-eval[ifeval], gguf, math-verify, reasoning-gym (no pycosat), and their dependencies.

## D20 LiveCodeBench window: "later date" (owner, 29 Nov 2026) — replaces D16.2's date

The cutoff 2026-08-05 left 0 problems (the public dataset ends April 2025), so the stop rule fired and the owner chose a later date. Counted from the public file `test6.jsonl` (streamed, not saved; 134 MB; 175 problems dated 2025-01-04 to 2025-04-06):

| cutoff (problems after) | count |
|---|---|
| 2025-01-31 | **131** (Feb 51, Mar 68, Apr 12) |
| 2025-02-15 | 93 (under 100) |
| 2025-03-01 | 67 |

The agent picked **2025-01-31** (the owner gave no date), the latest cutoff that keeps at least 100. These are the dataset's newest additions but they predate the model (released Aug 2026), so **they are not guaranteed unseen**: every G1/G2 report that uses LiveCodeBench carries that caveat. `configs/datasets.json` is set; the loader still stops if the loaded count is under 100.

## D21 Follow-up pass (29 Nov 2026, after the owner's task list)

- **Logic prompt changed (D16.6 asks for the exact text to be logged).** The Reasoning Gym verifier checks only the bare answer, so the logic prompt now is: `{question}` + blank line + `Put your final answer inside <answer></answer> tags.` (my wording, the card has none) and the checker extracts the tag. Math, code and card wording are unchanged.
- **GPU pins** (`requirements-gpu.txt`, sources recorded, UNTESTED on a GPU): vllm 0.34.0, transformers 5.22.2, flash-linear-attention 0.6.0, causal-conv1d 1.7.0. CPU tests pass on torch 2.14.0 + transformers 5.22.2.
- **TACO**: columns and the stdin shape verified on 6 real rows (reading them fetched 125.5 MB: the input_output column of one row group, about 44% of that 287 MB file, because Parquet cannot be read in smaller pieces); the call shape matches TACO's own harness; no real `fn_name` row seen.
- **Docker**: not installed here; the five sandbox behaviour tests exist but have never run.
- **Pre-flight findings** (`docs/PREFLIGHT.md`), fixed: identical samples from a shared vLLM seed, a batch size that would run out of memory, full-length logits in capture passes, special tokens in decoded answers. **Open, need the owner**: (B1) the 3,000 tokens/s cost assumption is probably 2 to 3 times too high; (B2) the batch-1 runtime is far too slow for S9 and S10 on the real model, so a batched steered generator (or vLLM steering, D13c) is needed first; (F4) a rented instance may not allow the code sandbox, so code checks might have to run elsewhere.
- **D6 (Full-tier llama.cpp route) is not decided.** gcc, g++ and cmake are installed on this machine, so a build is possible. Waiting for the owner before any work on it.

## D22 Baked, a weight-edited variant (owner, 2 Dec 2026)

- A third variant writes the steering effect into the weights so the file runs in stock engines. **For now a G1 baseline only; whether it ships as a product tier is decided after G1.** The Lite and Full tiers still leave the weights unchanged.
- B1 directional ablation and B2 Steer2Edit component edits (`export/baked.py`); both use the Full tier's direction file; no bias parameters, no architecture change. CPU only, no GPU spend. Details and deviations: `reports/baked_report.md`; G1 additions and cost: `G1_PLAN.md`.
- Base revision recorded in manifests: Qwen/Qwen3.8-27B at 37561816e66b5b9153b1b64c10968c18c1e6f4a0.

**Redistributing a modified Qwen3.8-27B (Apache License 2.0, section 4; my reading, not legal advice):** give recipients a copy of the licence; mark modified files with prominent notices that they were changed; keep the original copyright, patent, trademark and attribution notices; include the contents of a NOTICE file if the original has one (the repository has none); the licence grants no trademark rights (section 6). Every Baked output gets `LICENSE`, `NOTICE_OF_CHANGES.md` and a manifest. **Nothing is published** (D7 still deferred, R4).

## D23 Full stays in G1 (owner, 2 Dec 2026)

- G1 compares Full too, so S6-S8 are built BEFORE G1 (changes the plan's order). The G1 pass rule itself is unchanged (D16.4).
- Done on CPU: batched Full-tier generation (`ThinkTrimRuntime.generate_batch`), equal to the one-prompt runtime in greedy tests; `tt.stages.eval_runtime` uses it.
- The owner reports cloud GPUs under $1/h (card not named). `configs/costs.json` uses $1.00 as an assumption. **The $500 budget through G1 and the $80 session cap are unchanged**; estimates are in G1_PLAN.md.

## D24 Baked Lite (owner, 2 Dec 2026)

- A fast, low-data version of Baked beside Lite, Full and Baked: B1 only (reusing `export/baked.py` and `steer/gated.py`), about 50 direction / 20 selection / 50 test questions, `python -m tune.baked_lite`. **An indication only: it passes no gate.**
- Base model: a config setting (`configs/baked_lite.json`), first target Qwen/Qwen3.5-9B at revision c202236235762e1c871ad0ccb60c8ee5ba337b9a, unquantised, one 24 GB RTX 4090. D1 (Qwen3.8-27B) is unchanged for everything else.
- Thinking cap 16,384 (starting value); truncated answers count as wrong. Runtime steering and B2 are optional and off by default.
- Agent's design choices, open to the owner: maths only; model card's "thinking mode, general tasks" sampling including presence penalty 1.5; selection rule (at most 1 fewer correct and at most 1 more truncated or looping answer on the 20 selection questions, then fewest thinking tokens); the direction is computed from all direction traces, correct or not.
- First GPU step is `smoke`, which stops; `run` refuses without `--approved`. No money is authorised for it yet.

## D25 Target model for Baked Lite and Full Lite: Qwen/Qwen3-8B (owner, 3 Dec 2026) — replaces D24's Qwen3.5-9B

Revision b968826d9c46dd6066d109eabc6255188de91218, Apache 2.0, unquantised, one 24 GB RTX 4090. The owner's pasted Full Lite prompt still named Qwen3.5-9B; the owner's own sentence above it ("the model to test those is gonna be qwen3-8B") is taken as the decision. D1 is unchanged for everything else.

## D26 Full Lite (owner, 3 Dec 2026)

- The Full tier with less data and fewer settings: gated steering at paragraph breaks, ONE fixed strength (no difficulty probe), settled-answer probe with early stop (k_min 3). Weights unchanged. `python -m tune.full_lite`. **An indication only: it passes no gate.**
- Shared with Baked Lite and built once: questions, direction answers, labels, direction file, unedited results, token-cap answers (copied when N matches).
- Agent's design choices, open to the owner: stop if the held-out probe AUROC is below 0.6 or its 95% lower bound is <= 0.5; probe layer and C by cross-validation on 70% of questions, AUROC reported on the other 30%; starting strengths 0.05/0.1/0.2 of the typical hidden-state size (also now Baked Lite's optional runtime strengths) and tau 0.7/0.9; forced-stop answers greedy with 256 tokens (plan S8.2; the Qwen3 card advises against greedy for thinking mode, but these answers come after thinking is closed); batch size planned for 8,192 tokens with halving on out-of-memory; for Qwen3-8B every thinking prompt gets `<think>` and a newline appended, because its template does not open the block.
- First GPU step is `smoke`, which stops; `run` refuses without `--approved`. No money is authorised.

## D27 Lite methods on Qwen3-0.6B on the laptop CPU (owner, 3 Dec 2026) — this run only

- Baked Lite and Full Lite run on `Qwen/Qwen3-0.6B` (local copy), replacing D25's target for this run only. Baked Lite and its baselines run in llama.cpp (f16 GGUF); Full Lite and its baselines run in Hugging Face with hooks. No cross-engine comparison. A 0.6B model and a small sample: an indication only. No GPU, no spending, no push without approval.
- First step is a smoke test (`scripts/lite_cpu.py smoke`); the run waits for the owner's approval of question counts, samples and thinking cap.
- The 47 saved demo traces are NOT reused: their 12 questions overlap the Lite direction set in 1 question, and the token limit and prompt differ.

## D28 Licence of our code: MIT (owner, 5 Dec 2026)

- Settles the licence part of D7. Copyright line: `bermuda-xrs` (the agent's choice of name, owner may change). It covers the project's own code only, not Qwen files in `configs/upstream*/` or any model. Publishing, release signing (rest of D7) and pushing still need the owner's approval.

## D29 Desktop app runs all editions (owner, 5 Dec 2026)

- The app prepares and runs Lite, Baked Lite, Baked, Full Lite and Full, with Safe / Balanced / Fast presets, a report card and Endless, on this computer or on a cloud GPU the user rents and connects. Local is the default.
- Build-only pass (owner): nothing in it was run or tested.
- Deferred by the owner: coding questions in preparation (needs a safe sandbox); an installer and ready-made model packs.
- The notes in the app about the method's state were removed (owner: they inform users themselves).
- Agent's design choices, open to the owner: one command (`tune/prepare.py`) built on the Baked Lite pipeline for all editions instead of extending `tt/stages.py`; grids instead of Optuna searches; quick and standard sizes; GGUF files in q8_0; 4-bit only for the non-Baked editions; ssh with the user's key only.

## D30 Coding questions, packs and installer (owner, 5 Dec 2026)

- Built the three items deferred in D29. Installer tool: NSIS 3.13 portable zip (owner asked for it after checking it is free; zlib/libpng, bzip2, CPL-1.0 for the LZMA module, which is not used). Downloaded from SourceForge, 2,363,925 bytes, MD5 530e3623c077cba879ed2ae6e13be362 matching SourceForge, SHA-256 ba63dffc...b3d8, unpacked into `.tools/nsis/` (git-ignored).
- Coding questions only run in a sandbox (Docker or Linux unshare), else preparation stops (R5).
- No ready-made pack exists yet (it needs a preparation run). Publishing the installer or packs still needs the owner's approval (D7).

## Status

- 29 Nov 2026: S0 done. Code-first work: see reports/code_first_report.md; the owner's answers to its questions are D16. S1 on the instance not started. Pushed to the public repo bermuda-xrs/thinktrim.
