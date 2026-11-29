# S0 questions to the owner

Sent 29 Nov 2026 (rule R1, step S0.2). Answers: see DECISIONS.md (entry in the last column).

## Blocking (needed before S1)

| # | Question | Answer in |
|---|---|---|
| 1 | **GPU access.** I only run commands on the Windows laptop. How do I reach a cloud GPU? Either the owner rents an 80 GB instance and gives SSH access, or I write scripts and the owner runs them. I cannot create accounts (R4). | D2 |
| 2 | **Provider and spending cap.** Which provider; total and per-session limit? The plan has no cost estimate. Rough guess: 150–400 H100-hours, about $400–$1,500. A proper estimate is due in S0.5. | D2, Spending rules |
| 3 | **Repo location.** The working folder is under OneDrive and not a git repo; OneDrive would sync large data. Suggest a folder outside OneDrive such as `C:\thinktrim`. | Repo and storage |
| 4 | **Open decisions D3–D8.** D3: MATH train split for maths, a pre-cutoff set with tests for code (APPS or TACO), a generator with built-in checkers for logic (Reasoning Gym). D4: needs Qwen3.8's training cutoff for the LiveCodeBench window; GPQA-Diamond is gated. D6/D7/D8: suggest deferring to S11/S12 (deviation from S0, needs OK). | D3, D4, D6–D8 |

## Odd or inconsistent in the plan

| # | Issue | Answer in |
|---|---|---|
| 5 | **Sampling temperature.** Component A says about 0.7; S3.4 says use the S2.3 settings (temperature 1.0). Which one? | D9 |
| 6 | **32,768-token cap.** Long AIME traces get truncated and counted wrong, skewing the full-thinking baseline and training traces. The model card may recommend more. Raise it? | D10 |
| 7 | **Statistical power.** 60 AIME problems cannot verify a "≤ 1 point loss" (one problem ≈ 1.7 points; CI several points wide). The Endless guardrail (~300 fixed questions, ≤ 0.5 point) and the "Safe ≤ 0.5 point" preset on the dev set have the same problem. A decision rule is needed (non-inferiority margin with a CI bound). | D11 |
| 8 | **Lite parity (S4.7).** llama.cpp control vectors probably also steer prompt tokens, but the S4.3 hook steers generated tokens only, so exact parity may be impossible as written. Suggest matching the Python Lite hook to llama.cpp once S4.6 confirms its behaviour. | D12 |
| 9 | **Search throughput.** Optuna searches (50–100 trials of long generations) are too slow with Hugging Face `generate`; the plan assumes vLLM only for unsteered sampling. Steering inside vLLM is extra work and untested on this hybrid model. Is it in scope? | D13 |
| 10 | **Logic checker.** S2.2 defines checkers for maths, code and multiple choice, but not for the 500 logic puzzles. | D14 |
| 11 | **Unverified facts.** Qwen3.8-27B and the 2026 papers (HEST, VERS, NeurIPS) are past the agent's knowledge. The model card will be checked in S1.3 (hybrid layers, `reasoning_effort`) and mismatches flagged. | D1 |
