# Code-first report: S1–S4 code (and later stages that need no results)

29 Nov 2026. **Summary:** code for S1–S4 is written and its 113 CPU tests pass on a tiny random-weight Qwen3.5-architecture model. Nothing has run on Qwen3.8-27B, nothing was rented or spent, and no number in the repo is a measurement.

## What exists (by plan step)

| Plan step | Code | Tested on CPU | Not run / not written |
|---|---|---|---|
| S1.1–S1.2, S1.6, S1.8 | repo layout, `tt/common.py` (seed, RUNLOG, BUDGET), `scripts/session.sh`, `sync_back.sh`, `requirements-*` | dry-run, helpers | GPU pins (`requirements-gpu.txt` is a TODO) |
| S1.4, S1.5, S1.7 | `scripts/s1_inspect.py` → `configs/model.json`, `boundary_tokens.json` (from the model's public files) | real tokenizer: markers, 37 boundary tokens, layer types | confirmation by running the model |
| S1.3 | `scripts/s1_gpu_check.py` (`--dry-run`) | dry-run only | the run itself, llama.cpp check |
| S2.1–S2.7 | `prep/datasets.py`, `eval/checkers.py` (math, MC, code sandbox, logic), `eval/stats.py`, `eval/prompts.py`, `eval/run_baselines.py` | checkers (20 hand-labelled cases each), stats, prompts with the real tokenizer, S2 flow with a fake backend, token-cap-by-truncation | dataset downloads (field names unverified), vLLM run |
| S3.1–S3.9 | `prep/splits.py`, `prep/segment.py`, `prep/s3_build.py` | split sizes, overlap filter, labels, S3 flow with fake traces | TACO loader, real sampling, the 200-label hand check (CSV helper exists; a human fills it) |
| S4.1–S4.9 | `steer/hooks.py`, `capture.py`, `directions.py`, `s4_lite.py`, `tune/search.py`, `tune/evaluate.py`, `export/cvec_gguf.py` | γ=0 identity on both layer types, gated-only-at-boundary, per-row γ, capture = HF hidden states, search/presets, GGUF round-trip, parity rule | everything needing the real model: sweep, search, parity runs, Lite eval |
| Later, no results needed | `probes/`, `runtime/run.py` + `pack.py`, `endless/` | probes, early-exit rule, runtime equals HF generate at γ=0, checksum refusal, scheduler (two simulated weeks: never outside a window), guardrail, log store | OpenAI-compatible server, llama.cpp patch (D6), Endless shadow comparison/update pipeline |

Every GPU script supports `--dry-run` (plan, estimated time, cost; unmeasured inputs are listed).

## Facts read from the public model files (not from running it)

- Qwen3.8-27B is real: `Qwen3_5ForConditionalGeneration`, 64 layers, hidden size 5120, vocab 248,320, three Gated DeltaNet layers then one full-attention layer, repeated (full attention at layers 4, 8, …, 64). Matches the plan.
- Markers `<think>` = 248068, `</think>` = 248069. Thinking prompt ends `<think>\n`; thinking off ends `<think>\n\n</think>\n\n`.
- `reasoning_effort`: `xhigh` (default), `medium`, `low`. In the template, xhigh and low add one system sentence and **medium adds nothing**. So default (full) thinking is xhigh, and medium's prompt is the same as having no system text.
- Sampling for thinking mode: temperature 1.0, top-p 0.95, top-k 20, min-p 0, presence penalty 0 (matches D9). Native context 262,144.
- Only 37 vocabulary tokens contain `\n\n` (plain `\n\n` among them); there are no `.\n\n`-style merged tokens, unlike the plan's example.
- llama.cpp (source reading, `reports/S4_6_llamacpp_findings.md`): the hybrid graph does call the control-vector hook; it adds to **all** tokens; our 1-based layer *l* maps to tensor `direction.{l-1}`, so layer 1 is not exportable. The Lite hook therefore steers the prompt too (D12).

## Questions for the owner (R1): answered 29 Nov 2026

All six are answered and recorded as D16 in DECISIONS.md (thinking cap 65,536 / search 32,768; LiveCodeBench after 2026-08-05; G2 equal weight with a 3-point flag; G1 token and accuracy rules; early-exit harm over correct answers; card wording for prompts where it exists) and implemented in `eval/stats.py`, `probes/early_exit.py`, `configs/` and `prep/datasets.py`. The commit also pushes to the public repo.

## TODO placeholders (all in `configs/`, all flagged, none measured)

Rental rate and throughput numbers (`costs.json`), benchmark sizes and mean token counts (`workload.json`), LCB date and logic task list (`datasets.json`), all search ranges (`search_space.json`), thought-rule extensions (`thought_rules.json`), `model_hint` and GGUF layer semantics to confirm on a real llama.cpp build, text-only loading of the multimodal checkpoint, dataset field names, and GPU package pins.

## Local test environment notes

Python 3.14 venv `C:\thinktrim\.venv` (git-ignored; `requirements-cpu.lock`). Local-only shims: `pycosat` (needs a C compiler on Windows) is stubbed in `conftest.py`; Math-Verify's timeout is disabled on Windows (it needs fork/signals; Linux keeps the default). The code sandbox (R5) refuses to run model code unless a network-isolated sandbox exists; tests set `TT_ALLOW_UNSANDBOXED=1`. **The instance must pass `eval.checkers.sandbox_ok()` for real.**

Nothing is pushed anywhere (the public GitHub repo is still empty).
