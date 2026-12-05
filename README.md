# ThinkTrim (working name)

Build plan: `ThinkTrim_build_plan_v0.4`. Owner answers: [DECISIONS.md](DECISIONS.md). Current state: [reports/code_first_report.md](reports/code_first_report.md).

**Status: code written and tested on CPU with a tiny random-weight model. Nothing has run on Qwen3.8-27B. No result in this repo is a measurement.**

| Folder | Content (plan stage) |
|---|---|
| `tt/` | shared helpers, dry-run planner, tiny-model builder, generation backends |
| `eval/` | checkers, statistics (paired bootstrap, G1/G2 rules), prompts, baselines script (S2) |
| `prep/` | dataset loaders, splits and overlap filter, thought labels, S3 script |
| `steer/` | steering hook, activation capture, directions, S4 Lite script (S4, S6) |
| `probes/`, `tune/` | difficulty/settled probes, early exit, Optuna search and presets (S7, S8, S10) |
| `export/`, `runtime/` | llama.cpp control-vector GGUF, model pack, runtime algorithm, server (S4.6, S11) |
| `endless/` | scheduler, update guardrail, log store (S13) |
| `tt/stages.py`, `tt/rehearsal.py` | S4-S10 stage runners; the CPU rehearsal of the whole chain |
| `docs/` | user guide draft (S11.6) |
| `scripts/` | S1 inspect/smoke test, instance session and sync scripts |
| `configs/` | settings; entries with `status` starting `TODO` are unmeasured placeholders |

Run the CPU tests (about 2 minutes): `.venv\Scripts\python -m pytest tests -q`

Whole-pipeline cost table: `python -m tt.pipeline --dry-run`. Plan one GPU run without spending: `python -m eval.run_baselines --dry-run`, `python -m prep.s3_build sample --dry-run`, `python -m steer.s4_lite search --dry-run`, `python scripts/s1_gpu_check.py --dry-run`.

## Licence

The project's own code is MIT licensed (see [LICENSE](LICENSE)). Files copied from Qwen's model repositories in `configs/upstream*/` stay under their own Apache 2.0 licence, and models are not covered by this licence.
