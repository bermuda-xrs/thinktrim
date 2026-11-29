# ThinkTrim user guide (draft)

> **Not released and not tested on a real model.** Everything below describes what the code is built to do. No model pack exists yet, so there are no measured results, and the installation steps have not been tried on a clean machine (S11.5 is not done).

## What it does

Reasoning models write a long hidden "thinking" section before answering. ThinkTrim nudges the model's internal state at paragraph breaks so it rechecks less, nudges less on questions it judges hard, and stops thinking once the answer looks settled. The model's weights are not changed.

## Two tiers

| | Lite | Full |
|---|---|---|
| What | one fixed direction added in some layers | direction at paragraph breaks only, strength set per question, early stop |
| Runs on | llama.cpp (`--control-vector-scaled`) | the Python server in this repo (`python -m tt.cli serve`); a llama.cpp route is not written |
| Needs | a control-vector `.gguf` | a model pack (vectors, probes, presets) |

## Install (from a source checkout)

```
pip install -e .            # add .[gpu] on the GPU machine, .[data] for dataset downloads
thinktrim tune Qwen/Qwen3.8-27B --dry-run     # prints the plan and cost estimate
```

The `configs/` folder is read from the checkout (set `THINKTRIM_HOME` to point elsewhere). Tried only in a fresh virtual environment on CPU.

## Quick start (when a pack exists)

```
python -m tt.cli serve --model Qwen/Qwen3.8-27B --pack packs/qwen3.8-27b --preset balanced --port 8000
```

Then use any OpenAI-style client against `http://127.0.0.1:8000/v1/chat/completions`. Thinking comes back as `reasoning_content`, the answer as `content`. Everything stays on your machine.

Lite file for llama.cpp: `python -m tt.cli export --lite` writes a control-vector GGUF. Load it with `--control-vector-scaled FILE:SCALE --control-vector-layer-range A B` (use a relative file name on Windows) (the exporter prints the right layer numbers; llama.cpp counts layers from 0 and cannot steer layer 1).

## Presets (picked on a held-out dev set, then tested on benchmarks)

| Preset | Allowed accuracy loss vs full thinking on the dev set |
|---|---|
| Safe | up to 0.5 point |
| Balanced | up to 1 point |
| Fast | up to 3 points |

## Limitations

- One model pack per model and per quantization; tuning is a one-time run per model (`python -m tt.cli tune <model>`; stops at two owner approval gates).
- Accuracy claims need the non-inferiority tests in `eval/stats.py` on the real model. None have been run.
- The Full tier needs the Python server (single request at a time). Speed on a real GPU is unmeasured.
- Steering can change behaviour outside reasoning; the side-effect checks (instruction following, chat prompts) are not done.
- Endless (continuous improvement) is off by default and only the scheduling and update-safety logic exist.
