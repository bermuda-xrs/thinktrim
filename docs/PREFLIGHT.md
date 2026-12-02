# Pre-flight checklist for the first real-model run

Written 29 Nov 2026 by reading the code against the real model's known facts (`configs/model.json`, `configs/upstream/`, the meta-device architecture check, the pinned package metadata). **Nothing here has run on a GPU.** Each item is a place a real run could plausibly break, with a one-line check. Items marked FIXED were bugs found while writing this list; the fix is tested on CPU only.

Model facts used: 64 layers (48 Gated DeltaNet + 16 full attention), hidden 5120, 4 KV heads x 256 dims, vocab 248,320, ~26.9 B text parameters (about 54 GB in bf16, about 55 GB with the vision tower).

## A. Memory

| # | Risk | One-line check |
|---|---|---|
| A1 | Weights ~55 GB leave about 25 GB on an 80 GB card. | After loading, `nvidia-smi` shows about 55 GB used. |
| A2 | HF KV cache is 64 KiB per token (16 x 2 x 4 x 256 x 2 bytes). One sequence of 65,536 + 2,048 tokens is 4.4 GB, so a batch of 8 (the old default) needs 35 GB and runs out of memory. | FIXED: `tt.backends.hf_batch_size` picks 3 for that length and 7 for the 32k search length with 25 GB free. Check: the first search run logs its batch size and peak memory stays under 78 GB. |
| A3 | Capture passes (`hidden_at`) computed logits for every position: T x 248,320 values, 32 GB at T = 65k. | FIXED: `logits_to_keep=1` in `steer/capture.py` and the runtime prefill. Check: S4.1 on the longest trace pair keeps peak memory under 70 GB. |
| A4 | DeltaNet state is a fixed ~0.15 GB per sequence (float32) on top of the KV cache. | Included as a 0.4 GB margin in `hf_batch_size`; check peak memory vs the prediction. |
| A5 | vLLM at 0.90 utilisation leaves only about 10 to 12 GB for KV (about 160 to 190k tokens), i.e. few concurrent long sequences. | The vLLM start-up log line "GPU KV cache size" and "Maximum concurrency for 75,776 tokens" are recorded in RUNLOG.md. |

## B. Speed and cost (the estimates are guesses)

| # | Risk | One-line check |
|---|---|---|
| B1 | `configs/costs.json` assumes 3,000 tokens/s. Decode is memory-bound: 54 GB / 3.35 TB/s = 16 ms per step on an H100 (about 62 steps/s per sequence), and the small KV pool (A5) limits concurrency to roughly 16 to 20 sequences, i.e. 1,000 to 1,500 tokens/s, 2 to 3 times lower than assumed. An A100 (2.0 TB/s) is slower still. S2 and S3 costs could be 2 to 3 times higher. | S1 smoke test measures tokens/s at batch 1, 8 and 16; write the result into `configs/costs.json` BEFORE trusting any estimate, and send the owner the revised numbers. |
| B2 | **The batch-1 runtime (`ThinkTrimRuntime`, used by `tt.stages.eval_runtime` and `s10_run`) decodes at roughly 15 to 25 tokens/s.** The G2 evaluation (about 3,500 generations x ~3k tokens = 10 M tokens) would take over 100 hours, and a 75-trial S10 search is not feasible at all. | PARTLY FIXED: `ThinkTrimRuntime.generate_batch` (CPU-tested, equals the one-prompt runtime) is used for evaluation and S10. Its real speed is unmeasured and still bounded by HF `generate` and KV memory. Measure batched tokens/s in S1. |
| B3 | HF steered `generate` speed (D13a) is unmeasured. | The S4.4 sweep prints tokens/s; send the owner the revised S4 search estimate before the search. |

## C. Versions

| # | Risk | One-line check |
|---|---|---|
| C1 | vLLM 0.34.0 pins torch 2.14.0 and transformers >= 5.16.1, < 5.23.0; this project pins transformers 5.22.2 (`requirements-gpu.txt`, sources inside). Untested on a GPU. | `pip install -r requirements-gpu.txt && pip check`. |
| C2 | Without flash-linear-attention the DeltaNet layers use a very slow reference path. | Model load logs contain no "falling back to its reference PyTorch implementation". |
| C3 | transformers 5.40 removes `past_key_values=` (the decode loop uses it). | `transformers==5.22.2` stays pinned; if upgraded, run `tests/test_modules.py` first. |
| C4 | `causal-conv1d` builds from source and needs nvcc matching torch. | `pip install --no-build-isolation causal-conv1d==1.7.0` succeeds, or skip it (optional). |

## D. vLLM engine and sampling

| # | Risk | One-line check |
|---|---|---|
| D1 | FIXED: one shared per-request seed made the 4 (AIME: 16) samples of a question identical, which would have silently ruined every accuracy and CI number. Seeds are now seed + index (`tt.backends.sampling_kwargs`). | S2 smoke test: the 4 samples of one question are not all identical. |
| D2 | Prefix caching for hybrid (DeltaNet) models may be unsupported or off in the pinned version. | `VLLMBackend` leaves it to vLLM (`prefix_caching=None`); the start-up log states what was chosen. |
| D3 | The vision tower is profiled and uses memory unless disabled. | FIXED: `limit_mm_per_prompt` is set to zero for images and video. Check the start-up memory log. |
| D4 | Prompt + 65,536 thinking + answer must fit `max_model_len`; code prompts can be thousands of tokens. | FIXED: `max_model_len` is the thinking cap + 10,240 (75,776). Check: no "prompt too long" rejection in the smoke test. |
| D5 | Stop tokens: the model uses `<|im_end|>` (248046) and `<|endoftext|>` (248044). | Smoke test: finish_reason is "stop" for a short question and the last token id is 248046. |
| D6 | vLLM may fill unset sampling fields from `generation_config.json`. | All of temperature, top-p, top-k and min-p are passed explicitly; check the log echoes them. |

## E. Hugging Face path (steering, capture, runtime)

| # | Risk | One-line check |
|---|---|---|
| E1 | Loading class: `AutoModelForCausalLM` would not match the checkpoint's weight names. | `tt.modelutil.load_real` uses `Qwen3_5ForConditionalGeneration` (all 1,184 names match on the meta device); the load log shows no missing or unexpected keys. |
| E2 | The wrapper passes `inputs_embeds` to its language model, so a hook on the language model sees no ids. | FIXED: the hook is on the outer module (`input_module`); covered by tests on both wrappers. Check: `scripts/s1_gpu_check.py` (zero hook leaves greedy output identical). |
| E3 | The wrapper caches `rope_deltas` from the last `generate()`. | FIXED: `reset_state` before every manual decode loop (test fails without it). |
| E4 | Hooks add in bf16: a small step can vanish when it is below bf16 resolution of the residual. | The first S4.4 run prints the largest change in next-token log-probability at the chosen gamma; it must be clearly above zero. |
| E5 | Left-padded batches with the DeltaNet layers. | Equal to unpadded runs on the tiny model (tests, both wrappers). On the real model: 3 prompts of different length, greedy, batch vs solo, identical tokens. |
| E6 | Multi-GPU (`device_map="auto"`) is untested with the hooks. | Use one GPU. |
| E7 | Answers decoded with special tokens would put the text `<|im_end|>` into exact-match checkers. | FIXED: `eval.prompts.decode_answer` (skip special tokens), used everywhere. |
| E8 | Inputs were built on the CPU while the model is on the GPU (runtime, HF backend, capture, the hook's prompt scan). | FIXED by inspection; no GPU here, so untested. Check: the S1 smoke test runs one steered and one captured prompt. |

## F. Data and checkers

| # | Risk | One-line check |
|---|---|---|
| F1 | Reasoning Gym verifies only the bare answer, not a whole reply. | FIXED: the logic prompt asks for `<answer></answer>` tags (my wording, DECISIONS D21) and `check_logic` extracts them. |
| F2 | LiveCodeBench loads only through raw jsonl files; private tests are base64 + zlib + a pickled string (read with a restricted unpickler). | The loader prints 131 problems after 2025-01-31 (stops below 100). Run one problem's public tests through the checker. |
| F3 | TACO: no real `fn_name` row has been seen. | In S3.1 count rows with `fn_name` in the first file and run a reference solution from `solutions` through `check_code` for 5 of them. |
| F4 | **The code sandbox may not exist on a rented instance.** vast.ai containers usually forbid user namespaces and Docker, so `unshare -rnpf --kill-child true` can fail and `sandbox_ok()` is then False: the checker refuses to run model code (R5). | On the instance run `python -c "from eval import checkers; print(checkers.sandbox_ok())"`. If False, run code checks later on a machine with Docker (`tests/test_docker_sandbox.py` has never been run) rather than weakening R5. |

## G. Limits and bookkeeping

| # | Risk | One-line check |
|---|---|---|
| G1 | The first real call must stay inside the owner's budget. | `python -m tt.pipeline --dry-run` before each stage; `scripts/session.sh --stage SX`, and `--end` logs the session to BUDGET.md. |
| G2 | The 2% truncation alert stops the run (exit code 3). | Treat exit 3 as "tell the owner", not as an error to retry. |
| G3 | The instance disk is lost on destroy. | `scripts/sync_back.sh` after every work block. |
| G4 | Disk: model 55 GB, traces a few GB, 500 GB available. | `df -h` after S3. |
