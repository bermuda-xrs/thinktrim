# STATUS (2 Dec 2026)

**Nothing has run on Qwen3.8-27B.** "Tested on CPU" means tiny random-weight models or synthetic data: the code works, not the method.

| component | tested on CPU | checked from docs / public files | needs GPU |
|---|---|---|---|
| Steering hook, capture, directions | yes, both layer types and both wrappers | real architecture built on the meta device | effect on the real model |
| llama.cpp control vector (Lite) | yes, against llama.cpp b12843 | llama.cpp source | real-model parity, quantised parity |
| Baselines, checkers, statistics, gates | yes (fake backend) | dataset schemas, model card sampling | all results |
| Probes, early exit, runtime (one-prompt and batched), server | yes | - | all results; batched speed unmeasured; GPU device placement untested |
| **Baked B1** (weight ablation) | yes: equals runtime ablation, alpha 0 identity, only intended tensors, diff round trip, reload and generate | matrix names on the real checkpoint index | any effect; edit of the real shards |
| **Baked B2** (Steer2Edit) | formulae on small matrices; end to end on both layer types | paper v1/v4 (in part) and the authors' efficiency code | any effect; the DeltaNet adaptation |
| Baked diff file, manifest, licence notice | yes | Apache 2.0 text in the model repo | - |
| Baked GGUF + Q4_K_M | yes, tiny model, llama.cpp loads and generates (f32 source, no MTP head) | - | real 55 GB conversion, MTP head, quantised quality |
| **Baked Lite** (Qwen3-8B) | end to end on tiny models (both hybrid wrappers and plain Qwen3), resume, alpha 0 identity, test questions unread during selection, smoke with CUDA faked | 8B config, tokenizer, card, licence; 120 questions fixed by seed | smoke test, then everything |
| **Full Lite** (Qwen3-8B) | end to end on the same tiny models; batched equals one-prompt runtime; strength 0 without stop equals plain generation; resume; probe stop rules; test questions unread before selection; smoke with CUDA faked | as above | smoke test (includes the batched/one-prompt match on the real model), then everything |
| Baked search script, G1 run for B1/B2 | not written | - | yes |
| vLLM backend, GPU package pins | no | PyPI metadata, release notes | install and run |
| Code sandbox (Linux, Docker) | command construction only | - | instance or a Docker machine |
| Desktop app editions: `tune/prepare.py`, `tune/endless_update.py`, app pages, engine setup scripts, cloud connection (D29) | no: written and byte-compiled only; the earlier test suite was not re-run | - | everything |
| Small-model demo (Qwen3-0.6B) | stopped by the owner: 47 of 168 training traces | - | no GPU; resume on request |
