# Baked (weight-edited model): build report, 2 Dec 2026

**Summary:** B1 and B2 are built and pass 14 CPU tests on tiny random models. Nothing was run on Qwen3.8-27B, nothing was spent, nothing published. Whether Baked shortens reasoning is unknown.

## Built
- `export/baked.py`: B1 and B2, component means for B2, diff file (new and old values of changed tensors only), apply / revert, manifest with base revision, settings, direction checksum and SHA-256 of every file, LICENSE copy and notice of changes, `--dry-run`.
- `export/baked_to_gguf.py`: llama.cpp conversion and Q4_K_M (prints commands unless `--run`).
- `eval/gates.py`: `comparison_table`, `timed_generate`. `G1_PLAN.md`, `STATUS.md`.
- No bias is added; `config.json` is copied byte for byte.

## Tests (tiny models from the Qwen3.8 config: Gated DeltaNet and full-attention layers, text and multimodal wrappers)

| # | test | result |
|---|---|---|
| 1 | B1 edited weights = unedited model with a hook ablating r on the same writes (alpha 1 and 0.4; all hidden states and logits, atol 1e-4, float32) | pass |
| 2 | alpha = 0 leaves every tensor bit-identical | pass |
| 3 | edited layers' writes have ~zero component along r (relative < 1e-5) | pass |
| 4 | only the intended tensors change; config unchanged | pass |
| 5 | base + diff = edited, edited - diff = base, wrong base refused | pass |
| 6 | edited model saves, reloads, generates in transformers | pass |
| 7 | GGUF conversion and Q4_K_M; llama.cpp b12843 loads and generates | pass for both wrappers (f32, `--no-mtp`) |
| - | B2 elastic net, head edit and neuron edit against hand calculation; end to end | pass |

**Reading of "the chosen layers' outputs":** it is the edited layers' **writes** (attention/DeltaNet output and MLP output) that lose the component. The residual stream still carries whatever the embedding and unedited layers put along r.

## Steer2Edit: what was implemented and where it differs
Sources: arXiv 2602.09870 (v1; v4 only partly verbatim) and `Trustworthy-ML-Lab/Steer2Edit`, `efficient_reasoning/{edit,extract_directions}.py`. The repository has no licence, so nothing was copied.

Same as the code: cosine score g = cos(v, W_i mu_i); elastic-net lambda with separate rho for attention and MLP and a shared alpha; head edit lambda v k^T with k = unit(W_i^T v); neuron edit lambda sign(w_j . v) v; rho <= 0 disables.

| difference | paper / code | here | why |
|---|---|---|---|
| steering vector | one per block output (attention and MLP separately), mean over all response tokens, shortest minus longest 5% of traces | the Full tier's residual direction at boundary tokens (execution minus reflection/transition), same for both blocks of a layer | owner's instruction |
| mu | 0.5 (mean of positive + mean of negative) projection inputs over response tokens | same rule at the direction's own positions (boundary tokens), domains weighted equally | follows from the first row; my choice |
| Gated DeltaNet | not covered | a "head" is one value head's columns of `linear_attn.out_proj` (48 x 128 on the real model); its input is the gated, normalised value output | my adaptation |
| layers | all | a configurable range | owner's search space |

Because v is a residual-stream difference rather than a block-output difference, the paper's reported gains should not be expected to carry over without testing.

## B1 notes
- r = -s_hat; r r^T does not depend on the sign, so B1 removes the whole execution-vs-rechecking axis from the writes, in both directions. It cannot "add execution"; that would need a bias.
- The optional embedding edit has no direction of its own and uses the lowest edited layer's (off by default).
- The equivalence test is float32. In bf16 the edited weights are rounded, so equivalence is approximate.

## Size and cost
- 23 layers (26-48) would change about 5 GB of tensors; the diff keeps new and old, about 10 GB. A full edited copy is about 55 GB.
- G1 GPU hours added: **18 to 31 h, $46 to $77** (G1_PLAN.md).

## Licence (Qwen3.8-27B is Apache 2.0)
See DECISIONS D22. Nothing published.

## Open questions for the owner
1. **G1 scope and budget.** You listed Full in the G1 comparison. That moves S6-S8 before G1 and, with the current batch-1 runtime, takes the estimate to about $1,000 against $500. Which option in G1_PLAN.md?
2. **B2 direction.** Using the Full direction file for both blocks is as instructed but departs from Steer2Edit. Keep it, or also allow a faithful B2 with per-block directions as a second variant?
3. **B2 on DeltaNet and the choice of mu positions** (table above): approve?
4. **Selection rule** for B1/B2 settings before G1: fewest tokens within 1 point of full thinking on dev (as written in G1_PLAN.md)?
