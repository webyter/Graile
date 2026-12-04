# Graile development progress

Status of the plan agreed for this project, phase by phase. The rule for this
file: a phase is only marked done when a test or a recorded run proves it.

## Milestone 1 — vertical slice (this build)

| Phase | Scope | State | Evidence |
|---|---|---|---|
| 0 | Project scaffold, config system, hardware detection/benchmark | done | `tests/test_config.py`, `graile hardware detect/benchmark` |
| 1 | Byte-level BPE tokenizer, versioned, lossless | done | `tests/test_tokenizer.py` |
| 2 | Transformer + KV cache + generation | done | `tests/test_model.py`, `test_attention.py`, `test_kv_cache.py`, `test_inference.py` |
| 3 | Dataset pipeline, memmap shards, pretraining, checkpoint/resume | done | `tests/test_datasets.py`, `test_training.py`, `test_checkpoint.py` |
| 4 | Real training run that reduces validation loss | done | `tests/test_integration.py::test_dataset_to_model_to_text` |
| 5 | Evaluation reports and INT8 comparison | done (CPU) | `graile evaluate`, `graile benchmark --quantize` |
| 6 | Instruction training with masked loss | done | `test_instruction_training_runs` |
| 7 | Continual training, replay, promotion gate | done | `test_continual_replay_mixes_sources`, `training/continual.py` |
| 8 | SQLite storage, FastAPI, React dashboard | **not started** | `graile serve` exits with an explanation |
| 9 | Security review, packaging, deployment | partial | safe checkpoint loading, local-only, no service yet |
| 10 | Growth and multimodal interfaces | designed only | `docs/ARCHITECTURE.md` §4 |

## Measured results

No throughput, loss or benchmark number is written here unless it was produced
by a run in this repository. Every entry names the source, and the machine is
described as it reported itself.

Hardware, from the CI runner (`graile hardware detect`, GitHub Actions run
`47329404036`): AMD EPYC 7763, 2 logical cores, AVX2/FMA/F16C, no AVX-512, no
bf16, 7.7 GB RAM, CPU only, Python 3.11.18 with torch 2.4.1+cpu.

| Measurement | Value | Source |
|---|---|---|
| fp32 matmul | 23.15 GFLOPS | `graile hardware benchmark --quick` |
| Attention (8 heads, 128 seq, fp32) | 0.69 ms/step | same |
| Training throughput, 1.8M-param model, batch 4 x 128 | 3,226 tokens/s | same |
| Inference throughput, same model | 446 tokens/s | same |
| Recommendation for `mini` on this runner | batch 4, seq 512, accum 32, fp32, ~8.6 h per 100M tokens | `recommend_training()` |

Integration training run (2 layers, d_model 64, vocab 512, ctx 64, seq 32,
micro-batch 4, lr 5e-3, warmup 3), same CI run:

| Step | Train loss | Validation loss | Throughput |
|---|---|---|---|
| 1 | 6.2568 | — | 13,352 tok/s |
| 10 | 4.9402 | 4.9916 | 20,505 tok/s |
| 20 | 4.4723 | 4.9239 | 21,787 tok/s |
| 30 | 4.5678 | 4.8772 | 21,776 tok/s |
| 40 (resumed from the step-30 checkpoint) | 4.4160 | 4.8528 | 19,516 tok/s |

The resume row is the important one: training continued from step 30 with the
restored optimiser, scheduler, RNG and sampler state, and validation loss kept
falling. Baseline for reference: an untrained model of this vocabulary has
cross-entropy ln(512) = 6.24, so the loss moved from chance to roughly 128
perplexity on a 22-document corpus. That is a pipeline proof, not a claim about
model quality - the corpus is tiny and the point is that it learns at all.

These numbers describe a 2-vCPU CI runner and a toy model. They are not
extrapolations to the 10M `mini` preset or to your machine; run
`graile hardware benchmark` locally for that.

## What is verified, and what is not

Verified by automated tests (run in CI on Linux, CPU-only):

* 72 tests pass and `ruff check` is clean on every push (workflow `CI`);
* tokenizer round-trips including unicode, code, whitespace and special tokens;
* causal masking (changing the future does not change the past logits);
* SDPA and the explicit attention path agree;
* incremental KV-cached decoding reproduces the full forward pass;
* parameter accounting matches the analytic count for every preset;
* gradients reach every parameter;
* a real training run reduces loss, with validation loss recorded;
* checkpoints are atomic, integrity-checked, rotated, and resumable;
* dataset splits do not overlap;
* the CLI runs and fails loudly.

Not verified anywhere yet, and therefore not claimed:

* CUDA, ROCm and Apple MPS training paths (no such hardware in CI);
* `torch.compile` on the inference model;
* dynamic INT8 quantisation beyond what CPU CI exercises;
* PM2 supervision via `start.sh` / `stop.sh`;
* multi-GPU or multi-node training (not implemented);
* Windows.

## Known limitations

* The model is small. `mini` at ~10.2M parameters will learn grammar and local
  structure on a modest corpus; it will not be broadly knowledgeable. Larger
  presets are configuration targets that need hardware this project has not
  measured.
* Instruction and preference training are implemented but untested at scale; the
  SFT tests use eight examples.
* Preference optimisation (stage F) and verifiable RL (stage G) are **not**
  implemented. There is no preference loss, no reward model and no execution
  harness in this build. The plan lists them as later stages; this file will say
  so until they exist.
* No tokenizer expansion across checkpoints: a tokenizer change requires a new
  tokenizer and, realistically, retraining. The guard rails exist (fingerprints);
  the migration tool does not.
* No batched inference; generation is batch size 1.

## Content policy

There is no censorship layer. `graile dataset prepare` defaults to
`--policy open`: no topic, profanity, quality or language filtering; only empty
documents and duplicates are removed. Credential- and PII-shaped strings are
detected and counted in the manifest but kept, unless `--drop-secrets` or a
stricter policy is passed. The chat template ships a neutral system message with
no behavioural constraints, and no refusal examples are inserted anywhere.

The consequence is stated plainly rather than hidden: the model reflects its
corpus, including anything undesirable in it. That is why secret detection
exists as an opt-in tool and why the manifest reports what it found.

## Next round

1. SQLite storage (runs, metrics, conversations, memories, dataset metadata)
   with migrations and backups.
2. FastAPI service: generation streaming over SSE, training control, dataset
   and checkpoint management, system resources — bound to `127.0.0.1` by
   default, single-user password auth with Argon2id and CSRF protection.
3. React + TypeScript dashboard over that API, with real metrics only.
4. Evaluation suite expansion: fixed task sets for arithmetic, code and
   instruction following, contamination checks between eval and training data.
5. Portable export/import packages (weights + tokenizer + config, and full
   resumable training state) with checksums.
