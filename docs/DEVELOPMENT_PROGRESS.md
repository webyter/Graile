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
| 8 | SQLite storage, RAG index, FastAPI, React dashboard | API and index done; dashboard built in CI | `tests/test_storage.py`, `test_service.py`, `test_knowledge.py`; `frontend` job |
| 9 | Security, packaging, deployment | partial | Argon2id password, loopback bind, CSRF, rate limits, backups, optional TLS (`tests/test_service.py`); portable packages (`tests/test_packaging.py`); deployment not done |
| 10 | Preference optimisation (stage F, DPO) | done on synthetic pairs | `tests/test_preference.py` |
| 11 | Verifiable RL (stage G) and multimodal interfaces | designed only | `docs/ARCHITECTURE.md` §4 |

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
| Recommendation for `low` on this runner | batch 4, seq 512, accum 32, fp32, ~8.6 h per 100M tokens | `recommend_training()` |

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
extrapolations to the 10M `low` preset or to your machine; run
`graile hardware benchmark` locally for that.

## Chat-quality run (in progress)

The earlier SFT set was 76,979 arithmetic drills with a single greeting, so the
model answered `hi` with a number: the recovery checkpoint returned `72.` for a
raw `hi` prompt and `3.` in chat. The fixed task set now includes five chat
probes, and that checkpoint records `0/5` in
`datasets/evaluation/intelligence-history.jsonl`.

The replacement pipeline is:

1. `configs/wikipedia-100m.yaml` pretrains a 6.5M-parameter model for 100M
   tokens (6,104 steps x 16,384 tokens per step) on the prepared 265M-token
   Wikipedia shard, reusing the existing 1,854-token BPE. This host
   (Xeon 8488C, 2 logical cores) exposes AMX/avx512-bf16; bf16 autocast
   measured ~1.6x faster than fp32 in `/tmp` benchmarks, so the config sets
   `precision: bf16` explicitly. Observed throughput is ~3,000 tokens/s
   (ETA ~9 hours); the run is not finished, so no loss curve is claimed here.
2. `scripts/build_chat_sft.py` merges curated greetings, Qwen teacher
   conversation data and a capped arithmetic subset into
   `datasets/processed/chat-sft-v1.jsonl`, so greetings are not drowned by
   arithmetic drills. Category names match the weakness-report aliases, so
   `--weakness-report` weighting applies to the merged set.
3. `scripts/intelligence_check.sh RUN` scores the fixed probes, appends to the
   history and reports the change since the previous check. The dashboard
   exposes the same history at `/api/intelligence` and in the Overview and Lab
   panels.

## What is verified, and what is not

Verified by automated tests (run in CI on Linux, CPU-only):

* the whole suite passes and `ruff check` is clean on every push (workflow
  `CI`); the count is in the run itself, not in this file;
* tokenizer round-trips including unicode, code, whitespace and special tokens;
* causal masking (changing the future does not change the past logits);
* SDPA and the explicit attention path agree;
* incremental KV-cached decoding reproduces the full forward pass;
* parameter accounting matches the analytic count for every preset;
* gradients reach every parameter;
* a real training run reduces loss, with validation loss recorded;
* checkpoints are atomic, integrity-checked, rotated, and resumable;
* dataset splits do not overlap;
* the CLI runs and fails loudly;
* SQLite migrations are idempotent, a newer schema is refused, and a backup
  reads back with the same rows;
* conversations, messages, memories and recall round-trip through the database;
* the retrieval index replaces a re-ingested path, removes a deleted
  document's postings, and ranks the matching passage first;
* the API refuses a request without a session cookie, refuses a write without
  the CSRF header, rejects a wrong password, rate limits sign-in, and answers
  409 when there is no checkpoint to chat with;
* `scripts/service_smoke.sh` starts the service on a real loopback socket,
  reads `/api/health`, `/api/overview`, `/api/system`, `/api/security`,
  `/api/runs`, `/api/datasets` and `/api/knowledge`, and stops it cleanly;
* portable packages carry weights, config and tokenizer, verify every member
  digest, and refuse an altered package before installing anything;
* conversation consolidation is extractive, idempotent, and reaches recall
  through the same memory search as a hand-written memory;
* a preference run reads prompt/chosen/rejected pairs, writes step and eval
  records, moves at least one weight, and keeps the source training step;
* retrieval recall@k and MRR are computed against a labelled set, and a miss
  is reported with the passages that were returned instead;
* fixed task sets are scored by exact match, and a task prompt found in a
  prepared dataset is reported as contamination rather than counted;
* the tokenizer search is one function shared by the CLI, the service and the
  package writer, and an explicit path is returned first (test_tokenizer.py).

Not verified anywhere yet, and therefore not claimed:

* CUDA, ROCm and Apple MPS training paths (no such hardware in CI);
* `torch.compile` on the inference model;
* dynamic INT8 quantisation beyond what CPU CI exercises;
* PM2 supervision via `start.sh` / `stop.sh`;
* the dashboard in a browser: the TypeScript typecheck and production build
  pass locally and in CI, but no page was opened while writing this, and its
  fetch/SSE wiring has no automated test;
* the Python 3.10 compat job and the dashboard job in CI: neither has run yet;
* TLS in a browser: the certificate/key flags are validated, but no handshake
  is exercised in CI;
* ONNX and GGUF export (not implemented on purpose: no verifiable runtime);
* retrieval against a standard benchmark: the numbers come from the labelled
  set you supply, so they are comparable only with the same labels;
* DPO at scale: the test is four synthetic pairs and three steps, so nothing
  here says preference training improves a real model;
* task accuracy on a trained model: the sets are nine prompts and the test runs
  one of them with a 32-wide model, so no benchmark number is claimed;
* multi-GPU or multi-node training (not implemented);
* Windows.

## Known limitations

* The model is small. `low` at ~10.2M parameters will learn grammar and local
  structure on a modest corpus; it will not be broadly knowledgeable. Larger
  presets are configuration targets that need hardware this project has not
  measured.
* Instruction and preference training are implemented but untested at scale; the
  SFT tests use eight examples.
* Preference optimisation (stage F) is implemented as DPO and tested on four
  synthetic pairs with a tiny model. That says the code runs and its loss is
  finite, not that DPO improves a real model. Verifiable RL (stage G) is not
  implemented: there is no reward model and no execution harness.
* No tokenizer expansion across checkpoints: a tokenizer change requires a new
  tokenizer and, realistically, retraining. The guard rails exist (fingerprints);
  the migration tool does not.
* No batched inference; generation is batch size 1.
* Retrieval is lexical. A question that shares no word with the passage that
  answers it will not find it; that is the price of not downloading a
  pretrained embedding model.
* The service is single-user: no roles, and no encryption at rest beyond file
  modes. It binds to `127.0.0.1` and refuses anything else; TLS is optional
  and off unless a certificate and key are passed.
* Consolidation is extractive: a conversation becomes its first question and
  last answer, not a summary written by the model.

## Content policy

There is no censorship layer, and nothing is inspected in the default path.
`graile dataset prepare` defaults to `--policy none`: no length gate, no topic,
profanity, quality or language check, no spam heuristic, and no credential or
PII scan; every document is written out as it was read. `--policy open`
detects and counts credential- and PII-shaped strings in the manifest while
keeping them. `--policy standard`/`strict` add the opt-in drops, and
`--drop-secrets` needs one of those inspecting policies. Duplicate merging
is off by default as well; `--dedupe` turns it on, because duplicates are
redundant rather than objectionable. The chat template ships a neutral
system message with no behavioural constraints, and no refusal examples are
inserted anywhere.

The consequence is stated plainly rather than hidden: the model reflects its
corpus, including anything undesirable in it. That is why the scanners exist
as opt-in tools and why an inspecting manifest reports what it found.

## Next round

1. Verifiable RL (stage G): a sandboxed execution harness, a reward signal
   and a policy-gradient loop. Preference optimisation (stage F) is done.
2. Larger task sets: the nine prompts are a smoke set; add held-out items per
   task and record measured accuracy per checkpoint.
3. Retrieval benchmark: a fixed labelled set over the bundled corpus, so
   recall@k can be compared between versions instead of only within one.
4. Learned memory consolidation: the extractive form exists; a model-written
   summary needs a trained checkpoint and a prompt contract.
5. Deployment packaging: a systemd unit and a release archive around the
   existing `.graile` packages.
6. Multimodal interfaces (see `docs/ARCHITECTURE.md` §4).
