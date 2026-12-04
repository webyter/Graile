# Graile

Graile is a local language-model project that trains its own transformer from
randomly initialised weights. No pretrained checkpoints, no hosted inference, no
API keys: you supply text, Graile learns a tokenizer, trains on the data, and
generates from the weights it produced.

This repository is the working slice of that system: tokenizer, model,
training loop with real checkpoint/resume, streaming generation, evaluation,
a CLI, a local FastAPI service with password auth, a SQLite database that
keeps runs, conversations and memories, a BM25 retrieval index over your own
files, and a React dashboard over the same API.

**Start here:** `./install.sh && ./scripts/smoke_train.sh` trains a model with
no downloads; `graile serve --set-password && graile serve` serves the API and
the dashboard on `http://127.0.0.1:8765`.

## What this build actually does

| Area | Status |
|---|---|
| Byte-level BPE tokenizer, trained locally, versioned | works |
| Decoder-only transformer (RoPE, RMSNorm, SwiGLU, GQA, KV cache, sliding window) | works |
| Autoregressive pretraining with AdamW, cosine schedule, grad accumulation, AMP | works |
| Atomic checkpoints, integrity checks, rotation, exact resume | works |
| Streaming generation (greedy / temperature / top-k / top-p, repetition penalty, stop sequences) | works |
| Dataset pipeline: streaming readers, opt-in quality/spam/secret/PII scans, opt-in MinHash dedupe, splits, uint16 memmap shards | works |
| Instruction training with assistant-only loss masking | works |
| Preference optimisation (DPO, stage F) on chosen/rejected pairs | works |
| Continual training with experience replay and a promotion gate | works |
| Evaluation reports (loss, perplexity, continuation agreement, repetition, throughput) | works |
| Task sets: arithmetic, code fragments, instruction following, exact-match scoring, contamination check | works |
| CLI, hardware detection/benchmark, INT8 comparison | works |
| FastAPI service: loopback bind, Argon2id password, cookies, CSRF, rate limits; TLS behind `--tls-cert/--tls-key` (handshake unverified) | works |
| SQLite storage: runs, metrics, conversations, memories, backups, migrations | works |
| Retrieval: BM25 index over your own files, recalls memories into the prompt, recall@k/MRR on a labelled set | works |
| Memory consolidation: a conversation folded into one memory (extractive) | works |
| Portable packages: one verified `.graile` file, inference or full training | works |
| React + TypeScript dashboard | typechecked and built in CI; not yet opened in a browser here |

Nothing in the table is stubbed: if a row says "works", a test in `tests/` drives
it end to end.

## Requirements

* Python 3.10 or newer
* No GPU required. CPU training is the default profile.
* Optional: an NVIDIA GPU with a CUDA-capable torch wheel (`--gpu` install).
* Optional: Node 20 to build the dashboard (`cd frontend && npm install`).
* Debian-based Linux is the reference platform; macOS and other Linux
  distributions work. Windows is untested.

## Install

```bash
git clone <your-fork> Graile && cd Graile
./install.sh          # CPU profile (default)
./install.sh --gpu    # CUDA profile, only if nvidia-smi works
```

`install.sh` creates `.venv`, installs pinned dependencies, and runs
`graile hardware detect`. It never installs CUDA packages on a CPU-only machine.

## Five-minute smoke run (fully offline, no downloads)

```bash
./scripts/smoke_train.sh
```

That trains a 2400-token vocabulary on the bundled corpus, prepares a dataset,
trains ~120 steps, and generates text. Everything it produces lands under
`checkpoints/`, `datasets/` and `models/`.

The same pipeline by hand:

```bash
graile tokenizer train tests/fixtures/seed_corpus.txt --vocab-size 2400 \
    --out models/smoke/tokenizer.json
graile dataset prepare smoke --input tests/fixtures/seed_corpus.txt
graile dataset tokenize smoke --split all
graile model create --name smoke --preset mini-s --vocab-size 2400 \
    --layers 3 --d-model 96 --heads 4 --kv-heads 2 --d-ff 256 --context 128
graile train pretrain --config configs/smoke.yaml --dataset smoke --run-name smoke
graile generate --run smoke --prompt "The river" --max-tokens 40
```

## Training a real model

The first real target is `mini`: about 10.2M parameters, 16k vocabulary, 512
tokens of context. On a laptop CPU expect a few thousand tokens per second;
`graile hardware benchmark` measures your machine rather than guessing.

```bash
# 1. data (downloads require --confirm and are checksum-verified)
graile dataset list
graile dataset fetch tinystories-valid --confirm

# 2. tokenizer over the prepared text
graile dataset prepare tinystories-valid
graile tokenizer train tinystories-valid --vocab-size 16384 \
    --out models/tokenizer.json

# 3. tokenised shards (memory-mapped, never fully loaded)
graile dataset tokenize tinystories-valid --split all

# 4. train
graile train pretrain --config configs/mini.yaml --dataset tinystories-valid \
    --run-name mini

# 5. control it from another terminal
graile train status --run mini
graile train pause  --run mini     # checkpoint at the next step boundary
graile train resume --run mini --steps 6000

# 6. evaluate and generate
graile evaluate --run mini --dataset tinystories-valid
graile generate --run mini --prompt "Once upon a time"
graile chat   --run mini
```

Configurations live in `configs/`: `smoke.yaml` (minutes), `mini-s.yaml` (~1.8M
parameters), `mini.yaml` (~10M). `graile presets` lists every size target up to
`max` (3B+); larger presets are configuration targets, not trained here.

### Pinned data sources

| Source | Size | Licence |
|---|---|---|
| `tinystories-valid` | 19.4 MB | CDLA-Sharing-1.0 |
| `wikipedia-en-shard05` | 244 MB | CC-BY-SA-3.0 / GFDL |
| `stack-smol-python` | 87 MB | permissive licences only (The Stack opt-out list applied upstream) |

Digests are pinned where the host publishes one; otherwise the first download is
recorded and every later download must match it. Authorization is written to
`datasets/manifests/authorized.json`. Nothing is fetched without `--confirm`.
Import your own files with `graile dataset import <name> <path>...`.

## Preference training (stage F)

```bash
# pairs.jsonl, one object per line
{"prompt": "The river was", "chosen": "quiet in the morning.", "rejected": "LOUD LOUD LOUD."}
{"prompt": "The function returns", "chosen": "the number of tokens read.", "rejected": "a value."}

graile train preference --checkpoint checkpoints/smoke-*/step-0000120.pt \
    --pairs pairs.jsonl --steps 40 --beta 0.1
```

The objective is DPO: the policy's margin between chosen and rejected is pushed
above the frozen reference's margin, scored on answer tokens only. No reward
model, no sampling loop, no sandbox - that is why it runs on the same CPU as
the rest of the project. A run writes its own checkpoint with `preference`
metadata and does not promote itself; `graile model activate` is the explicit
step. The test uses four synthetic pairs, so it proves the code runs, not that
DPO improves a real model.

## Task sets and contamination

```bash
graile tasks --run mini --set all
graile tasks --run mini --contamination smoke
```

Nine fixed prompts in three sets: arithmetic (an exact first-word answer),
code (a required fragment such as `def add(` - generated code is never
executed) and instruction following (a one-word answer). The score is a count of
exact matches over fixed prompts, so it is comparable between checkpoints and
between runs. `--contamination` compares token n-grams of every prompt with a
prepared dataset and fails when a prompt already appears there: a contaminated
prompt is not held out, whatever it scores.

## Command overview

```
graile hardware  detect | benchmark
graile dataset   list | fetch | import | prepare | tokenize | validate
graile tokenizer train | inspect
graile model     create | inspect | list | export | import | activate | rollback
graile train     pretrain | resume | instruct | continual | preference | pause | stop | status
graile memory    add | list | search | consolidate | forget
graile knowledge ingest | list | search | evaluate | forget | stats
graile evaluate | benchmark | generate | chat | presets | serve | dashboard | backup
graile tasks     --set arithmetic|code|instruction|all [--contamination <dataset>]
```

## Serve it locally

```bash
graile serve --set-password   # once: an Argon2id hash in storage/service.json
graile serve                  # API + dashboard on http://127.0.0.1:8765
graile dashboard              # the same, and opens a browser
graile serve --tls-cert cert.pem --tls-key key.pem   # https instead of http
```

The service binds to `127.0.0.1` only: it is single-user, so any other `--host`
is refused. TLS is optional and needs both files: with a certificate the scheme
is https and the session cookie is marked `Secure`. `--no-auth` exists for
loopback-only scripts and tests. `/docs` is FastAPI's own API documentation;
`/api/overview`, `/api/system`, `/api/runs`, `/api/datasets`, `/api/memory`,
`/api/knowledge` and `/api/security` are the endpoints the dashboard reads.

```bash
cd frontend && npm install && npm run build   # the React dashboard, once
cd frontend && npm run dev                    # or: dev server, proxying /api
```

`frontend/dist` is served by the same process at `/`. Until it is built, `/`
explains how to build it and `/api/*` still works.

## Memory and retrieval

```bash
graile memory add "Prefers British spelling" --kind preference --importance 0.9
graile memory search "spelling" --limit 3
graile knowledge ingest ~/notes
graile knowledge search "quiet river" --limit 5
graile knowledge evaluate --labels labels.jsonl --limit 5
graile backup --out storage/backups/manual.db
```

Memory, conversations, run metrics and the retrieval index share one SQLite file
(`storage/graile.db`, WAL). `graile backup` is `VACUUM INTO`: one consistent
copy, safe to take while training writes. Retrieval is Okapi BM25 over passages
from your own files, not embeddings: no pretrained embedding model is part of
this project, and a randomly initialised one would rank worse than words.
`graile chat` and the dashboard add the top passages and recalled memories to
the prompt as context, before the question.

`graile memory consolidate --min-messages 4` folds a conversation into one
memory. That one is extractive - the first question and the last answer - and
is deliberately not a model-written summary; a learned summariser is a later
stage.

`graile knowledge evaluate --labels labels.jsonl` prints recall@k and MRR, and
every miss with the passages that were returned instead. The labels are yours
(`{"question": …, "source": …, "contains": …}` per line); no standard benchmark
ships here, so the number describes your corpus and your questions.

## Portable packages

```bash
graile model export --run mini --package mini.graile          # run this model
graile model export --run mini --package train.graile --include-training
graile model import mini.graile --name mini
```

A package is one zip: `weights.safetensors`, `config.json`, `tokenizer.json`,
and with `--include-training` the checkpoint too, so training resumes exactly.
`manifest.json` lists every member's size and SHA-256, and `model import`
verifies all of them before it writes anything: an altered or truncated package
is refused, never half-installed.

## Content policy: Graile does not censor

There is no topic filter, no profanity list, no refusal injection and no
language gate in the default path.

* `graile dataset prepare` defaults to `--policy none`: nothing is inspected.
  Every document that is read is written out exactly as it came in - no length
  gate, no language or script check, no spam heuristic, no quality score, no
  credential or personal-data scan, nothing flagged.
* `--policy open` is the opt-in audit mode: credential- and PII-shaped strings
  are *detected* and counted in the manifest, and kept. `--policy standard` or
  `strict` (with `--drop-secrets`) add opt-in drops. That is data hygiene, not
  censorship: a model trained on scraped API keys will memorise them.
* Duplicate merging is off by default too; `--dedupe` turns it on, because
  duplicates are redundant rather than objectionable.
* The chat template's default system message is a neutral one-line descriptor.
  Override it with `graile chat --system "..."` or by training your own
  instruction data.
* No refusal-style examples are generated or inserted anywhere. What the model
  says is a function of the data you give it.

You choose the corpus, so you choose the behaviour. If you enable the optional
`open`/`standard`/`strict` policies, the manifest records every scan and every
drop reason.

## Testing

```bash
./scripts/local_test.sh        # ruff + pytest, same as CI
pytest -q                      # tests only
pytest -q -m "not slow"       # skip the training integration tests
./scripts/service_smoke.sh    # start the service, hit it over a real socket, stop
cd frontend && npm run build  # typecheck and build the dashboard (as CI does)
```

CI (`.github/workflows/ci.yml`) installs the CPU wheels, lints, and runs the
whole suite including a real training run on the bundled corpus, a service smoke
over a real loopback socket and the API tests; a second job runs the fast tests
on Python 3.10, and a third typechecks and builds the dashboard.

## How it works, briefly

`graile/architecture/` holds the model: pre-norm transformer blocks with
grouped-query attention, RoPE, RMSNorm, SwiGLU, and a KV cache shared by
inference and evaluation. `graile/tokenizer/` holds a byte-level BPE trained
from scratch. `graile/datasets/` turns messy files into split JSONL (checking
them only if you ask) and then into memory-mapped `uint16` shards.
`graile/training/` owns optimisation, checkpointing and the three training
modes. `graile/storage/` is the SQLite database; `graile/knowledge/` is the
BM25 index; `graile/service/` is the FastAPI app and its auth;
`graile/packaging/` is the verified one-file package format.
`docs/ARCHITECTURE.md` explains the decisions and their trade-offs.

## Safety and scope

* Graile binds nothing but `127.0.0.1`; inference, training and the service are
  local.
* The service authenticates one password with Argon2id, keeps sessions in the
  database, requires a CSRF header on every write, and rate limits sign-in.
* Checkpoints are loaded with `weights_only=True` after SHA-256 verification.
* Nothing about a document is inspected by default (see the content policy
  above). The optional scanners report what they find; only an opt-in policy
  drops on it.
* Generated code is never executed. There is no execution harness in this
  build; when one is added it will default to disabled.
* Offline operation is the default and the only tested mode.

## Layout

```
graile/          library: architecture, tokenizer, datasets, training, inference, evaluation,
                 storage (SQLite), knowledge (BM25), service (FastAPI), packaging
configs/         experiment YAML (smoke, mini-s, mini)
frontend/        React + TypeScript dashboard (Vite), built into frontend/dist
tests/           unit + integration tests, bundled corpus
scripts/         local_test.sh, smoke_train.sh
docs/            architecture and development notes
datasets/        raw / processed / tokenized (git-ignored payloads)
checkpoints/     training runs (git-ignored)
models/          model configs, exported safetensors, tokenizers
storage/         graile.db, service.json (password hash), control files, backups
```

## Licence

Apache-2.0 for the code. Datasets keep their own licences; see the table above
and `datasets/manifests/authorized.json` for what was actually fetched.
