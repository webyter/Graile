# Graile

Graile's student is a local language model trained from randomly initialised
weights. Normal inference uses that student; an optional, separately configured
teacher can help generate training examples or provide explicit comparisons.
The student does not depend on the teacher or a hosted inference API at runtime.

This repository is the working slice of that system: tokenizer, model,
training loop with real checkpoint/resume, streaming generation, evaluation,
a CLI, a local FastAPI service with password auth, a SQLite database that
keeps runs, conversations and memories, a BM25 retrieval index over your own
files, and a React dashboard over the same API.

**Start here:** `./setup.sh` installs dependencies and builds the dashboard.
Run `./train.sh /path/to/texts` to prepare your own corpus and train a model.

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
| FastAPI service: loopback by default; remote bind requires explicit opt-in, TLS, and password auth | works |
| SQLite storage: runs, metrics, conversations, memories, backups, migrations | works |
| Retrieval: BM25 index over your own files, recalls memories into the prompt, recall@k/MRR on a labelled set | works |
| Memory consolidation: a conversation folded into one memory (extractive) | works |
| Portable packages: one verified `.graile` file, inference or full training | works |
| React + TypeScript dashboard | typechecked and built in CI; not yet opened in a browser here |

Nothing in the table is stubbed: if a row says "works", a test in `tests/` drives
it end to end.

## Requirements

* Python 3.10–3.12 (the pinned PyTorch version does not support Python 3.13+)
* No GPU required. CPU training is the default profile.
* Optional: an NVIDIA GPU with a CUDA-capable torch wheel (`./setup.sh --gpu`).
* Optional: Node.js 20+ and npm to build the dashboard.
* Debian-based Linux is the reference platform; macOS and other Linux
  distributions work. Windows is untested.

## Install

```bash
git clone <your-fork> Graile && cd Graile
./setup.sh          # install CPU dependencies and build the dashboard
./setup.sh --gpu    # CUDA profile, only if nvidia-smi works
```

`setup.sh` creates `.venv`, installs pinned dependencies, detects hardware, and
builds the dashboard when Node.js/npm are available. It never installs CUDA
packages unless `--gpu` is requested.

## Train

```bash
./train.sh --offline /path/to/your/text-files my-model 1000
```

Offline mode accepts a local text file or directory, prepares and tokenizes it,
then trains locally. Once dependencies and the corpus are present, this mode
does not need network access. The run name and step count are optional; the
default is 1,000 steps with an automatically generated run name. Model size is
selected to match the trained tokenizer vocabulary.

Online mode downloads an approved, checksum-verified source, then trains it
locally. `--confirm` explicitly acknowledges the source download and licence:

```bash
./.venv/bin/graile dataset list
./train.sh --online tinystories-valid --confirm tinystories 1000
```

The online source must be fetched while connected; after that, its local copy
can also be trained offline with `./train.sh --offline datasets/raw/tinystories-valid`.
The original positional form, `./train.sh CORPUS_PATH [RUN_NAME] [STEPS]`, remains
available as an offline alias.

Check progress and sample output with:

```bash
.venv/bin/graile train status --run my-model
.venv/bin/graile generate --run my-model --prompt "Once upon a time"
```

All outputs are kept under `datasets/`, `models/`, and `checkpoints`. Use a
substantial corpus for useful training. Advanced users can still use
`graile train pretrain` directly with a custom YAML in `configs/`.

Prepared JSONL datasets can also be trained without writing a tokenized shard.
This keeps only document offsets in memory and tokenizes sampled documents on
demand; the prepared train/validation files must remain unchanged to resume:

```bash
.venv/bin/graile train stream --dataset my-dataset \
  --config configs/my-config.yaml \
  --tokenizer models/my-model/tokenizer.json \
  --steps 1000 --run-name my-stream-run
```

Resume that run with:

```bash
.venv/bin/graile train stream --run my-stream-run --steps 2000
```

This is local-file streaming after dataset preparation, not training directly
from an unverified network response.

To continue a checkpoint on new prepared data, provide a tokenized replay
dataset. This creates a gated candidate and never activates it automatically:

```bash
.venv/bin/graile train stream --dataset new-dataset \
  --from-checkpoint checkpoints/my-model/final.pt \
  --replay-dataset my-replay-dataset \
  --steps 1000
```

## Learning from ratings

Normal chat uses the from-scratch Graile student and does not load Qwen. An
explicitly configured teacher can generate training examples. Select
`GRAILE_TEACHER_BACKEND` (`transformers`, `ollama`, `openai-compatible`, or
`llama.cpp`) and set `GRAILE_TEACHER_MODEL_ID`; HTTP backends also need
`GRAILE_TEACHER_BASE_URL`. Set `GRAILE_TEACHER_API_KEY_ENV` to the *name* of an
environment variable containing a key when the server requires authentication.
Credentials are not stored in the dataset or cache. Run a connection check and
generate a validated, resumable JSONL dataset with:

```bash
set -a; . ./.env; set +a
.venv/bin/graile teacher test
.venv/bin/graile dataset generate --count 100 \
  --out datasets/processed/teacher-instructions.jsonl
```

Generation writes durable progress to a sibling `.partial` file, caches
responses locally, deduplicates examples, and checks each example with the
instruction-data quality validator. A JSON manifest records the output digest,
category statistics, and teacher backend/model/revision. A resume refuses to
mix different category schedules or teacher model configurations. Re-running
with the same settings continues toward the requested total. Qwen (or another
teacher) is only a data source; ordinary Graile inference does not load it. For an explicit comparison,
set `GRAILE_CHAT_BACKEND=pretrained` and configure
`GRAILE_PRETRAINED_MODEL_ID`; pass `--backend pretrained` for one-off CLI use.
Student checkpoints are selected only from an explicitly activated run or a
run named by the caller.

To direct SFT toward measured weaknesses, write a fixed-task report and pass it
to instruction training. The report's arithmetic, code, and instruction
accuracies increase sampling for the matching mathematics, programming, and
instruction-following categories. Instruction rows must include category
labels that match at least one report category; training now errors rather than
silently ignoring weights when they do not. Category-labeled data is also split
so each eligible category contributes held-out examples. SFT defaults to 5,000
steps after the starting checkpoint; use `--steps` to tune the budget:

```bash
.venv/bin/graile tasks --out datasets/evaluation/tasks.json
.venv/bin/graile train instruct --data datasets/processed/teacher-instructions.jsonl \
  --checkpoint checkpoints/active/final.pt --weakness-report datasets/evaluation/tasks.json
```

This changes training-example sampling only; it does not change model weights
until an explicit training command runs, and it does not treat the small task
suite as a broad capability benchmark.

Chat also routes bounded arithmetic, common length/mass/time/volume/temperature
conversions, and explicit ISO date arithmetic to deterministic local tools. It
can report the local clock with its timezone offset. The API marks successful
tool results as verified; invalid dates and unknown or incompatible units are
reported as unverified errors rather than guessed. These are tool capabilities,
not learned student skills.

Use **Like** and **Unlike** on assistant replies in Chat. Ratings are stored
locally. A DPO preference pair is created only when the same prompt has both a
liked and an unliked, different response; a rating alone does not immediately
change model weights. Export the ready pairs and train a separate preference run:

```bash
.venv/bin/graile feedback export --overwrite
.venv/bin/graile train preference \
  --pairs datasets/processed/feedback-preferences.jsonl \
  --checkpoint checkpoints/my-model/step-000100.pt \
  --steps 40 \
  --run-name my-model-preferences
```

The export is `datasets/processed/feedback-preferences.jsonl`. Replace the
sample checkpoint path with the checkpoint for the model that produced the
responses. DPO inherits its architecture and tokenizer and creates a separate
run; evaluate it before explicitly activating it. Useful preference training
requires both enough matched ratings and a trained base checkpoint.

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

Preference training requires a real trained checkpoint and a JSONL file of
human preference records with `prompt`, `chosen`, and `rejected` fields. Run
`graile train preference --help` for options.

The objective is DPO: the policy's margin between chosen and rejected is pushed
above the frozen reference's margin, scored on answer tokens only. No reward
model, no sampling loop, no sandbox - that is why it runs on the same CPU as
the rest of the project. A run writes its own checkpoint with `preference`
metadata and does not promote itself; `graile model activate` is the explicit
step.

## Task sets and contamination

Nine fixed prompts in three sets: arithmetic (an exact first-word answer),
code (a required fragment such as `def add(` - generated code is never
executed) and instruction following (a one-word answer). Teacher-data
validation syntax-checks fenced Python but does not execute it. The score is a
count of exact matches over fixed prompts, so it is comparable between
checkpoints and between runs. `--contamination` compares token n-grams of every
prompt with a prepared dataset and fails when a prompt already appears there:
a contaminated prompt is not held out, whatever it scores.
`graile tasks --out report.json` writes per-set metrics tied to the evaluated
checkpoint; pass the report to
`graile train instruct --weakness-report report.json --checkpoint <same-file>`
to upweight matching weak data categories. Weakness-weighted SFT requires
matching category labels in the instruction JSONL. Run `graile tasks --help`
for options. Use an actual trained run and prepared dataset when checking
contamination.

## Command overview

```
graile hardware  detect | benchmark
graile dataset   list | fetch | import | prepare | tokenize | validate | generate
graile tokenizer train | inspect
graile teacher   test
graile model     create | inspect | list | export | import | activate | rollback
graile train     pretrain | resume | instruct | continual | preference | pause | stop | status
graile feedback  export
graile memory    add | list | search | consolidate | forget
graile knowledge ingest | list | search | evaluate | forget | stats
graile evaluate | benchmark | generate | chat | presets | serve | dashboard | backup
graile tasks     --set arithmetic|code|instruction|all [--contamination <dataset>] [--out <file>]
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
graile model export --run low --package low.graile             # run this model
graile model export --run low --package train.graile --include-training
graile model import low.graile --name low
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

* Graile binds to `127.0.0.1` by default. Remote service access requires
  explicit opt-in, TLS, and password authentication.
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
configs/         experiment YAML (smoke, low)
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
