# Graile architecture

This document records the decisions that shape the codebase, the invariants the
tests protect, and the seams left open for later work.

## 1. Scope of this build

Graile is a local model stack: data → tokenizer → model → training →
checkpoints → inference → evaluation, plus the layers that make it usable from
outside a terminal: a SQLite database, a local FastAPI service, a React
dashboard, long-term memory and a retrieval index.

The milestone this build has to prove: *a randomly initialised model trains on
local data, its validation loss falls, it checkpoints, it resumes exactly, and
it generates text without calling any external model* - and that the same state
is reachable from the local API. The integration tests in
`tests/test_integration.py` assert the first; `tests/test_service.py`,
`tests/test_storage.py` and `tests/test_knowledge.py` assert the second.

## 2. Module map

```
graile/
  core/          configuration dataclasses, filesystem layout, logging
  hardware/      detection, measured benchmarks, safe-configuration advice
  tokenizer/     byte-level BPE training (bpe.py) and runtime (vocab.py)
  architecture/  rope, rmsnorm, swiglu, attention, kv_cache, embeddings, transformer
  datasets/      sources, readers, filters, dedupe, prepare, binshard
  training/      optimizer, scheduler, checkpoint, control, metrics, pretrain,
                 supervised, continual
  inference/     chat template, generation engine
  evaluation/    held-out reports
  optimization/  INT8 comparison against the fp32 baseline
  storage/       SQLite connection, migrations, backups, one Store over it
  knowledge/     BM25 index, ingestion of your own files, context assembly
  packaging/     portable .graile packages: weights, config, tokenizer, manifest
  service/       FastAPI app, auth (Argon2id, sessions, CSRF), schemas
  cli.py         typer entry point
frontend/        React + TypeScript dashboard (Vite)
```

Dependencies point one way: `core` ← everything, `architecture` ← training and
inference, `training` ← CLI. `storage` depends on `paths` and the training
metrics log; `knowledge` depends on `storage` only through a connection;
`service` depends on `storage`, `knowledge` and `inference`, never the reverse.
`inference` does not import `training`; the one shared concept (device
selection) is duplicated in six lines rather than introducing a cycle.
`core/tokenizer_lookup.py` is the single search for the tokenizer a checkpoint
was trained with, so the CLI, the service and the package writer cannot
disagree about where it lives.

## 3. Decisions

### 3.1 Configuration is data and is fingerprinted

`ModelConfig` carries every shape that affects a tensor. `config_fingerprint()`
hashes those fields (excluding the model's name) and is stored in every
checkpoint. Resuming into an architecture with a different fingerprint is an
error, not a warning. This is what prevents the classic failure of loading
weights into a subtly different model and observing nonsense loss.

`d_ff` is materialised in `to_dict()`, so a config round-trips to the same shape
even if the default-rounding rule changes later.

### 3.2 Tokenizer layout is versioned and immutable once used

* ids 0–255 are raw bytes, so any UTF-8 text is representable and nothing can
  fail to encode;
* merge *i* gets id `256 + i`;
* special tokens and a reserve for future multimodal tokens follow the merges;
* the saved file stores the merge table plus the special-token order, and a
  fingerprint. Token strings are never stored, which removes an entire class of
  encoding ambiguity.

The tokenizer fingerprint travels with every shard and every checkpoint. Training
refuses a shard tokenised with a different tokenizer, and the CLI refuses to
start when model vocabulary and tokenizer vocabulary disagree. Retraining the
tokenizer therefore cannot silently corrupt a model.

### 3.3 Pre-tokenization is lossless by construction

The BPE splitter is a regex close to GPT-2's, but `pretokenize()` fills the gaps
between matches, so `"".join(pretokenize(text)) == text` for every input. The
test suite asserts this on code, whitespace, combining characters and emoji.
A single dropped character here would silently corrupt every future dataset.

### 3.4 Training invariants

* Learning rate at step *n* is a pure function of *n* (warmup + cosine). No
  scheduler state can drift across a resume.
* The optimiser excludes biases, norm gains and the embedding from weight decay.
* Gradients are clipped after `unscale_`, so clipping happens in real units.
* A non-finite loss skips the step; five in a row aborts the run rather than
  writing a poisoned checkpoint.
* An out-of-memory error halves the micro batch and retries the step.
* Every interruption (SIGINT, SIGTERM, control file) finishes the current
  optimiser step, writes a checkpoint, and exits with a status.
* Resuming restores model, optimiser, scheduler, scaler, Python/NumPy/torch RNG
  states and the data sampler state. The sampler's RNG lives in the shard, not
  in global state, which is why windows differ across seeds but not across
  resumes.

### 3.5 Checkpoint safety

Writes go to a temporary file, are fsynced, then renamed. Each checkpoint has a
sidecar with its SHA-256; loading verifies it before deserialising, and
deserialisation uses `weights_only=True`, so a tampered file cannot execute
code. Rotation keeps the most recent N *and* the best checkpoint. Inference
reads `active.json` → `best.json` → `latest.json`, in that order, so a promoted
model stays promoted.

### 3.6 Data pipeline

Raw files → readers (txt/md/html/json/jsonl/csv/parquet/code) → normalisation →
deterministic hash-based split (98/1/1 by default) → JSONL with a manifest
containing counts and digests. Nothing is checked or dropped unless you ask:
`--policy open` detects and counts secrets and PII while keeping them,
`standard`/`strict` also drop, and `--dedupe` merges exact and near
duplicates (redundancy, not a judgement about what they say).

Tokenisation then writes one flat array per split (`uint16` while the vocabulary
fits, `uint32` after) plus a sidecar with the tokenizer fingerprint and the
file's own SHA-256. Training memory-maps it; a 4 GB shard trains on a laptop
because only sampled windows are paged in.

Splits are assigned by hashing the document, not by position, so re-running the
pipeline on more data does not move existing documents between splits.
Contamination is therefore structural rather than a later check.

### 3.7 Inference

One contiguous KV buffer per layer; the model writes into it and advances it, so
callers cannot forget. When the context fills, generation re-prefills from the
tail instead of overflowing. Streaming decodes the whole produced id list each
step and emits only the delta: a token boundary can fall inside a UTF-8
sequence, and re-decoding avoids ever emitting mojibake.

Sampling supports greedy, temperature, top-k, top-p and a repetition penalty,
all applied in that order on a float32 copy of the logits.

### 3.8 Continual training

Experience replay mixes older data into every batch (fraction configurable).
After a continual run, candidate and deployed checkpoints are evaluated on the
same fixed batches; promotion is refused when the relative loss regression
exceeds a threshold. Nothing auto-promotes unless `--auto-promote` is passed.

### 3.9 Storage

One SQLite file in WAL mode, with numbered migrations recorded in
`schema_migrations`; a database written by a newer Graile is refused rather
than read and quietly mis-interpreted. Training keeps writing its own
`metrics.jsonl` and checkpoints as before; `Store.sync_runs()` imports that
history idempotently by wall time, so the dashboard reads one database
instead of walking the filesystem per request. `VACUUM INTO` is the backup:
one consistent copy, safe to take while a training process writes. Foreign
keys are on, so deleting a conversation deletes its messages.

### 3.10 Local service and auth

FastAPI on `127.0.0.1`: one user, no TLS, so any other bind address is
refused rather than quietly served. The password exists only as an Argon2id
hash (64 MiB, three passes) in `storage/service.json`, mode 0600. A session is
a random 32-byte token in an HttpOnly, SameSite=Strict cookie; the database
holds only its SHA-256, so a copy of the database does not hand out live
sessions. State-changing requests must carry the session's CSRF token in
`X-CSRF-Token`: a cookie alone would let another origin POST here, while a
custom header cannot be set cross-origin without a CORS preflight, which this
app does not answer. Sign-in is rate limited per client address.

Chat streaming is a POST whose response is SSE, not an EventSource GET: a GET
that writes messages would be wrong, and a POST can carry both the CSRF header
and the parameters.

TLS is optional and off by default, because a loopback socket is not on a
network. When `--tls-cert` and `--tls-key` are given, uvicorn terminates TLS,
the scheme becomes https and the session cookie is marked `Secure` for the
request that set it; giving only one of the two files is refused rather than
silently serving plain http.

### 3.12 Portable packages

One file, a plain zip: `weights.safetensors`, `config.json`, `tokenizer.json`
and, for a training package, `checkpoint.pt` with the optimiser and RNG state.
`manifest.json` records every member's size and SHA-256, plus the model config,
step and token count.

`model import` verifies every digest from the archive before it writes
anything into the Graile home, then re-saves the checkpoint through
`save_checkpoint`, so the installed copy has its own atomic write and sidecar.
An altered or truncated package is refused; it is never half-installed.

Why a zip rather than a custom container: `unzip -l` shows what is inside and
the manifest's digests are what the import trusts, not the zip's own CRC.
ONNX and GGUF are deliberately not offered: exporting to a format whose
runtime cannot be verified here would be an untested claim, not a feature.

### 3.11 Retrieval

Okapi BM25 over words, with the inverted index and the passages in SQLite.
Lexical, not neural, and that is a constraint rather than an oversight: no
pretrained embedding model is part of the student, and a randomly
initialised transformer produces vectors worse than words for finding a passage
that mentions a term. Words rather than BPE tokens, because term frequency
needs word granularity; chunks never overlap, so one answer cannot arrive
twice. Re-ingesting a path replaces its passages, which keeps repeated
ingestion idempotent; deleting a document decrements the term frequencies.

Retrieved context is appended to the chat template's neutral system line as
material, labelled as such, never as instructions. Ingestion reads your files
and does not rewrite them.

`knowledge evaluate` reports recall@k and MRR on a labelled set you supply, and
lists every miss with what was returned instead. An empty index or an empty
label file raises rather than reporting 0%. No benchmark is bundled, so the
number describes your corpus and your questions.

### 3.13 Preference objective (stage F)

One pair per step, scored on answer tokens only: the assistant-only mask decides
where the response starts, so a prompt cannot be rewarded for being long.

    logits = beta * ((logp_policy(chosen) - logp_policy(rejected))
                     - (logp_ref(chosen) - logp_ref(rejected)))
    loss   = -logsigmoid(logits)

The reference is a frozen copy of the starting checkpoint, held in memory for
the run. The source training step is preserved in the saved checkpoint and the
preference step count is stored beside it, so neither number misleads. The run
does not activate itself: promotion is `graile model activate`.

Why DPO rather than PPO: no reward model, no sampling loop, no execution
harness, and every number reproducible on the same CPU. That also means the
test proves the code runs on four synthetic pairs - it does not prove that
preference training improves a real model.

### 3.14 Task sets and contamination

Nine fixed prompts in three sets, scored by exact match: arithmetic on the
first word, code on a required fragment, instruction following on a one-word
answer. Generated code is never executed, so a fragment (``def add(``) is what
can honestly be checked. The prompts and expected answers never change, which
is what makes a score comparable between checkpoints.

``--contamination`` compares token n-grams of every prompt with a prepared
dataset and fails when a prompt already appears there: a prompt that is in the
training text is not held out, whatever it scores. Nine prompts are a smoke
set, not a benchmark, and the docs say so.

## 4. Extension seams

* **Larger models** — `ModelConfig` already describes 1B/3B shapes; the limit is
  memory and time, not architecture. `graile presets` reports exact counts.
* **Longer contexts** — RoPE caches are built on demand up to `max_seq_len`;
  `sliding_window` is implemented in the mask builder and tested.
* **Multimodal** — the tokenizer reserves ids, and the special-token table has
  room. A vision encoder would attach at the embedding stage: image features
  projected into `d_model` and prepended to the token sequence, so the text
  backbone is unchanged. No vision code exists yet, deliberately.
* **Quantisation** — `graile benchmark --quantize` measures INT8 against fp32 on
  the same batches and reports the loss change, so the trade-off is a
  measurement rather than a claim.
* **Batched inference and embeddings** — generation is batch size 1 and
  retrieval is lexical; both are seams, not decisions carved in stone.
* **External runtimes** — ONNX and GGUF export stay out until a runtime for
  them can be verified in this repository. A format nobody ran is a claim.
* **Stage G (verifiable RL)** — needs a sandboxed execution harness, a reward
  signal and a policy-gradient loop. None of that is here, and it must default
  to disabled when it is.

## 5. What is deliberately not here

* No external model, API, or pretrained weights are part of the student. An
  optional teacher is used only when explicitly selected for data generation
  or comparison; normal inference is local and student-only.
* No execution of model-generated code. When a harness is added it must default
  to off, run with resource limits, and have no network or filesystem access
  beyond a scratch directory.
* No pretending: unsupported hardware paths report themselves as unverified in
  `docs/DEVELOPMENT_PROGRESS.md` instead of being described as working.
