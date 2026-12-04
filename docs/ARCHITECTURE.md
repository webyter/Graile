# Graile architecture

This document records the decisions that shape the codebase, the invariants the
tests protect, and the seams left open for later work.

## 1. Scope of this build

Graile is a vertical slice of a local model stack: data → tokenizer → model →
training → checkpoints → inference → evaluation. The service layer (FastAPI),
the dashboard (React), SQLite memory and retrieval are deliberately absent; they
are not stubbed, they are simply not here yet, and the CLI says so.

The milestone this build has to prove: *a randomly initialised model trains on
local data, its validation loss falls, it checkpoints, it resumes exactly, and
it generates text without calling any external model.* The integration tests in
`tests/test_integration.py` assert exactly that.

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
  cli.py         typer entry point
```

Dependencies point one way: `core` ← everything, `architecture` ← training and
inference, `training` ← CLI. `inference` does not import `training`; the one
shared concept (device selection) is duplicated in six lines rather than
introducing a cycle.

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
filters (length, quality, spam, secrets, PII, language) → exact + MinHash
deduplication → deterministic hash-based split (98/1/1 by default) → JSONL with
a manifest containing counts, drop reasons, digests and licences.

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
* **Service layer** — every capability the API will need (train, pause, resume,
  evaluate, generate) already exists as a function with no CLI coupling.

## 5. What is deliberately not here

* No external model, API, or pretrained weights, at any layer.
* No execution of model-generated code. When a harness is added it must default
  to off, run with resource limits, and have no network or filesystem access
  beyond a scratch directory.
* No pretending: unsupported hardware paths report themselves as unverified in
  `docs/DEVELOPMENT_PROGRESS.md` instead of being described as working.
