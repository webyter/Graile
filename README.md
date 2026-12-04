# Graile

Graile is a local language-model project that trains its own transformer from
randomly initialised weights. No pretrained checkpoints, no hosted inference, no
API keys: you supply text, Graile learns a tokenizer, trains on the data, and
generates from the weights it produced.

This repository is the first working slice of that system: tokenizer, model,
training loop with real checkpoint/resume, streaming generation, evaluation and
a CLI. The service API, React dashboard, long-term memory and retrieval layers
come next, on the same foundation.

## What this build actually does

| Area | Status |
|---|---|
| Byte-level BPE tokenizer, trained locally, versioned | works |
| Decoder-only transformer (RoPE, RMSNorm, SwiGLU, GQA, KV cache, sliding window) | works |
| Autoregressive pretraining with AdamW, cosine schedule, grad accumulation, AMP | works |
| Atomic checkpoints, integrity checks, rotation, exact resume | works |
| Streaming generation (greedy / temperature / top-k / top-p, repetition penalty, stop sequences) | works |
| Dataset pipeline: streaming readers, quality/spam/secret/PII filters, MinHash dedupe, splits, uint16 memmap shards | works |
| Instruction training with assistant-only loss masking | works |
| Continual training with experience replay and a promotion gate | works |
| Evaluation reports (loss, perplexity, continuation agreement, repetition, throughput) | works |
| CLI, hardware detection/benchmark, INT8 comparison | works |
| FastAPI service, React dashboard, SQLite memory, RAG index | not in this build |

Nothing in the table is stubbed: if a row says "works", a test in `tests/` drives
it end to end.

## Requirements

* Python 3.10 or newer
* No GPU required. CPU training is the default profile.
* Optional: an NVIDIA GPU with a CUDA-capable torch wheel (`--gpu` install).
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
graile dataset prepare smoke --input tests/fixtures/seed_corpus.txt --min-quality 0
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

## Command overview

```
graile hardware  detect | benchmark
graile dataset   list | fetch | import | prepare | tokenize | validate
graile tokenizer train | inspect
graile model     create | inspect | list | export | activate | rollback
graile train     pretrain | resume | instruct | continual | pause | stop | status
graile evaluate | benchmark | generate | chat | presets
```

`graile serve` and `graile dashboard` exist but currently exit with a message:
those layers are the next round of work.

## Content policy: Graile does not censor

There is no topic filter, no profanity list, no refusal injection and no
language gate in the default path.

* `graile dataset prepare` defaults to `--policy open`: nothing is removed for
  what a document says, which language it is in, or which words it uses. Only
  empty or very short documents (under `--min-chars`, default 32) are skipped,
  and exact/near duplicates are merged because they are redundant, not because
  of their content.
* Credential- and PII-shaped strings are still *detected* and reported in the
  dataset manifest (`flagged but kept`), so you know what is in your corpus.
  Nothing is removed unless you pass `--drop-secrets`, `--policy standard` or
  `--policy strict`. That is data hygiene, not censorship: a model trained on
  scraped API keys will memorise them.
* The chat template's default system message is a neutral one-line descriptor.
  Override it with `graile chat --system "..."` or by training your own
  instruction data.
* No refusal-style examples are generated or inserted anywhere. What the model
  says is a function of the data you give it.

You choose the corpus, so you choose the behaviour. If you enable the optional
`standard`/`strict` policies, the manifest records every drop reason.

## Testing

```bash
./scripts/local_test.sh     # ruff + pytest, same as CI
pytest -q                   # tests only
pytest -q -m "not slow"     # skip the training integration tests
```

CI (`.github/workflows/ci.yml`) installs the CPU wheels, lints, and runs the
whole suite including a real training run on the bundled corpus.

## How it works, briefly

`graile/architecture/` holds the model: pre-norm transformer blocks with
grouped-query attention, RoPE, RMSNorm, SwiGLU, and a KV cache shared by
inference and evaluation. `graile/tokenizer/` holds a byte-level BPE trained
from scratch. `graile/datasets/` turns messy files into deduplicated JSONL and
then into memory-mapped `uint16` shards. `graile/training/` owns optimisation,
checkpointing and the three training modes. `docs/ARCHITECTURE.md` explains the
decisions and their trade-offs.

## Safety and scope

* Graile binds nothing to the network; inference and training are local.
* Checkpoints are loaded with `weights_only=True` after SHA-256 verification.
* Content filtering is opt-in and off by default (see the content policy above).
  Secret- and PII-shaped strings are reported even when kept.
* Generated code is never executed. There is no execution harness in this
  build; when one is added it will default to disabled.
* Offline operation is the default and the only tested mode.

## Layout

```
graile/          library: architecture, tokenizer, datasets, training, inference, evaluation
configs/         experiment YAML (smoke, mini-s, mini)
tests/           unit + integration tests, bundled corpus
scripts/         local_test.sh, smoke_train.sh
docs/            architecture and development notes
datasets/        raw / processed / tokenized (git-ignored payloads)
checkpoints/     training runs (git-ignored)
models/          model configs, exported safetensors, tokenizers
```

## Licence

Apache-2.0 for the code. Datasets keep their own licences; see the table above
and `datasets/manifests/authorized.json` for what was actually fetched.
