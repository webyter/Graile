"""The ``graile`` command line interface.

Every command is a thin wrapper over the library modules; the CLI never
reimplements logic. Errors are printed as one clear line and exit non-zero, so
shell scripts can rely on the status code.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Optional

import typer

from graile import __version__
from graile.core import paths
from graile.core.config import (
    ModelConfig,
    RuntimeConfig,
    TokenizerConfig,
    TrainConfig,
    human_count,
    load_experiment,
)
from graile.core.logging import configure_logging, get_logger
from graile.core.presets import get_preset, list_presets, preset_table

log = get_logger("graile.cli")

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="GraileLM - an original, from-scratch local language model.",
)
hardware_app = typer.Typer(no_args_is_help=True, help="Detect and benchmark this machine.")
dataset_app = typer.Typer(no_args_is_help=True, help="Fetch, import, prepare and validate data.")
tokenizer_app = typer.Typer(no_args_is_help=True, help="Train and inspect the BPE tokenizer.")
model_app = typer.Typer(no_args_is_help=True, help="Create, inspect, export and activate models.")
train_app = typer.Typer(no_args_is_help=True, help="Run and control training.")
app.add_typer(hardware_app, name="hardware")
app.add_typer(dataset_app, name="dataset")
app.add_typer(tokenizer_app, name="tokenizer")
app.add_typer(model_app, name="model")
app.add_typer(train_app, name="train")


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _fail(message: str, code: int = 1) -> None:
    typer.secho(message, fg=typer.colors.RED, err=True)
    raise typer.Exit(code)


def _ok(message: str) -> None:
    typer.secho(message, fg=typer.colors.GREEN)


def _info(message: str) -> None:
    typer.echo(message)


def _find_tokenizer(explicit: Optional[str] = None) -> "object":
    from graile.tokenizer.vocab import Tokenizer

    if explicit:
        path = paths.resolve(explicit)
        if not path.exists():
            _fail(f"tokenizer not found: {path}")
        return Tokenizer.load(path)
    candidates: list[Path] = []
    for default in (paths.models_dir() / "tokenizer.json", paths.tokenized_dir() / "tokenizer.json"):
        if default.exists():
            candidates.append(default)
    candidates.extend(
        sorted(paths.models_dir().glob("*/tokenizer.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    )
    if not candidates:
        _fail(
            "no tokenizer found. Train one with `graile tokenizer train <text> "
            "--out models/tokenizer.json` or pass --tokenizer."
        )
    return Tokenizer.load(candidates[0])


def _load_experiment_or_presets(config: Optional[str], preset: str) -> dict:
    if config:
        path = paths.resolve(config)
        if not path.exists():
            _fail(f"config file not found: {path}")
        parsed = load_experiment(path)
        parsed.setdefault("tokenizer", TokenizerConfig())
        parsed.setdefault("runtime", RuntimeConfig())
        return parsed
    model_config = get_preset(preset)
    tokenizer_config = TokenizerConfig(vocab_size=model_config.vocab_size)
    return {
        "model": model_config,
        "train": TrainConfig(seq_len=min(512, model_config.max_seq_len)),
        "tokenizer": tokenizer_config,
        "runtime": RuntimeConfig(),
    }


def _resolve_checkpoint(checkpoint: Optional[str], run: Optional[str]) -> Path:
    from graile.training.checkpoint import active_checkpoint, find_run_dir

    if checkpoint:
        path = paths.resolve(checkpoint)
        if not path.exists():
            _fail(f"checkpoint not found: {path}")
        return path
    if run:
        try:
            run_dir = find_run_dir(run)
        except FileNotFoundError as exc:
            _fail(str(exc))
        active = active_checkpoint(run_dir)
        if active is None:
            _fail(f"run {run_dir.name} has no checkpoints yet")
        return active
    checkpoints = sorted(
        paths.checkpoints_dir().glob("*/active.json"), key=lambda p: p.stat().st_mtime, reverse=True
    )
    if checkpoints:
        pointer = json.loads(checkpoints[0].read_text(encoding="utf-8"))
        candidate = checkpoints[0].parent / f"{pointer['checkpoint']}.pt"
        if candidate.exists():
            return candidate
    latest = sorted(
        paths.checkpoints_dir().glob("*/latest.json"), key=lambda p: p.stat().st_mtime, reverse=True
    )
    if latest:
        pointer = json.loads(latest[0].read_text(encoding="utf-8"))
        candidate = latest[0].parent / f"{pointer['checkpoint']}.pt"
        if candidate.exists():
            return candidate
    _fail("no checkpoint found. Train a model first or pass --checkpoint.")


def _load_generator(checkpoint: Optional[str], run: Optional[str], threads: Optional[int]):
    from graile.inference.engine import Generator
    from graile.training.checkpoint import build_model_from_payload, load_checkpoint

    path = _resolve_checkpoint(checkpoint, run)
    payload = load_checkpoint(path)
    model = build_model_from_payload(payload)
    tokenizer = _find_tokenizer(payload.get("tokenizer", {}).get("path"))
    return Generator(model, tokenizer, device="auto", num_threads=threads), payload, tokenizer, path


@app.callback()
def main(
    version: bool = typer.Option(False, "--version", help="Print the Graile version and exit."),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Debug logging."),
) -> None:
    configure_logging("DEBUG" if verbose else None)
    paths.ensure_dirs()
    if version:
        typer.echo(f"graile {__version__}")
        raise typer.Exit(0)


# --------------------------------------------------------------------------
# hardware
# --------------------------------------------------------------------------
@hardware_app.command("detect")
def hardware_detect(
    json_out: bool = typer.Option(False, "--json", help="Print the raw profile as JSON."),
    save: bool = typer.Option(True, help="Cache the profile for later commands."),
) -> None:
    """Detect CPU, memory, GPUs and available backends."""
    from graile.hardware.detect import detect

    profile = detect()
    if save:
        profile.save()
    if json_out:
        typer.echo(json.dumps(profile.to_dict(), indent=2))
        return
    for line in profile.summary_lines():
        typer.echo(line)


@hardware_app.command("benchmark")
def hardware_benchmark(
    quick: bool = typer.Option(False, "--quick", help="Short run: smaller matrices, fewer steps."),
    device: str = typer.Option("auto", help="auto | cpu | cuda | mps"),
    preset: str = typer.Option("mini", help="Preset to size the recommendation for."),
) -> None:
    """Measure matmul, attention, training and inference speed on this machine."""
    from graile.hardware.benchmark import run_benchmark
    from graile.hardware.detect import detect, load_profile
    from graile.hardware.recommend import recommend_training

    profile = load_profile() or detect()
    try:
        result = run_benchmark(profile=profile, device=device, quick=quick)
    except RuntimeError as exc:
        _fail(str(exc))
    for line in result.summary_lines():
        typer.echo(line)
    saved = result.save()
    typer.echo(f"saved: {saved}")
    recommendation = recommend_training(profile, result, get_preset(preset))
    typer.echo("")
    typer.echo(f"recommended settings for {preset}:")
    typer.echo(json.dumps({k: v for k, v in recommendation.items() if k != "rationale"}, indent=2))
    for reason in recommendation["rationale"]:
        typer.echo(f"  - {reason}")


# --------------------------------------------------------------------------
# datasets
# --------------------------------------------------------------------------
@dataset_app.command("list")
def dataset_list() -> None:
    """List downloadable sources and prepared datasets."""
    from graile.datasets.prepare import list_datasets
    from graile.datasets.sources import list_sources

    typer.echo("pinned sources (download with --confirm):")
    for source in list_sources():
        typer.echo(
            f"  {source.name:<24} {source.size_mb:7.1f} MB  {source.kind:<8} {source.license}"
        )
    prepared = list_datasets()
    typer.echo("")
    if not prepared:
        typer.echo("prepared datasets: none")
        return
    typer.echo("prepared datasets:")
    for entry in prepared:
        typer.echo(
            f"  {entry['name']:<24} {entry['documents']:>8} docs  "
            f"{entry['bytes'] / 1024**2:8.1f} MB  {entry['path']}"
        )


@dataset_app.command("fetch")
def dataset_fetch(
    name: str = typer.Argument(..., help="Source name from `graile dataset list`."),
    confirm: bool = typer.Option(
        False, "--confirm", help="Required: acknowledges the download and its licence."
    ),
    allow_large: bool = typer.Option(
        False, "--allow-large", help="Required for sources above 300 MB."
    ),
) -> None:
    """Download and checksum one pinned source (resumable)."""
    from graile.datasets.sources import fetch_source

    try:
        path = fetch_source(name, confirm=confirm, allow_large=allow_large)
    except (PermissionError, KeyError, ValueError, RuntimeError) as exc:
        _fail(str(exc))
    _ok(f"ready: {path}")


@dataset_app.command("import")
def dataset_import(
    name: str = typer.Argument(..., help="Dataset name to create."),
    inputs: list[str] = typer.Argument(..., help="Files or directories to import."),
    copy: bool = typer.Option(True, help="Copy into datasets/raw instead of referencing."),
) -> None:
    """Register local files as a raw dataset without touching their contents."""
    manifest_dir = paths.manifest_dir()
    manifest_dir.mkdir(parents=True, exist_ok=True)
    destination = paths.raw_dir() / name
    destination.mkdir(parents=True, exist_ok=True)
    entries = []
    import hashlib

    for raw in inputs:
        source = paths.resolve(raw)
        if not source.exists():
            _fail(f"input not found: {source}")
        files = [source] if source.is_file() else [p for p in source.rglob("*") if p.is_file()]
        for file_path in files:
            target = destination / file_path.name
            if copy and file_path.resolve() != target.resolve():
                shutil.copy2(file_path, target)
            digest = hashlib.sha256(target.read_bytes()[: 4 << 20]).hexdigest()[:16]
            entries.append(
                {
                    "source": str(file_path),
                    "stored": str(target),
                    "bytes": target.stat().st_size,
                    "sha256_prefix": digest,
                }
            )
    manifest = {"name": name, "files": entries, "imported_at": __import__("time").time()}
    (manifest_dir / f"import-{name}.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    total = sum(entry["bytes"] for entry in entries) / 1024**2
    _ok(f"imported {len(entries)} files ({total:.1f} MB) into {destination}")


@dataset_app.command("prepare")
def dataset_prepare(
    name: str = typer.Argument(..., help="Dataset name."),
    inputs: Optional[list[str]] = typer.Option(
        None, "--input", "-i", help="Files/directories. Defaults to datasets/raw/<name>."
    ),
    policy: str = typer.Option(
        "open",
        "--policy",
        help="open (default, no content filtering) | standard | strict",
    ),
    min_quality: Optional[float] = typer.Option(
        None, "--min-quality", help="Quality floor in [0, 1]; 0 under the open policy."
    ),
    min_chars: int = typer.Option(
        32, "--min-chars", help="Minimum document length (the only gate under 'open')."
    ),
    languages: Optional[str] = typer.Option(
        None, help="Comma separated allowed languages, e.g. en,es."
    ),
    spam: Optional[bool] = typer.Option(
        None, "--spam/--no-spam", help="Spam heuristic (off under the open policy)."
    ),
    drop_secrets: bool = typer.Option(
        False, "--drop-secrets", help="Remove documents containing credential-shaped strings."
    ),
    dedupe_threshold: float = typer.Option(0.8, help="Near-duplicate Jaccard threshold."),
    train_ratio: float = typer.Option(0.98, help="Train split fraction."),
) -> None:
    """Clean, deduplicate and split a dataset into train/val/test JSONL.

    Nothing is removed for its content unless you ask: the default policy is
    ``open``. Duplicates are always removed, and credentials are reported in
    the manifest even when they are kept.
    """
    from graile.datasets.filters import ContentFilter
    from graile.datasets.prepare import prepare_dataset

    if inputs:
        resolved = [paths.resolve(p) for p in inputs]
    else:
        source_dir = paths.raw_dir() / name
        if not source_dir.exists():
            _fail(f"no --input given and {source_dir} does not exist")
        resolved = [source_dir]
    allowed = tuple(part.strip() for part in languages.split(",")) if languages else None
    try:
        content_filter = ContentFilter(
            policy=policy,  # type: ignore[arg-type]
            min_chars=min_chars,
            min_quality=min_quality,
            allowed_languages=allowed,
            spam_check=spam,
            secret_policy="drop" if drop_secrets else None,
        )
    except ValueError as exc:
        _fail(str(exc))
    remaining = max(0.0, 1.0 - train_ratio)
    ratios = (train_ratio, remaining / 2, remaining / 2)
    manifest = prepare_dataset(
        name,
        resolved,
        ratios=ratios,
        content_filter=content_filter,
        dedupe_threshold=dedupe_threshold,
    )
    _ok(
        f"prepared {name}: {manifest['kept']} documents kept, "
        f"{manifest['duplicates']} duplicates dropped (policy: {manifest['policy']})"
    )
    drops = ", ".join(f"{key}={value}" for key, value in sorted(manifest["dropped"].items()))
    typer.echo(f"drops: {drops or 'none'}")
    if manifest.get("flags"):
        typer.echo(
            "flagged but kept: "
            + ", ".join(f"{key}={value}" for key, value in sorted(manifest["flags"].items()))
        )


@dataset_app.command("tokenize")
def dataset_tokenize(
    name: str = typer.Argument(..., help="Prepared dataset name."),
    split: str = typer.Option("train", help="Split to tokenise: train | val | test | all."),
    tokenizer_path: Optional[str] = typer.Option(None, "--tokenizer", help="Tokenizer JSON."),
    dtype: Optional[str] = typer.Option(None, help="uint16 | uint32 (auto by vocab size)."),
) -> None:
    """Tokenise a prepared split into a memory-mapped binary shard."""
    from graile.datasets.binshard import iter_processed_texts, tokenize_split

    tokenizer = _find_tokenizer(tokenizer_path)
    prepared = paths.processed_dir() / name
    splits = ["train", "val", "test"] if split == "all" else [split]
    for current in splits:
        source = prepared / f"{current}.jsonl"
        if not source.exists():
            if split == "all":
                typer.echo(f"skipping {current}: {source} does not exist")
                continue
            _fail(f"missing split file: {source}")
        target = paths.tokenized_dir() / f"{name}.{current}.bin"
        meta = tokenize_split(
            tokenizer,
            iter_processed_texts(source),
            target,
            split=current,
            name=f"{name}.{current}",
            dtype=dtype,
            source_manifest=str(prepared / "manifest.json"),
        )
        _ok(f"{target.name}: {meta.n_tokens:,} tokens, {meta.n_docs:,} documents")


@dataset_app.command("validate")
def dataset_validate(name: str = typer.Argument(..., help="Dataset name or shard prefix.")) -> None:
    """Verify digests, counts and split separation for a prepared dataset."""
    import hashlib

    prepared = paths.processed_dir() / name
    manifest_path = prepared / "manifest.json"
    if not manifest_path.exists():
        _fail(f"no manifest at {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    problems: list[str] = []

    def digest(path: Path) -> str:
        hasher = hashlib.sha256()
        with open(path, "rb") as fh:
            while block := fh.read(1 << 20):
                hasher.update(block)
        return hasher.hexdigest()

    for split, expected in manifest.get("split_digests", {}).items():
        split_path = prepared / f"{split}.jsonl"
        if not split_path.exists():
            problems.append(f"{split}.jsonl is missing")
            continue
        actual = digest(split_path)
        if expected and actual != expected:
            problems.append(f"{split}.jsonl digest changed")
        count = sum(1 for _ in open(split_path, "rb"))
        typer.echo(f"  {split}: {count:,} documents")

    train_hashes = {
        json.loads(line)["hash"]
        for line in open(prepared / "train.jsonl", "r", encoding="utf-8")
        if line.strip()
    }
    for split in ("val", "test"):
        path = prepared / f"{split}.jsonl"
        if not path.exists():
            continue
        overlap = 0
        for line in open(path, "r", encoding="utf-8"):
            if not line.strip():
                continue
            if json.loads(line).get("hash") in train_hashes:
                overlap += 1
        if overlap:
            problems.append(f"{split} shares {overlap} documents with train")

    if problems:
        _fail("validation failed:\n  " + "\n  ".join(problems))
    _ok(f"{name}: validation passed")


# --------------------------------------------------------------------------
# tokenizer
# --------------------------------------------------------------------------
@tokenizer_app.command("train")
def tokenizer_train(
    inputs: list[str] = typer.Argument(..., help="Raw files/directories or a processed dataset name."),
    vocab_size: int = typer.Option(16384, help="Total vocabulary including specials."),
    out: str = typer.Option("models/tokenizer.json", help="Where to write the tokenizer."),
    max_bytes: int = typer.Option(32 * 1024 * 1024, help="Corpus bytes used for training."),
    min_frequency: int = typer.Option(2, help="Minimum pair frequency."),
) -> None:
    """Learn a byte-level BPE tokenizer from local text."""
    from itertools import chain

    from graile.datasets.binshard import iter_processed_texts
    from graile.datasets.pipeline import iter_documents
    from graile.tokenizer.vocab import Tokenizer

    config = TokenizerConfig(
        vocab_size=vocab_size, min_frequency=min_frequency, max_train_bytes=max_bytes
    )
    streams = []
    for raw in inputs:
        candidate = paths.resolve(raw)
        prepared = paths.processed_dir() / raw
        if prepared.exists() and (prepared / "train.jsonl").exists():
            streams.append(iter_processed_texts(prepared / "train.jsonl"))
        elif candidate.exists():
            streams.append((doc.text for doc in iter_documents(candidate)))
        else:
            _fail(f"input not found: {raw}")

    def callback(step: int, total: int) -> None:
        if step % 500 == 0 or step == total:
            typer.echo(f"  learned {step} merges", err=False)

    tokenizer = Tokenizer.train(chain.from_iterable(streams), config, callback=callback)
    target = paths.resolve(out)
    tokenizer.save(target)
    _ok(
        f"tokenizer saved: {target} "
        f"(vocab {tokenizer.vocab_size}, {tokenizer.n_merges} merges, "
        f"fingerprint {tokenizer.fingerprint()})"
    )


@tokenizer_app.command("inspect")
def tokenizer_inspect(
    path: Optional[str] = typer.Option(None, "--tokenizer", help="Tokenizer JSON file."),
    text: str = typer.Option("Hello, world! def f(x): return x + 1", help="Sample text."),
    limit: int = typer.Option(20, help="Merged tokens to display."),
) -> None:
    """Show a tokenizer's vocabulary and how it encodes a sample."""
    tokenizer = _find_tokenizer(path)
    for line in tokenizer.describe(limit=limit):
        typer.echo(line)
    ids = tokenizer.encode(text)
    typer.echo("")
    typer.echo(f"sample : {text!r}")
    typer.echo(f"tokens : {ids}")
    typer.echo(f"pieces : {[tokenizer.token_repr(i) for i in ids]}")
    typer.echo(f"decode : {tokenizer.decode(ids)!r}")


# --------------------------------------------------------------------------
# models
# --------------------------------------------------------------------------
@model_app.command("create")
def model_create(
    name: str = typer.Option(..., help="Model name (used as the directory)."),
    preset: str = typer.Option("mini", help=f"One of: {', '.join(list_presets())}"),
    vocab_size: Optional[int] = typer.Option(None, help="Override the vocabulary size."),
    layers: Optional[int] = typer.Option(None, "--layers"),
    d_model: Optional[int] = typer.Option(None, "--d-model"),
    heads: Optional[int] = typer.Option(None),
    kv_heads: Optional[int] = typer.Option(None, "--kv-heads"),
    d_ff: Optional[int] = typer.Option(None, "--d-ff"),
    context: Optional[int] = typer.Option(None, "--context"),
) -> None:
    """Write a model configuration and report its exact parameter count."""
    try:
        config = get_preset(
            preset,
            name=name,
            vocab_size=vocab_size,
            n_layers=layers,
            d_model=d_model,
            n_heads=heads,
            n_kv_heads=kv_heads,
            d_ff=d_ff,
            max_seq_len=context,
        )
    except (KeyError, ValueError) as exc:
        _fail(str(exc))
    target = paths.models_dir() / name
    target.mkdir(parents=True, exist_ok=True)
    config_path = target / "config.json"
    config_path.write_text(json.dumps(config.to_dict(), indent=2), encoding="utf-8")
    report = config.num_params()
    _ok(f"created {name}: {report.summary()}")
    typer.echo(f"config: {config_path}")
    typer.echo(f"fingerprint: {config.fingerprint()}")


@model_app.command("inspect")
def model_inspect(
    preset: Optional[str] = typer.Argument(None, help="Preset name."),
    config: Optional[str] = typer.Option(None, "--config", help="Model config JSON."),
    checkpoint: Optional[str] = typer.Option(None, "--checkpoint", help="Checkpoint to inspect."),
) -> None:
    """Show architecture details and the exact parameter count."""
    if checkpoint:
        from graile.training.checkpoint import load_checkpoint

        payload = load_checkpoint(paths.resolve(checkpoint))
        payload_config = ModelConfig.from_dict(payload["model_config"], strict=False)
        model_config = payload_config
        typer.echo(
            f"checkpoint : {checkpoint}\nstep       : {payload.get('step')}\n"
            f"tokens     : {human_count(payload.get('tokens_seen', 0))}"
        )
    elif config:
        model_config = ModelConfig.from_dict(
            json.loads(paths.resolve(config).read_text(encoding="utf-8"))
        )
    elif preset:
        model_config = get_preset(preset)
    else:
        for row in preset_table():
            typer.echo(
                f"{row['preset']:<8} {row['params']:>7}  "
                f"{row['layers']:>2}L d{row['d_model']:<5} h{row['heads']:<3} "
                f"kv{row['kv_heads']:<3} ctx{row['context']:<5} vocab{row['vocab']}"
            )
        return
    report = model_config.num_params()
    typer.echo(json.dumps(model_config.to_dict(), indent=2))
    typer.echo(report.summary())
    typer.echo(f"fingerprint: {model_config.fingerprint()}")


@model_app.command("list")
def model_list() -> None:
    """List configured models, training runs and their checkpoints."""
    from graile.training.checkpoint import list_checkpoints

    typer.echo("models:")
    found = False
    for config_path in sorted(paths.models_dir().glob("*/config.json")):
        found = True
        try:
            model_config = ModelConfig.from_dict(json.loads(config_path.read_text("utf-8")))
        except (json.JSONDecodeError, ValueError):
            typer.echo(f"  {config_path.parent.name:<24} (unreadable config)")
            continue
        typer.echo(
            f"  {config_path.parent.name:<24} {human_count(model_config.num_params().total):>8}"
        )
    if not found:
        typer.echo("  none")

    typer.echo("")
    typer.echo("training runs:")
    runs = sorted(
        (p for p in paths.checkpoints_dir().glob("*") if p.is_dir()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not runs:
        typer.echo("  none")
    for run_dir in runs[:20]:
        infos = list_checkpoints(run_dir)
        best = run_dir / "best.json"
        best_step = ""
        if best.exists():
            try:
                best_step = f" best step {json.loads(best.read_text('utf-8'))['step']}"
            except (json.JSONDecodeError, KeyError):
                best_step = ""
        typer.echo(
            f"  {run_dir.name:<32} {len(infos):>3} checkpoints"
            f"{' (latest step ' + str(infos[-1].step) + ')' if infos else ''}{best_step}"
        )


@model_app.command("export")
def model_export(
    checkpoint: Optional[str] = typer.Option(None, "--checkpoint"),
    run: Optional[str] = typer.Option(None, "--run"),
    out: Optional[str] = typer.Option(None, "--out", help="Target .safetensors path."),
) -> None:
    """Export weights as safetensors with configuration and tokenizer metadata."""
    from graile.training.checkpoint import (
        build_model_from_payload,
        export_safetensors,
        load_checkpoint,
    )

    path = _resolve_checkpoint(checkpoint, run)
    payload = load_checkpoint(path)
    model = build_model_from_payload(payload)
    model_config = ModelConfig.from_dict(payload["model_config"], strict=False)
    target = (
        paths.resolve(out)
        if out
        else paths.models_dir() / f"{path.stem}.safetensors"
    )
    written = export_safetensors(
        model, target, model_config, tokenizer_info=payload.get("tokenizer") or {}
    )
    _ok(f"exported weights: {written} ({target.stat().st_size / 1024**2:.1f} MB)")


@model_app.command("activate")
def model_activate(
    checkpoint: str = typer.Option(..., "--checkpoint", help="Checkpoint name or path."),
    run: Optional[str] = typer.Option(None, "--run", help="Run directory name."),
) -> None:
    """Point inference at one checkpoint."""
    from graile.training.checkpoint import find_run_dir, set_active

    candidate = paths.resolve(checkpoint)
    if candidate.exists():
        run_dir = candidate.parent
        name = candidate.stem
    else:
        if not run:
            _fail("pass --run when --checkpoint is not a path")
        run_dir = find_run_dir(run)
        name = checkpoint
        if not (run_dir / f"{name}.pt").exists():
            _fail(f"no checkpoint {name} in {run_dir}")
    pointer = set_active(run_dir, name)
    _ok(f"active model: {run_dir.name}/{name} ({pointer})")


@model_app.command("rollback")
def model_rollback(
    run: str = typer.Option(..., "--run", help="Run directory name."),
    to: Optional[str] = typer.Option(None, "--to", help="Explicit checkpoint name."),
) -> None:
    """Activate the previous checkpoint of a run."""
    from graile.training.checkpoint import find_run_dir, list_checkpoints, set_active

    run_dir = find_run_dir(run)
    infos = [info for info in list_checkpoints(run_dir) if info.name.startswith("step-")]
    if not infos:
        _fail(f"run {run_dir.name} has no step checkpoints to roll back to")
    if to:
        target = to[:-3] if to.endswith(".pt") else to
        if not (run_dir / f"{target}.pt").exists():
            _fail(f"no checkpoint {target} in {run_dir}")
    else:
        active = run_dir / "active.json"
        current = None
        if active.exists():
            try:
                current = json.loads(active.read_text("utf-8"))["checkpoint"]
            except (json.JSONDecodeError, KeyError):
                current = None
        older = [info for info in infos if info.name != current]
        if not older:
            _fail("no earlier checkpoint available")
        target = older[max(0, len(older) - 2)].name if current else older[-2].name if len(older) > 1 else older[0].name
    pointer = set_active(run_dir, target)
    _ok(f"rolled back to {target} ({pointer})")


# --------------------------------------------------------------------------
# training
# --------------------------------------------------------------------------
def _build_sources(dataset: str, seq_len: int, tokenizer) -> tuple:
    from graile.datasets.binshard import load_shard

    train_shard = load_shard(
        "train",
        dataset=dataset,
        seq_len=seq_len,
        expect_tokenizer=tokenizer.fingerprint(),
        expect_vocab=tokenizer.vocab_size,
    )
    try:
        val_shard = load_shard(
            "val",
            dataset=dataset,
            seq_len=seq_len,
            expect_tokenizer=tokenizer.fingerprint(),
            expect_vocab=tokenizer.vocab_size,
        )
    except FileNotFoundError:
        typer.echo("warning: no validation shard found; training without validation")
        val_shard = None
    return train_shard, val_shard


@train_app.command("pretrain")
def train_pretrain_cmd(
    config: Optional[str] = typer.Option(None, "--config", help="Experiment YAML."),
    preset: str = typer.Option("mini", help="Preset when no --config is given."),
    dataset: str = typer.Option(..., "--dataset", help="Prepared dataset name."),
    run_name: Optional[str] = typer.Option(None, "--run-name"),
    steps: Optional[int] = typer.Option(None, "--steps"),
    batch_size: Optional[int] = typer.Option(None, "--batch-size", help="Micro batch size."),
    grad_accum: Optional[int] = typer.Option(None, "--grad-accum"),
    lr: Optional[float] = typer.Option(None, "--lr"),
    seq_len: Optional[int] = typer.Option(None, "--seq-len"),
    device: str = typer.Option("auto", help="auto | cpu | cuda | mps"),
    tokenizer_path: Optional[str] = typer.Option(None, "--tokenizer"),
    precision: Optional[str] = typer.Option(None, help="auto | fp32 | bf16 | fp16"),
) -> None:
    """Train a new model from random initialisation."""
    from graile.training.pretrain import env_thread_limit, train_pretrain

    parsed = _load_experiment_or_presets(config, preset)
    model_config: ModelConfig = parsed["model"]
    train_config: TrainConfig = parsed["train"]
    tokenizer = _find_tokenizer(tokenizer_path)

    if model_config.vocab_size != tokenizer.vocab_size:
        _fail(
            f"model vocabulary {model_config.vocab_size} does not match tokenizer "
            f"vocabulary {tokenizer.vocab_size}; recreate the model or retrain the tokenizer"
        )
    for attr, value in (
        ("max_steps", steps),
        ("micro_batch_size", batch_size),
        ("grad_accum", grad_accum),
        ("lr", lr),
        ("seq_len", seq_len),
        ("run_name", run_name),
        ("precision", precision),
    ):
        if value is not None:
            setattr(train_config, attr, value)
    if train_config.seq_len > model_config.max_seq_len:
        _fail(
            f"seq_len {train_config.seq_len} exceeds model context {model_config.max_seq_len}"
        )

    env_thread_limit()
    train_shard, val_shard = _build_sources(dataset, train_config.seq_len, tokenizer)
    try:
        summary = train_pretrain(
            model_config=model_config,
            train_config=train_config,
            train_source=train_shard,
            val_source=val_shard,
            tokenizer_info={**tokenizer.info(), "path": str(tokenizer_path or "")},
            dataset_info={"name": dataset, "seq_len": train_config.seq_len},
            device=device,
        )
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        _fail(str(exc))
    typer.echo(json.dumps(summary, indent=2))
    _ok(f"run directory: {summary['run_dir']}")


@train_app.command("resume")
def train_resume_cmd(
    run: str = typer.Option(..., "--run", help="Run name or directory."),
    steps: Optional[int] = typer.Option(None, "--steps", help="New total step target."),
    dataset: Optional[str] = typer.Option(None, "--dataset", help="Override dataset name."),
    device: str = typer.Option("auto"),
) -> None:
    """Continue an interrupted or finished run from its latest checkpoint."""
    from graile.training.checkpoint import find_run_dir, latest_checkpoint
    from graile.training.pretrain import resume_training

    run_dir = find_run_dir(run)
    checkpoint = latest_checkpoint(run_dir)
    if checkpoint is None:
        _fail(f"run {run_dir.name} has no checkpoints")
    meta_path = run_dir / "run.json"
    meta = json.loads(meta_path.read_text("utf-8")) if meta_path.exists() else {}
    dataset_name = dataset or (meta.get("dataset") or {}).get("name")
    if not dataset_name:
        _fail("cannot determine the dataset for this run; pass --dataset")
    tokenizer = _find_tokenizer()
    try:
        train_shard, val_shard = _build_sources(
            dataset_name, (meta.get("train_config") or {}).get("seq_len", 512), tokenizer
        )
    except FileNotFoundError as exc:
        _fail(str(exc))
    summary = resume_training(
        checkpoint,
        train_shard,
        val_shard,
        max_steps=steps,
        device=device,
        tokenizer_info={**tokenizer.info()},
    )
    typer.echo(json.dumps(summary, indent=2))


@train_app.command("instruct")
def train_instruct_cmd(
    data: str = typer.Option(..., "--data", help="Instruction JSONL."),
    config: Optional[str] = typer.Option(None, "--config"),
    preset: str = typer.Option("mini", help="Preset when no --config is given."),
    checkpoint: Optional[str] = typer.Option(None, "--checkpoint", help="Start from these weights."),
    run_name: Optional[str] = typer.Option(None, "--run-name"),
    steps: int = typer.Option(500, "--steps"),
    lr: float = typer.Option(1e-4, "--lr"),
    device: str = typer.Option("auto"),
) -> None:
    """Supervised instruction training with assistant-only loss masking."""
    from graile.training.supervised import train_instruct

    parsed = _load_experiment_or_presets(config, preset)
    model_config: ModelConfig = parsed["model"]
    train_config: TrainConfig = parsed["train"]
    train_config.max_steps = steps
    train_config.lr = lr
    train_config.run_name = run_name or "instruct"
    tokenizer = _find_tokenizer()
    resume = _resolve_checkpoint(checkpoint, None) if checkpoint else None
    try:
        summary = train_instruct(
            examples_path=paths.resolve(data),
            model_config=model_config,
            train_config=train_config,
            tokenizer=tokenizer,
            device=device,
            resume_from=resume,
        )
    except (ValueError, FileNotFoundError) as exc:
        _fail(str(exc))
    typer.echo(json.dumps(summary, indent=2))


@train_app.command("continual")
def train_continual_cmd(
    checkpoint: str = typer.Option(..., "--checkpoint", help="Current model checkpoint."),
    new_dataset: str = typer.Option(..., "--new-dataset", help="Dataset with new data."),
    replay_dataset: str = typer.Option(..., "--replay-dataset", help="Older data for replay."),
    steps: int = typer.Option(200, "--steps"),
    replay_fraction: float = typer.Option(0.15, "--replay-fraction"),
    lr: Optional[float] = typer.Option(None, "--lr"),
    run_dir: Optional[str] = typer.Option(None, "--run-dir"),
    auto_promote: bool = typer.Option(False, "--auto-promote"),
    max_regression: float = typer.Option(0.02, "--max-regression"),
    device: str = typer.Option("auto"),
) -> None:
    """Continue training on new data with replay, then gate promotion."""
    from graile.datasets.binshard import load_shard
    from graile.training.continual import train_continual
    from graile.training.checkpoint import load_checkpoint

    payload = load_checkpoint(paths.resolve(checkpoint))
    seq_len = (payload.get("train_config") or {}).get("seq_len", 512)
    tokenizer = _find_tokenizer((payload.get("tokenizer") or {}).get("path"))
    new_shard = load_shard(
        "train", dataset=new_dataset, seq_len=seq_len, expect_vocab=tokenizer.vocab_size
    )
    replay_shard = load_shard(
        "train", dataset=replay_dataset, seq_len=seq_len, expect_vocab=tokenizer.vocab_size
    )
    val_shard = load_shard(
        "val", dataset=replay_dataset, seq_len=seq_len, expect_vocab=tokenizer.vocab_size
    )
    result = train_continual(
        checkpoint_path=paths.resolve(checkpoint),
        new_source=new_shard,
        replay_source=replay_shard,
        val_source=val_shard,
        steps=steps,
        lr=lr,
        replay_fraction=replay_fraction,
        run_dir=paths.resolve(run_dir) if run_dir else None,
        device=device,
        max_regression=max_regression,
        auto_promote=auto_promote,
    )
    typer.echo(json.dumps(result, indent=2, default=str))


def _control(run: str, action: str) -> None:
    from graile.training.checkpoint import find_run_dir
    from graile.training.control import ControlChannel

    try:
        run_dir = find_run_dir(run)
    except FileNotFoundError as exc:
        _fail(str(exc))
    channel = ControlChannel(run_dir.name)
    channel.request(action)
    _ok(f"requested {action} for {run_dir.name}; it applies at the next step boundary")


@train_app.command("pause")
def train_pause(run: str = typer.Option(..., "--run")) -> None:
    """Ask a running training process to checkpoint and stop."""
    _control(run, "pause")


@train_app.command("stop")
def train_stop(run: str = typer.Option(..., "--run")) -> None:
    """Ask a running training process to checkpoint and exit."""
    _control(run, "stop")


@train_app.command("status")
def train_status(run: str = typer.Option(..., "--run")) -> None:
    """Show the latest metrics of a run."""
    from graile.training.checkpoint import find_run_dir, list_checkpoints
    from graile.training.metrics import load_metrics, summarize

    run_dir = find_run_dir(run)
    records = load_metrics(run_dir / "metrics.jsonl")
    summary = summarize(records)
    typer.echo(json.dumps(summary, indent=2))
    for info in list_checkpoints(run_dir)[-5:]:
        typer.echo(
            f"  {info.name:<20} step {info.step:>6}  tokens {human_count(info.tokens_seen):>8}"
            f"  {'val %.4f' % info.val_loss if info.val_loss else ''}"
        )


# --------------------------------------------------------------------------
# evaluation, generation, benchmarking
# --------------------------------------------------------------------------
@app.command("evaluate")
def evaluate_cmd(
    checkpoint: Optional[str] = typer.Option(None, "--checkpoint"),
    run: Optional[str] = typer.Option(None, "--run"),
    dataset: str = typer.Option(..., "--dataset", help="Tokenised dataset name."),
    split: str = typer.Option("val", help="val | test"),
    include_train: bool = typer.Option(
        True, help="Also measure continuation on training data (memorisation probe)."
    ),
    batches: int = typer.Option(20, "--batches"),
    samples: int = typer.Option(3, "--samples"),
    device: str = typer.Option("auto"),
) -> None:
    """Evaluate a checkpoint on held-out data and write a versioned report."""
    from graile.datasets.binshard import load_shard
    from graile.evaluation.runner import evaluate_model
    from graile.training.checkpoint import build_model_from_payload, load_checkpoint

    path = _resolve_checkpoint(checkpoint, run)
    payload = load_checkpoint(path)
    model = build_model_from_payload(payload)
    tokenizer = _find_tokenizer((payload.get("tokenizer") or {}).get("path"))
    seq_len = (payload.get("train_config") or {}).get("seq_len", 512)
    val_shard = load_shard(split, dataset=dataset, seq_len=seq_len)
    train_shard = load_shard("train", dataset=dataset, seq_len=seq_len) if include_train else None
    report = evaluate_model(
        model,
        tokenizer,
        val_shard,
        model_name=path.parent.name,
        checkpoint=str(path),
        step=int(payload.get("step", 0)),
        dataset=dataset,
        split=split,
        train_shard=train_shard,
        device=device,
        samples=samples,
        n_batches=batches,
        config=payload.get("model_config") or {},
    )
    written = report.save()
    for line in report.summary_lines():
        typer.echo(line)
    typer.echo("")
    for sample in report.samples:
        typer.echo(f"  > {sample['prompt']}")
        typer.echo(f"    {sample['completion'][:200]}")
    _ok(f"report: {written}")


@app.command("benchmark")
def benchmark_cmd(
    quick: bool = typer.Option(False, "--quick"),
    quantize: bool = typer.Option(
        False, "--quantize", help="Also benchmark dynamic INT8 against fp32."
    ),
    checkpoint: Optional[str] = typer.Option(None, "--checkpoint"),
    dataset: Optional[str] = typer.Option(None, "--dataset", help="Dataset for the INT8 loss check."),
) -> None:
    """Measure hardware throughput; optionally compare INT8 against fp32."""
    hardware_benchmark(quick=quick, device="auto", preset="mini")
    if not quantize:
        return
    from graile.datasets.binshard import load_shard
    from graile.optimization.quantize import evaluate_quantization

    if not dataset:
        _fail("--quantize needs --dataset (a tokenised dataset with a val split)")
    path = _resolve_checkpoint(checkpoint, None)
    shard = load_shard("val", dataset=dataset, seq_len=256)
    result = evaluate_quantization(path, shard)
    typer.echo(json.dumps(result, indent=2))


@app.command("generate")
def generate_cmd(
    prompt: str = typer.Option(..., "--prompt", "-p"),
    checkpoint: Optional[str] = typer.Option(None, "--checkpoint"),
    run: Optional[str] = typer.Option(None, "--run"),
    max_tokens: int = typer.Option(96, "--max-tokens"),
    temperature: float = typer.Option(0.8, "--temperature"),
    top_k: int = typer.Option(40, "--top-k"),
    top_p: float = typer.Option(0.95, "--top-p"),
    greedy: bool = typer.Option(False, "--greedy"),
    raw: bool = typer.Option(
        False, "--raw", help="Continue the prompt literally instead of applying the chat template."
    ),
    stop: Optional[list[str]] = typer.Option(None, "--stop"),
) -> None:
    """Generate text from a trained checkpoint."""
    from graile.inference.chat import format_prompt
    from graile.inference.engine import SamplingParams

    generator, _, tokenizer, _ = _load_generator(checkpoint, run, None)
    text = prompt if raw else format_prompt(prompt)
    params = SamplingParams(
        max_new_tokens=max_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        greedy=greedy,
        stop_sequences=tuple(stop or ()),
    )
    if not raw:
        typer.echo(text, nl=False)
    for chunk in generator.stream(text, params):
        typer.echo(chunk, nl=False)
    typer.echo("")


@app.command("chat")
def chat_cmd(
    checkpoint: Optional[str] = typer.Option(None, "--checkpoint"),
    run: Optional[str] = typer.Option(None, "--run"),
    system: str = typer.Option("", "--system", help="Override the system prompt."),
    max_tokens: int = typer.Option(160, "--max-tokens"),
    temperature: float = typer.Option(0.8, "--temperature"),
) -> None:
    """Interactive local chat. Type /exit to leave, /reset to clear history."""
    from graile.inference.chat import format_prompt
    from graile.inference.engine import SamplingParams

    generator, _, _, _ = _load_generator(checkpoint, run, None)
    history: list[dict[str, str]] = []
    typer.echo("Graile chat - /exit to quit, /reset to clear.")
    while True:
        try:
            line = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            typer.echo("")
            return
        if not line:
            continue
        if line in ("/exit", "/quit"):
            return
        if line == "/reset":
            history.clear()
            typer.echo("history cleared")
            continue
        history.append({"role": "user", "content": line})
        prompt = format_prompt(history, system=system or None)
        typer.echo("graile> ", nl=False)
        parts: list[str] = []
        for chunk in generator.stream(
            prompt, SamplingParams(max_new_tokens=max_tokens, temperature=temperature)
        ):
            typer.echo(chunk, nl=False)
            parts.append(chunk)
        typer.echo("")
        history.append({"role": "assistant", "content": "".join(parts)})


@app.command("serve", hidden=True)
def serve_cmd() -> None:
    """Start the local API (not part of this build)."""
    _fail(
        "the FastAPI service is not part of this build yet. This round delivers training, "
        "checkpointing, evaluation and generation; the API and dashboard land in the next "
        "round on the same foundation. See docs/ARCHITECTURE.md.",
        code=2,
    )


@app.command("dashboard", hidden=True)
def dashboard_cmd() -> None:
    """Open the web dashboard (not part of this build)."""
    _fail(
        "the React dashboard is not part of this build yet; see docs/ARCHITECTURE.md for the "
        "planned scope.",
        code=2,
    )


@app.command("presets")
def presets_cmd() -> None:
    """List the built-in model size presets."""
    for row in preset_table():
        typer.echo(
            f"{row['preset']:<8} {row['params']:>8} params  "
            f"{row['layers']:>2} layers, d_model {row['d_model']}, "
            f"{row['heads']} heads / {row['kv_heads']} kv, ctx {row['context']}, "
            f"vocab {row['vocab']}"
        )


def run() -> None:  # pragma: no cover - console entry point
    try:
        app()
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == "__main__":  # pragma: no cover
    run()
