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
feedback_app = typer.Typer(no_args_is_help=True, help="Export user preference pairs for DPO.")
memory_app = typer.Typer(no_args_is_help=True, help="Remember, recall and forget.")
knowledge_app = typer.Typer(no_args_is_help=True, help="Index your own files and search them.")
teacher_app = typer.Typer(no_args_is_help=True, help="Configure and test a local or remote teacher.")
app.add_typer(hardware_app, name="hardware")
app.add_typer(dataset_app, name="dataset")
app.add_typer(tokenizer_app, name="tokenizer")
app.add_typer(model_app, name="model")
app.add_typer(train_app, name="train")
app.add_typer(feedback_app, name="feedback")
app.add_typer(memory_app, name="memory")
app.add_typer(knowledge_app, name="knowledge")
app.add_typer(teacher_app, name="teacher")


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
    from graile.core.tokenizer_lookup import find_tokenizer
    from graile.tokenizer.vocab import Tokenizer

    if explicit:
        path = paths.resolve(explicit)
        if not path.exists():
            _fail(f"tokenizer not found: {path}")
        return Tokenizer.load(path)
    try:
        return Tokenizer.load(find_tokenizer())
    except FileNotFoundError:
        _fail(
            "no tokenizer found. Train one with `graile tokenizer train <text> "
            "--out models/tokenizer.json` or pass --tokenizer."
        )


def _checkpoint_tokenizer(payload: dict, explicit: Optional[str] = None) -> "object":
    from graile.training.checkpoint import validate_checkpoint_tokenizer

    tokenizer_info = payload.get("tokenizer")
    declared_path = (
        tokenizer_info.get("path") if isinstance(tokenizer_info, dict) else None
    )
    tokenizer = _find_tokenizer(explicit or declared_path)
    try:
        validate_checkpoint_tokenizer(payload, tokenizer)
    except ValueError as exc:
        _fail(str(exc))
    return tokenizer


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
    from graile.training.checkpoint import active_checkpoint, find_run_dir, latest_checkpoint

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
        selected = active_checkpoint(run_dir) or latest_checkpoint(run_dir)
        if selected is None:
            _fail(f"run {run_dir.name} has no checkpoints yet")
        return selected
    checkpoints = sorted(
        paths.checkpoints_dir().glob("*/active.json"), key=lambda p: p.stat().st_mtime, reverse=True
    )
    if checkpoints:
        pointer = json.loads(checkpoints[0].read_text(encoding="utf-8"))
        candidate = checkpoints[0].parent / f"{pointer['checkpoint']}.pt"
        if candidate.exists():
            return candidate
    _fail(
        "no active Graile checkpoint; evaluate a run and activate it with "
        "`graile model activate` or pass --checkpoint/--run."
    )


def _load_generator(
    checkpoint: Optional[str],
    run: Optional[str],
    threads: Optional[int],
    backend: Optional[str] = None,
):
    import os

    selected_backend = backend
    if selected_backend is None:
        selected_backend = (
            os.environ.get("GRAILE_CHAT_BACKEND", "graile")
            if checkpoint is None and run is None
            else "graile"
        )
    if selected_backend == "pretrained":
        if checkpoint or run:
            _fail("--backend pretrained cannot be combined with --checkpoint or --run")
        from graile.inference.pretrained import PretrainedGenerator

        generator = PretrainedGenerator.from_pretrained()
        return generator, generator.info(), generator.tokenizer, None
    if selected_backend != "graile":
        _fail("--backend must be 'graile' or 'pretrained'")

    from graile.inference.engine import Generator
    from graile.training.checkpoint import build_model_from_payload, load_checkpoint

    path = _resolve_checkpoint(checkpoint, run)
    payload = load_checkpoint(path)
    model = build_model_from_payload(payload)
    tokenizer = _checkpoint_tokenizer(payload)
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


@feedback_app.command("export")
def feedback_export_cmd(
    out: Optional[str] = typer.Option(
        None, "--out", help="Output JSONL path (default: datasets/processed/feedback-preferences.jsonl)."
    ),
    overwrite: bool = typer.Option(False, "--overwrite", help="Replace an existing output file."),
) -> None:
    """Export same-prompt like/unlike pairs for preference training."""
    from tempfile import NamedTemporaryFile

    from graile.storage.store import Store

    with Store() as store:
        pairs = store.preference_pairs()
    if not pairs:
        _fail("no matched preference pairs; like and unlike replies to the same prompt in Chat")

    target = (
        paths.resolve(out)
        if out is not None
        else paths.processed_dir() / "feedback-preferences.jsonl"
    )
    if target.exists() and not overwrite:
        _fail(f"{target} already exists; choose another --out path or pass --overwrite")

    lines = [json.dumps(item, ensure_ascii=False) for item in pairs]
    temporary: Path | None = None
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write("\n".join(lines) + "\n")
        temporary.replace(target)
    except OSError as exc:
        _fail(f"could not export feedback to {target}: {exc}")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    _ok(f"exported {len(lines)} preference pairs to {target}")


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
    preset: str = typer.Option("low", help="Preset to size the recommendation for."),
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
        "none",
        "--policy",
        help="none (default: nothing inspected) | open (detect, keep) | standard | strict",
    ),
    min_quality: Optional[float] = typer.Option(
        None, "--min-quality", help="Quality floor in [0, 1]; needs an inspecting policy."
    ),
    min_chars: Optional[int] = typer.Option(
        None, "--min-chars", help="Minimum document length; no gate under the default policy."
    ),
    languages: Optional[str] = typer.Option(
        None, help="Comma separated allowed languages, e.g. en,es."
    ),
    spam: Optional[bool] = typer.Option(
        None, "--spam/--no-spam", help="Spam heuristic; needs an inspecting policy."
    ),
    drop_secrets: bool = typer.Option(
        False, "--drop-secrets", help="Remove documents with credential-shaped strings (needs --policy open/standard/strict)."
    ),
    deduplicate: bool = typer.Option(
        False,
        "--dedupe/--no-dedupe",
        help="Merge exact/near duplicates (off by default: nothing is dropped).",
    ),
    dedupe_threshold: float = typer.Option(0.8, help="Near-duplicate Jaccard threshold."),
    train_ratio: float = typer.Option(0.98, help="Train split fraction."),
) -> None:
    """Clean, deduplicate and split a dataset into train/val/test JSONL.

    Nothing is inspected or removed by default: the policy is ``none``, so every
    document is written out exactly as it was read - no length gate, no language
    or spam check, no quality score, no credential or PII scan. Choose ``open``
    to detect and report those strings while keeping them, or ``standard`` /
    ``strict`` for opt-in data hygiene. ``--dedupe`` merges exact and near
    duplicates; that is redundancy, not a judgement about the text.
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
        deduplicate=deduplicate,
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
def dataset_validate(
    name: str = typer.Argument(..., help="Dataset name, shard prefix, or instruction JSONL."),
    clean_output: Optional[str] = typer.Option(
        None, "--clean-output", help="Write valid instruction rows to this new JSONL file."
    ),
) -> None:
    """Validate instruction JSONL or prepared dataset digests and splits."""
    import hashlib

    source = paths.resolve(name)
    if source.is_file():
        from graile.datasets.quality import validate_instruction_jsonl

        try:
            report = validate_instruction_jsonl(source, clean_output=clean_output)
        except (FileNotFoundError, ValueError) as exc:
            _fail(str(exc))
        typer.echo(json.dumps(report, indent=2))
        if report["rejected"]:
            _fail(f"{report['rejected']} of {report['rows']} instruction rows failed validation")
        _ok(f"{report['rows']} instruction rows passed validation")
        return

    if clean_output:
        _fail("--clean-output is available only when validating an instruction JSONL file")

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


@dataset_app.command("generate")
def dataset_generate(
    count: int = typer.Option(100, "--count", min=1, max=100_000, help="Target total examples in the output."),
    out: str = typer.Option(
        "datasets/processed/teacher-instructions.jsonl",
        "--out",
        help="Validated output JSONL path; interrupted runs resume from a .partial file.",
    ),
    categories: str = typer.Option(
        "language,mathematics,logic,programming,general_knowledge,conversation,instruction_following,tool_use",
        "--categories",
        help="Comma-separated generation categories.",
    ),
) -> None:
    """Generate, deduplicate, validate and locally checkpoint teacher examples."""
    from graile.teacher.adapter import TeacherAdapter, TeacherConfig
    from graile.teacher.dataset import generate_instruction_dataset

    try:
        adapter = TeacherAdapter(TeacherConfig.from_env())
    except (ValueError, RuntimeError, OSError) as exc:
        _fail(f"teacher configuration failed: {exc}")

    try:
        report = generate_instruction_dataset(
            adapter,
            paths.resolve(out),
            count=count,
            categories=tuple(item.strip() for item in categories.split(",") if item.strip()),
        )
    except (ValueError, RuntimeError, OSError) as exc:
        _fail(f"dataset generation failed: {exc}")
    finally:
        adapter.close()
    typer.echo(json.dumps(report, indent=2))
    _ok(
        f"validated {report['accepted']} examples; rejected {report['rejected']}; "
        f"output: {report['cleaned_path']}"
    )


@teacher_app.command("test")
def teacher_test(
    prompt: str = typer.Option(
        "Reply with a short greeting and identify yourself as the configured teacher.",
        "--prompt",
        help="Prompt to send to the configured teacher.",
    ),
) -> None:
    """Send a small test request to the configured teacher backend."""
    from graile.teacher.adapter import TeacherAdapter, TeacherConfig

    try:
        adapter = TeacherAdapter(TeacherConfig.from_env())
    except (ValueError, RuntimeError, OSError) as exc:
        _fail(f"teacher configuration failed: {exc}")
    try:
        response = adapter.generate(prompt)
        typer.echo(response)
        typer.echo(json.dumps(adapter.stats(), indent=2))
    except (ValueError, RuntimeError, OSError) as exc:
        _fail(f"teacher test failed: {exc}")
    finally:
        adapter.close()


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
    preset: str = typer.Option("low", help=f"One of: {', '.join(list_presets())}"),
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
    package: Optional[str] = typer.Option(
        None, "--package", help="Also write a portable .graile package here."
    ),
    include_training: bool = typer.Option(
        False,
        "--include-training",
        help="Put checkpoint.pt in the package so training can resume from it.",
    ),
) -> None:
    """Export weights as safetensors, and optionally one portable package."""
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

    if package or include_training:
        from graile.packaging import export_package

        try:
            built = export_package(
                path,
                paths.resolve(package) if package else None,
                include_training=include_training,
                name=path.parent.name,
            )
        except (FileNotFoundError, ValueError) as exc:
            _fail(str(exc))
        _ok(
            f"packaged {built['kind']} package: {built['path']} "
            f"({built['bytes'] / 1024**2:.1f} MB; digests in its manifest.json)"
        )


@model_app.command("import")
def model_import(
    package: str = typer.Argument(..., help="Portable .graile package."),
    name: Optional[str] = typer.Option(
        None, "--name", help="Local name for the imported model."
    ),
    run_dir: Optional[str] = typer.Option(
        None, "--run-dir", help="Checkpoint directory to install into."
    ),
) -> None:
    """Verify every digest in a package, then install it as a local run."""
    from graile.packaging import import_package

    try:
        imported = import_package(
            paths.resolve(package),
            name=name,
            run_dir=paths.resolve(run_dir) if run_dir else None,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        _fail(str(exc))
    _ok(
        f"imported {imported['kind']} package as run {imported['run']} "
        f"(step {imported['step']})"
    )
    typer.echo(f"checkpoint: {imported['checkpoint']}")
    if imported.get("tokenizer"):
        typer.echo(f"tokenizer : {imported['tokenizer']}")
    if imported.get("model_dir"):
        typer.echo(f"model dir : {imported['model_dir']}")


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
    preset: str = typer.Option("low", help="Preset when no --config is given."),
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


@train_app.command("stream")
def train_stream_cmd(
    dataset: Optional[str] = typer.Option(
        None, "--dataset", help="Prepared dataset name under datasets/processed."
    ),
    config: Optional[str] = typer.Option(None, "--config", help="Experiment YAML for a new run."),
    preset: Optional[str] = typer.Option(None, "--preset", help="Model preset for a new run."),
    tokenizer_path: Optional[str] = typer.Option(None, "--tokenizer"),
    run_name: Optional[str] = typer.Option(None, "--run-name"),
    run: Optional[str] = typer.Option(None, "--run", help="Resume a streaming run."),
    from_checkpoint: Optional[str] = typer.Option(
        None, "--from-checkpoint", help="Continue a checkpoint on the streaming dataset."
    ),
    replay_dataset: Optional[str] = typer.Option(
        None, "--replay-dataset", help="Tokenized dataset to replay while continuing a model."
    ),
    replay_fraction: float = typer.Option(0.15, "--replay-fraction"),
    steps: Optional[int] = typer.Option(
        None, "--steps", help="Training step target; additional steps with --from-checkpoint."
    ),
    batch_size: Optional[int] = typer.Option(None, "--batch-size"),
    seq_len: Optional[int] = typer.Option(None, "--seq-len"),
    lr: Optional[float] = typer.Option(None, "--lr"),
    device: str = typer.Option("auto"),
) -> None:
    """Train from prepared JSONL documents without writing tokenized shards."""
    from graile.datasets.streaming import JsonlStreamingBatchSource
    from graile.training.checkpoint import find_run_dir, latest_checkpoint, load_checkpoint
    from graile.training.pretrain import env_thread_limit, resume_training, train_pretrain

    if run and from_checkpoint:
        _fail("--run and --from-checkpoint cannot be used together")
    if steps is not None and steps < 1:
        _fail("--steps must be positive")

    if run:
        if any(
            value is not None
            for value in (config, preset, run_name, batch_size, seq_len, lr, replay_dataset)
        ):
            _fail(
                "--run cannot be combined with --config, --preset, --run-name, "
                "--batch-size, --seq-len, --lr, or --replay-dataset"
            )
        try:
            run_dir = find_run_dir(run)
            checkpoint = latest_checkpoint(run_dir)
            if checkpoint is None:
                _fail(f"run {run_dir.name} has no checkpoints yet")
            payload = load_checkpoint(checkpoint)
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            _fail(str(exc))

        dataset_info = payload.get("dataset") or {}
        if not isinstance(dataset_info, dict):
            _fail(f"run {run_dir.name} has invalid dataset metadata")
        dataset_kind = dataset_info.get("kind")
        if dataset_kind not in ("streaming", "continual"):
            _fail(f"run {run_dir.name} is not a streaming training run")
        if dataset and dataset != dataset_info.get("name"):
            _fail(f"run {run_dir.name} was trained on dataset {dataset_info.get('name')!r}")
        model_config = ModelConfig.from_dict(payload["model_config"], strict=False)
        train_config = TrainConfig.from_dict(payload["train_config"], strict=False)
        tokenizer = _checkpoint_tokenizer(payload, tokenizer_path)
        streaming_info = dataset_info.get("streaming", {})
        if dataset_kind == "continual" and not isinstance(streaming_info, dict):
            _fail(f"run {run_dir.name} is missing streaming dataset metadata")
        train_path_value = (
            streaming_info.get("train_path")
            if dataset_kind == "continual"
            else dataset_info.get("train_path")
        )
        val_path_value = (
            streaming_info.get("val_path")
            if dataset_kind == "continual"
            else dataset_info.get("val_path")
        )
        if not isinstance(train_path_value, str) or not isinstance(val_path_value, str):
            _fail(f"run {run_dir.name} is missing streaming dataset paths")
        train_path = Path(train_path_value)
        val_path = Path(val_path_value)
        if tokenizer.vocab_size != model_config.vocab_size:
            _fail("tokenizer vocabulary does not match the streaming run's model")
        if steps is not None and steps <= int(payload.get("step", 0)):
            _fail(f"--steps must be greater than the checkpoint step {payload.get('step', 0)}")
        try:
            streaming_train = JsonlStreamingBatchSource(
                train_path, tokenizer, train_config.seq_len, seed=train_config.seed
            )
            val_source = JsonlStreamingBatchSource(
                val_path, tokenizer, train_config.seq_len, seed=train_config.seed + 1
            )
            if dataset_kind == "continual":
                from graile.datasets.binshard import PackedShard
                from graile.training.continual import MixedBatchSource

                replay_path = streaming_info.get("replay_path")
                if not isinstance(replay_path, str):
                    _fail(f"run {run_dir.name} is missing its replay shard path")
                replay_source = PackedShard(
                    replay_path,
                    seq_len=train_config.seq_len,
                    seed=train_config.seed,
                    expect_tokenizer=tokenizer.fingerprint(),
                    expect_vocab=model_config.vocab_size,
                )
                train_source = MixedBatchSource(
                    streaming_train,
                    replay_source,
                    replay_fraction=float(dataset_info["replay_fraction"]),
                    seed=train_config.seed,
                )
            else:
                train_source = streaming_train
            env_thread_limit()
            summary = resume_training(
                checkpoint,
                train_source,
                val_source,
                max_steps=steps,
                device=device,
                tokenizer_info=tokenizer.info(),
            )
        except (ValueError, FileNotFoundError, RuntimeError) as exc:
            _fail(str(exc))
    elif from_checkpoint:
        if any(
            value is not None
            for value in (config, preset, run_name, batch_size, seq_len)
        ):
            _fail(
            "--from-checkpoint cannot be combined with --config, --preset, "
            "--run-name, --batch-size, or --seq-len"
            )
        if not dataset:
            _fail("--dataset is required when streaming from a checkpoint")
        if not replay_dataset:
            _fail("--replay-dataset is required when streaming from a checkpoint")
        from graile.datasets.binshard import load_shard
        from graile.training.checkpoint import load_checkpoint
        from graile.training.continual import train_continual

        try:
            checkpoint = _resolve_checkpoint(from_checkpoint, None)
            payload = load_checkpoint(checkpoint)
            model_config = ModelConfig.from_dict(payload["model_config"], strict=False)
            train_config = TrainConfig.from_dict(payload["train_config"], strict=False)
            tokenizer = _checkpoint_tokenizer(payload, tokenizer_path)
            dataset_dir = paths.processed_dir() / dataset
            train_path = dataset_dir / "train.jsonl"
            val_path = dataset_dir / "val.jsonl"
            if not train_path.is_file() or not val_path.is_file():
                    _fail(f"prepared dataset {dataset!r} must contain train.jsonl and val.jsonl")
            train_source = JsonlStreamingBatchSource(
                    train_path, tokenizer, train_config.seq_len, seed=train_config.seed
                )
            val_source = JsonlStreamingBatchSource(
                    val_path, tokenizer, train_config.seq_len, seed=train_config.seed + 1
                )
            replay_source = load_shard(
            "train",
            dataset=replay_dataset,
            seq_len=train_config.seq_len,
            seed=train_config.seed,
            expect_tokenizer=tokenizer.fingerprint(),
            expect_vocab=model_config.vocab_size,
            )
            env_thread_limit()
            result = train_continual(
            checkpoint_path=checkpoint,
            new_source=train_source,
            replay_source=replay_source,
            val_source=val_source,
            steps=steps if steps is not None else 1000,
            lr=lr,
            replay_fraction=replay_fraction,
            device=device,
            auto_promote=False,
            )
        except (ValueError, FileNotFoundError, RuntimeError) as exc:
            _fail(str(exc))
        typer.echo(json.dumps(result, indent=2))
        _ok(f"candidate checkpoint: {result.get('candidate')}")
        return
    else:
        if not dataset:
            _fail("--dataset is required for a new streaming run")
        if replay_dataset:
            _fail("--replay-dataset requires --from-checkpoint")
        parsed = _load_experiment_or_presets(config, preset)
        model_config = parsed["model"]
        train_config = parsed["train"]
        tokenizer = _find_tokenizer(tokenizer_path)
        if model_config.vocab_size != tokenizer.vocab_size:
            _fail(
                f"model vocabulary {model_config.vocab_size} does not match tokenizer "
                f"vocabulary {tokenizer.vocab_size}"
            )
        for attr, value in (
            ("max_steps", steps),
            ("micro_batch_size", batch_size),
            ("seq_len", seq_len),
            ("lr", lr),
            ("run_name", run_name),
        ):
            if value is not None:
                setattr(train_config, attr, value)
        if train_config.seq_len > model_config.max_seq_len:
            _fail(
                f"seq_len {train_config.seq_len} exceeds model context {model_config.max_seq_len}"
            )
        dataset_dir = paths.processed_dir() / dataset
        train_path = dataset_dir / "train.jsonl"
        val_path = dataset_dir / "val.jsonl"
        if not train_path.is_file() or not val_path.is_file():
            _fail(f"prepared dataset {dataset!r} must contain train.jsonl and val.jsonl")
        dataset_info = {
            "kind": "streaming",
            "name": dataset,
            "train_path": str(train_path.resolve()),
            "val_path": str(val_path.resolve()),
        }
        try:
            train_source = JsonlStreamingBatchSource(
                train_path, tokenizer, train_config.seq_len, seed=train_config.seed
            )
            val_source = JsonlStreamingBatchSource(
                val_path, tokenizer, train_config.seq_len, seed=train_config.seed + 1
            )
            env_thread_limit()
            summary = train_pretrain(
                model_config=model_config,
                train_config=train_config,
                train_source=train_source,
                val_source=val_source,
                tokenizer_info={**tokenizer.info(), "path": str(tokenizer_path or "")},
                dataset_info=dataset_info,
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
    weakness_report: Optional[str] = typer.Option(
        None,
        "--weakness-report",
        help=(
            "Task report JSON from `graile tasks --out`; emphasizes weak categories "
            "when the instruction rows have matching category fields."
        ),
    ),
    config: Optional[str] = typer.Option(None, "--config"),
    preset: str = typer.Option("low", help="Preset when no --config is given."),
    checkpoint: Optional[str] = typer.Option(None, "--checkpoint", help="Start from these weights."),
    run_name: Optional[str] = typer.Option(None, "--run-name"),
    steps: int = typer.Option(
        5000, "--steps", help="Fine-tuning steps after the starting checkpoint (default: 5000)."
    ),
    lr: float = typer.Option(1e-4, "--lr"),
    device: str = typer.Option("auto"),
) -> None:
    """Supervised instruction training with assistant-only loss masking."""
    from graile.training.supervised import category_weights_from_report, train_instruct

    category_weights = None
    if weakness_report:
        report_path = paths.resolve(weakness_report)
        try:
            report_data = json.loads(report_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            _fail(f"weakness report not found: {report_path}")
        except json.JSONDecodeError as exc:
            _fail(f"invalid weakness report: {exc}")
        report_checkpoint = (
            report_data.get("checkpoint") if isinstance(report_data, dict) else None
        )
        if isinstance(report_data, dict) and "checkpoint" in report_data and not report_checkpoint:
            _fail("weakness report is not tied to a Graile checkpoint")
        if report_checkpoint and not checkpoint:
            _fail("pass the matching --checkpoint used to produce the weakness report")
        if (
            report_checkpoint
            and checkpoint
            and paths.resolve(str(report_checkpoint)) != paths.resolve(checkpoint)
        ):
            _fail(
                "weakness report was measured on a different checkpoint; "
                "rerun `graile tasks --out` for the checkpoint used by this training run"
            )
        try:
            category_weights = category_weights_from_report(report_data)
        except ValueError as exc:
            _fail(f"invalid weakness report: {exc}")
    checkpoint_path = _resolve_checkpoint(checkpoint, None) if checkpoint else None
    checkpoint_payload = None
    if checkpoint_path is not None:
        from graile.training.checkpoint import load_checkpoint

        try:
            checkpoint_payload = load_checkpoint(checkpoint_path)
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            _fail(str(exc))

    if config:
        parsed = _load_experiment_or_presets(config, preset)
    elif checkpoint_payload is not None:
        try:
            model_config = ModelConfig.from_dict(checkpoint_payload["model_config"], strict=False)
            train_config = TrainConfig.from_dict(
                checkpoint_payload.get("train_config") or {}, strict=False
            )
        except (KeyError, TypeError, ValueError) as exc:
            _fail(f"checkpoint has no usable training configuration: {exc}")
        parsed = {"model": model_config, "train": train_config}
    else:
        parsed = _load_experiment_or_presets(config, preset)

    model_config: ModelConfig = parsed["model"]
    train_config: TrainConfig = parsed["train"]
    starting_step = int(checkpoint_payload.get("step", 0)) if checkpoint_payload else 0
    train_config.max_steps = starting_step + steps
    train_config.lr = lr
    train_config.run_name = run_name or "instruct"
    tokenizer_path = (
        (checkpoint_payload.get("tokenizer") or {}).get("path")
        if checkpoint_payload is not None
        else None
    )
    tokenizer = (
        _checkpoint_tokenizer(checkpoint_payload)
        if checkpoint_payload is not None
        else _find_tokenizer(tokenizer_path)
    )
    try:
        summary = train_instruct(
            examples_path=paths.resolve(data),
            model_config=model_config,
            train_config=train_config,
            tokenizer=tokenizer,
            device=device,
            resume_from=checkpoint_path,
            category_weights=category_weights,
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
    tokenizer = _checkpoint_tokenizer(payload)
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


@train_app.command("preference")
def train_preference_cmd(
    pairs: str = typer.Option(
        ..., "--pairs", help="JSONL of prompt/chosen/rejected rows."
    ),
    checkpoint: str = typer.Option(
        ..., "--checkpoint", help="Policy checkpoint to start from."
    ),
    steps: int = typer.Option(40, "--steps"),
    beta: float = typer.Option(0.1, "--beta"),
    lr: float = typer.Option(5e-5, "--lr"),
    seq_len: int = typer.Option(256, "--seq-len"),
    run_name: str = typer.Option("preference", "--run-name"),
    out_dir: Optional[str] = typer.Option(None, "--out-dir"),
    tokenizer_path: Optional[str] = typer.Option(None, "--tokenizer"),
    device: str = typer.Option("auto"),
    eval_every: int = typer.Option(10, "--eval-every"),
    seed: int = typer.Option(1337, "--seed"),
) -> None:
    """Preference optimisation (stage F) on chosen/rejected answers."""
    from graile.training.checkpoint import load_checkpoint
    from graile.training.preference import train_preference

    payload = load_checkpoint(paths.resolve(checkpoint))
    declared = tokenizer_path or (payload.get("tokenizer") or {}).get("path")
    tokenizer = _checkpoint_tokenizer(
        payload,
        declared if declared and paths.resolve(declared).exists() else None,
    )
    try:
        summary = train_preference(
            paths.resolve(pairs),
            checkpoint=paths.resolve(checkpoint),
            tokenizer=tokenizer,
            steps=steps,
            lr=lr,
            beta=beta,
            seq_len=seq_len,
            run_name=run_name,
            out_dir=paths.resolve(out_dir) if out_dir else None,
            device=device,
            eval_every=eval_every,
            seed=seed,
        )
    except (ValueError, FileNotFoundError) as exc:
        _fail(str(exc))
    typer.echo(json.dumps(summary, indent=2))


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
    tokenizer = _checkpoint_tokenizer(payload)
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


@app.command("tasks")
def tasks_cmd(
    checkpoint: Optional[str] = typer.Option(None, "--checkpoint"),
    run: Optional[str] = typer.Option(None, "--run"),
    set_name: str = typer.Option(
        "all", "--set", help="chat | arithmetic | code | instruction | all"
    ),
    max_new_tokens: int = typer.Option(24, "--max-tokens"),
    limit: Optional[int] = typer.Option(
        None, "--limit", help="Maximum number of tasks to run in total."
    ),
    contamination_dataset: Optional[str] = typer.Option(
        None,
        "--contamination",
        help="Prepared dataset to check the task prompts against.",
    ),
    out: Optional[str] = typer.Option(
        None, "--out", help="Write task-set results as JSON for curriculum weighting."
    ),
    history: bool = typer.Option(
        False, "--history", help="Append this check to the intelligence history."
    ),
    history_path: Optional[str] = typer.Option(
        None, "--history-path", help="JSONL path for the intelligence history."
    ),
    compare: bool = typer.Option(
        False, "--compare", help="Show the change from the previous check."
    ),
) -> None:
    """Score the local Graile student and optionally check contamination."""
    from graile.datasets.binshard import iter_processed_texts
    from graile.evaluation.tasks import (
        CONTAMINATION_TOKENS,
        contamination,
        evaluate_task_sets,
        select_tasks,
    )

    generator, _, tokenizer, selected_checkpoint = _load_generator(
        checkpoint, run, None, backend="graile"
    )
    sets = None if set_name == "all" else (set_name,)
    try:
        reports = evaluate_task_sets(
            generator,
            sets=sets,
            max_new_tokens=max_new_tokens,
            limit=limit,
        )
    except ValueError as exc:
        _fail(str(exc))
    for report in reports:
        _ok(
            f"{report['set']}: {report['correct']}/{report['tasks']} "
            f"({report['accuracy']:.1%})"
        )
        for result in report["results"]:
            if not result["correct"]:
                typer.echo(
                    f"  miss: {result['prompt']} -> {str(result['generated'])[:80]!r}"
                )
    from graile.evaluation.history import append_history, change, read_history, summarise

    record = summarise(
        reports,
        checkpoint=selected_checkpoint,
        run=run
        or (selected_checkpoint.parent.name if selected_checkpoint is not None else None),
        task_set=set_name,
    )
    if history or history_path:
        target = append_history(record, history_path)
        _ok(
            f"intelligence: {record['overall']['correct']}/{record['overall']['tasks']} "
            f"({record['overall']['accuracy']:.1%}) -> {target}"
        )
    if compare:
        delta = change(read_history(history_path, limit=2))
        if delta is None:
            _info("no previous intelligence record to compare")
        else:
            _ok(f"change since previous check: {delta:+.1%}")
    if contamination_dataset:
        processed = paths.processed_dir() / contamination_dataset / "train.jsonl"
        if not processed.exists():
            _fail(f"no processed split at {processed}")
        hits = contamination(
            select_tasks(sets), iter_processed_texts(processed), tokenizer
        )
        if hits:
            typer.echo(json.dumps(hits, indent=2))
            _fail(
                f"{len(hits)} task prompt(s) already appear in "
                f"{contamination_dataset}; the accuracy above is not held out"
            )
        _ok(
            f"no task prompt shares {CONTAMINATION_TOKENS} tokens with "
            f"{contamination_dataset}"
        )
    if out:
        report_path = paths.resolve(out)
        if report_path.exists():
            _fail(f"report already exists: {report_path}; choose another --out path")
        report_data = {
            "checkpoint": str(selected_checkpoint) if selected_checkpoint else None,
            "task_set": set_name,
            "summary": record,
            "reports": reports,
        }
        try:
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(
                json.dumps(report_data, indent=2) + "\n", encoding="utf-8"
            )
        except OSError as exc:
            _fail(f"could not write task report to {report_path}: {exc}")
        _ok(f"task report: {report_path}")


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
    hardware_benchmark(quick=quick, device="auto", preset="low")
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
    backend: Optional[str] = typer.Option(
        None, "--backend", help="Inference backend: pretrained or graile."
    ),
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

    generator, _, tokenizer, _ = _load_generator(checkpoint, run, None, backend)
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
    backend: Optional[str] = typer.Option(
        None, "--backend", help="Inference backend: pretrained or graile."
    ),
    system: str = typer.Option("", "--system", help="Override the system prompt."),
    max_tokens: int = typer.Option(160, "--max-tokens"),
    temperature: float = typer.Option(0.8, "--temperature"),
    context: bool = typer.Option(
        True,
        "--context/--no-context",
        help="Add recalled memories and indexed passages to the prompt.",
    ),
) -> None:
    """Interactive local chat. Type /exit to leave, /reset to clear history."""
    from graile.inference.chat import format_prompt, system_with_context
    from graile.inference.engine import SamplingParams
    from graile.storage.store import Store
    from graile.tools.calculator import CalculatorError, try_calculate_prompt
    from graile.tools.dates import DateTimeToolError, try_datetime_prompt
    from graile.tools.units import UnitConversionError, try_convert_prompt

    generator, _, _, _ = _load_generator(checkpoint, run, None, backend)
    store = Store() if context else None
    history: list[dict[str, str]] = []
    typer.echo("Graile chat - /exit to quit, /reset to clear.")
    try:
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
            try:
                conversion = try_convert_prompt(line)
            except UnitConversionError as exc:
                reply = f"I couldn't safely convert those units: {exc}."
                _info("tool: local unit conversion (verification failed)")
            else:
                reply = conversion.answer if conversion is not None else ""
                if conversion is not None:
                    _info("tool: local unit conversion (exact conversion)")
            if not reply:
                try:
                    date_result = try_datetime_prompt(line)
                except DateTimeToolError as exc:
                    reply = f"I couldn't safely calculate that date: {exc}."
                    _info("tool: local date/time (verification failed)")
                else:
                    reply = date_result.answer if date_result is not None else ""
                    if date_result is not None:
                        _info("tool: local date/time (deterministic result)")
            if not reply:
                try:
                    calculation = try_calculate_prompt(line)
                except CalculatorError as exc:
                    reply = f"I couldn't safely evaluate that expression: {exc}."
                    _info("tool: local calculator (verification failed)")
                else:
                    reply = calculation.answer if calculation is not None else ""
                    if calculation is not None:
                        _info("tool: local calculator (exact arithmetic)")
            if not reply:
                base = system or None
                if store is not None:
                    items = store.context_for(line)
                    if items:
                        _info(f"context: {len(items)} passage(s) and memory(ies)")
                    base = system_with_context(items, base)
                prompt = format_prompt(history, system=base)
                typer.echo("graile> ", nl=False)
                parts: list[str] = []
                for chunk in generator.stream(
                    prompt, SamplingParams(max_new_tokens=max_tokens, temperature=temperature)
                ):
                    typer.echo(chunk, nl=False)
                    parts.append(chunk)
                typer.echo("")
                reply = "".join(parts)
            else:
                typer.echo(f"graile> {reply}")
            history.append({"role": "assistant", "content": reply})
    finally:
        if store is not None:
            store.close()


@app.command("serve")
def serve_cmd(
    host: str = typer.Option(
        "127.0.0.1", "--host", help="Bind address; remote binds require --allow-remote."
    ),
    port: int = typer.Option(8765, "--port", help="Port to serve on."),
    allow_remote: bool = typer.Option(
        False, "--allow-remote", help="Allow remote access (requires TLS and password auth)."
    ),
    set_password: bool = typer.Option(
        False, "--set-password", help="Set or replace the service password, then exit."
    ),
    no_auth: bool = typer.Option(
        False, "--no-auth", help="No password; loopback only, for local scripts."
    ),
    open_browser: bool = typer.Option(
        False, "--open", help="Open the dashboard in a browser once it is up."
    ),
    tls_cert: Optional[str] = typer.Option(
        None, "--tls-cert", help="PEM certificate; serves https together with --tls-key."
    ),
    tls_key: Optional[str] = typer.Option(
        None, "--tls-key", help="PEM private key; serves https together with --tls-cert."
    ),
) -> None:
    """Run the API and dashboard."""
    from graile.service.auth import Credentials

    remote_bind = host not in ("127.0.0.1", "localhost", "::1")
    if remote_bind and not allow_remote:
        _fail(f"refusing to bind {host} without --allow-remote")
    if remote_bind and (not tls_cert or not tls_key):
        _fail("remote access requires both --tls-cert and --tls-key")
    if remote_bind and no_auth:
        _fail("remote access requires password authentication; --no-auth is loopback-only")
    if bool(tls_cert) != bool(tls_key):
        _fail("--tls-cert and --tls-key must be given together")
    certificate = paths.resolve(tls_cert) if tls_cert else None
    private_key = paths.resolve(tls_key) if tls_key else None
    if certificate is not None and not certificate.exists():
        _fail(f"TLS certificate not found: {certificate}")
    if private_key is not None and not private_key.exists():
        _fail(f"TLS private key not found: {private_key}")
    scheme = "https" if certificate is not None else "http"
    credentials = Credentials()
    if set_password:
        first = typer.prompt("new service password", hide_input=True)
        second = typer.prompt("repeat it", hide_input=True)
        if first != second:
            _fail("the two passwords differ")
        try:
            credentials.set_password(first)
        except (ValueError, RuntimeError) as exc:
            _fail(str(exc))
        _ok(f"password set in {credentials.path} (Argon2id hash, mode 0600)")
        return
    if not credentials.has_password() and not no_auth:
        _fail(
            "no service password is set. Run `graile serve --set-password` once, "
            "or pass --no-auth for loopback-only scripts."
        )
    try:
        import uvicorn

        from graile.service.app import create_app, dashboard_dist
    except ImportError as exc:
        _fail(
            f"the service needs fastapi, uvicorn and argon2-cffi ({exc}). "
            "Run ./install.sh or install requirements-cpu.txt."
        )
    if not (dashboard_dist() / "index.html").exists():
        _info(
            "the dashboard is not built; the API still runs. Build it with: "
            "cd frontend && npm install && npm run build"
        )
    application = create_app(
        require_auth=not no_auth,
        credentials=credentials,
        bind_address=host,
    )
    _ok(
        f"graile {__version__} on {scheme}://{host}:{port} "
        f"(auth: {'off' if no_auth else 'password'}, "
        f"bind: {'remote' if remote_bind else 'loopback'})"
    )
    if open_browser:
        import threading
        import webbrowser

        threading.Timer(
            1.2, lambda: webbrowser.open(f"{scheme}://{host}:{port}/")
        ).start()
    uvicorn.run(
        application,
        host=host,
        port=port,
        log_level="info",
        ssl_certfile=str(certificate) if certificate is not None else None,
        ssl_keyfile=str(private_key) if private_key is not None else None,
    )


@app.command("dashboard")
def dashboard_cmd(
    port: int = typer.Option(8765, "--port"),
    tls_cert: Optional[str] = typer.Option(None, "--tls-cert"),
    tls_key: Optional[str] = typer.Option(None, "--tls-key"),
) -> None:
    """Serve the API and open the React dashboard in a browser."""
    serve_cmd(
        host="127.0.0.1",
        port=port,
        set_password=False,
        no_auth=False,
        open_browser=True,
        tls_cert=tls_cert,
        tls_key=tls_key,
    )


@app.command("backup")
def backup_cmd(
    out: Optional[str] = typer.Option(None, "--out", help="Destination .db file."),
) -> None:
    """Write a consistent copy of the SQLite database."""
    from graile.storage import db

    written = db.backup(paths.resolve(out) if out else None)
    _ok(f"backup: {written} ({written.stat().st_size / 1024**2:.1f} MB)")


# --------------------------------------------------------------------------
# memory
# --------------------------------------------------------------------------
@memory_app.command("add")
def memory_add(
    text: str = typer.Argument(..., help="The fact, preference or note to keep."),
    kind: str = typer.Option("note", help="note | preference | fact | project"),
    importance: float = typer.Option(0.5, "--importance", min=0.0, max=1.0),
) -> None:
    """Store one memory in the local database."""
    from graile.storage.store import Store

    with Store() as store:
        try:
            memory = store.add_memory(
                text, kind=kind, importance=importance, source="cli"
            )
        except ValueError as exc:
            _fail(str(exc))
    _ok(
        f"remembered #{memory['id']} ({memory['kind']}, "
        f"importance {memory['importance']:.2f})"
    )


@memory_app.command("list")
def memory_list(
    limit: int = typer.Option(50, "--limit"),
    kind: Optional[str] = typer.Option(None, "--kind"),
) -> None:
    """List stored memories, most important first."""
    from graile.storage.store import Store

    with Store() as store:
        memories = store.list_memories(limit=limit, kind=kind)
    if not memories:
        _info("no memories yet; add one with `graile memory add ...`")
        return
    for memory in memories:
        typer.echo(
            f"  #{memory['id']:<5} {memory['kind']:<10} "
            f"{memory['importance']:.2f}  {_one_line(memory['text'])}"
        )


@memory_app.command("search")
def memory_search(
    query: str = typer.Argument(..., help="Words to recall by."),
    limit: int = typer.Option(6, "--limit"),
) -> None:
    """Recall memories that share words with the question."""
    from graile.storage.store import Store

    with Store() as store:
        memories = store.search_memories(query, limit=limit)
    if not memories:
        _info("nothing recalled; the memory shares no words with that query")
        return
    for memory in memories:
        typer.echo(
            f"  {memory['score']:.3f}  {memory['kind']:<10} "
            f"{_one_line(memory['text'])}"
        )


@memory_app.command("forget")
def memory_forget(memory_id: int = typer.Argument(..., help="Memory id.")) -> None:
    """Delete one memory."""
    from graile.storage.store import Store

    with Store() as store:
        removed = store.forget_memory(memory_id)
    if not removed:
        _fail(f"no memory #{memory_id}")
    _ok(f"forgot #{memory_id}")


@memory_app.command("consolidate")
def memory_consolidate(
    conversation: Optional[int] = typer.Option(
        None, "--conversation", help="Conversation id; default every long one."
    ),
    min_messages: int = typer.Option(4, "--min-messages"),
) -> None:
    """Fold a conversation into one memory (extractive, not a model summary)."""
    from graile.storage.store import Store

    with Store() as store:
        if conversation is None:
            memories = store.consolidate_all(min_messages=min_messages)
        else:
            memory = store.consolidate_conversation(conversation)
            if memory is None:
                _fail(f"conversation #{conversation} has too little to consolidate")
            memories = [memory]
    if not memories:
        _info("nothing to consolidate; conversations are shorter than --min-messages")
        return
    for memory in memories:
        _ok(f"memory #{memory['id']} from {memory['source']}")


def _one_line(text: str, width: int = 90) -> str:
    flattened = " ".join(text.split())
    return flattened if len(flattened) <= width else flattened[: width - 1] + "…"


# --------------------------------------------------------------------------
# knowledge (retrieval index over your own files)
# --------------------------------------------------------------------------
@knowledge_app.command("ingest")
def knowledge_ingest(
    files: list[str] = typer.Argument(..., help="Files or directories to index."),
) -> None:
    """Index files into the local BM25 index. Nothing is filtered."""
    from graile.storage.store import Store

    with Store() as store:
        for entry in files:
            try:
                written = store.ingest(paths.resolve(entry))
            except FileNotFoundError as exc:
                _fail(str(exc))
            except ValueError as exc:
                _fail(str(exc))
            if not written:
                _info(f"{entry}: no supported files found")
                continue
            _ok(
                f"{entry}: {len(written)} documents, "
                f"{sum(item['chunks'] for item in written)} passages indexed"
            )
        stats = store.knowledge_stats()
    _info(
        f"index: {stats['documents']} documents, {stats['chunks']} passages, "
        f"{stats['unique_terms']} terms"
    )


@knowledge_app.command("list")
def knowledge_list() -> None:
    """List indexed documents."""
    from graile.storage.store import Store

    with Store() as store:
        documents = store.documents()
    if not documents:
        _info("nothing indexed yet; use `graile knowledge ingest <path>`")
        return
    for document in documents:
        typer.echo(
            f"  #{document['id']:<5} {document['chunks']:>4} passages  "
            f"{document['bytes'] / 1024:>8.1f} KB  {document['path']}"
        )


@knowledge_app.command("search")
def knowledge_search(
    query: str = typer.Argument(..., help="Words to search for."),
    limit: int = typer.Option(6, "--limit"),
) -> None:
    """Search the index. BM25 ranks passages; nothing is rewritten."""
    from graile.storage.store import Store

    with Store() as store:
        hits = store.search_knowledge(query, limit=limit)
    if not hits:
        _info("no passage matched; index something first or change the words")
        return
    for hit in hits:
        typer.echo(f"  {hit['score']:.3f}  {hit['title']} #{hit['ordinal']}")
        typer.echo(f"    {_one_line(hit['text'], width=100)}")


@knowledge_app.command("evaluate")
def knowledge_evaluate(
    labels: str = typer.Option(..., "--labels", help="JSONL of question/source labels."),
    limit: int = typer.Option(5, "--limit", help="How many passages to score per question."),
) -> None:
    """Measure recall@k and MRR on your labelled question set."""
    from graile.knowledge.evaluate import evaluate_retrieval, load_labels
    from graile.storage.store import Store

    try:
        labelled = load_labels(paths.resolve(labels))
    except (FileNotFoundError, ValueError) as exc:
        _fail(str(exc))
    with Store() as store:
        try:
            report = evaluate_retrieval(store.knowledge, labelled, k=limit)
        except ValueError as exc:
            _fail(str(exc))
    summary = {key: value for key, value in report.items() if key != "misses"}
    typer.echo(json.dumps(summary, indent=2))
    for miss in report["misses"]:
        returned = ", ".join(miss["returned"]) or "nothing"
        typer.echo(f"  miss: {miss['question']} -> {returned}")
    _ok(
        f"recall@{limit} {report['recall_at_k']:.1%}, MRR {report['mrr']:.3f} "
        f"on {report['questions']} labelled questions"
    )


@knowledge_app.command("forget")
def knowledge_forget(document_id: int = typer.Argument(..., help="Document id.")) -> None:
    """Remove one document and its passages from the index."""
    from graile.storage.store import Store

    with Store() as store:
        removed = store.forget_document(document_id)
    if not removed:
        _fail(f"no document #{document_id}")
    _ok(f"removed document #{document_id} from the index")


@knowledge_app.command("stats")
def knowledge_stats() -> None:
    """Show index counts."""
    from graile.storage.store import Store

    with Store() as store:
        stats = store.knowledge_stats()
    for key, value in stats.items():
        typer.echo(f"  {key:<18} {value}")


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
