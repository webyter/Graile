"""Portable Graile packages: one file with weights, config and tokenizer.

Two kinds, both a plain zip so any tool can look inside:

* **inference package** - ``weights.safetensors``, ``config.json`` and
  ``tokenizer.json``: enough to generate, nothing to resume;
* **training package** - the same plus ``checkpoint.pt``, which carries the
  optimiser, scheduler and RNG state, so training resumes exactly.

``manifest.json`` lists every member with its size and SHA-256. Import checks
each digest *before* anything is written into the Graile home, so a package
that was cut short or altered is refused instead of half-installed.

Why a zip rather than a custom format: it is inspectable with tools the user
already has, and the checksums in the manifest are what the import trusts, not
the zip's own CRC.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

from graile import __version__
from graile.core import paths
from graile.core.config import ModelConfig
from graile.core.logging import get_logger
from graile.training.checkpoint import (
    CHECKPOINT_FORMAT,
    CHECKPOINT_VERSION,
    build_model_from_payload,
    export_safetensors,
    load_checkpoint,
    model_from_safetensors,
    save_checkpoint,
    set_active,
)

log = get_logger(__name__)

PACKAGE_FORMAT = "graile-package"
PACKAGE_VERSION = 1
MANIFEST = "manifest.json"
WEIGHTS = "weights.safetensors"
CONFIG = "config.json"
TOKENIZER = "tokenizer.json"
TRAINING = "checkpoint.pt"
SUFFIX = ".graile"


def _digest(path: Path, chunk: int = 1 << 20) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(chunk):
            hasher.update(block)
    return hasher.hexdigest()


def _safe_name(label: str) -> str:
    safe = "".join(char if char.isalnum() or char in "-_." else "-" for char in label)
    return safe.strip("-") or "imported"


def _tokenizer_path(payload: dict[str, Any]) -> Path:
    """Find the tokenizer a checkpoint was trained with.

    The search is shared with the CLI and the service, so all three agree on
    where a tokenizer lives. A package without a tokenizer would fail on
    import, so this raises instead of writing one.
    """
    from graile.core.tokenizer_lookup import find_tokenizer

    declared = (payload.get("tokenizer") or {}).get("path")
    try:
        return find_tokenizer(declared)
    except FileNotFoundError as exc:
        raise ValueError(
            "the checkpoint has no reachable tokenizer; train one with "
            "`graile tokenizer train` or pass its path through the checkpoint"
        ) from exc


def export_package(
    checkpoint: str | Path,
    target: str | Path | None = None,
    *,
    include_training: bool = False,
    name: str | None = None,
    notes: str = "",
) -> dict[str, Any]:
    """Write one portable package from a checkpoint.

    ``include_training`` adds the checkpoint itself, which is the difference
    between "run this model" and "continue training it".
    """
    source = Path(checkpoint)
    payload = load_checkpoint(source)
    model = build_model_from_payload(payload)
    model_config = ModelConfig.from_dict(payload["model_config"], strict=False)
    tokenizer_info = dict(payload.get("tokenizer") or {})
    tokenizer_source = _tokenizer_path(payload)
    label = name or source.stem
    destination = (
        Path(target)
        if target is not None
        else paths.models_dir() / f"{_safe_name(label)}{SUFFIX}"
    )
    destination = paths.resolve(destination) if not destination.is_absolute() else destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    kind = "training" if include_training else "inference"

    with tempfile.TemporaryDirectory() as temporary:
        staging = Path(temporary)
        export_safetensors(
            model,
            staging / WEIGHTS,
            model_config,
            tokenizer_info=tokenizer_info,
        )
        (staging / CONFIG).write_text(
            json.dumps(model_config.to_dict(), indent=2), encoding="utf-8"
        )
        shutil.copyfile(tokenizer_source, staging / TOKENIZER)
        members = [WEIGHTS, CONFIG, TOKENIZER]
        if include_training:
            shutil.copyfile(source, staging / TRAINING)
            members.append(TRAINING)

        entries = [
            {
                "name": member,
                "bytes": (staging / member).stat().st_size,
                "sha256": _digest(staging / member),
            }
            for member in members
        ]
        manifest = {
            "format": PACKAGE_FORMAT,
            "version": PACKAGE_VERSION,
            "kind": kind,
            "name": label,
            "created_at": time.time(),
            "graile_version": __version__,
            "step": int(payload.get("step", 0) or 0),
            "tokens_seen": int(payload.get("tokens_seen", 0) or 0),
            "parameters": int(model_config.num_params().total),
            "model": model_config.to_dict(),
            "tokenizer": tokenizer_info,
            "source_checkpoint": str(source),
            "notes": notes,
            "members": entries,
        }
        (staging / MANIFEST).write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        temporary_zip = destination.with_suffix(destination.suffix + ".tmp")
        temporary_zip.unlink(missing_ok=True)
        with zipfile.ZipFile(
            temporary_zip, "w", compression=zipfile.ZIP_DEFLATED
        ) as archive:
            archive.write(staging / MANIFEST, MANIFEST)
            for member in members:
                archive.write(staging / member, member)
        temporary_zip.replace(destination)

    log.info("wrote %s package %s", kind, destination)
    return {
        "path": str(destination),
        "bytes": destination.stat().st_size,
        "kind": kind,
        "manifest": manifest,
    }


def inspect_package(package: str | Path, verify: bool = True) -> dict[str, Any]:
    """Read a package's manifest, verifying every member's digest.

    Verification reads the members from the archive, so a file that was cut
    short fails here rather than at the end of a training run.
    """
    target = Path(package)
    if not target.exists():
        raise FileNotFoundError(target)
    with zipfile.ZipFile(target) as archive:
        names = archive.namelist()
        if MANIFEST not in names:
            raise ValueError(f"{target.name} has no {MANIFEST}; not a Graile package")
        try:
            manifest = json.loads(archive.read(MANIFEST))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{target.name} has an unreadable manifest: {exc}") from exc
        if manifest.get("format") != PACKAGE_FORMAT:
            raise ValueError(f"{target.name} is not a Graile package")
        if int(manifest.get("version", 0)) > PACKAGE_VERSION:
            raise ValueError(
                f"{target.name} was written by a newer Graile (package version "
                f"{manifest.get('version')}, this build understands {PACKAGE_VERSION})"
            )
        entries = manifest.get("members") or []
        if not entries:
            raise ValueError(f"{target.name} lists no members")
        if verify:
            for entry in entries:
                member = str(entry.get("name"))
                if member not in names:
                    raise ValueError(f"{target.name} is missing {member}")
                data = archive.read(member)
                if len(data) != int(entry.get("bytes", -1)):
                    raise ValueError(
                        f"{target.name}: {member} failed its integrity check "
                        "(wrong size; the package is incomplete)"
                    )
                if hashlib.sha256(data).hexdigest() != entry.get("sha256"):
                    raise ValueError(
                        f"{target.name}: {member} failed its integrity check"
                    )
    return manifest


def import_package(
    package: str | Path,
    *,
    name: str | None = None,
    run_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Verify a package and install it as a local run.

    A training package is saved through ``save_checkpoint`` again, so the
    local copy gets its own atomic write and SHA-256 sidecar. An inference
    package is rebuilt into a checkpoint the same way, with its tokenizer
    copied into ``models/<name>/``.
    """
    target = Path(package)
    manifest = inspect_package(target, verify=True)
    members = [str(entry["name"]) for entry in manifest["members"]]
    for member in members:
        if "/" in member or "\\" in member or member.startswith("."):
            raise ValueError(f"package member {member!r} is not a plain file name")
    kind = "training" if TRAINING in members else "inference"
    label = _safe_name(name or str(manifest.get("name") or target.stem))
    directory = (
        Path(run_dir) if run_dir is not None else paths.checkpoints_dir() / f"{label}-package"
    )
    with tempfile.TemporaryDirectory() as temporary, zipfile.ZipFile(target) as archive:
        staging = Path(temporary)
        for member in members:
            (staging / member).write_bytes(archive.read(member))

        if kind == "training":
            # The package digest already covered the file; the local copy is
            # then rewritten atomically so it gains a sidecar of its own.
            payload = load_checkpoint(staging / TRAINING, verify=False)
            info = save_checkpoint(directory, payload)
            set_active(directory, info.name)
            return {
                "kind": kind,
                "name": label,
                "run": directory.name,
                "checkpoint": str(info.path),
                "step": info.step,
                "tokens_seen": info.tokens_seen,
                "manifest": manifest,
            }

        model, info = model_from_safetensors(staging / WEIGHTS)
        config = ModelConfig.from_dict(
            info.get("model_config") or manifest.get("model") or {}, strict=False
        )
        model_directory = paths.models_dir() / label
        model_directory.mkdir(parents=True, exist_ok=True)
        tokenizer_target = model_directory / TOKENIZER
        if (staging / TOKENIZER).exists():
            shutil.copyfile(staging / TOKENIZER, tokenizer_target)
        shutil.copyfile(staging / WEIGHTS, model_directory / WEIGHTS)
        payload = {
            "format": CHECKPOINT_FORMAT,
            "version": CHECKPOINT_VERSION,
            "model_config": config.to_dict(),
            "model_state": model.state_dict(),
            "step": int(manifest.get("step", 0) or 0),
            "tokens_seen": int(manifest.get("tokens_seen", 0) or 0),
            "tokenizer": (
                {"path": str(tokenizer_target)}
                if tokenizer_target.exists()
                else dict(info.get("tokenizer") or {})
            ),
        }
        saved = save_checkpoint(directory, payload)
        set_active(directory, saved.name)
        return {
            "kind": kind,
            "name": label,
            "run": directory.name,
            "checkpoint": str(saved.path),
            "step": saved.step,
            "model_dir": str(model_directory),
            "tokenizer": str(tokenizer_target) if tokenizer_target.exists() else None,
            "manifest": manifest,
        }
