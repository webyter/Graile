"""Pinned dataset sources and resumable, verified downloads.

Two rules govern this module:

1. Nothing is downloaded without ``confirm=True`` (or
   ``GRAILE_ALLOW_DOWNLOAD=1``) and the caller naming the source.
2. Every byte is verified. If a source has a published digest we check it; if
   the host does not expose one, the first download is pinned (trust on first
   use) and every later download must match that pin.

Downloads resume: a partial ``.part`` file is continued with an HTTP Range
request rather than restarted.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from graile.core import paths
from graile.core.logging import get_logger

log = get_logger(__name__)

_CHUNK = 1 << 20


@dataclass(frozen=True)
class DatasetSource:
    name: str
    url: str
    size_bytes: int
    license: str
    description: str
    kind: str
    sha256: str | None = None
    homepage: str = ""
    languages: str = "en"

    @property
    def size_mb(self) -> float:
        return self.size_bytes / 1024**2

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


SOURCES: dict[str, DatasetSource] = {
    "tinystories-valid": DatasetSource(
        name="tinystories-valid",
        url=(
            "https://huggingface.co/datasets/roneneldan/TinyStories"
            "/resolve/main/TinyStories-valid.txt"
        ),
        size_bytes=19_447_282,
        sha256="94e431816c4cce81ff71e4408ff8d3bda9a42e8d2663986697c3954288cb38b4",
        license="CDLA-Sharing-1.0",
        description="Short synthetic children's stories; clean simple English prose.",
        kind="text",
        homepage="https://huggingface.co/datasets/roneneldan/TinyStories",
    ),
    "wikipedia-en-shard05": DatasetSource(
        name="wikipedia-en-shard05",
        url=(
            "https://huggingface.co/datasets/wikimedia/wikipedia"
            "/resolve/main/20231101.en/train-00005-of-00041.parquet"
        ),
        size_bytes=243_974_056,
        sha256="220d31bb222ba2d449c845733622a6a2b7a89db3e28b24bfcb3a9bb3e52c6c8d",
        license="CC-BY-SA-3.0 / GFDL",
        description=(
            "One shard (1/41) of the 2023-11-01 English Wikipedia dump as cleaned parquet."
        ),
        kind="parquet",
        homepage="https://huggingface.co/datasets/wikimedia/wikipedia",
    ),
    "stack-smol-python": DatasetSource(
        name="stack-smol-python",
        url=(
            "https://huggingface.co/datasets/bigcode/the-stack-smol"
            "/resolve/main/data/python/data.json"
        ),
        size_bytes=86_969_704,
        sha256=None,
        license="Permissive licences only (The Stack opt-out list applied upstream)",
        description="Python sample of The Stack; records are JSON objects with code in 'content'.",
        kind="json",
        homepage="https://huggingface.co/datasets/bigcode/the-stack-smol",
    ),
}


def list_sources() -> list[DatasetSource]:
    return list(SOURCES.values())


def _lock_path(name: str) -> Path:
    return paths.manifest_dir() / f"{name}.lock.json"


def _read_lock(name: str) -> dict[str, Any] | None:
    path = _lock_path(name)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def _write_lock(name: str, payload: dict[str, Any]) -> None:
    path = _lock_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def _record_authorization(source: DatasetSource) -> None:
    path = paths.manifest_dir() / "authorized.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, Any]] = []
    if path.exists():
        try:
            entries = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            entries = []
    entries.append(
        {
            "name": source.name,
            "url": source.url,
            "size_bytes": source.size_bytes,
            "license": source.license,
            "authorized_at": time.time(),
        }
    )
    path.write_text(json.dumps(entries, indent=2), encoding="utf-8")


def sha256_file(path: Path, chunk: int = _CHUNK) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _download(url: str, target: Path, expected_size: int) -> None:
    """Fetch ``url`` into ``target``, resuming a partial file when possible."""
    part = target.with_suffix(target.suffix + ".part")
    target.parent.mkdir(parents=True, exist_ok=True)
    start = part.stat().st_size if part.exists() else 0
    if start and start >= expected_size > 0:
        part.replace(target)
        return

    request = urllib.request.Request(url, headers={"User-Agent": "graile/0.1"})
    if start:
        request.add_header("Range", f"bytes={start}-")
        log.info("resuming %s at %.1f MB", target.name, start / 1024**2)

    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            mode = "ab" if start and getattr(response, "status", 200) == 206 else "wb"
            if mode == "wb":
                start = 0
            written = start
            last_report = 0.0
            with open(part, mode) as fh:
                while True:
                    block = response.read(_CHUNK)
                    if not block:
                        break
                    fh.write(block)
                    written += len(block)
                    now = time.time()
                    if now - last_report > 5:
                        last_report = now
                        pct = (written / expected_size * 100) if expected_size else 0
                        log.info(
                            "  %s: %.1f/%.1f MB (%.1f%%)",
                            target.name,
                            written / 1024**2,
                            expected_size / 1024**2,
                            pct,
                        )
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"download failed with HTTP {exc.code} for {url}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"download failed for {url}: {exc.reason}. The partial file is kept for resume."
        ) from exc
    part.replace(target)


def fetch_source(
    name: str,
    confirm: bool = False,
    dest_dir: str | Path | None = None,
    allow_large: bool = False,
) -> Path:
    """Download (or verify) one pinned source and return its local path.

    ``confirm`` must be true, or ``GRAILE_ALLOW_DOWNLOAD=1`` set, before any
    network access happens. Sources over 300 MB additionally need
    ``allow_large``.
    """
    key = name.strip().lower()
    if key not in SOURCES:
        raise KeyError(f"unknown source {name!r}; known: {', '.join(SOURCES)}")
    source = SOURCES[key]

    env_confirm = os.environ.get("GRAILE_ALLOW_DOWNLOAD", "") in ("1", "true", "yes")
    if not (confirm or env_confirm):
        raise PermissionError(
            f"refusing to download {source.size_mb:.1f} MB ({source.license}) without "
            "confirmation: re-run with --confirm"
        )
    if source.size_bytes > 300 * 1024**2 and not allow_large:
        raise PermissionError(
            f"{source.name} is {source.size_mb:.0f} MB; pass --allow-large to acknowledge"
        )

    # Each source gets its own directory under datasets/raw so that
    # `graile dataset prepare <name>` finds it without any --input flag.
    directory = Path(dest_dir) if dest_dir else paths.raw_dir() / source.name
    target = directory / Path(source.url).name
    lock = _read_lock(source.name)
    known_digest = source.sha256 or (lock or {}).get("sha256")

    if target.exists():
        digest = sha256_file(target)
        if known_digest and digest != known_digest:
            raise ValueError(
                f"{target} does not match the pinned digest; delete it and fetch again"
            )
        log.info("%s already present (%.1f MB, sha256 %s)", target.name, source.size_mb, digest[:12])
        return target

    log.info("downloading %s: %.1f MB, license %s", source.name, source.size_mb, source.license)
    _download(source.url, target, source.size_bytes)
    digest = sha256_file(target)

    if known_digest:
        if digest != known_digest:
            target.unlink(missing_ok=True)
            raise ValueError(
                f"checksum mismatch for {source.name}: expected {known_digest}, got {digest}. "
                "The file was removed; re-run to retry."
            )
    else:
        log.warning(
            "no published digest for %s; pinning sha256 %s on first fetch", source.name, digest
        )
        _write_lock(
            source.name,
            {
                "name": source.name,
                "sha256": digest,
                "size_bytes": target.stat().st_size,
                "url": source.url,
                "pinned_at": time.time(),
            },
        )
    _record_authorization(source)
    log.info("verified %s (sha256 %s)", target.name, digest[:12])
    return target


def verify_source(name: str, path: str | Path) -> dict[str, Any]:
    """Recompute the digest of a local file and compare it with the pin."""
    key = name.strip().lower()
    if key not in SOURCES:
        raise KeyError(f"unknown source {name!r}")
    source = SOURCES[key]
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(target)
    digest = sha256_file(target)
    expected = source.sha256 or (_read_lock(source.name) or {}).get("sha256")
    return {
        "name": source.name,
        "path": str(target),
        "sha256": digest,
        "expected": expected,
        "ok": expected is None or digest == expected,
        "size_bytes": target.stat().st_size,
    }
