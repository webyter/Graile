"""Turn raw inputs into split datasets, keeping every document as it came in.

Nothing is filtered or merged by default (see ``ContentFilter`` and the
``deduplicate`` argument). The output is plain JSONL per split plus a manifest
that records exactly what went in, what was dropped and why, and the digest of
every file produced. Training never reads raw data directly - it reads these
processed files, so a run can always be traced back to a manifest.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from graile.core import paths
from graile.core.logging import get_logger
from graile.datasets.dedupe import MinHashDeduplicator, exact_hash
from graile.datasets.filters import ContentFilter
from graile.datasets.pipeline import Document, iter_documents

log = get_logger(__name__)


def _file_digest(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def _split_for(text: str, ratios: tuple[float, float, float]) -> str:
    """Deterministic document assignment, independent of input order."""
    digest = hashlib.blake2b(text.encode("utf-8", errors="ignore"), digest_size=8).digest()
    bucket = int.from_bytes(digest, "little") % 10_000
    train_edge = int(ratios[0] * 10_000)
    val_edge = train_edge + int(ratios[1] * 10_000)
    if bucket < train_edge:
        return "train"
    if bucket < val_edge:
        return "val"
    return "test"


@dataclass
class PrepareStats:
    name: str
    inputs: list[str]
    policy: str = "none"
    kept: int = 0
    bytes_kept: int = 0
    duplicates: int = 0
    dropped: Counter[str] = field(default_factory=Counter)
    flags: Counter[str] = field(default_factory=Counter)
    languages: Counter[str] = field(default_factory=Counter)
    splits: Counter[str] = field(default_factory=Counter)
    quality_sum: float = 0.0
    created_at: float = 0.0
    split_files: dict[str, str] = field(default_factory=dict)
    split_digests: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "inputs": self.inputs,
            "policy": self.policy,
            "kept": self.kept,
            "bytes_kept": self.bytes_kept,
            "duplicates": self.duplicates,
            "dropped": dict(self.dropped),
            "flags": dict(self.flags),
            "languages": dict(self.languages),
            "splits": dict(self.splits),
            "quality_mean": round(self.quality_sum / self.kept, 4) if self.kept else 0.0,
            "split_files": self.split_files,
            "split_digests": self.split_digests,
            "created_at": self.created_at,
        }


def prepare_dataset(
    name: str,
    inputs: list[str | Path],
    ratios: tuple[float, float, float] = (0.98, 0.01, 0.01),
    content_filter: ContentFilter | None = None,
    policy: str = "none",
    dedupe_threshold: float = 0.8,
    deduplicate: bool = False,
    seed: int = 1337,
    out_dir: str | Path | None = None,
    max_docs: int | None = None,
    licenses: list[str] | None = None,
) -> dict[str, Any]:
    """Clean, deduplicate and split one dataset. Returns the manifest.

    ``policy`` defaults to ``none``: nothing is inspected and nothing is
    removed, so every document is written out exactly as it was read. ``open``
    detects and reports secret- and PII-shaped strings while keeping them;
    ``standard`` and ``strict`` add opt-in data hygiene (spam, quality floor,
    credential removal). ``deduplicate`` is off by default as well: pass it to
    merge exact and near duplicates, which is a redundancy measure rather than
    a judgement about the text.
    """
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError("split ratios must sum to 1")
    if not inputs:
        raise ValueError("no input files given")

    content_filter = content_filter or ContentFilter(policy=policy)  # type: ignore[arg-type]
    deduper = MinHashDeduplicator(threshold=dedupe_threshold) if deduplicate else None
    target = Path(out_dir) if out_dir else paths.processed_dir() / name
    target.mkdir(parents=True, exist_ok=True)

    split_paths = {split: target / f"{split}.jsonl" for split in ("train", "val", "test")}
    split_files = {split: open(path, "w", encoding="utf-8") for split, path in split_paths.items()}
    stats = PrepareStats(
        name=name,
        inputs=[str(p) for p in inputs],
        policy=content_filter.policy,
        created_at=time.time(),
    )

    def handle(document: Document) -> None:
        decision = content_filter.evaluate(document.text)
        if not decision.keep:
            stats.dropped[decision.reason] += 1
            return
        for flag, count in decision.flags.items():
            stats.flags[flag] += count
        original: int | None = None
        if deduper is not None:
            is_duplicate, _similarity, original = deduper.add(
                document.text, label=document.doc_id
            )
            if is_duplicate:
                stats.duplicates += 1
                stats.dropped["duplicate"] += 1
                return
        split = _split_for(document.text, ratios)
        record = {
            "text": document.text,
            "source": document.source,
            "doc_id": document.doc_id,
            "meta": document.meta,
            "quality": round(decision.quality, 4),
            "language": decision.language,
            "hash": exact_hash(document.text)[:16],
            "near_dup_of": original,
        }
        split_files[split].write(json.dumps(record, ensure_ascii=False) + "\n")
        stats.kept += 1
        stats.bytes_kept += len(document.text.encode("utf-8"))
        stats.languages[decision.language] += 1
        stats.splits[split] += 1
        stats.quality_sum += decision.quality

    try:
        for raw in inputs:
            raw_path = Path(raw)
            log.info("reading %s", raw_path)
            for document in iter_documents(raw_path):
                handle(document)
                if max_docs is not None and stats.kept >= max_docs:
                    break
            if max_docs is not None and stats.kept >= max_docs:
                log.info("stopping at the requested limit of %d documents", max_docs)
                break
    finally:
        for fh in split_files.values():
            fh.close()

    for split, path in split_paths.items():
        stats.split_files[split] = str(path)
        if path.exists():
            stats.split_digests[split] = _file_digest(path)

    manifest = stats.to_dict()
    manifest.update(
        {
            "filters": content_filter.to_dict(),
            "dedupe": deduper.stats() if deduper is not None else {"enabled": False},
            "split_ratios": list(ratios),
            "seed": seed,
            "licenses": licenses or [],
            "format": "graile-processed-v1",
        }
    )
    manifest_path = target / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log.info(
        "prepared %s: %d documents kept, %d dropped, %.1f MB text",
        name,
        stats.kept,
        sum(stats.dropped.values()),
        stats.bytes_kept / 1024**2,
    )
    return manifest


def load_manifest(name: str, out_dir: str | Path | None = None) -> dict[str, Any]:
    base = Path(out_dir) if out_dir else paths.processed_dir() / name
    path = base / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"no manifest for dataset {name!r} at {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def list_datasets(out_dir: str | Path | None = None) -> list[dict[str, Any]]:
    base = Path(out_dir) if out_dir else paths.processed_dir()
    if not base.exists():
        return []
    found = []
    for manifest_path in sorted(base.glob("*/manifest.json")):
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        found.append(
            {
                "name": data.get("name", manifest_path.parent.name),
                "documents": data.get("kept", 0),
                "bytes": data.get("bytes_kept", 0),
                "splits": data.get("splits", {}),
                "created_at": data.get("created_at"),
                "path": str(manifest_path.parent),
            }
        )
    return found
