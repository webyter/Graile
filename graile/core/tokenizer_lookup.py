"""Find the tokenizer a checkpoint was trained with.

Three call sites used to carry their own copy of this search: the CLI, the
service and the package writer. One function means they cannot disagree about
where a tokenizer lives, and a new location is added in one place.

Order: the path the checkpoint declares, then the conventional places (the
Graile home, ``models/``, ``datasets/tokenized/``), then the newest
``models/*/tokenizer.json``. A caller that needs a different contract should
ask for the path it means instead of passing a search order.
"""

from __future__ import annotations

from pathlib import Path

from graile.core import paths

TOKENIZER_NAME = "tokenizer.json"


def candidates(explicit: str | Path | None = None) -> list[Path]:
    """Every place a tokenizer may live, most specific first."""
    found: list[Path] = []
    if explicit:
        found.append(paths.resolve(explicit))
    found.extend(
        [
            paths.home() / TOKENIZER_NAME,
            paths.models_dir() / TOKENIZER_NAME,
            paths.tokenized_dir() / TOKENIZER_NAME,
        ]
    )
    found.extend(
        sorted(
            paths.models_dir().glob(f"*/{TOKENIZER_NAME}"),
            key=lambda candidate: candidate.stat().st_mtime,
            reverse=True,
        )
    )
    return found


def find_tokenizer(explicit: str | Path | None = None) -> Path:
    """Return the first tokenizer that exists, or raise ``FileNotFoundError``."""
    searched = candidates(explicit)
    for candidate in searched:
        if candidate.exists():
            return candidate
    places = ", ".join(str(path) for path in dict.fromkeys(searched))
    raise FileNotFoundError(f"no {TOKENIZER_NAME} found (looked in: {places})")


def load_tokenizer(explicit: str | Path | None = None):
    """Load the tokenizer found by :func:`find_tokenizer`."""
    from graile.tokenizer.vocab import Tokenizer

    return Tokenizer.load(find_tokenizer(explicit))
