"""Content scanning: quality, spam, secrets, personal data and language.

**Graile neither censors nor inspects by default.** The default policy is
``none``: ``graile dataset prepare`` runs no check at all. Every document that
is read is written out exactly as it came in - no length gate, no language or
script detection, no spam heuristic, no quality score, no credential or
personal-data scan, and nothing flagged. What the model learns is what you
gave it, unchanged.

The scanners below exist because a model trained on a corpus full of scraped
credentials will happily memorise them. They are opt-in and never the default:

===========  ============================================================
policy       behaviour
===========  ============================================================
``none``     inspect nothing; keep every document verbatim (default)
``open``     keep everything; detect, report and keep secret-/PII-shaped
             strings
``standard`` drop spam and very low-quality documents; drop documents with
             credential-shaped strings; flag personal data
``strict``   as ``standard`` plus a higher quality bar and PII dropping
===========  ============================================================

These are heuristics, not a classifier of ideas. Every threshold is
configurable and every decision records its reason, so a manifest shows exactly
what was dropped and why - or that nothing was.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Literal

Policy = Literal["drop", "flag", "allow"]
ContentPolicy = Literal["none", "open", "standard", "strict"]

SECRET_PATTERNS: dict[str, re.Pattern[str]] = {
    "private_key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |PGP )?PRIVATE KEY-----"),
    "aws_access_key": re.compile(r"\bA(?:KIA|SIA)[0-9A-Z]{16}\b"),
    "aws_secret_key": re.compile(
        r"(?i)aws_secret_access_key\s*[=:]\s*['\"]?[A-Za-z0-9/+=]{40}"
    ),
    "github_token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b"),
    "slack_token": re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}"),
    "api_key_assignment": re.compile(
        r"(?i)\b(?:api[_-]?key|secret[_-]?key|access[_-]?token|auth[_-]?token)\b"
        r"\s*[=:]\s*['\"]?[A-Za-z0-9_\-]{16,}"
    ),
    "password_assignment": re.compile(r"(?i)\bpassword\b\s*[=:]\s*['\"]?[^\s'\"]{8,}"),
}

PII_PATTERNS: dict[str, re.Pattern[str]] = {
    "email": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]{2,}\b"),
    "phone": re.compile(
        r"(?<!\d)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{4}(?!\d)"
    ),
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "card_number": re.compile(r"\b(?:\d[ -]?){13,16}\b"),
}

SPAM_MARKERS = (
    "buy now",
    "click here",
    "subscribe now",
    "limited time offer",
    "make money fast",
    "free crypto",
    "100% guaranteed",
)

_URL_RE = re.compile(r"https?://\S+")
_LETTER_RANGES = {
    "latin": ((0x41, 0x5A), (0x61, 0x7A), (0xC0, 0x24F)),
    "cyrillic": ((0x400, 0x4FF),),
    "greek": ((0x370, 0x3FF),),
    "cjk": ((0x4E00, 0x9FFF), (0x3040, 0x30FF), (0xAC00, 0xD7AF)),
    "arabic": ((0x600, 0x6FF),),
    "hebrew": ((0x590, 0x5FF),),
    "devanagari": ((0x900, 0x97F),),
}

_LATIN_STOPWORDS: dict[str, tuple[str, ...]] = {
    "en": ("the", "and", "of", "to", "in", "is", "that", "for", "with", "on", "this"),
    "es": ("el", "la", "de", "que", "y", "en", "los", "del", "se", "por", "una"),
    "fr": ("le", "la", "les", "de", "que", "et", "en", "du", "des", "une", "est"),
    "de": ("der", "die", "und", "zu", "den", "von", "nicht", "mit", "ist", "das", "ein"),
    "pt": ("de", "que", "os", "uma", "para", "com", "não", "dos", "das", "por"),
    "it": ("il", "la", "che", "di", "un", "per", "con", "non", "una", "dei"),
    "nl": ("de", "het", "een", "van", "en", "dat", "op", "te", "zijn", "voor"),
}


@dataclass
class Decision:
    keep: bool
    reason: str
    quality: float
    language: str
    flags: dict[str, int] = field(default_factory=dict)


def detect_script(text: str, sample: int = 2000) -> str:
    """Dominant writing system by counting letters per Unicode block."""
    sample_text = text[:sample]
    counts: dict[str, int] = {}
    for char in sample_text:
        if not char.isalpha():
            continue
        code = ord(char)
        for script, ranges in _LETTER_RANGES.items():
            if any(lo <= code <= hi for lo, hi in ranges):
                counts[script] = counts.get(script, 0) + 1
                break
        else:
            counts["other"] = counts.get("other", 0) + 1
    if not counts:
        return "unknown"
    return max(counts.items(), key=lambda kv: kv[1])[0]


def detect_language(text: str, sample: int = 4000) -> str:
    """Approximate ISO-639-1 language code.

    Non-Latin scripts map to their dominant language with high confidence;
    Latin-script text is scored by stopword frequency, which is good enough to
    reject wrong-language documents without shipping a heavy language model.
    """
    script = detect_script(text, sample)
    mapping = {
        "cyrillic": "ru",
        "greek": "el",
        "cjk": "zh",
        "arabic": "ar",
        "hebrew": "he",
        "devanagari": "hi",
    }
    if script in mapping:
        return mapping[script]
    if script not in ("latin", "unknown"):
        return "unknown"

    words = re.findall(r"[^\W\d_]+", text[:sample].lower())
    if not words:
        return "unknown"
    scores = {
        lang: sum(1 for word in words if word in stopwords)
        for lang, stopwords in _LATIN_STOPWORDS.items()
    }
    best_lang, best_score = max(scores.items(), key=lambda kv: kv[1])
    if best_score == 0:
        return "unknown"
    return best_lang


def quality_score(text: str) -> float:
    """A 0..1 heuristic for "is this worth training on".

    Rewards alphabetic content, vocabulary variety and readable line lengths;
    penalises noise, wall-of-text lines and stubs.
    """
    if len(text) < 40:
        return 0.0
    length = len(text)
    alnum = sum(1 for char in text if char.isalnum()) / length
    words = text.split()
    if not words:
        return 0.0
    distinct = len({word.lower() for word in words}) / len(words)
    avg_word = sum(len(word) for word in words) / len(words)
    lines = [line for line in text.split("\n") if line.strip()]
    avg_line = sum(len(line) for line in lines) / max(1, len(lines))
    score = (
        0.40 * min(1.0, alnum / 0.75)
        + 0.30 * min(1.0, distinct / 0.60)
        + 0.15 * min(1.0, avg_word / 5.0)
        + 0.15 * (1.0 - min(1.0, max(0.0, avg_line - 120.0) / 400.0))
    )
    return max(0.0, min(1.0, score))


def is_spam(text: str) -> tuple[bool, str]:
    lowered = text.lower()
    hits = sum(1 for marker in SPAM_MARKERS if marker in lowered)
    urls = len(_URL_RE.findall(text))
    if hits >= 2:
        return True, "spam markers"
    if urls >= 5 and urls * 80 > len(text):
        return True, "link farm"
    letters = [c for c in text if c.isalpha()]
    if len(letters) > 200:
        caps = sum(1 for c in letters if c.isupper()) / len(letters)
        if caps > 0.7:
            return True, "shouting"
    return False, ""


class ContentFilter:
    """Applies a content policy to a document.

    ``none`` is the default and does nothing: ``evaluate`` keeps every text it
    is given, without measuring it. Nothing here looks at a document unless you
    choose ``open`` (detect and report, keep), ``standard`` or ``strict``.
    """

    def __init__(
        self,
        policy: ContentPolicy = "none",
        *,
        min_chars: int | None = None,
        max_chars: int = 4_000_000,
        min_quality: float | None = None,
        secret_policy: Policy | None = None,
        pii_policy: Policy | None = None,
        pii_drop_threshold: int = 8,
        allowed_languages: tuple[str, ...] | None = None,
        check_language: bool | None = None,
        spam_check: bool | None = None,
    ) -> None:
        if policy not in ("none", "open", "standard", "strict"):
            raise ValueError(f"unknown content policy {policy!r}")
        if policy == "none" and (
            (min_quality is not None and min_quality > 0.0)
            or (min_chars is not None and min_chars > 0)
            or secret_policy in ("drop", "flag")
            or pii_policy in ("drop", "flag")
            or allowed_languages is not None
            or check_language is True
            or spam_check is True
        ):
            raise ValueError(
                "policy 'none' inspects nothing; use 'open' to detect and keep, "
                "or 'standard'/'strict' to drop"
            )
        self.policy: ContentPolicy = policy
        standards = {
            "none": dict(min_quality=0.0, secret_policy="allow", pii_policy="allow", spam=False, language=False),
            "open": dict(min_quality=0.0, secret_policy="flag", pii_policy="allow", spam=False, language=False),
            "standard": dict(min_quality=0.25, secret_policy="drop", pii_policy="flag", spam=True, language=True),
            "strict": dict(min_quality=0.40, secret_policy="drop", pii_policy="drop", spam=True, language=True),
        }[policy]
        self.min_chars = int(min_chars) if min_chars is not None else (0 if policy == "none" else 32)
        self.max_chars = int(max_chars)
        self.min_quality = float(standards["min_quality"] if min_quality is None else min_quality)
        self.secret_policy: Policy = secret_policy or standards["secret_policy"]  # type: ignore[assignment]
        self.pii_policy: Policy = pii_policy or standards["pii_policy"]  # type: ignore[assignment]
        self.pii_drop_threshold = int(pii_drop_threshold)
        self.allowed_languages = allowed_languages
        self.check_language = bool(standards["language"] if check_language is None else check_language)
        self.spam_check = bool(standards["spam"] if spam_check is None else spam_check)

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy": self.policy,
            "min_chars": self.min_chars,
            "max_chars": self.max_chars,
            "min_quality": self.min_quality,
            "secret_policy": self.secret_policy,
            "pii_policy": self.pii_policy,
            "pii_drop_threshold": self.pii_drop_threshold,
            "check_language": self.check_language,
            "spam_check": self.spam_check,
            "allowed_languages": self.allowed_languages,
        }

    def scan_secrets(self, text: str) -> dict[str, int]:
        found: dict[str, int] = {}
        for name, pattern in SECRET_PATTERNS.items():
            count = len(pattern.findall(text))
            if count:
                found[name] = count
        return found

    def scan_pii(self, text: str) -> dict[str, int]:
        found: dict[str, int] = {}
        for name, pattern in PII_PATTERNS.items():
            count = len(pattern.findall(text))
            if count:
                found[name] = count
        return found

    def evaluate(self, text: str) -> Decision:
        if self.policy == "none":
            # Nothing is measured: no length gate, no language, no spam, no
            # quality score, no credential or PII scan, no flag.
            return Decision(True, "unrestricted", 0.0, "unknown")
        length = len(text)
        if length < self.min_chars:
            return Decision(False, "too short", 0.0, "unknown")
        if length > self.max_chars:
            return Decision(False, "too long", 0.0, "unknown")

        language = detect_language(text) if self.check_language else "unknown"
        if (
            self.allowed_languages
            and language not in self.allowed_languages
            and language != "unknown"
        ):
            return Decision(False, f"language {language}", 0.0, language)

        if self.spam_check:
            spam, why = is_spam(text)
            if spam:
                return Decision(False, why, 0.0, language)

        quality = quality_score(text)
        if self.min_quality > 0.0 and quality < self.min_quality:
            return Decision(False, f"low quality ({quality:.2f})", quality, language)

        # Scans always run (the counts are recorded in the manifest), but only
        # a policy that says "drop" actually removes the document.
        secrets = self.scan_secrets(text)
        pii = self.scan_pii(text)
        pii_total = sum(pii.values())

        flags: dict[str, int] = {}
        if secrets:
            flags["secrets"] = sum(secrets.values())
        if pii_total:
            flags["pii"] = pii_total

        if secrets and self.secret_policy == "drop":
            return Decision(False, "contains credentials", quality, language, flags)
        if pii_total and self.pii_policy == "drop" and pii_total >= self.pii_drop_threshold:
            return Decision(False, "personal data", quality, language, flags)

        unicode_issues = sum(
            1 for char in text[:4000] if unicodedata.category(char) in ("Co", "Cs", "Cn")
        )
        if unicode_issues:
            flags["unicode_suspicious"] = unicode_issues
        return Decision(True, "ok", quality, language, flags)
