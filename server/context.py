"""Fit complete recent turns into a local model's context window."""

from __future__ import annotations


class ContextTooLong(ValueError):
    """The current request and system instructions alone do not fit."""


def output_limit(ctx: int, *, tools: bool = False) -> int:
    """Reserve space for input even if the caller asks for a full-window reply."""
    return max(1, ctx - (768 if tools else 512))


def _size(message: dict) -> int:
    return len(str(message.get("content", "")).encode("utf-8"))


async def fit_messages(
    engine, messages: list[dict], ctx: int, max_new_tokens: int, *, tools: bool = False
) -> list[dict]:
    reserve = 256 + (256 if tools else 0)
    budget = ctx - max_new_tokens - min(reserve, ctx // 4)
    system = messages[:1] if messages and messages[0].get("role") == "system" else []
    rest = messages[len(system) :]
    if not rest:
        return system

    # Do not tokenize huge discarded history. Keep every recent turn until a
    # generous byte ceiling, then count the actual input on the local tokenizer.
    kept = [rest[-1]]
    bytes_used = sum(_size(item) for item in system + kept)
    for message in reversed(rest[:-1]):
        size = _size(message)
        if bytes_used + size > max(1, ctx) * 16:
            break
        kept.append(message)
        bytes_used += size
    kept.reverse()

    tokenize = getattr(engine, "tokenize", None)

    async def fits(items: list[dict]) -> bool:
        candidate = system + items
        text = "\n".join(str(item.get("content", "")) for item in candidate)
        overhead = 8 * len(candidate)
        if tokenize is not None:
            try:
                return await tokenize(text) + overhead <= budget
            except Exception:
                pass
        # Without a tokenizer, count UTF-8 bytes rather than assuming English.
        return len(text.encode("utf-8")) + overhead <= budget

    first_user = next((i for i, m in enumerate(kept) if m.get("role") == "user"), len(kept) - 1)
    if await fits(kept[first_user:]):
        return system + kept[first_user:]
    if not await fits(kept[-1:]):
        raise ContextTooLong(
            "This request is too long for the active context window. "
            "Shorten the message or attached excerpts, or request a shorter reply."
        )

    starts = [i for i, m in enumerate(kept) if m.get("role") == "user"]
    lo, hi = 0, len(starts) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if await fits(kept[starts[mid]:]):
            hi = mid
        else:
            lo = mid + 1
    return system + kept[starts[lo]:]
