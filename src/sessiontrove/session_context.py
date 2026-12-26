"""Group the texts that a harness added to a conversation, for display."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from sessiontrove.records import ContextItem
from sessiontrove.text_format import truncate_text

_NAME_MAX_CHARS = 200
# Length of the heading of a version in text, or of its fields in JSON.
_VERSION_OVERHEAD_CHARS = 150


@dataclass(frozen=True, slots=True)
class ContextVersion:
    """One distinct text of a context entry."""

    text: str
    first: str | None
    """Timestamp of the first time this text was saved."""
    times: int
    """How often exactly this text was saved."""


@dataclass(frozen=True, slots=True)
class ContextEntry:
    """All texts saved under one name, such as the system prompt."""

    number: int
    name: str
    versions: tuple[ContextVersion, ...]

    @property
    def times(self) -> int:
        """Return how often a text with this name was saved."""
        return sum(version.times for version in self.versions)

    @property
    def longest(self) -> int:
        """Return the length of the longest version in characters."""
        return max(len(version.text) for version in self.versions)


def group_context(items: Sequence[ContextItem]) -> tuple[ContextEntry, ...]:
    """Group ``items`` by name in order of first appearance, numbered from 1."""
    by_name: dict[str, dict[str, list[ContextItem]]] = {}
    for item in items:
        if item.text.strip():
            by_name.setdefault(item.name, {}).setdefault(item.text, []).append(item)
    return tuple(
        ContextEntry(
            number=number,
            name=name,
            versions=tuple(
                ContextVersion(text=text, first=same[0].timestamp, times=len(same))
                for text, same in texts.items()
            ),
        )
        for number, (name, texts) in enumerate(by_name.items(), start=1)
    )


def context_entry_json(
    entry: ContextEntry, *, max_chars: int | None = 0
) -> dict[str, Any]:
    """Return the JSON fields of ``entry``, without its texts for None.

    The texts are exactly as saved; the encoder escapes control characters.
    """
    data: dict[str, Any] = {
        "item": entry.number,
        "name": entry.name if max_chars == 0 else shorten_name(entry.name),
        "times": entry.times,
        "versions": len(entry.versions),
        "chars": entry.longest,
    }
    if max_chars is not None:
        limited = limit_texts([version.text for version in entry.versions], max_chars)
        data["texts"] = [
            {
                "text": text,
                "truncated": cut,
                "first": version.first,
                "times": version.times,
            }
            for version, (text, cut) in zip(entry.versions, limited, strict=False)
        ]
        data["omitted_versions"] = len(entry.versions) - len(limited)
    return data


def shorten_name(name: str) -> str:
    """Return ``name`` cut to a length that fits on one line."""
    return truncate_text(name, _NAME_MAX_CHARS, hint="")[0]


def limit_texts(texts: Sequence[str], max_chars: int) -> list[tuple[str, bool]]:
    """Return the leading texts as ``(text, cut)`` within ``max_chars`` (0: all).

    Each text also counts the length of the lines printed around it.
    """
    if max_chars == 0:
        return [(text, False) for text in texts]
    limited: list[tuple[str, bool]] = []
    left = max_chars
    for text in texts:
        if left <= 0:
            break
        limited.append(truncate_text(text, left, hint="pass --max-chars 0"))
        left -= len(text) + _VERSION_OVERHEAD_CHARS
    return limited
