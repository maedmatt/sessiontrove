"""Shared message-author classification for user-side transcript records.

Every harness constructs :class:`UserRecord` instances through
:func:`build_user_record`, passing any format-level origin hint. Text markers
such as ``[from NAME]`` are plain text and prove nothing, so this classifier
only reflects what the recorded text and harness metadata state.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from sessiontrove.records import Author, Part, RecordHeader, TextPart, UserRecord

_FROM_BRACKET_RE = re.compile(
    r"^\[from\s+([A-Za-z0-9._-]+)(?:\s[^\]]*)?\]", re.IGNORECASE
)
_HAND_IN_PREFIX_RE = re.compile(r"^\[hand-in\](?:[^\n]*\n|\s+)", re.IGNORECASE)
_AGENT_MESSAGE_RE = re.compile(
    r"^<agent-message\b[^>]*\bfrom=[\"']?([A-Za-z0-9._-]+)", re.IGNORECASE
)
_TEAMMATE_MESSAGE_RE = re.compile(
    r"^<teammate-message\b[^>]*\bteammate_id=[\"']?([A-Za-z0-9._-]+)", re.IGNORECASE
)
_TIMESTAMP_TAG_RE = re.compile(r"^<timestamp>.*?</timestamp>\s*", re.DOTALL)
_WRAPPER_TAGS = (
    re.compile(r"^<USER_REQUEST>(.*?)</USER_REQUEST>\s*$", re.DOTALL),
    re.compile(r"^<user_query>(.*?)</user_query>\s*$", re.DOTALL),
    re.compile(r"^<pasted_content\b[^>]*>(.*?)</pasted_content>\s*$", re.DOTALL),
)
_LEADING_WRAPPER_RE = re.compile(
    r"^<(?:USER_REQUEST|user_query|pasted_content\b[^>]*)>\s*", re.IGNORECASE
)

_SYSTEM_PREFIXES = (
    "<task-notification>",
    "[Request interrupted",
    "<local-command-stdout>",
    "<local-command-stderr>",
    "<local-command-caveat>",
    "<bash-stdout>",
    "<bash-stderr>",
    "This session is being continued",
    "<subagent_notification>",
    "<system-reminder>",
    "Caveat:",
    "Stop hook feedback:",
)
_AGENT_ORIGINS = frozenset({"peer", "coordinator"})
_SYSTEM_ORIGINS = frozenset({"task-notification", "auto-continuation"})


def classify_text(
    text: str,
    *,
    origin_kind: str | None = None,
    origin_sender: str | None = None,
) -> tuple[Author, str | None]:
    """Classify a user-side message into ``(author, sender)``."""
    raw = text.strip()
    unwrapped = _unwrap_text(raw)

    agent_sender = _match_agent_marker(unwrapped)
    if agent_sender is not None:
        return "agent", agent_sender

    if origin_kind in _AGENT_ORIGINS:
        fallback = "coordinator" if origin_kind == "coordinator" else None
        return "agent", origin_sender or fallback
    if origin_kind in _SYSTEM_ORIGINS:
        return "system", None

    if _is_system_text(raw) or (unwrapped != raw and _is_system_text(unwrapped)):
        return "system", None

    return "user", None


def classify_parts(
    parts: Sequence[Part],
    *,
    origin_kind: str | None = None,
    origin_sender: str | None = None,
) -> tuple[Author, str | None]:
    """Classify the :class:`TextPart` content of a user-side record."""
    texts = [part.text for part in parts if isinstance(part, TextPart) and part.text]
    return classify_text(
        "\n".join(texts), origin_kind=origin_kind, origin_sender=origin_sender
    )


def build_user_record(
    header: RecordHeader,
    parts: tuple[Part, ...],
    *,
    origin_kind: str | None = None,
    origin_sender: str | None = None,
    classification_parts: Sequence[Part] | None = None,
) -> UserRecord:
    """Build a :class:`UserRecord` with its shared ``author`` and ``sender``."""
    author, sender = classify_parts(
        parts if classification_parts is None else classification_parts,
        origin_kind=origin_kind,
        origin_sender=origin_sender,
    )
    return UserRecord(header=header, parts=parts, author=author, sender=sender)


def parse_from_filter(value: str) -> tuple[Author, str | None]:
    """Parse ``--from`` into ``(author, sender_lower)``, rejecting blank input."""
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(
            "--from must not be empty. Use user, agents, system, or an agent name."
        )
    lowered = cleaned.lower()
    if lowered == "user":
        return "user", None
    if lowered == "agents":
        return "agent", None
    if lowered == "system":
        return "system", None
    return "agent", lowered


def matches_author_filter(
    author: Author | None,
    sender: str | None,
    filter_author: Author,
    filter_sender: str | None,
) -> bool:
    """Return whether ``(author, sender)`` satisfies a parsed ``--from`` filter."""
    if author != filter_author:
        return False
    if filter_sender is None:
        return True
    return sender is not None and sender.lower() == filter_sender


def format_author_label(author: Author, sender: str | None) -> str:
    """Format an author label as ``user``, ``agent (NAME)``, or ``system``."""
    if author == "agent":
        return f"agent ({sender})" if sender else "agent"
    return author


def _unwrap_text(text: str) -> str:
    """Strip known outer prompt wrappers and leading ``[hand-in]`` markers."""
    current = text
    for _ in range(4):
        previous = current
        current = _TIMESTAMP_TAG_RE.sub("", current, count=1).lstrip()
        for wrapper in _WRAPPER_TAGS:
            match = wrapper.match(current)
            if match:
                current = match.group(1).strip()
        if current == previous:
            stripped = _LEADING_WRAPPER_RE.sub("", current, count=1).lstrip()
            if stripped != current:
                current = stripped
        if current == previous:
            break
    hand_in = _HAND_IN_PREFIX_RE.sub("", current, count=1).lstrip()
    if _match_agent_marker(hand_in) is not None:
        return hand_in
    return current


def _match_agent_marker(text: str) -> str | None:
    """Return the sender name if ``text`` starts with an agent marker, else None."""
    for pattern in (_FROM_BRACKET_RE, _AGENT_MESSAGE_RE, _TEAMMATE_MESSAGE_RE):
        match = pattern.match(text)
        if match:
            return match.group(1)
    return None


def _is_system_text(text: str) -> bool:
    """Return whether ``text`` starts with a known program-generated marker."""
    return text.startswith(_SYSTEM_PREFIXES)
