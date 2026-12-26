"""Text sanitization, command formatting, snippets, and JSON serialization."""

from __future__ import annotations

import json
import math
import re
import shlex
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# ANSI/VT escape sequences (CSI, OSC, DCS/APC/PM/SOS, two-byte ESC, C1 CSI).
_ESCAPE_RE = re.compile(
    r"\x1b\[[0-?]*[ -/]*[@-~]"
    r"|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)"
    r"|\x1b[PX^_][^\x1b]*\x1b\\"
    r"|\x1b[@-Z\\-_]"
    r"|\x9b[0-?]*[ -/]*[@-~]"
)

# C0 controls except \n and \t, DEL, C1 controls, and Unicode bidi overrides.
_CONTROL_RE = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]"
)

_WHITESPACE_RE = re.compile(r"\s+")
DEFAULT_MAX_CHARS = 20000


def sanitize_multiline(text: str) -> str:
    """Remove escape sequences and control characters while keeping newlines."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    without_escapes = _ESCAPE_RE.sub("", normalized)
    return _CONTROL_RE.sub("", without_escapes)


def sanitize_line(text: str) -> str:
    """Remove escape sequences and control characters and collapse to one line."""
    return _WHITESPACE_RE.sub(" ", sanitize_multiline(text)).strip()


def truncate_text(
    text: str, max_chars: int, *, hint: str = "pass --full"
) -> tuple[str, bool]:
    """Truncate ``text`` to ``max_chars`` when positive, returning ``(text, cut)``."""
    if max_chars <= 0 or len(text) <= max_chars:
        return text, False
    omitted = len(text) - max_chars
    suffix = f"... (+{omitted} chars, {hint})" if hint else f"... (+{omitted} chars)"
    return f"{text[:max_chars]}{suffix}", True


def build_snippet(text: str, terms: Sequence[str], *, max_chars: int = 200) -> str:
    """Return a single-line snippet of about ``max_chars`` around the first match."""
    cleaned = sanitize_line(text)
    if len(cleaned) <= max_chars:
        return cleaned
    lowered = cleaned.lower()
    positions = [pos for term in terms if (pos := lowered.find(term)) >= 0]
    anchor = min(positions) if positions else 0
    lead = max_chars // 3
    start = max(0, anchor - lead)
    end = start + max_chars
    if end > len(cleaned):
        end = len(cleaned)
        start = max(0, end - max_chars)
    snippet = cleaned[start:end]
    if start > 0:
        space = snippet.find(" ")
        if 0 < space < 20:
            snippet = snippet[space + 1 :]
        snippet = f"...{snippet}"
    if end < len(cleaned):
        space = snippet.rfind(" ")
        if len(snippet) - space < 20 and space > 0:
            snippet = snippet[:space]
        snippet = f"{snippet}..."
    return snippet


def format_timestamp(value: datetime | None, fallback: str | None = None) -> str:
    """Format a UTC timestamp as ``YYYY-MM-DD HH:MM``, or ``-`` when unknown."""
    if value is not None:
        return value.astimezone(UTC).strftime("%Y-%m-%d %H:%M")
    if fallback:
        cleaned = sanitize_line(fallback)
        if cleaned:
            return cleaned[:16]
    return "-"


def format_cli_command(
    parts: Sequence[str], *, explicit_archive: Path | None = None
) -> str:
    """Format a shell-safe ``sessiontrove`` command, appending ``--archive`` if set."""
    tokens = ["sessiontrove", *parts]
    if explicit_archive is not None:
        tokens.extend(["--archive", str(explicit_archive)])
    return " ".join(shlex.quote(token) for token in tokens)


def format_tool_arguments(arguments: Any) -> str:
    """Format tool call arguments as plain text for searching or display."""
    if isinstance(arguments, str):
        return arguments
    try:
        return json.dumps(arguments, ensure_ascii=False)
    except TypeError, ValueError:
        return str(arguments)


def encode_json(payload: Any, *, indent: int | None = 2) -> str:
    """Serialize ``payload`` as strict JSON, replacing non-finite floats with null."""
    try:
        return json.dumps(payload, allow_nan=False, indent=indent)
    except ValueError:
        return json.dumps(_replace_non_finite(payload), allow_nan=False, indent=indent)


def _replace_non_finite(value: Any) -> Any:
    """Replace ``NaN`` and ``Infinity`` floats recursively with None."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _replace_non_finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_replace_non_finite(item) for item in value]
    return value
