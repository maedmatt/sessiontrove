"""Text sanitization, command formatting, snippets, and JSON serialization."""

from __future__ import annotations

import json
import math
import re
import shlex
from collections.abc import Sequence
from datetime import UTC, datetime, tzinfo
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
_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")
# Every character that sanitize_multiline() can change, escape sequences included.
_UNSAFE_RE = re.compile(
    r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069"
    r"\u2028\u2029\ud800-\udfff]"
)
_LINE_BREAK_RE = re.compile(r"\r\n|[\r\u2028\u2029]")
# Characters that json.dumps() writes as they are, but that can steer a terminal.
_JSON_ESCAPE_RE = re.compile(r"[\x7f-\x9f\u061c\u200e\u200f\u2028-\u202e\u2066-\u2069]")

_WHITESPACE_RE = re.compile(r"\s+")
DEFAULT_MAX_CHARS = 20000
_VALUE_OPTIONS = frozenset(
    {
        "--archive",
        "--agent",
        "--project",
        "--since",
        "--from",
        "--limit",
        "--turns",
        "--last",
        "--item",
        "--match",
        "--max-chars",
        "--by",
        "--machine",
        "--port",
    }
)


def replace_surrogates(text: str) -> str:
    """Replace unpaired UTF-16 surrogates with the Unicode replacement character."""
    return _SURROGATE_RE.sub("\ufffd", text)


def sanitize_multiline(text: str) -> str:
    """Remove escape sequences, control chars, and unpaired surrogates."""
    if _UNSAFE_RE.search(text) is None:
        return text
    normalized = _LINE_BREAK_RE.sub("\n", replace_surrogates(text))
    without_escapes = _ESCAPE_RE.sub("", normalized)
    return _CONTROL_RE.sub("", without_escapes)


def sanitize_line(text: str) -> str:
    """Remove escape sequences and control characters and collapse to one line."""
    return _WHITESPACE_RE.sub(" ", sanitize_multiline(text)).strip()


def indent_archived_text(text: str) -> str:
    """Prefix every line of archived ``text`` with two spaces."""
    return "\n".join(f"  {line}" for line in text.split("\n"))


def is_safe_cli_arg(value: str) -> bool:
    """Return whether ``value`` can appear safely in a printed shell suggestion."""
    if not value:
        return False
    if any(ch in value for ch in "\r\n\t"):
        return False
    return sanitize_multiline(value) == value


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


def parse_timestamp(value: Any) -> datetime | None:
    """Parse an ISO 8601 timestamp into UTC, returning None when invalid."""
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=UTC)
        return parsed.astimezone(UTC)
    except ValueError, OverflowError:
        return None


def _safe_astimezone(value: datetime, tz: tzinfo | None) -> datetime | None:
    """Convert ``value`` to ``tz``, returning None when the result overflows."""
    try:
        return value.astimezone(tz)
    except OverflowError, OSError, ValueError:
        return None


def format_timestamp(
    value: datetime | None,
    fallback: Any = None,
    *,
    tz: tzinfo | None = None,
) -> str:
    """Format a timestamp in local time as ``YYYY-MM-DD HH:MM``, or ``-`` if unknown."""
    if value is not None:
        local = _safe_astimezone(value, tz)
        if local is not None:
            return local.strftime("%Y-%m-%d %H:%M")
    if isinstance(fallback, str) and fallback:
        parsed = parse_timestamp(fallback)
        if parsed is not None:
            local = _safe_astimezone(parsed, tz)
            if local is not None:
                return local.strftime("%Y-%m-%d %H:%M")
        cleaned = sanitize_line(fallback)
        if cleaned:
            return cleaned[:16]
    return "-"


def format_optional_timestamp(raw: Any, *, tz: tzinfo | None = None) -> str | None:
    """Format a raw message timestamp in local time, or return None when absent."""
    if not isinstance(raw, str) or not raw:
        return None
    parsed = parse_timestamp(raw)
    if parsed is not None:
        local = _safe_astimezone(parsed, tz)
        return local.strftime("%Y-%m-%d %H:%M") if local is not None else None
    cleaned = sanitize_line(raw)
    return cleaned[:16] if cleaned else None


def format_local_day(value: datetime | None, *, tz: tzinfo | None = None) -> str:
    """Format a timestamp in local time as ``YYYY-MM-DD``, or ``-`` when unknown."""
    if value is None:
        return "-"
    local = _safe_astimezone(value, tz)
    return local.strftime("%Y-%m-%d") if local is not None else "-"


def format_timezone_label(
    values: Sequence[datetime | None] = (), *, tz: tzinfo | None = None
) -> str:
    """Return a concise timezone label for local-time output, e.g. ``CET``."""
    samples = [
        local
        for value in values
        if value is not None and (local := _safe_astimezone(value, tz)) is not None
    ]
    if not samples:
        samples = [datetime.now(UTC).astimezone(tz)]
    names: list[str] = []
    for sample in samples:
        name = _tz_name_or_offset(sample)
        if name not in names:
            names.append(name)
    return "/".join(names)


def _tz_name_or_offset(sample: datetime) -> str:
    """Return ``tzname()`` for an aware datetime, or ``UTC+HH:MM`` if unnamed."""
    name = sample.tzname()
    if name:
        return name
    offset = sample.strftime("%z")
    if len(offset) == 5:
        return f"UTC{offset[:3]}:{offset[3:]}"
    return "local"


def format_cli_command(
    parts: Sequence[str],
    *,
    explicit_archive: Path | None = None,
    positionals: Sequence[str] = (),
) -> str | None:
    """Format a safe ``sessiontrove`` command, or None when any token is unsafe."""
    archive_str = str(explicit_archive) if explicit_archive is not None else None
    all_tokens = [*parts, *positionals]
    if archive_str is not None:
        all_tokens.append(archive_str)
    if not parts or any(not is_safe_cli_arg(token) for token in all_tokens):
        return None
    subcommand = parts[0]
    options = _format_option_tokens(parts[1:], archive_str)
    if any(pos.startswith("-") for pos in positionals):
        tokens = ["sessiontrove", subcommand, *options, "--", *positionals]
    else:
        tokens = ["sessiontrove", subcommand, *positionals, *options]
    return " ".join(shlex.quote(token) for token in tokens)


def _format_option_tokens(
    raw_options: Sequence[str], archive_str: str | None
) -> list[str]:
    """Use ``--opt=val`` when ``val`` starts with ``-``, and append ``--archive``."""
    tokens: list[str] = []
    index = 0
    while index < len(raw_options):
        token = raw_options[index]
        if token in _VALUE_OPTIONS and index + 1 < len(raw_options):
            value = raw_options[index + 1]
            tokens.extend(
                (f"{token}={value}",) if value.startswith("-") else (token, value)
            )
            index += 2
            continue
        tokens.append(token)
        index += 1
    if archive_str is not None:
        tokens.extend(
            (f"--archive={archive_str}",)
            if archive_str.startswith("-")
            else ("--archive", archive_str)
        )
    return tokens


def format_tool_arguments(arguments: Any) -> str:
    """Format tool call arguments as plain text for searching or display."""
    if isinstance(arguments, str):
        return arguments
    try:
        return json.dumps(arguments, ensure_ascii=False)
    except TypeError, ValueError:
        return str(arguments)


def encode_json(payload: Any, *, indent: int | None = 2) -> str:
    """Serialize ``payload`` as strict UTF-8 JSON, escaping only control characters."""
    cleaned = _sanitize_json_value(payload)
    text = json.dumps(cleaned, allow_nan=False, indent=indent, ensure_ascii=False)
    return _JSON_ESCAPE_RE.sub(lambda match: f"\\u{ord(match[0]):04x}", text)


def _sanitize_json_value(value: Any) -> Any:
    """Replace ``NaN``/``Infinity`` floats and unpaired surrogates recursively."""
    if isinstance(value, str):
        return replace_surrogates(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {
            (replace_surrogates(key) if isinstance(key, str) else key): (
                _sanitize_json_value(item)
            )
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_value(item) for item in value]
    return value
