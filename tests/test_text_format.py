"""Tests for :mod:`sessiontrove.text_format`."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path

from sessiontrove.text_format import (
    build_snippet,
    encode_json,
    format_cli_command,
    format_timestamp,
    sanitize_line,
    sanitize_multiline,
    truncate_text,
)


def test_sanitize_multiline_strips_ansi_and_control_characters() -> None:
    """Escape sequences, C0/C1 controls, and bidi overrides are removed."""
    dirty = "\x1b[31mred\x1b[0m\x1b]0;title\x07\x00\x07ok\u202espoof\r\nnext\tline"

    assert sanitize_multiline(dirty) == "redokspoof\nnext\tline"


def test_sanitize_line_collapses_whitespace_and_controls() -> None:
    """Single-line sanitization removes escapes and collapses newlines to spaces."""
    dirty = "  \x1b[1mhello\x1b[0m\n\tworld  \x08! "

    assert sanitize_line(dirty) == "hello world !"


def test_truncate_text_respects_limit_and_zero_disables() -> None:
    """Positive limits cut with an omission count; 0 leaves text intact."""
    cut_text, was_cut = truncate_text("abcdefghij", 4, hint="use --full")
    assert was_cut is True
    assert cut_text == "abcd... (+6 chars, use --full)"

    full_text, was_cut = truncate_text("abcdefghij", 0)
    assert was_cut is False
    assert full_text == "abcdefghij"


def test_build_snippet_centers_around_match_with_ellipses() -> None:
    """A long message produces a bounded snippet centered near the matched term."""
    prefix = "alpha " * 40
    suffix = "omega " * 40
    text = f"{prefix}needle here {suffix}"

    snippet = build_snippet(text, ("needle",), max_chars=80)

    assert "needle here" in snippet
    assert snippet.startswith("...")
    assert snippet.endswith("...")
    assert len(snippet) <= 90


def test_format_timestamp_formats_utc_or_fallback() -> None:
    """UTC timestamps render as ``YYYY-MM-DD HH:MM`` and missing values as ``-``."""
    moment = datetime(2026, 12, 18, 14, 7, 1, tzinfo=UTC)
    assert format_timestamp(moment) == "2026-12-18 14:07"
    assert format_timestamp(None, "2026-12-18T14:07:01Z") == "2026-12-18T14:07"
    assert format_timestamp(None) == "-"


def test_format_cli_command_quotes_paths_and_appends_explicit_archive() -> None:
    """Explicit ``--archive`` is appended and spaces are shell-quoted."""
    assert format_cli_command(["show", "abc12345"]) == "sessiontrove show abc12345"
    assert (
        format_cli_command(
            ["show", "abc12345", "--turns", "12-"],
            explicit_archive=Path("/tmp/my archive"),
        )
        == "sessiontrove show abc12345 --turns 12- --archive '/tmp/my archive'"
    )


def test_encode_json_replaces_non_finite_floats() -> None:
    """NaN and Infinity floats become null so output stays strict JSON."""
    encoded = encode_json({"a": math.nan, "b": [math.inf, 1.5]})
    assert json.loads(encoded) == {"a": None, "b": [None, 1.5]}
