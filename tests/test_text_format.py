"""Tests for :mod:`sessiontrove.text_format`."""

from __future__ import annotations

import json
import math
import shlex
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

from sessiontrove.commands import parse_command
from sessiontrove.text_format import (
    build_snippet,
    encode_json,
    format_cli_command,
    format_optional_timestamp,
    format_timestamp,
    format_timezone_label,
    parse_timestamp,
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


def test_format_timestamp_uses_target_timezone_and_optional_message_time() -> None:
    """Timestamps convert to local/given timezone; missing message time is None."""
    cet = timezone(timedelta(hours=1), "CET")
    cest = timezone(timedelta(hours=2), "CEST")
    moment = datetime(2026, 12, 18, 14, 7, 1, tzinfo=UTC)

    assert format_timestamp(moment, tz=UTC) == "2026-12-18 14:07"
    assert format_timestamp(moment, tz=cet) == "2026-12-18 15:07"
    assert format_timestamp(None, "2026-12-18T14:07:01Z", tz=cet) == "2026-12-18 15:07"
    assert format_timestamp(None) == "-"

    assert format_optional_timestamp("2026-12-18T14:07:01Z", tz=cest) == (
        "2026-12-18 16:07"
    )
    assert format_optional_timestamp(None, tz=cet) is None
    assert format_timezone_label([moment], tz=cet) == "CET"
    assert (
        format_timezone_label([moment], tz=timezone(timedelta(hours=2))) == "UTC+02:00"
    )


def test_format_cli_command_quotes_paths_and_appends_explicit_archive() -> None:
    """Explicit ``--archive`` is appended and spaces are shell-quoted."""
    assert format_cli_command(["show", "abc12345"]) == "sessiontrove show abc12345"
    assert (
        format_cli_command(
            ["show", "--turns", "12-"],
            explicit_archive=Path("/tmp/my archive"),
            positionals=("abc12345",),
        )
        == "sessiontrove show abc12345 --turns 12- --archive '/tmp/my archive'"
    )


def test_format_cli_command_rejects_unsafe_tokens_and_round_trips_edge_args() -> None:
    """Unsafe control chars return None; dash and quoted args parse cleanly."""
    assert format_cli_command(["show"], positionals=("\x1b[2Jbad",)) is None
    assert format_cli_command(["list", "--project", "bad\nproj"]) is None
    assert (
        format_cli_command(["list"], explicit_archive=Path("/tmp/\x1b[31marc")) is None
    )

    commands = [
        format_cli_command(["show"], positionals=("-dash1234",)),
        format_cli_command(
            ["show", "--turns", "1", "--match", "--tools"],
            positionals=("-dash1234",),
        ),
        format_cli_command(
            ["search", "--project", "-my'proj"],
            positionals=("--tools",),
        ),
        format_cli_command(
            ["list", "--project", "*o'brien*"],
            explicit_archive=Path("/tmp/-dash arc"),
        ),
        format_cli_command(
            ["search", "--from", "user"],
            positionals=('say "hello"',),
        ),
    ]
    for cmd in commands:
        assert cmd is not None
        tokens = shlex.split(cmd)
        assert tokens[0] == "sessiontrove"
        parse_command(tokens[1:])


def test_encode_json_replaces_non_finite_floats() -> None:
    """NaN and Infinity floats become null so output stays strict JSON."""
    encoded = encode_json({"a": math.nan, "b": [math.inf, 1.5]})
    assert json.loads(encoded) == {"a": None, "b": [None, 1.5]}


def test_overflowing_timestamps_numeric_values_and_surrogates_do_not_crash() -> None:
    """Overflowing ISO dates, non-strings, and unpaired surrogates degrade cleanly."""
    assert parse_timestamp("0001-01-01T00:00:00+01:00") is None
    assert parse_timestamp(12345) is None
    assert format_optional_timestamp(12345) is None
    assert format_timestamp(None, 12345) == "-"

    cleaned = sanitize_multiline("before\ud800after")
    assert cleaned == "before\ufffdafter"
    cleaned.encode("utf-8")

    encoded = encode_json({"text": "hi\ud800there"})
    encoded.encode("utf-8")
    assert json.loads(encoded) == {"text": "hi\ufffdthere"}
