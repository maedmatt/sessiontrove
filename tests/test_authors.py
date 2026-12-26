"""Tests for :mod:`sessiontrove.authors`."""

from __future__ import annotations

import time

import pytest

from sessiontrove.authors import (
    build_user_record,
    classify_text,
    format_author_label,
    matches_author_filter,
    parse_from_filter,
)
from sessiontrove.records import RecordHeader, TextPart


@pytest.mark.parametrize(
    ("text", "origin_kind", "origin_sender", "expected"),
    [
        ("hello world", None, None, ("user", None)),
        ("hello world", "human", None, ("user", None)),
        ("/clear", None, None, ("user", None)),
        ("<command-name>/help</command-name>", None, None, ("user", None)),
        ("<bash-input>ls -la</bash-input>", None, None, ("user", None)),
        (
            "<pasted_content id='1'>plain paste</pasted_content>",
            None,
            None,
            ("user", None),
        ),
        (
            "<send_user_message_question_reply>yes</send_user_message_question_reply>",
            None,
            None,
            ("user", None),
        ),
        ("[from claude] run the tests", None, None, ("agent", "claude")),
        (
            "[from claude in Herdr pane wG:p5] carry out the brief",
            "human",
            None,
            ("agent", "claude"),
        ),
        (
            "<USER_REQUEST>\n[from commands] ready\n</USER_REQUEST>",
            None,
            None,
            ("agent", "commands"),
        ),
        (
            "[hand-in]\n[from worker-1] done",
            "human",
            None,
            ("agent", "worker-1"),
        ),
        (
            '<pasted_content id="ab12">\n[from reviewer] looks good\n</pasted_content>',
            "human",
            None,
            ("agent", "reviewer"),
        ),
        (
            '<agent-message from="coordinator">please check</agent-message>',
            "peer",
            "coord",
            ("agent", "coordinator"),
        ),
        ("plain message from peer", "peer", "worker-2", ("agent", "worker-2")),
        ("plain message from coord", "coordinator", None, ("agent", "coordinator")),
        (
            "<task-notification>job finished</task-notification>",
            None,
            None,
            ("system", None),
        ),
        ("anything", "task-notification", None, ("system", None)),
        ("[Request interrupted by user]", None, None, ("system", None)),
        (
            "<local-command-stdout>ok</local-command-stdout>",
            None,
            None,
            ("system", None),
        ),
        (
            "<local-command-stderr>err</local-command-stderr>",
            None,
            None,
            ("system", None),
        ),
        ("<bash-stdout>output</bash-stdout>", None, None, ("system", None)),
        (
            "This session is being continued from a previous conversation.",
            None,
            None,
            ("system", None),
        ),
        (
            "<subagent_notification>done</subagent_notification>",
            None,
            None,
            ("system", None),
        ),
    ],
)
def test_classify_text_distinguishes_user_agent_and_system(
    text: str,
    origin_kind: str | None,
    origin_sender: str | None,
    expected: tuple[str, str | None],
) -> None:
    """Shared classifier identifies agent markers, origin hints, and system messages."""
    assert (
        classify_text(text, origin_kind=origin_kind, origin_sender=origin_sender)
        == expected
    )


def test_build_user_record_sets_author_and_sender() -> None:
    """``build_user_record`` attaches author and sender onto :class:`UserRecord`."""
    record = build_user_record(
        RecordHeader("u1"),
        (TextPart(text="[from claude] please review"),),
        origin_kind="human",
    )
    assert record.author == "agent"
    assert record.sender == "claude"


def test_parse_and_match_from_filter() -> None:
    """``--from`` accepts ``user``, ``agents``, ``system``, or a specific agent name."""
    assert parse_from_filter("user") == ("user", None)
    assert parse_from_filter("agents") == ("agent", None)
    assert parse_from_filter("system") == ("system", None)
    assert parse_from_filter("Claude") == ("agent", "claude")

    assert matches_author_filter("user", None, "user", None)
    assert not matches_author_filter("agent", "claude", "user", None)
    assert matches_author_filter("agent", "claude", "agent", None)
    assert matches_author_filter("agent", "Claude", "agent", "claude")
    assert not matches_author_filter("agent", "codex", "agent", "claude")

    with pytest.raises(ValueError, match="--from"):
        parse_from_filter("   ")


def test_format_author_label() -> None:
    """Author labels name ``user``, ``agent (NAME)``, or ``system``."""
    assert format_author_label("user", None) == "user"
    assert format_author_label("agent", "claude") == "agent (claude)"
    assert format_author_label("agent", None) == "agent"
    assert format_author_label("system", None) == "system"


@pytest.mark.parametrize(
    "text",
    [
        "[from peer" + " " * 100_000 + "x",
        "[from peer" + "\t" * 100_000 + "]",
        "[hand-in]" + " " * 100_000 + "x",
        "<agent-message" + " " * 100_000 + "x",
        "<agent-message" + " from=!" * 15_000,
        "<teammate-message" + " teammate_id=!" * 10_000,
        "<timestamp>" + "a" * 100_000,
        "<USER_REQUEST>" + " " * 100_000 + "x",
        "<USER_REQUEST>" + "</USER_REQUEST> " * 6_000 + "x",
        "<pasted_content " + "a" * 100_000 + ">x",
    ],
)
def test_classify_text_stays_linear_on_long_unclosed_markers(text: str) -> None:
    """Every author and wrapper pattern finishes quickly on 100,000-char inputs."""
    start = time.perf_counter()
    classify_text(text)
    elapsed_s = time.perf_counter() - start
    assert elapsed_s < 0.5, f"classify_text took {elapsed_s:.3f}s"
