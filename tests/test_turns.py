"""Tests for :mod:`sessiontrove.turns`."""

from __future__ import annotations

import pytest

from sessiontrove.records import (
    AssistantRecord,
    ModelChangeRecord,
    RecordHeader,
    TextPart,
    ToolResultRecord,
    UserRecord,
)
from sessiontrove.turns import (
    TurnRange,
    count_turns,
    group_turns,
    parse_turn_range,
    select_turns,
)


def _header(record_id: str) -> RecordHeader:
    return RecordHeader(id=record_id)


def _user(record_id: str, text: str) -> UserRecord:
    return UserRecord(header=_header(record_id), parts=(TextPart(text=text),))


def _assistant(record_id: str, text: str) -> AssistantRecord:
    return AssistantRecord(header=_header(record_id), parts=(TextPart(text=text),))


def test_group_turns_numbers_from_one_with_turn_zero_preamble() -> None:
    """Records before the first user message form turn 0; user messages start 1..N."""
    records = (
        ModelChangeRecord(header=_header("m0"), model="gpt-5"),
        _user("u1", "first"),
        _assistant("a1", "reply 1"),
        ToolResultRecord(header=_header("t1"), tool_name="bash"),
        _user("u2", "second"),
        _assistant("a2", "reply 2"),
    )

    turns = group_turns(records)

    assert [turn.number for turn in turns] == [0, 1, 2]
    assert [r.header.id for r in turns[0].records] == ["m0"]
    assert [r.header.id for r in turns[1].records] == ["u1", "a1", "t1"]
    assert [r.header.id for r in turns[2].records] == ["u2", "a2"]
    assert count_turns(records) == 2


def test_group_turns_without_preamble_starts_at_one() -> None:
    """When a user message is first, turn 0 is omitted and turn 1 is first."""
    records = (_user("u1", "hi"), _assistant("a1", "hello"))

    turns = group_turns(records)

    assert [turn.number for turn in turns] == [1]
    assert count_turns(records) == 1


def test_group_turns_empty_records_returns_empty() -> None:
    """An empty transcript has no turns and turn count 0."""
    assert group_turns(()) == ()
    assert count_turns(()) == 0


def test_group_turns_only_preamble_has_zero_user_turns() -> None:
    """Records without any user message form turn 0 and count as 0 user turns."""
    records = (ModelChangeRecord(header=_header("m0"), model="m"),)

    turns = group_turns(records)

    assert [turn.number for turn in turns] == [0]
    assert count_turns(records) == 0


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ("0", TurnRange(0, 0)),
        ("12", TurnRange(12, 12)),
        ("12-15", TurnRange(12, 15)),
        ("12-", TurnRange(12, None)),
        ("-5", TurnRange(None, 5)),
        (" 3-7 ", TurnRange(3, 7)),
    ],
)
def test_parse_turn_range_accepts_valid_specs(spec: str, expected: TurnRange) -> None:
    """Single numbers, closed ranges, and open-ended ranges parse accurately."""
    assert parse_turn_range(spec) == expected


@pytest.mark.parametrize("spec", ["", "-", "abc", "15-12", "-1-3", "1-2-3"])
def test_parse_turn_range_rejects_invalid_specs(spec: str) -> None:
    """Malformed or inverted ranges raise ValueError with usage guidance."""
    with pytest.raises(ValueError, match="--turns"):
        parse_turn_range(spec)


def test_select_turns_filters_inclusively() -> None:
    """``select_turns`` returns turns inside the range, preserving order."""
    records = (
        ModelChangeRecord(header=_header("m0"), model="m"),
        _user("u1", "one"),
        _user("u2", "two"),
        _user("u3", "three"),
    )
    turns = group_turns(records)

    assert [t.number for t in select_turns(turns, parse_turn_range("1-2"))] == [1, 2]
    assert [t.number for t in select_turns(turns, parse_turn_range("2-"))] == [2, 3]
    assert [t.number for t in select_turns(turns, parse_turn_range("-1"))] == [0, 1]
    assert [t.number for t in select_turns(turns, None)] == [0, 1, 2, 3]


def test_turn_range_format_round_trips() -> None:
    """Formatted ranges parse back to the same :class:`TurnRange`."""
    for spec in ("12", "12-15", "12-", "-5"):
        parsed = parse_turn_range(spec)
        assert parsed.format() == spec


def test_system_messages_stay_inside_current_turn_while_agents_start_turns() -> None:
    """User and agent messages start turns; system messages stay inside the turn."""
    records = (
        UserRecord(
            header=_header("s0"),
            parts=(TextPart(text="<task-notification>early</task-notification>"),),
            author="system",
        ),
        _user("u1", "first"),
        UserRecord(
            header=_header("s1"),
            parts=(TextPart(text="[Request interrupted by user]"),),
            author="system",
        ),
        _assistant("a1", "reply"),
        UserRecord(
            header=_header("ag1"),
            parts=(TextPart(text="[from claude] follow up"),),
            author="agent",
            sender="claude",
        ),
    )

    turns = group_turns(records)

    assert [t.number for t in turns] == [0, 1, 2]
    assert [r.header.id for r in turns[0].records] == ["s0"]
    assert [r.header.id for r in turns[1].records] == ["u1", "s1", "a1"]
    assert [r.header.id for r in turns[2].records] == ["ag1"]
    assert count_turns(records) == 2


def test_group_turns_keeps_file_order_and_marks_replies_to_another_turn() -> None:
    """A reply whose parent belongs to another turn carries that turn number."""
    records = (
        UserRecord(
            header=RecordHeader(id="u1", parent_id=None),
            parts=(TextPart(text="prompt A"),),
        ),
        UserRecord(
            header=RecordHeader(id="u2", parent_id=None),
            parts=(TextPart(text="prompt B"),),
        ),
        AssistantRecord(
            header=RecordHeader(id="a1", parent_id="u1"),
            parts=(TextPart(text="reply to A"),),
        ),
        ToolResultRecord(
            header=RecordHeader(id="t1", parent_id="a1"),
            tool_name="bash",
            parts=(TextPart(text="out"),),
        ),
        AssistantRecord(
            header=RecordHeader(id="b1", parent_id="u2"),
            parts=(TextPart(text="reply to B"),),
        ),
    )

    turns = group_turns(records)

    assert [t.number for t in turns] == [1, 2]
    assert [r.header.id for r in turns[0].records] == ["u1"]
    assert [r.header.id for r in turns[1].records] == ["u2", "a1", "t1", "b1"]
    assert [r.header.parent_turn for r in turns[0].records] == [None]
    assert [r.header.parent_turn for r in turns[1].records] == [None, 1, 1, None]


def test_group_turns_linear_replies_and_self_cycles_leave_parent_turn_none() -> None:
    """Linear replies and malformed self-parent links do not invent foreign turns."""
    records = (
        UserRecord(
            header=RecordHeader(id="u1", parent_id=None),
            parts=(TextPart(text="one"),),
        ),
        AssistantRecord(
            header=RecordHeader(id="a1", parent_id="u1"),
            parts=(TextPart(text="reply 1"),),
        ),
        UserRecord(
            header=RecordHeader(id="u2", parent_id="a1"),
            parts=(TextPart(text="two"),),
        ),
        AssistantRecord(
            header=RecordHeader(id="a2", parent_id="a2"),
            parts=(TextPart(text="self cycle"),),
        ),
    )

    turns = group_turns(records)

    assert [r.header.parent_turn for t in turns for r in t.records] == [
        None,
        None,
        None,
        None,
    ]
