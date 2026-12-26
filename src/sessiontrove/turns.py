"""Turn grouping and turn-range selection shared by list, search, and show.

A turn starts at a user or agent message and ends before the next one, numbered
from 1 in file order so turn numbers stay valid as a session grows. System
messages stay inside the current turn. Records before the first user or agent
message form turn 0.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from sessiontrove.records import Record, UserRecord

_TURN_RANGE_RE = re.compile(r"^(\d+)?-(\d+)?$|^(\d+)$")


@dataclass(frozen=True, slots=True)
class Turn:
    """One numbered turn of a parsed transcript."""

    number: int
    """Turn number: 0 for records before the first user message, else 1..N."""

    records: tuple[Record, ...]
    """Transcript records belonging to this turn, in file order."""


@dataclass(frozen=True, slots=True)
class TurnRange:
    """Inclusive turn range parsed from ``--turns``."""

    start: int | None
    """First included turn number, or None for the beginning."""

    end: int | None
    """Last included turn number, or None for the end."""

    def contains(self, turn_number: int) -> bool:
        """Return whether ``turn_number`` lies within this range."""
        if self.start is not None and turn_number < self.start:
            return False
        if self.end is not None and turn_number > self.end:
            return False
        return True

    def format(self) -> str:
        """Return the CLI string representation of this range."""
        if self.start is not None and self.start == self.end:
            return str(self.start)
        left = "" if self.start is None else str(self.start)
        right = "" if self.end is None else str(self.end)
        return f"{left}-{right}"


def is_turn_start(record: Record) -> bool:
    """Return whether ``record`` starts a new turn (user or agent message)."""
    return isinstance(record, UserRecord) and record.author != "system"


def group_turns(records: Sequence[Record]) -> tuple[Turn, ...]:
    """Group ``records`` in file order into numbered :class:`Turn` objects."""
    turns: list[Turn] = []
    current_number = 0
    current_records: list[Record] = []
    for record in records:
        if is_turn_start(record):
            if current_records:
                turns.append(
                    Turn(number=current_number, records=tuple(current_records))
                )
            current_number += 1
            current_records = [record]
        else:
            current_records.append(record)
    if current_records:
        turns.append(Turn(number=current_number, records=tuple(current_records)))
    return tuple(turns)


def count_turns(records: Sequence[Record]) -> int:
    """Return the number of user- or agent-started turns in ``records``."""
    return sum(1 for record in records if is_turn_start(record))


def parse_turn_range(spec: str) -> TurnRange:
    """Parse a ``--turns`` range such as ``12``, ``12-15``, ``12-``, or ``-5``."""
    cleaned = spec.strip()
    match = _TURN_RANGE_RE.fullmatch(cleaned)
    if not match:
        raise ValueError(
            f"invalid --turns value {spec!r}. "
            "Use a turn number or range such as 12, 12-15, 12-, or -5."
        )
    single = match.group(3)
    if single is not None:
        number = int(single)
        return TurnRange(start=number, end=number)
    left_raw, right_raw = match.group(1), match.group(2)
    if left_raw is None and right_raw is None:
        raise ValueError(
            f"invalid --turns value {spec!r}. "
            "Use a turn number or range such as 12, 12-15, 12-, or -5."
        )
    start = int(left_raw) if left_raw is not None else None
    end = int(right_raw) if right_raw is not None else None
    if start is not None and end is not None and start > end:
        raise ValueError(
            f"invalid --turns range {spec!r}: start {start} is greater than end {end}."
        )
    return TurnRange(start=start, end=end)


def select_turns(
    turns: Sequence[Turn], turn_range: TurnRange | None
) -> tuple[Turn, ...]:
    """Return the subset of ``turns`` matching ``turn_range``, or all for None."""
    if turn_range is None:
        return tuple(turns)
    return tuple(turn for turn in turns if turn_range.contains(turn.number))
