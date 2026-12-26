"""Parallel session statistics aggregation for ``sessiontrove stats``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from typing import Any, Literal

from sessiontrove.archive_query import map_session_batches
from sessiontrove.authors import format_author_label, matches_author_filter
from sessiontrove.harness import Harness
from sessiontrove.records import AssistantRecord, Author, Record, TextPart, UserRecord
from sessiontrove.session_index import (
    IndexedSession,
    parse_session_records,
    parse_timestamp,
)
from sessiontrove.turns import count_turns, group_turns

type GroupBy = Literal["agent", "project", "sender"]

_PARALLEL_THRESHOLD = 16


@dataclass(frozen=True, slots=True)
class _Contribution:
    """One session's counts and activity span for a single grouping key."""

    key: str
    turns: int
    messages: int
    first: datetime | None
    last: datetime | None
    author: Author | None = None
    sender: str | None = None


@dataclass(frozen=True, slots=True)
class GroupRow:
    """Aggregated statistics for one ``agent``, ``project``, or ``sender`` group."""

    key: str
    sessions: int
    turns: int
    messages: int
    first: datetime | None
    last: datetime | None
    author: Author | None = None
    sender: str | None = None


@dataclass(frozen=True, slots=True)
class StatsResult:
    """Aggregated statistics rows plus the count of skipped damaged sessions."""

    rows: list[GroupRow]
    skipped: int = 0


@dataclass(frozen=True, slots=True)
class _StatsBatchOutcome:
    """Per-batch group contributions and skipped session count."""

    contributions: tuple[_Contribution, ...]
    skipped: int = 0


def collect_stats(
    items: Sequence[IndexedSession],
    harnesses: Mapping[str, Harness],
    *,
    group_by: GroupBy,
    from_filter: tuple[Author, str | None] | None,
) -> StatsResult:
    """Aggregate sessions, turns, messages, and activity spans across ``items``."""
    worker = partial(_collect_batch, group_by=group_by, from_filter=from_filter)
    outcomes = map_session_batches(
        items,
        harnesses,
        worker,
        parallel_threshold=_PARALLEL_THRESHOLD,
        chunks_per_worker=4,
    )
    contributions = [c for outcome in outcomes for c in outcome.contributions]
    skipped = sum(outcome.skipped for outcome in outcomes)
    return StatsResult(
        rows=_aggregate_rows(contributions, group_by=group_by),
        skipped=skipped,
    )


def _collect_batch(
    items: Sequence[IndexedSession],
    harnesses: Mapping[str, Harness],
    *,
    group_by: GroupBy,
    from_filter: tuple[Author, str | None] | None,
) -> list[_StatsBatchOutcome]:
    """Extract per-session group contributions for one batch of sessions."""
    result: list[_Contribution] = []
    skipped = 0
    for item in items:
        entries = _collect_one_session(
            item, harnesses, group_by=group_by, from_filter=from_filter
        )
        if entries is None:
            skipped += 1
        else:
            result.extend(entries)
    return [_StatsBatchOutcome(contributions=tuple(result), skipped=skipped)]


def _collect_one_session(
    item: IndexedSession,
    harnesses: Mapping[str, Harness],
    *,
    group_by: GroupBy,
    from_filter: tuple[Author, str | None] | None,
) -> list[_Contribution] | None:
    """Collect stats contributions for one session, or None when damaged."""
    try:
        records = parse_session_records(item, harnesses)
        if records is None:
            return None
        if group_by == "sender":
            return _user_contributions(
                item, records, fixed_key=None, from_filter=from_filter
            )
        key = (
            (item.session.agent or "-")
            if group_by == "agent"
            else (item.session.cwd or "-")
        )
        if from_filter is None:
            num_msgs = sum(1 for record in records if _has_message_text(record))
            return [
                _Contribution(
                    key,
                    count_turns(records),
                    num_msgs,
                    item.started_at or item.activity_at,
                    item.activity_at,
                )
            ]
        return _user_contributions(
            item, records, fixed_key=key, from_filter=from_filter
        )
    except Exception:
        return None


def _has_message_text(record: Record) -> bool:
    """Return whether ``record`` is a user or assistant message with text."""
    if not isinstance(record, (UserRecord, AssistantRecord)):
        return False
    return any(
        isinstance(part, TextPart) and isinstance(part.text, str) and part.text.strip()
        for part in record.parts
    )


def _user_contributions(
    item: IndexedSession,
    records: Sequence[Record],
    *,
    fixed_key: str | None,
    from_filter: tuple[Author, str | None] | None,
) -> list[_Contribution]:
    """Count matching ``UserRecord`` turns, messages, and spans per group key."""
    turns_by_bucket: dict[tuple[str, Author | None, str | None], set[int]] = {}
    msgs_by_bucket: dict[tuple[str, Author | None, str | None], int] = {}
    spans: dict[
        tuple[str, Author | None, str | None], tuple[datetime | None, datetime | None]
    ] = {}
    for turn in group_turns(records):
        for record in turn.records:
            if not isinstance(record, UserRecord) or not _has_message_text(record):
                continue
            if from_filter is not None and not matches_author_filter(
                record.author, record.sender, from_filter[0], from_filter[1]
            ):
                continue
            bucket = (
                (fixed_key, None, None)
                if fixed_key is not None
                else (
                    format_author_label(record.author, record.sender),
                    record.author,
                    record.sender,
                )
            )
            turns_by_bucket.setdefault(bucket, set()).add(turn.number)
            msgs_by_bucket[bucket] = msgs_by_bucket.get(bucket, 0) + 1
            stamp = parse_timestamp(record.header.timestamp) or item.activity_at
            prev_first, prev_last = spans.get(bucket, (None, None))
            spans[bucket] = _update_span(prev_first, prev_last, stamp)
    return [
        _Contribution(
            bucket[0],
            len(turns_by_bucket[bucket]),
            count,
            spans[bucket][0],
            spans[bucket][1],
            author=bucket[1],
            sender=bucket[2],
        )
        for bucket, count in msgs_by_bucket.items()
    ]


def _update_span(
    first: datetime | None, last: datetime | None, stamp: datetime | None
) -> tuple[datetime | None, datetime | None]:
    """Extend a ``(first, last)`` timestamp span with ``stamp``."""
    if stamp is None:
        return first, last
    return (
        stamp if first is None or stamp < first else first,
        stamp if last is None or stamp > last else last,
    )


def _aggregate_rows(
    contributions: Sequence[_Contribution], *, group_by: GroupBy
) -> list[GroupRow]:
    """Merge per-session contributions into sorted :class:`GroupRow` records."""
    buckets: dict[tuple[str, Author | None, str | None], list[Any]] = {}
    for item in contributions:
        bucket_key = (item.key, item.author, item.sender)
        bucket = buckets.get(bucket_key)
        if bucket is None:
            buckets[bucket_key] = [
                1,
                item.turns,
                item.messages,
                item.first,
                item.last,
            ]
            continue
        bucket[0] += 1
        bucket[1] += item.turns
        bucket[2] += item.messages
        first, last = _update_span(bucket[3], bucket[4], item.first)
        bucket[3], bucket[4] = _update_span(first, last, item.last)

    rows = [
        GroupRow(
            bucket_key[0],
            vals[0],
            vals[1],
            vals[2],
            vals[3],
            vals[4],
            author=bucket_key[1],
            sender=bucket_key[2],
        )
        for bucket_key, vals in buckets.items()
    ]
    epoch_min = datetime.min.replace(tzinfo=UTC)
    rows.sort(
        key=lambda r: (
            (-r.messages, -r.sessions)
            if group_by == "sender"
            else (-r.sessions, -r.messages),
            -(r.last or epoch_min).timestamp(),
            r.key,
        )
    )
    return rows
