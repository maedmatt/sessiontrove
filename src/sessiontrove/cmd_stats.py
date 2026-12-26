"""Implementation of ``sessiontrove stats``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any, Literal

from sessiontrove.archive_query import (
    check_non_negative,
    emit_freshness_warning,
    error_exit_code,
    map_session_batches,
)
from sessiontrove.authors import matches_author_filter
from sessiontrove.filter_hints import OutsideHint, describe_outside_filters
from sessiontrove.harness import Harness
from sessiontrove.records import AssistantRecord, Author, Record, UserRecord
from sessiontrove.session_filters import (
    ProjectMatchNote,
    SessionFilter,
    load_filtered_archive,
    parse_from_option,
)
from sessiontrove.session_index import IndexedSession, parse_timestamp
from sessiontrove.text_format import (
    encode_json,
    format_cli_command,
    format_local_day,
    format_timezone_label,
    sanitize_line,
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


@dataclass(frozen=True, slots=True)
class GroupRow:
    """Aggregated statistics for one ``agent``, ``project``, or ``sender`` group."""

    key: str
    sessions: int
    turns: int
    messages: int
    first: datetime | None
    last: datetime | None


@dataclass(frozen=True, slots=True)
class _StatsReport:
    """Completed stats output shared by text and JSON printers."""

    root: Path
    by: GroupBy
    total_sessions: int
    matched_sessions: int
    total_groups: int
    shown: tuple[GroupRow, ...]
    from_author: str | None
    project_note: ProjectMatchNote | None
    outside: OutsideHint | None
    next_cmd: str | None


def run_stats(
    *,
    explicit_archive: Path | None,
    by: GroupBy,
    agents: Sequence[str],
    project: str | None,
    since: str | None,
    from_author: str | None = None,
    limit: int,
    as_json: bool,
) -> int:
    """Aggregate sessions, turns, messages, and activity span by group."""
    try:
        check_non_negative("--limit", limit)
        from_filter = parse_from_option(from_author)
        loaded = load_filtered_archive(
            explicit_archive, agents=agents, project=project, since=since
        )
    except (OSError, ValueError) as error:
        return error_exit_code(error)

    session_filter = SessionFilter(agents=tuple(agents), project=project, since=since)
    worker = partial(_collect_batch, group_by=by, from_filter=from_filter)
    contributions = map_session_batches(
        loaded.filtered,
        loaded.harnesses,
        worker,
        parallel_threshold=_PARALLEL_THRESHOLD,
        chunks_per_worker=4,
    )
    rows = _aggregate_rows(contributions, group_by=by)
    shown = tuple(rows[:limit] if limit > 0 else rows)
    outside = (
        describe_outside_filters(
            loaded.indexed, session_filter, known_agents=tuple(loaded.harnesses)
        )
        if not loaded.filtered
        else None
    )
    report = _StatsReport(
        root=loaded.root,
        by=by,
        total_sessions=len(loaded.indexed),
        matched_sessions=len(loaded.filtered),
        total_groups=len(rows),
        shown=shown,
        from_author=from_author,
        project_note=loaded.project_note,
        outside=outside,
        next_cmd=_next_command(
            shown,
            by=by,
            outside=outside,
            has_archive_sessions=bool(loaded.indexed),
            explicit_archive=explicit_archive,
        ),
    )
    _print_json(report) if as_json else _print_text(report)
    emit_freshness_warning(
        loaded.root,
        [item.session for item in loaded.indexed],
        explicit_archive=explicit_archive,
    )
    return 0


def _collect_batch(
    items: Sequence[IndexedSession],
    harnesses: Mapping[str, Harness],
    *,
    group_by: GroupBy,
    from_filter: tuple[Author, str | None] | None,
) -> list[_Contribution]:
    """Extract per-session group contributions for one batch of sessions."""
    result: list[_Contribution] = []
    for item in items:
        records = _parse_records(item, harnesses)
        if group_by == "sender":
            result.extend(
                _user_contributions(
                    item, records, fixed_key=None, from_filter=from_filter
                )
            )
            continue
        key = (
            (item.session.agent or "-")
            if group_by == "agent"
            else (item.session.cwd or "-")
        )
        if from_filter is None:
            num_msgs = sum(
                1 for r in records if isinstance(r, (UserRecord, AssistantRecord))
            )
            result.append(
                _Contribution(
                    key,
                    count_turns(records),
                    num_msgs,
                    item.started_at or item.activity_at,
                    item.activity_at,
                )
            )
        else:
            result.extend(
                _user_contributions(
                    item, records, fixed_key=key, from_filter=from_filter
                )
            )
    return result


def _parse_records(
    item: IndexedSession, harnesses: Mapping[str, Harness]
) -> tuple[Record, ...]:
    """Parse ``item`` records, returning an empty tuple if parsing fails."""
    harness = harnesses.get(item.session.agent or "")
    if harness is None:
        return ()
    try:
        return harness.parse(item.session).records
    except Exception:
        return ()


def _user_contributions(
    item: IndexedSession,
    records: Sequence[Record],
    *,
    fixed_key: str | None,
    from_filter: tuple[Author, str | None] | None,
) -> list[_Contribution]:
    """Count matching ``UserRecord`` turns, messages, and spans per group key."""
    turns_by_key: dict[str, set[int]] = {}
    msgs_by_key: dict[str, int] = {}
    spans: dict[str, tuple[datetime | None, datetime | None]] = {}
    for turn in group_turns(records):
        for record in turn.records:
            if not isinstance(record, UserRecord):
                continue
            if from_filter is not None and not matches_author_filter(
                record.author, record.sender, from_filter[0], from_filter[1]
            ):
                continue
            key = fixed_key if fixed_key is not None else _sender_key(record)
            turns_by_key.setdefault(key, set()).add(turn.number)
            msgs_by_key[key] = msgs_by_key.get(key, 0) + 1
            stamp = parse_timestamp(record.header.timestamp) or item.activity_at
            prev_first, prev_last = spans.get(key, (None, None))
            spans[key] = _update_span(prev_first, prev_last, stamp)
    return [
        _Contribution(key, len(turns_by_key[key]), count, spans[key][0], spans[key][1])
        for key, count in msgs_by_key.items()
    ]


def _sender_key(record: UserRecord) -> str:
    """Return the grouping label for one user-side record."""
    return (record.sender or "agent") if record.author == "agent" else record.author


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
    buckets: dict[str, list[Any]] = {}
    for item in contributions:
        bucket = buckets.get(item.key)
        if bucket is None:
            buckets[item.key] = [1, item.turns, item.messages, item.first, item.last]
            continue
        bucket[0] += 1
        bucket[1] += item.turns
        bucket[2] += item.messages
        first, last = _update_span(bucket[3], bucket[4], item.first)
        bucket[3], bucket[4] = _update_span(first, last, item.last)

    rows = [
        GroupRow(key, vals[0], vals[1], vals[2], vals[3], vals[4])
        for key, vals in buckets.items()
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


def _next_command(
    shown: Sequence[GroupRow],
    *,
    by: GroupBy,
    outside: OutsideHint | None,
    has_archive_sessions: bool,
    explicit_archive: Path | None,
) -> str | None:
    """Return the next suggested command after ``stats``."""
    if shown:
        top = shown[0].key
        if by in ("agent", "project") and top != "-":
            return format_cli_command(
                ["list", f"--{by}", top], explicit_archive=explicit_archive
            )
        if by == "sender":
            who = "agents" if top == "agent" else top
            return format_cli_command(
                ["search", "--from", who], explicit_archive=explicit_archive
            )
        return format_cli_command(["list"], explicit_archive=explicit_archive)
    if not has_archive_sessions:
        return format_cli_command(["archive"], explicit_archive=explicit_archive)
    relaxed = outside.relaxed_args if outside is not None else ()
    return format_cli_command(
        ["stats", "--by", by, *relaxed], explicit_archive=explicit_archive
    )


def _format_day(value: datetime | None) -> str:
    """Format a timestamp in local time as ``YYYY-MM-DD``, or ``-`` when unknown."""
    return format_local_day(value)


def _print_text(report: _StatsReport) -> None:
    """Print a compact aligned summary table and next-step command."""
    if not report.shown:
        if report.total_sessions == 0:
            print(f"No sessions found in {report.root}.")
        elif report.outside is not None:
            print(
                f"No sessions matched filters "
                f"({report.total_sessions} sessions in archive)."
            )
            print(report.outside.message)
        elif report.from_author is not None:
            who = sanitize_line(report.from_author)
            print(
                f"No messages matching --from {who} "
                f"across {report.matched_sessions} sessions."
            )
        else:
            print(f"No matching groups across {report.matched_sessions} sessions.")
        if report.project_note is not None:
            print(report.project_note.message)
        if report.next_cmd is not None:
            print(f"Next: {report.next_cmd}")
        return

    labels = [sanitize_line(row.key) for row in report.shown]
    width = max(len(report.by), max(len(label) for label in labels))
    print(
        f"{report.by:<{width}}  {'sessions':>8}  {'turns':>6}  "
        f"{'messages':>8}  {'first':<10}  {'last':<10}"
    )
    for label, row in zip(labels, report.shown, strict=True):
        first_s = _format_day(row.first)
        last_s = _format_day(row.last)
        print(
            f"{label:<{width}}  {row.sessions:>8}  {row.turns:>6}  "
            f"{row.messages:>8}  {first_s:<10}  {last_s:<10}"
        )
    stamps = [
        dt for row in report.shown for dt in (row.first, row.last) if dt is not None
    ]
    tz_note = f", times in {format_timezone_label(stamps)}" if stamps else ""
    scope = (
        f"{report.matched_sessions} of {report.total_sessions} sessions"
        if report.matched_sessions < report.total_sessions
        else f"{report.total_sessions} sessions"
    )
    print(
        f"Showing {len(report.shown)} of {report.total_groups} groups "
        f"({scope}{tz_note})."
    )
    if report.project_note is not None:
        print(report.project_note.message)
    if report.next_cmd is not None:
        print(f"Next: {report.next_cmd}")


def _print_json(report: _StatsReport) -> None:
    """Print the ``stats`` payload as JSON."""
    payload: dict[str, Any] = {
        "archive": str(report.root),
        "by": report.by,
        "total_sessions": report.total_sessions,
        "matched_sessions": report.matched_sessions,
        "total": report.total_groups,
        "shown": len(report.shown),
        "groups": [
            {
                "key": row.key,
                "sessions": row.sessions,
                "turns": row.turns,
                "messages": row.messages,
                "first": row.first.isoformat() if row.first is not None else None,
                "last": row.last.isoformat() if row.last is not None else None,
            }
            for row in report.shown
        ],
        "next": report.next_cmd,
    }
    if report.project_note is not None:
        payload["project_note"] = report.project_note.message
    if report.outside is not None:
        payload["note"] = report.outside.message
    print(encode_json(payload))
