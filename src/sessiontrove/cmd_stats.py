"""Implementation of ``sessiontrove stats``."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sessiontrove.archive_query import (
    check_non_negative,
    emit_freshness_warning,
    emit_skipped_warning,
    error_exit_code,
)
from sessiontrove.filter_hints import OutsideHint, describe_outside_filters
from sessiontrove.session_filters import (
    ProjectMatchNote,
    SessionFilter,
    load_filtered_archive,
    parse_from_option,
)
from sessiontrove.stats_engine import GroupBy, GroupRow, collect_stats
from sessiontrove.text_format import (
    encode_json,
    format_cli_command,
    format_local_day,
    format_timezone_label,
    sanitize_line,
)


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
    skipped: int = 0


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
    full_filter = SessionFilter(
        agents=tuple(agents),
        project=project,
        since=since,
        from_author=from_author,
    )
    stats_result = collect_stats(
        loaded.filtered, loaded.harnesses, group_by=by, from_filter=from_filter
    )
    rows = stats_result.rows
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
            full_filter=full_filter,
            outside=outside,
            has_archive_sessions=bool(loaded.indexed),
            explicit_archive=explicit_archive,
        ),
        skipped=stats_result.skipped,
    )
    _print_json(report) if as_json else _print_text(report)
    emit_skipped_warning(stats_result.skipped)
    emit_freshness_warning(
        loaded.root,
        [item.session for item in loaded.indexed],
        explicit_archive=explicit_archive,
    )
    return 0


def _next_command(
    shown: Sequence[GroupRow],
    *,
    by: GroupBy,
    full_filter: SessionFilter,
    outside: OutsideHint | None,
    has_archive_sessions: bool,
    explicit_archive: Path | None,
) -> str | None:
    """Return the next suggested command after ``stats``, preserving active filters."""
    if shown:
        return _next_group_command(
            shown[0],
            by=by,
            full_filter=full_filter,
            explicit_archive=explicit_archive,
        )
    if not has_archive_sessions:
        return format_cli_command(["archive"], explicit_archive=explicit_archive)
    if outside is not None:
        return format_cli_command(
            ["stats", "--by", by, *outside.relaxed_args],
            explicit_archive=explicit_archive,
        )
    if full_filter.from_author is not None:
        relaxed = SessionFilter(
            agents=full_filter.agents,
            project=full_filter.project,
            since=full_filter.since,
        )
        return format_cli_command(
            ["stats", "--by", by, *relaxed.to_cli_args()],
            explicit_archive=explicit_archive,
        )
    return format_cli_command(["stats", "--by", by], explicit_archive=explicit_archive)


def _next_group_command(
    top: GroupRow,
    *,
    by: GroupBy,
    full_filter: SessionFilter,
    explicit_archive: Path | None,
) -> str | None:
    """Build the drill-down ``list`` or ``search`` command for the top group row."""
    subcmd = "search" if full_filter.from_author is not None else "list"
    if by == "agent" and top.key != "-":
        refined = SessionFilter(
            agents=(top.key,),
            project=full_filter.project,
            since=full_filter.since,
            from_author=full_filter.from_author,
        )
        return format_cli_command(
            [subcmd, *refined.to_cli_args()], explicit_archive=explicit_archive
        )
    if by == "project" and top.key != "-":
        refined = SessionFilter(
            agents=full_filter.agents,
            project=top.key,
            since=full_filter.since,
            from_author=full_filter.from_author,
        )
        return format_cli_command(
            [subcmd, *refined.to_cli_args()], explicit_archive=explicit_archive
        )
    if by == "sender":
        who = _sender_filter_value(top)
        refined = SessionFilter(
            agents=full_filter.agents,
            project=full_filter.project,
            since=full_filter.since,
            from_author=who,
        )
        return format_cli_command(
            ["search", *refined.to_cli_args()], explicit_archive=explicit_archive
        )
    return format_cli_command(
        [subcmd, *full_filter.to_cli_args()], explicit_archive=explicit_archive
    )


def _sender_filter_value(row: GroupRow) -> str:
    """Return the ``--from`` argument that matches ``row``'s author and sender."""
    if row.author == "agent":
        if row.sender and row.sender.lower() not in ("user", "agents", "system"):
            return row.sender
        return "agents"
    if row.author is not None:
        return row.author
    return "agents" if row.key == "agent" else row.key


def _print_text(report: _StatsReport) -> None:
    """Print a compact aligned summary table and next-step command."""
    if not report.shown:
        if report.total_sessions == 0:
            print(f"No sessions found in {sanitize_line(str(report.root))}.")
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
        first_s = format_local_day(row.first)
        last_s = format_local_day(row.last)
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
        "skipped": report.skipped,
        "groups": [
            _group_to_json(row, include_author=report.by == "sender")
            for row in report.shown
        ],
        "next": report.next_cmd,
    }
    if report.project_note is not None:
        payload["project_note"] = report.project_note.message
    if report.outside is not None:
        payload["note"] = report.outside.message
    print(encode_json(payload))


def _group_to_json(row: GroupRow, *, include_author: bool) -> dict[str, Any]:
    """Serialize one :class:`GroupRow` to JSON."""
    entry: dict[str, Any] = {
        "key": row.key,
        "sessions": row.sessions,
        "turns": row.turns,
        "messages": row.messages,
        "first": row.first.isoformat() if row.first is not None else None,
        "last": row.last.isoformat() if row.last is not None else None,
    }
    if include_author:
        entry["author"] = row.author
        entry["sender"] = row.sender
    return entry
