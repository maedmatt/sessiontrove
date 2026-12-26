"""Implementation of ``sessiontrove list``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from sessiontrove.archive_query import (
    check_non_negative,
    emit_freshness_warning,
    emit_skipped_warning,
    error_exit_code,
    map_session_batches,
)
from sessiontrove.authors import format_author_label
from sessiontrove.filter_hints import OutsideHint, describe_outside_filters
from sessiontrove.harness import Harness
from sessiontrove.session_filters import (
    ProjectMatchNote,
    SessionFilter,
    load_filtered_archive,
)
from sessiontrove.session_index import (
    IndexedSession,
    parse_session_records,
    session_json_fields,
)
from sessiontrove.text_format import (
    encode_json,
    format_cli_command,
    format_timestamp,
    format_timezone_label,
    sanitize_line,
)
from sessiontrove.turns import count_turns

_PARALLEL_THRESHOLD = 24
_PREVIEW_MAX_CHARS = 120


def run_list(
    *,
    explicit_archive: Path | None,
    agents: Sequence[str],
    project: str | None,
    since: str | None,
    from_author: str | None = None,
    limit: int,
    as_json: bool,
) -> int:
    """List recent archived sessions, newest activity first, and return exit code."""
    try:
        check_non_negative("--limit", limit)
        loaded = load_filtered_archive(
            explicit_archive,
            agents=agents,
            project=project,
            since=since,
            from_author=from_author,
        )
    except (OSError, ValueError) as error:
        return error_exit_code(error)

    sess_filter = SessionFilter(
        agents=tuple(agents),
        project=project,
        since=since,
        from_author=from_author,
    )
    shown, turn_counts, skipped = _collect_healthy_sessions(
        loaded.filtered, loaded.harnesses, limit=limit
    )
    outside = (
        describe_outside_filters(
            loaded.indexed, sess_filter, known_agents=tuple(loaded.harnesses)
        )
        if not shown and skipped == 0
        else None
    )
    next_cmd = _next_command(
        shown,
        sess_filter=sess_filter,
        outside=outside,
        explicit_archive=explicit_archive,
    )
    if as_json:
        _print_json(
            loaded.root,
            loaded.indexed,
            loaded.filtered,
            shown,
            turn_counts,
            skipped=skipped,
            project_note=loaded.project_note,
            outside=outside,
            next_cmd=next_cmd,
        )
    else:
        _print_text(
            loaded.root,
            loaded.indexed,
            loaded.filtered,
            shown,
            turn_counts,
            sess_filter=sess_filter,
            project_note=loaded.project_note,
            outside=outside,
            next_cmd=next_cmd,
            explicit_archive=explicit_archive,
        )
    emit_skipped_warning(skipped)
    emit_freshness_warning(
        loaded.root,
        [item.session for item in loaded.indexed],
        explicit_archive=explicit_archive,
    )
    return 0


def _collect_healthy_sessions(
    filtered: Sequence[IndexedSession],
    harnesses: Mapping[str, Harness],
    *,
    limit: int,
) -> tuple[list[IndexedSession], list[int], int]:
    """Count turns up to ``limit``, dropping damaged sessions and counting skips."""
    if limit <= 0:
        counts = _count_turns_many(filtered, harnesses)
        kept = [
            (item, count)
            for item, count in zip(filtered, counts, strict=True)
            if count is not None
        ]
        skipped = len(filtered) - len(kept)
        return [item for item, _ in kept], [count for _, count in kept], skipped

    healthy: list[IndexedSession] = []
    counts_out: list[int] = []
    skipped = 0
    offset = 0
    while offset < len(filtered) and len(healthy) < limit:
        need = limit - len(healthy)
        batch = filtered[offset : offset + need]
        offset += len(batch)
        for item, count in zip(batch, _count_turns_many(batch, harnesses), strict=True):
            if count is None:
                skipped += 1
            else:
                healthy.append(item)
                counts_out.append(count)
    return healthy, counts_out, skipped


def _count_turns_many(
    items: Sequence[IndexedSession], harnesses: Mapping[str, Harness]
) -> list[int | None]:
    """Count turns for each displayed session."""
    return map_session_batches(
        items,
        harnesses,
        _count_turns_batch,
        parallel_threshold=_PARALLEL_THRESHOLD,
    )


def _count_turns_batch(
    items: Sequence[IndexedSession], harnesses: Mapping[str, Harness]
) -> list[int | None]:
    """Count turns for a batch of sessions."""
    return [_count_one(item, harnesses) for item in items]


def _count_one(item: IndexedSession, harnesses: Mapping[str, Harness]) -> int | None:
    """Return turn count for one session, or None when unreadable or damaged."""
    try:
        records = parse_session_records(item, harnesses)
        return count_turns(records) if records is not None else None
    except Exception:
        return None


def _next_command(
    shown: Sequence[IndexedSession],
    *,
    sess_filter: SessionFilter,
    outside: OutsideHint | None,
    explicit_archive: Path | None,
) -> str | None:
    """Return the exact next command to suggest after ``list``, or None if unsafe."""
    if shown:
        return format_cli_command(
            ["show"],
            explicit_archive=explicit_archive,
            positionals=(shown[0].short_id,),
        )
    if outside is not None:
        return format_cli_command(
            ["list", *outside.relaxed_args], explicit_archive=explicit_archive
        )
    if sess_filter.has_any:
        return format_cli_command(["list"], explicit_archive=explicit_archive)
    return format_cli_command(["archive"], explicit_archive=explicit_archive)


def _print_text(
    root: Path,
    all_indexed: Sequence[IndexedSession],
    filtered: Sequence[IndexedSession],
    shown: Sequence[IndexedSession],
    turn_counts: Sequence[int],
    *,
    sess_filter: SessionFilter,
    project_note: ProjectMatchNote | None,
    outside: OutsideHint | None,
    next_cmd: str | None,
    explicit_archive: Path | None,
) -> None:
    """Print compact plain-text session lines and the next-step command."""
    if sess_filter.from_author is not None:
        stats_cmd = format_cli_command(
            ["stats", "--by", "sender", *sess_filter.to_cli_args()],
            explicit_archive=explicit_archive,
        )
        who = sanitize_line(sess_filter.from_author)
        if stats_cmd is not None:
            print(f"Sessions started by {who} (use '{stats_cmd}' for all messages):")
        else:
            print(f"Sessions started by {who}:")

    if not shown:
        _print_empty_list(
            root,
            len(all_indexed),
            sess_filter=sess_filter,
            project_note=project_note,
            outside=outside,
            next_cmd=next_cmd,
        )
        return

    for item, num_turns in zip(shown, turn_counts, strict=True):
        session = item.session
        short_id = sanitize_line(item.short_id)
        date_str = format_timestamp(item.activity_at, item.activity_raw)
        agent = sanitize_line(session.agent or "-")
        author_str = (
            sanitize_line(format_author_label(session.author, session.sender))
            if session.author is not None
            else "-"
        )
        turns_str = f"{num_turns}t" if num_turns is not None else "-"
        cwd = sanitize_line(session.cwd or "-")
        fork_part = (
            f"  forked from {sanitize_line(item.forked_from)}"
            if item.forked_from
            else ""
        )
        print(
            f"{short_id}  {date_str}  {agent}  {author_str}  "
            f"{turns_str}  {cwd}{fork_part}"
        )
        summary = sanitize_line(session.title or session.preview or "")
        if summary:
            print(f"  {summary[:_PREVIEW_MAX_CHARS]}")

    activity_dts = [item.activity_at for item in shown if item.activity_at is not None]
    tz_note = (
        f", times in {format_timezone_label(activity_dts)}" if activity_dts else ""
    )
    if len(filtered) < len(all_indexed):
        print(
            f"Showing {len(shown)} of {len(filtered)} matching sessions "
            f"({len(all_indexed)} total{tz_note})."
        )
    else:
        suffix = f" ({tz_note.lstrip(', ')})" if tz_note else ""
        print(f"Showing {len(shown)} of {len(filtered)} sessions{suffix}.")
    if project_note is not None:
        print(project_note.message)
    if next_cmd is not None:
        print(f"Next: {next_cmd}")


def _print_empty_list(
    root: Path,
    total_sessions: int,
    *,
    sess_filter: SessionFilter,
    project_note: ProjectMatchNote | None,
    outside: OutsideHint | None,
    next_cmd: str | None,
) -> None:
    """Print zero-match or empty-archive output for ``list``."""
    if sess_filter.has_any:
        print(f"No sessions matched filters ({total_sessions} sessions in archive).")
        if outside is not None:
            print(outside.message)
        else:
            print("Try removing or broadening --agent, --project, --since, or --from.")
    else:
        print(f"No sessions found in {sanitize_line(str(root))}.")
    if project_note is not None:
        print(project_note.message)
    if next_cmd is not None:
        print(f"Next: {next_cmd}")


def _print_json(
    root: Path,
    all_indexed: Sequence[IndexedSession],
    filtered: Sequence[IndexedSession],
    shown: Sequence[IndexedSession],
    turn_counts: Sequence[int],
    *,
    skipped: int,
    project_note: ProjectMatchNote | None,
    outside: OutsideHint | None,
    next_cmd: str | None,
) -> None:
    """Print the ``list`` payload as JSON."""
    payload: dict[str, Any] = {
        "archive": str(root),
        "total_sessions": len(all_indexed),
        "matched_sessions": len(filtered),
        "total": len(filtered),
        "shown": len(shown),
        "skipped": skipped,
        "sessions": [
            session_json_fields(item, turns=num_turns, include_preview=True)
            for item, num_turns in zip(shown, turn_counts, strict=True)
        ],
        "next": next_cmd,
    }
    activity_dts = [item.activity_at for item in shown if item.activity_at is not None]
    if activity_dts:
        payload["timezone"] = format_timezone_label(activity_dts)
    if project_note is not None:
        payload["project_note"] = project_note.message
    if outside is not None:
        payload["note"] = outside.message
    print(encode_json(payload))
