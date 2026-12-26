"""Implementation of ``sessiontrove list``."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from sessiontrove.archive_query import (
    IndexedSession,
    check_non_negative,
    emit_freshness_warning,
    error_exit_code,
    load_filtered_archive,
)
from sessiontrove.authors import format_author_label
from sessiontrove.harness import Harness
from sessiontrove.registry import load_harnesses
from sessiontrove.text_format import (
    encode_json,
    format_cli_command,
    format_timestamp,
    sanitize_line,
)
from sessiontrove.turns import count_turns

_PARALLEL_THRESHOLD = 24
_MAX_WORKERS = 6
_PREVIEW_MAX_CHARS = 120

_WORKER_HARNESSES: dict[str, Harness] = {}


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

    shown = loaded.filtered[:limit] if limit > 0 else loaded.filtered
    turn_counts = _count_turns_many(shown, loaded.harnesses)
    has_filters = bool(agents or project or since or from_author)
    next_cmd = _next_command(
        shown, has_filters=has_filters, explicit_archive=explicit_archive
    )
    if as_json:
        _print_json(
            loaded.root, loaded.indexed, loaded.filtered, shown, turn_counts, next_cmd
        )
    else:
        _print_text(
            loaded.root,
            loaded.indexed,
            loaded.filtered,
            shown,
            turn_counts,
            next_cmd,
            has_filters=has_filters,
        )
    emit_freshness_warning(
        loaded.root, loaded.indexed, explicit_archive=explicit_archive
    )
    return 0


def _count_turns_many(
    items: Sequence[IndexedSession], harnesses: Mapping[str, Harness]
) -> list[int | None]:
    """Count turns for each displayed session."""
    if not items:
        return []
    if len(items) < _PARALLEL_THRESHOLD:
        return [_count_one(item, harnesses) for item in items]
    workers = min(_MAX_WORKERS, os.cpu_count() or 1)
    chunk_size = max(1, (len(items) + workers * 2 - 1) // (workers * 2))
    batches = [
        tuple(items[i : i + chunk_size]) for i in range(0, len(items), chunk_size)
    ]
    counts: list[int | None] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for batch_counts in pool.map(_count_batch_worker, batches):
            counts.extend(batch_counts)
    return counts


def _count_batch_worker(batch: tuple[IndexedSession, ...]) -> list[int | None]:
    """Worker entry point that counts turns for a batch of sessions."""
    if not _WORKER_HARNESSES:
        _WORKER_HARNESSES.update({h.name: h for h in load_harnesses()})
    return [_count_one(item, _WORKER_HARNESSES) for item in batch]


def _count_one(item: IndexedSession, harnesses: Mapping[str, Harness]) -> int | None:
    """Return turn count for one session, or None when it cannot be parsed."""
    harness = harnesses.get(item.session.agent or "")
    if harness is None:
        return None
    try:
        transcript = harness.parse(item.session)
    except Exception:
        return None
    return count_turns(transcript.records)


def _next_command(
    shown: Sequence[IndexedSession],
    *,
    has_filters: bool,
    explicit_archive: Path | None,
) -> str:
    """Return the exact next command to suggest after ``list``."""
    if shown:
        return format_cli_command(
            ["show", shown[0].short_id], explicit_archive=explicit_archive
        )
    if has_filters:
        return format_cli_command(["list"], explicit_archive=explicit_archive)
    return format_cli_command(["archive"], explicit_archive=explicit_archive)


def _print_text(
    root: Path,
    all_indexed: Sequence[IndexedSession],
    filtered: Sequence[IndexedSession],
    shown: Sequence[IndexedSession],
    turn_counts: Sequence[int | None],
    next_cmd: str,
    *,
    has_filters: bool,
) -> None:
    """Print compact plain-text session lines and the next-step command."""
    if not shown:
        if has_filters:
            print(
                f"No sessions matched filters ({len(all_indexed)} sessions in archive)."
            )
            print("Try removing or broadening --agent, --project, --since, or --from.")
        else:
            print(f"No sessions found in {root}.")
        print(f"Next: {next_cmd}")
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
        print(f"{short_id}  {date_str}  {agent}  {author_str}  {turns_str}  {cwd}")
        summary = sanitize_line(session.title or session.preview or "")
        if summary:
            print(f"  {summary[:_PREVIEW_MAX_CHARS]}")

    if len(filtered) < len(all_indexed):
        print(
            f"Showing {len(shown)} of {len(filtered)} matching sessions "
            f"({len(all_indexed)} total)."
        )
    else:
        print(f"Showing {len(shown)} of {len(filtered)} sessions.")
    print(f"Next: {next_cmd}")


def _print_json(
    root: Path,
    all_indexed: Sequence[IndexedSession],
    filtered: Sequence[IndexedSession],
    shown: Sequence[IndexedSession],
    turn_counts: Sequence[int | None],
    next_cmd: str,
) -> None:
    """Print the ``list`` payload as JSON."""
    payload = {
        "archive": str(root),
        "total": len(all_indexed),
        "matched": len(filtered),
        "shown": len(shown),
        "sessions": [
            {
                "id": item.short_id,
                "native_id": item.native_id,
                "agent": item.session.agent,
                "machine": item.session.machine,
                "started": item.session.started,
                "updated": item.session.updated,
                "author": item.session.author,
                "sender": item.session.sender,
                "cwd": item.session.cwd,
                "title": item.session.title,
                "preview": item.session.preview,
                "turns": num_turns,
            }
            for item, num_turns in zip(shown, turn_counts, strict=True)
        ],
        "next": next_cmd,
    }
    print(encode_json(payload))
