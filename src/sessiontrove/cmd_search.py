"""Implementation of ``sessiontrove search``."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from sessiontrove.archive_query import (
    UsageError,
    check_non_negative,
    emit_freshness_warning,
    error_exit_code,
)
from sessiontrove.search_engine import SearchHit, parse_search_query, search_sessions
from sessiontrove.session_filters import load_filtered_archive, parse_from_option
from sessiontrove.text_format import (
    encode_json,
    format_cli_command,
    format_timestamp,
    sanitize_line,
)


def run_search(
    *,
    explicit_archive: Path | None,
    text: str,
    agents: Sequence[str],
    project: str | None,
    since: str | None,
    from_author: str | None = None,
    limit: int,
    include_tools: bool,
    as_json: bool,
) -> int:
    """Search archived sessions and print matching turns with snippets."""
    try:
        check_non_negative("--limit", limit)
        terms = _parse_query(text)
        from_filter = parse_from_option(from_author)
        loaded = load_filtered_archive(
            explicit_archive, agents=agents, project=project, since=since
        )
    except (OSError, ValueError) as error:
        return error_exit_code(error)

    hits = search_sessions(
        loaded.filtered,
        loaded.harnesses,
        terms=terms,
        include_tools=include_tools,
        from_filter=from_filter,
    )
    shown = hits[:limit] if limit > 0 else hits
    active_filters = _active_filter_flags(agents, project, since, from_author)
    suggestions = _no_match_suggestions(
        terms=terms,
        active_filters=active_filters,
        include_tools=include_tools,
        has_from_filter=from_filter is not None,
        num_total=len(loaded.indexed),
        num_filtered=len(loaded.filtered),
    )
    next_cmd = _next_command(
        shown,
        text=text,
        from_author=from_author,
        has_filters=bool(active_filters),
        include_tools=include_tools,
        num_total=len(loaded.indexed),
        explicit_archive=explicit_archive,
    )
    if as_json:
        _print_json(
            loaded.root,
            text=text,
            include_tools=include_tools,
            num_searched=len(loaded.filtered),
            hits=hits,
            shown=shown,
            suggestions=suggestions,
            next_cmd=next_cmd,
        )
    else:
        _print_text(
            text=text,
            filter_desc=_format_filter_summary(agents, project, since, from_author),
            include_tools=include_tools,
            num_searched=len(loaded.filtered),
            hits=hits,
            shown=shown,
            suggestions=suggestions,
            next_cmd=next_cmd,
        )
    emit_freshness_warning(
        loaded.root,
        [item.session for item in loaded.indexed],
        explicit_archive=explicit_archive,
    )
    return 0


def _parse_query(text: str) -> tuple[str, ...]:
    """Parse ``text`` into search terms, raising :class:`UsageError` when empty."""
    try:
        return parse_search_query(text)
    except ValueError as error:
        raise UsageError(str(error)) from None


def _no_match_suggestions(
    *,
    terms: tuple[str, ...],
    active_filters: Sequence[str],
    include_tools: bool,
    has_from_filter: bool,
    num_total: int,
    num_filtered: int,
) -> list[str]:
    """Return only the no-match recovery hints that apply to this search."""
    if num_total == 0:
        return ["run 'sessiontrove archive' to populate the archive"]
    suggestions: list[str] = []
    if len(terms) > 1 and num_filtered > 0:
        suggestions.append("try fewer words")
    if active_filters:
        suggestions.append(f"remove or broaden {', '.join(active_filters)}")
    if not include_tools and not has_from_filter and num_filtered > 0:
        suggestions.append("add --tools to search tool calls and tool output")
    return suggestions


def _active_filter_flags(
    agents: Sequence[str],
    project: str | None,
    since: str | None,
    from_author: str | None,
) -> list[str]:
    """Return the names of filters that the caller set."""
    flags: list[str] = []
    if agents:
        flags.append("--agent")
    if project is not None:
        flags.append("--project")
    if since is not None:
        flags.append("--since")
    if from_author is not None:
        flags.append("--from")
    return flags


def _next_command(
    shown: Sequence[SearchHit],
    *,
    text: str,
    from_author: str | None,
    has_filters: bool,
    include_tools: bool,
    num_total: int,
    explicit_archive: Path | None,
) -> str | None:
    """Return the exact next command to suggest after ``search``."""
    if shown:
        first = shown[0]
        parts = ["show", first.item.short_id, "--turns", str(first.turn)]
        if first.from_tools:
            parts.append("--tools")
        if from_author is not None:
            parts.extend(["--from", from_author])
        return format_cli_command(parts, explicit_archive=explicit_archive)
    if num_total == 0:
        return format_cli_command(["archive"], explicit_archive=explicit_archive)
    if not include_tools and from_author is None:
        return format_cli_command(
            ["search", text, "--tools"], explicit_archive=explicit_archive
        )
    if has_filters:
        return format_cli_command(["search", text], explicit_archive=explicit_archive)
    return None


def _print_text(
    *,
    text: str,
    filter_desc: str,
    include_tools: bool,
    num_searched: int,
    hits: Sequence[SearchHit],
    shown: Sequence[SearchHit],
    suggestions: Sequence[str],
    next_cmd: str | None,
) -> None:
    """Print search hits or tailored no-match guidance as compact plain text."""
    if not shown:
        scope = "messages and tools" if include_tools else "messages"
        print(
            f"No matches for {sanitize_line(text)!r} in {scope} "
            f"across {num_searched} sessions{filter_desc}."
        )
        if suggestions:
            print(f"Try: {'; '.join(suggestions)}.")
        if next_cmd is not None:
            print(f"Next: {next_cmd}")
        return

    for hit in shown:
        session = hit.item.session
        short_id = sanitize_line(hit.item.short_id)
        agent = sanitize_line(session.agent or "-")
        date_str = format_timestamp(hit.item.activity_at, hit.item.activity_raw)
        author_label = (
            f"agent ({sanitize_line(hit.sender)})"
            if hit.author == "agent" and hit.sender
            else sanitize_line(hit.author)
        )
        cwd = sanitize_line(session.cwd or "-")
        print(f"{short_id}  t{hit.turn}  {agent}  {date_str}  {author_label}  {cwd}")
        print(f"  {hit.snippet}")

    print(
        f"Showing {len(shown)} of {len(hits)} matches "
        f"(searched {num_searched} sessions)."
    )
    if next_cmd is not None:
        print(f"Next: {next_cmd}")


def _format_filter_summary(
    agents: Sequence[str],
    project: str | None,
    since: str | None,
    from_author: str | None,
) -> str:
    """Format active filters for a no-match message, or ``""`` if none."""
    parts: list[str] = []
    if agents:
        parts.append(f"--agent {','.join(agents)}")
    if project is not None:
        parts.append(f"--project {project}")
    if since is not None:
        parts.append(f"--since {since}")
    if from_author is not None:
        parts.append(f"--from {from_author}")
    return f" ({', '.join(parts)})" if parts else ""


def _print_json(
    root: Path,
    *,
    text: str,
    include_tools: bool,
    num_searched: int,
    hits: Sequence[SearchHit],
    shown: Sequence[SearchHit],
    suggestions: Sequence[str],
    next_cmd: str | None,
) -> None:
    """Print the ``search`` payload as JSON."""
    payload: dict[str, Any] = {
        "archive": str(root),
        "query": text,
        "include_tools": include_tools,
        "searched_sessions": num_searched,
        "total_matches": len(hits),
        "shown": len(shown),
        "matches": [
            {
                "id": hit.item.short_id,
                "native_id": hit.item.native_id,
                "turn": hit.turn,
                "role": hit.role,
                "author": hit.author,
                "sender": hit.sender,
                "agent": hit.item.session.agent,
                "machine": hit.item.session.machine,
                "started": hit.item.session.started,
                "updated": hit.item.session.updated,
                "cwd": hit.item.session.cwd,
                "snippet": hit.snippet,
            }
            for hit in shown
        ],
        "next": next_cmd,
    }
    if not shown and suggestions:
        payload["suggestions"] = list(suggestions)
    print(encode_json(payload))
