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
from sessiontrove.filter_hints import OutsideHint, describe_outside_filters
from sessiontrove.search_engine import (
    SearchHit,
    SessionHitGroup,
    cap_hits_per_session,
    parse_search_query,
    search_sessions,
)
from sessiontrove.session_filters import (
    ProjectMatchNote,
    SessionFilter,
    load_filtered_archive,
    parse_from_option,
)
from sessiontrove.text_format import (
    encode_json,
    format_cli_command,
    format_optional_timestamp,
    format_timezone_label,
    parse_timestamp,
    sanitize_line,
)


def run_search(
    *,
    explicit_archive: Path | None,
    text: str | None,
    agents: Sequence[str],
    project: str | None,
    since: str | None,
    from_author: str | None = None,
    limit: int,
    include_tools: bool,
    include_reasoning: bool = False,
    as_json: bool,
) -> int:
    """Search archived sessions and print matching turns with snippets."""
    session_filter = SessionFilter(agents=tuple(agents), project=project, since=since)
    full_filter = SessionFilter(
        agents=tuple(agents),
        project=project,
        since=since,
        from_author=from_author,
    )
    try:
        check_non_negative("--limit", limit)
        terms = _parse_query(text, has_filters=full_filter.has_any)
        from_filter = parse_from_option(from_author)
        loaded = load_filtered_archive(
            explicit_archive, agents=agents, project=project, since=since
        )
    except (OSError, ValueError) as error:
        return error_exit_code(error)

    result = search_sessions(
        loaded.filtered,
        loaded.harnesses,
        terms=terms,
        include_tools=include_tools,
        include_reasoning=include_reasoning,
        from_filter=from_filter,
    )
    hits = result.hits
    groups = cap_hits_per_session(hits, limit=limit)
    shown = [hit for group in groups for hit in group.hits]
    more_commands = {
        group.item.short_id: _more_in_session_command(
            group,
            text=text,
            from_author=from_author,
            include_tools=include_tools,
            include_reasoning=include_reasoning,
            explicit_archive=explicit_archive,
        )
        for group in groups
        if group.more_count > 0
    }
    outside = (
        describe_outside_filters(
            loaded.indexed, session_filter, known_agents=tuple(loaded.harnesses)
        )
        if not loaded.filtered
        else None
    )
    suggestions = _no_match_suggestions(
        terms=terms,
        active_filters=full_filter.active_flags(),
        include_tools=include_tools,
        include_reasoning=include_reasoning,
        has_from_filter=from_filter is not None,
        num_total=len(loaded.indexed),
        num_filtered=len(loaded.filtered),
    )
    next_cmd = _next_command(
        shown,
        text=text,
        from_author=from_author,
        has_filters=full_filter.has_any,
        include_tools=include_tools,
        include_reasoning=include_reasoning,
        outside=outside,
        num_total=len(loaded.indexed),
        explicit_archive=explicit_archive,
    )
    if as_json:
        _print_json(
            loaded.root,
            text=text,
            include_tools=include_tools,
            include_reasoning=include_reasoning,
            total_sessions=len(loaded.indexed),
            matched_sessions=len(loaded.filtered),
            hits=hits,
            groups=groups,
            shown=shown,
            more_commands=more_commands,
            substring_fallback=result.matched_substring_fallback,
            project_note=loaded.project_note,
            outside=outside,
            suggestions=suggestions,
            next_cmd=next_cmd,
        )
    else:
        _print_text(
            text=text,
            filter_desc=full_filter.format_summary(),
            include_tools=include_tools,
            include_reasoning=include_reasoning,
            num_searched=len(loaded.filtered),
            hits=hits,
            groups=groups,
            shown=shown,
            more_commands=more_commands,
            substring_fallback=result.matched_substring_fallback,
            project_note=loaded.project_note,
            outside=outside,
            suggestions=suggestions,
            next_cmd=next_cmd,
        )
    emit_freshness_warning(
        loaded.root,
        [item.session for item in loaded.indexed],
        explicit_archive=explicit_archive,
    )
    return 0


def _parse_query(text: str | None, *, has_filters: bool) -> tuple[str, ...]:
    """Parse ``text`` into search terms, allowing omission only when filtering."""
    if text is None:
        if has_filters:
            return ()
        raise UsageError(
            "search text is required unless a filter (--agent, --project, --since, "
            '--from) is given. Example: sessiontrove search "rate limit".'
        )
    try:
        return parse_search_query(text)
    except ValueError as error:
        raise UsageError(str(error)) from None


def _no_match_suggestions(
    *,
    terms: tuple[str, ...],
    active_filters: Sequence[str],
    include_tools: bool,
    include_reasoning: bool,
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
    if terms and not has_from_filter and num_filtered > 0:
        if not include_tools:
            suggestions.append("add --tools to search tool calls and tool output")
        if not include_reasoning:
            suggestions.append("add --reasoning to search model reasoning")
    return suggestions


def _next_command(
    shown: Sequence[SearchHit],
    *,
    text: str | None,
    from_author: str | None,
    has_filters: bool,
    include_tools: bool,
    include_reasoning: bool,
    outside: OutsideHint | None,
    num_total: int,
    explicit_archive: Path | None,
) -> str | None:
    """Return the exact next command to suggest after ``search``."""
    if shown:
        return _next_hit_command(
            shown[0],
            text=text,
            from_author=from_author,
            explicit_archive=explicit_archive,
        )
    if num_total == 0:
        return format_cli_command(["archive"], explicit_archive=explicit_archive)
    if outside is not None:
        base = ["search", *([text] if text is not None else []), *outside.relaxed_args]
        return format_cli_command(base, explicit_archive=explicit_archive)
    if text is None:
        return None
    if from_author is None and not include_tools:
        return format_cli_command(
            ["search", text, "--tools"], explicit_archive=explicit_archive
        )
    if from_author is None and not include_reasoning:
        return format_cli_command(
            ["search", text, "--reasoning"], explicit_archive=explicit_archive
        )
    if has_filters:
        return format_cli_command(["search", text], explicit_archive=explicit_archive)
    return None


def _more_in_session_command(
    group: SessionHitGroup,
    *,
    text: str | None,
    from_author: str | None,
    include_tools: bool,
    include_reasoning: bool,
    explicit_archive: Path | None,
) -> str:
    """Build the ``show`` command displaying remaining hits in a capped session."""
    assert group.next_turn is not None  # Only called when group.more_count > 0.
    parts = ["show", group.item.short_id, "--turns", f"{group.next_turn}-"]
    if include_tools:
        parts.append("--tools")
    if include_reasoning:
        parts.append("--reasoning")
    if from_author is not None:
        parts.extend(["--from", from_author])
    if text is not None:
        parts.extend(["--match", text])
    return format_cli_command(parts, explicit_archive=explicit_archive)


def _next_hit_command(
    hit: SearchHit,
    *,
    text: str | None,
    from_author: str | None,
    explicit_archive: Path | None,
) -> str:
    """Build the targeted ``show`` command for the top search hit."""
    parts = ["show", hit.item.short_id, "--turns", str(hit.turn)]
    if hit.source == "tools":
        parts.append("--tools")
    elif hit.source == "reasoning":
        parts.append("--reasoning")
    if from_author is not None:
        parts.extend(["--from", from_author])
    if text is not None:
        parts.extend(["--match", text])
    return format_cli_command(parts, explicit_archive=explicit_archive)


def _scope_label(*, include_tools: bool, include_reasoning: bool) -> str:
    """Describe which parts of transcripts were searched."""
    parts = ["messages"]
    if include_tools:
        parts.append("tools")
    if include_reasoning:
        parts.append("reasoning")
    if len(parts) == 1:
        return parts[0]
    return ", ".join(parts[:-1]) + f" and {parts[-1]}"


def _print_text(
    *,
    text: str | None,
    filter_desc: str,
    include_tools: bool,
    include_reasoning: bool,
    num_searched: int,
    hits: Sequence[SearchHit],
    groups: Sequence[SessionHitGroup],
    shown: Sequence[SearchHit],
    more_commands: dict[str, str],
    substring_fallback: bool,
    project_note: ProjectMatchNote | None,
    outside: OutsideHint | None,
    suggestions: Sequence[str],
    next_cmd: str | None,
) -> None:
    """Print search hits or tailored no-match guidance as compact plain text."""
    if not shown:
        _print_no_matches(
            text=text,
            filter_desc=filter_desc,
            include_tools=include_tools,
            include_reasoning=include_reasoning,
            num_searched=num_searched,
            project_note=project_note,
            outside=outside,
            suggestions=suggestions,
            next_cmd=next_cmd,
        )
        return

    if substring_fallback and text is not None:
        print(
            f"No whole-word matches for {sanitize_line(text)!r}; "
            "showing matches inside longer words."
        )

    for group in groups:
        for hit in group.hits:
            _print_hit(hit)
        if group.more_count > 0:
            more_cmd = more_commands[group.item.short_id]
            print(f"  +{group.more_count} more in this session: {more_cmd}")

    tz_note = _hits_timezone_note(shown)
    print(
        f"Showing {len(shown)} of {len(hits)} matches "
        f"(searched {num_searched} sessions{tz_note})."
    )
    if project_note is not None:
        print(project_note.message)
    if next_cmd is not None:
        print(f"Next: {next_cmd}")


def _hits_timezone_note(hits: Sequence[SearchHit]) -> str:
    """Return ``', times in TZ'`` when any hit has a timestamp, else ``''``."""
    parsed = [dt for hit in hits if (dt := parse_timestamp(hit.timestamp)) is not None]
    if not parsed:
        return ""
    return f", times in {format_timezone_label(parsed)}"


def _print_no_matches(
    *,
    text: str | None,
    filter_desc: str,
    include_tools: bool,
    include_reasoning: bool,
    num_searched: int,
    project_note: ProjectMatchNote | None,
    outside: OutsideHint | None,
    suggestions: Sequence[str],
    next_cmd: str | None,
) -> None:
    """Print tailored no-match guidance when search finds zero hits."""
    scope = _scope_label(
        include_tools=include_tools, include_reasoning=include_reasoning
    )
    if text is not None:
        print(
            f"No matches for {sanitize_line(text)!r} in {scope} "
            f"across {num_searched} sessions{filter_desc}."
        )
    else:
        print(f"No messages matched across {num_searched} sessions{filter_desc}.")
    if project_note is not None:
        print(project_note.message)
    if outside is not None:
        print(outside.message)
    elif suggestions:
        print(f"Try: {'; '.join(suggestions)}.")
    if next_cmd is not None:
        print(f"Next: {next_cmd}")


def _print_hit(hit: SearchHit) -> None:
    """Print one formatted search hit and its snippet."""
    session = hit.item.session
    short_id = sanitize_line(hit.item.short_id)
    agent = sanitize_line(session.agent or "-")
    date_str = format_optional_timestamp(hit.timestamp)
    author_label = (
        f"agent ({sanitize_line(hit.sender)})"
        if hit.author == "agent" and hit.sender
        else sanitize_line(hit.author)
    )
    source_tag = f"  [{hit.source}]" if hit.source != "message" else ""
    cwd = sanitize_line(session.cwd or "-")
    fields = [short_id, f"t{hit.turn}", agent]
    if date_str is not None:
        fields.append(date_str)
    fields.append(f"{author_label}{source_tag}")
    fields.append(cwd)
    print("  ".join(fields))
    print(f"  {hit.snippet}")


def _print_json(
    root: Path,
    *,
    text: str | None,
    include_tools: bool,
    include_reasoning: bool,
    total_sessions: int,
    matched_sessions: int,
    hits: Sequence[SearchHit],
    groups: Sequence[SessionHitGroup],
    shown: Sequence[SearchHit],
    more_commands: dict[str, str],
    substring_fallback: bool,
    project_note: ProjectMatchNote | None,
    outside: OutsideHint | None,
    suggestions: Sequence[str],
    next_cmd: str | None,
) -> None:
    """Print the ``search`` payload as JSON."""
    matches: list[dict[str, Any]] = []
    for group in groups:
        for index, hit in enumerate(group.hits):
            entry: dict[str, Any] = {
                "id": hit.item.short_id,
                "native_id": hit.item.native_id,
                "turn": hit.turn,
                "role": hit.role,
                "author": hit.author,
                "sender": hit.sender,
                "source": hit.source,
                "agent": hit.item.session.agent,
                "machine": hit.item.session.machine,
                "timestamp": hit.timestamp,
                "started": hit.item.session.started,
                "updated": hit.item.session.updated,
                "cwd": hit.item.session.cwd,
                "snippet": hit.snippet,
            }
            if group.more_count > 0 and index == len(group.hits) - 1:
                entry["more_in_session"] = group.more_count
                entry["more_command"] = more_commands[group.item.short_id]
            matches.append(entry)
    payload: dict[str, Any] = {
        "archive": str(root),
        "query": text,
        "tools": include_tools,
        "reasoning": include_reasoning,
        "total_sessions": total_sessions,
        "matched_sessions": matched_sessions,
        "total": len(hits),
        "shown": len(shown),
        "matches": matches,
        "next": next_cmd,
    }
    parsed_dts = [
        dt for hit in shown if (dt := parse_timestamp(hit.timestamp)) is not None
    ]
    if parsed_dts:
        payload["timezone"] = format_timezone_label(parsed_dts)
    if text is not None and shown:
        payload["match_mode"] = "substring" if substring_fallback else "whole_word"
    if project_note is not None:
        payload["project_note"] = project_note.message
    if outside is not None:
        payload["note"] = outside.message
    if not shown and suggestions:
        payload["suggestions"] = list(suggestions)
    print(encode_json(payload))
