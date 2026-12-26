"""Implementation of ``sessiontrove search``."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from sessiontrove.archive_query import (
    UsageError,
    check_non_negative,
    emit_freshness_warning,
    emit_skipped_warning,
    error_exit_code,
)
from sessiontrove.filter_hints import OutsideHint, describe_outside_filters
from sessiontrove.search_engine import (
    OtherScopeCounts,
    SearchHit,
    SessionHitGroup,
    cap_hits_per_session,
    parse_search_query,
    search_sessions,
)
from sessiontrove.search_output import (
    SearchReport,
    print_search_json,
    print_search_text,
)
from sessiontrove.session_filters import (
    SessionFilter,
    load_filtered_archive,
    parse_from_option,
)
from sessiontrove.text_format import format_cli_command
from sessiontrove.turns import TurnRange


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
        all_items=loaded.indexed,
    )
    groups = cap_hits_per_session(result.hits, limit=limit)
    shown = tuple(hit for group in groups for hit in group.hits)
    more_commands: dict[str, str] = {}
    for group in groups:
        if group.more_count > 0:
            more_cmd = _more_in_session_command(
                group,
                text=text,
                from_author=from_author,
                include_tools=include_tools,
                include_reasoning=include_reasoning,
                explicit_archive=explicit_archive,
            )
            if more_cmd is not None:
                more_commands[group.item.short_id] = more_cmd
    outside = (
        describe_outside_filters(
            loaded.indexed, session_filter, known_agents=tuple(loaded.harnesses)
        )
        if not loaded.filtered
        else None
    )
    suggestions = tuple(
        _no_match_suggestions(
            terms=terms,
            active_filters=full_filter.active_flags(),
            include_tools=include_tools,
            include_reasoning=include_reasoning,
            has_from_filter=from_filter is not None,
            other_scopes=result.other_scopes,
            num_total=len(loaded.indexed),
            num_filtered=len(loaded.filtered),
        )
    )
    next_cmd = _next_command(
        shown,
        text=text,
        full_filter=full_filter,
        include_tools=include_tools,
        include_reasoning=include_reasoning,
        other_scopes=result.other_scopes,
        outside=outside,
        num_total=len(loaded.indexed),
        explicit_archive=explicit_archive,
    )
    report = SearchReport(
        root=loaded.root,
        text=text,
        filter_desc=full_filter.format_summary(),
        include_tools=include_tools,
        include_reasoning=include_reasoning,
        total_sessions=len(loaded.indexed),
        matched_sessions=len(loaded.filtered),
        hits=result.hits,
        groups=groups,
        shown=shown,
        more_commands=more_commands,
        prefix_fallback=result.matched_prefix_fallback,
        other_scopes=result.other_scopes,
        project_note=loaded.project_note,
        outside=outside,
        suggestions=suggestions,
        next_cmd=next_cmd,
        skipped=result.skipped,
    )
    print_search_json(report) if as_json else print_search_text(report)
    emit_skipped_warning(result.skipped)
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
    other_scopes: OtherScopeCounts | None,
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
        if not include_tools and (
            other_scopes is None or (other_scopes.tools or 0) > 0
        ):
            suggestions.append("add --tools to search tool calls and tool output")
        if not include_reasoning and (
            other_scopes is None or (other_scopes.reasoning or 0) > 0
        ):
            suggestions.append("add --reasoning to search model reasoning")
    return suggestions


def _next_command(
    shown: Sequence[SearchHit],
    *,
    text: str | None,
    full_filter: SessionFilter,
    include_tools: bool,
    include_reasoning: bool,
    other_scopes: OtherScopeCounts | None,
    outside: OutsideHint | None,
    num_total: int,
    explicit_archive: Path | None,
) -> str | None:
    """Return the exact next command to suggest after ``search``."""
    if shown:
        target_hit = next((hit for hit in shown if hit.whole_word), shown[0])
        return _next_hit_command(
            target_hit,
            text=text,
            from_author=full_filter.from_author,
            explicit_archive=explicit_archive,
        )
    if num_total == 0:
        return format_cli_command(["archive"], explicit_archive=explicit_archive)
    if outside is not None:
        return _outside_search_command(
            text=text,
            full_filter=full_filter,
            outside=outside,
            include_tools=include_tools,
            include_reasoning=include_reasoning,
            explicit_archive=explicit_archive,
        )
    if text is None:
        return None
    extra_scope_cmd = _next_other_scope_command(
        text,
        full_filter=full_filter,
        include_tools=include_tools,
        include_reasoning=include_reasoning,
        other_scopes=other_scopes,
        explicit_archive=explicit_archive,
    )
    if extra_scope_cmd is not None:
        return extra_scope_cmd
    if full_filter.has_any:
        return format_cli_command(
            ["search"], explicit_archive=explicit_archive, positionals=(text,)
        )
    return None


def _outside_search_command(
    *,
    text: str | None,
    full_filter: SessionFilter,
    outside: OutsideHint,
    include_tools: bool,
    include_reasoning: bool,
    explicit_archive: Path | None,
) -> str | None:
    """Build a valid relaxed ``search`` suggestion, preserving ``--from`` if set."""
    base = ["search", *outside.relaxed_args]
    if full_filter.from_author is not None and "--from" not in outside.relaxed_args:
        base.extend(["--from", full_filter.from_author])
    if include_tools:
        base.append("--tools")
    if include_reasoning:
        base.append("--reasoning")
    pos = (text,) if text is not None else ()
    if not pos and len(base) == 1:
        return None
    return format_cli_command(base, explicit_archive=explicit_archive, positionals=pos)


def _next_other_scope_command(
    text: str,
    *,
    full_filter: SessionFilter,
    include_tools: bool,
    include_reasoning: bool,
    other_scopes: OtherScopeCounts | None,
    explicit_archive: Path | None,
) -> str | None:
    """Suggest ``--tools``/``--reasoning`` when the same scan found hits there."""
    if other_scopes is None:
        return None
    want_tools = (other_scopes.tools or 0) > 0
    want_reasoning = (other_scopes.reasoning or 0) > 0
    if not (want_tools or want_reasoning):
        return None
    parts = ["search", *full_filter.to_cli_args()]
    if include_tools or want_tools:
        parts.append("--tools")
    if include_reasoning or want_reasoning:
        parts.append("--reasoning")
    return format_cli_command(
        parts, explicit_archive=explicit_archive, positionals=(text,)
    )


def _more_in_session_command(
    group: SessionHitGroup,
    *,
    text: str | None,
    from_author: str | None,
    include_tools: bool,
    include_reasoning: bool,
    explicit_archive: Path | None,
) -> str | None:
    """Build the ``show`` command displaying remaining hits in a capped session."""
    assert group.hidden_turns  # Only called when group.more_count > 0.
    turns_spec = TurnRange(
        start=group.hidden_turns[0], end=group.hidden_turns[-1]
    ).format()
    parts = ["show", "--turns", turns_spec]
    if include_tools:
        parts.append("--tools")
    if include_reasoning:
        parts.append("--reasoning")
    if from_author is not None:
        parts.extend(["--from", from_author])
    if text is not None:
        parts.extend(["--match", text])
    return format_cli_command(
        parts, explicit_archive=explicit_archive, positionals=(group.item.short_id,)
    )


def _next_hit_command(
    hit: SearchHit,
    *,
    text: str | None,
    from_author: str | None,
    explicit_archive: Path | None,
) -> str | None:
    """Build the targeted ``show`` command for the top search hit."""
    parts = ["show", "--turns", str(hit.turn)]
    if hit.source == "tools":
        parts.append("--tools")
    elif hit.source == "reasoning":
        parts.append("--reasoning")
    if from_author is not None:
        parts.extend(["--from", from_author])
    if text is not None:
        parts.extend(["--match", text])
    return format_cli_command(
        parts, explicit_archive=explicit_archive, positionals=(hit.item.short_id,)
    )
