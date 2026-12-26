"""Implementation of ``sessiontrove show``."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from sessiontrove.archive_query import (
    UsageError,
    check_non_negative,
    emit_freshness_warning,
    error_exit_code,
    require_archive_dir,
    resolve_archive_path,
)
from sessiontrove.session_filters import parse_from_option
from sessiontrove.session_index import (
    AmbiguousSessionError,
    IndexedSession,
    load_indexed_sessions,
    resolve_session_id,
)
from sessiontrove.show_budget import BoundedOutput, ShowConfig, fit_within_budget
from sessiontrove.text_format import (
    encode_json,
    format_cli_command,
    format_timestamp,
    sanitize_line,
)
from sessiontrove.turn_render import (
    RenderOptions,
    format_turn_text,
    render_turn,
)
from sessiontrove.turns import (
    TurnRange,
    count_turns,
    group_turns,
    parse_turn_range,
    select_turns,
)

_MAX_AMBIGUOUS_CANDIDATES = 10


def run_show(
    *,
    explicit_archive: Path | None,
    session_query: str,
    turns_spec: str | None,
    from_author: str | None = None,
    include_tools: bool,
    include_reasoning: bool,
    full: bool,
    max_chars: int,
    as_json: bool,
) -> int:
    """Show one archived session within ``max_chars`` and return the exit code."""
    try:
        check_non_negative("--max-chars", max_chars)
        turn_range = _parse_turns(turns_spec)
        from_filter = parse_from_option(from_author)
        root = require_archive_dir(resolve_archive_path(explicit_archive))
        indexed, harnesses = load_indexed_sessions(root)
        target = resolve_session_id(session_query, indexed)
    except AmbiguousSessionError as error:
        _print_ambiguous_error(error, explicit_archive=explicit_archive)
        return 1
    except (OSError, ValueError) as error:
        return error_exit_code(error)

    harness = harnesses.get(target.session.agent or "")
    if harness is None:
        return error_exit_code(
            ValueError(f"no reader registered for agent {target.session.agent!r}.")
        )
    try:
        transcript = harness.parse(target.session)
    except OSError as error:
        return error_exit_code(
            OSError(f"cannot read session {target.short_id}: {error}")
        )

    all_turns = group_turns(transcript.records)
    selected = select_turns(all_turns, turn_range)
    total_turns = count_turns(transcript.records)
    render_options = RenderOptions(
        include_tools=include_tools,
        include_reasoning=include_reasoning,
        full=full,
        from_filter=from_filter,
    )
    config = ShowConfig(
        explicit_archive=explicit_archive,
        turn_range=turn_range,
        from_author=from_author,
        render=render_options,
        max_chars=max_chars,
        as_json=as_json,
    )
    rendered = tuple(
        item
        for turn in selected
        if (item := render_turn(turn, render_options)) is not None
    )
    header_lines = _format_header(target, total_turns)

    def render_output(candidate: BoundedOutput) -> str:
        if as_json:
            return encode_json(
                _build_json_payload(root, target, total_turns, candidate)
            )
        return _render_full_text(header_lines, candidate, total_turns, config)

    bounded = fit_within_budget(
        rendered,
        all_turns=all_turns,
        target=target,
        config=config,
        render_output=render_output,
    )
    print(render_output(bounded))
    emit_freshness_warning(
        root,
        [item.session for item in indexed],
        explicit_archive=explicit_archive,
    )
    return 0


def _parse_turns(turns_spec: str | None) -> TurnRange | None:
    """Parse ``--turns``, mapping invalid ranges to :class:`UsageError`."""
    if turns_spec is None:
        return None
    try:
        return parse_turn_range(turns_spec)
    except ValueError as error:
        raise UsageError(str(error)) from None


def _print_ambiguous_error(
    error: AmbiguousSessionError, *, explicit_archive: Path | None
) -> None:
    """Print ambiguous session candidates and an example ``show`` command."""
    print(f"error: {error}", file=sys.stderr)
    for candidate in error.candidates[:_MAX_AMBIGUOUS_CANDIDATES]:
        date_str = format_timestamp(candidate.activity_at, candidate.activity_raw)
        agent = sanitize_line(candidate.session.agent or "-")
        cwd = sanitize_line(candidate.session.cwd or "-")
        print(
            f"  {sanitize_line(candidate.short_id)}  {date_str}  {agent}  {cwd}",
            file=sys.stderr,
        )
    if len(error.candidates) > _MAX_AMBIGUOUS_CANDIDATES:
        extra = len(error.candidates) - _MAX_AMBIGUOUS_CANDIDATES
        print(f"  ... and {extra} more", file=sys.stderr)
    example = format_cli_command(
        ["show", error.candidates[0].short_id], explicit_archive=explicit_archive
    )
    print(f"Example: {example}", file=sys.stderr)


def _format_header(target: IndexedSession, total_turns: int) -> list[str]:
    """Build the sanitized header lines for one session."""
    session = target.session
    started_str = format_timestamp(target.started_at, session.started)
    updated_str = format_timestamp(target.activity_at, target.activity_raw)
    lines = [
        f"session: {sanitize_line(target.short_id)} "
        f"({sanitize_line(target.native_id)})",
        f"agent: {sanitize_line(session.agent or '-')}  "
        f"started: {started_str}  updated: {updated_str}  turns: {total_turns}",
        f"cwd: {sanitize_line(session.cwd or '-')}",
    ]
    if session.title:
        lines.append(f"title: {sanitize_line(session.title)}")
    return lines


def _render_full_text(
    header_lines: Sequence[str],
    bounded: BoundedOutput,
    total_turns: int,
    config: ShowConfig,
) -> str:
    """Render the complete text output of ``show`` as a single string."""
    parts = ["\n".join(header_lines)]
    if not bounded.turns:
        if config.from_author is not None:
            parts.append(f"No messages matching --from {config.from_author}.")
        elif config.turn_range is not None:
            parts.append(
                f"No turns in range {config.turn_range.format()} "
                f"(session has {total_turns} turns)."
            )
        else:
            parts.append("No messages in session.")
        return "\n\n".join(parts)
    parts.extend(format_turn_text(turn) for turn in bounded.turns)
    if bounded.truncated and bounded.next_cmd is not None:
        parts.append(
            f"[output reached --max-chars {config.max_chars}]\n"
            f"Continue: {bounded.next_cmd}"
        )
    elif bounded.next_cmd is not None:
        parts.append(f"Next: {bounded.next_cmd}")
    return "\n\n".join(parts)


def _build_json_payload(
    root: Path,
    target: IndexedSession,
    total_turns: int,
    bounded: BoundedOutput,
) -> dict[str, Any]:
    """Build the JSON payload for ``show --json``."""
    session = target.session
    return {
        "archive": str(root),
        "session": {
            "id": target.short_id,
            "native_id": target.native_id,
            "agent": session.agent,
            "machine": session.machine,
            "started": session.started,
            "updated": session.updated,
            "author": session.author,
            "sender": session.sender,
            "cwd": session.cwd,
            "title": session.title,
            "total_turns": total_turns,
        },
        "turns": [
            {
                "turn": turn.number,
                "messages": [block.data for block in turn.blocks],
                "omitted_tools": turn.omitted_tools,
            }
            for turn in bounded.turns
        ],
        "truncated": bounded.truncated,
        "next": bounded.next_cmd,
    }
