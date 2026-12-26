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
from sessiontrove.search_engine import parse_search_query
from sessiontrove.session_filters import parse_from_option
from sessiontrove.session_index import (
    AmbiguousSessionError,
    IndexedSession,
    load_indexed_sessions,
    resolve_session_id,
    session_json_fields,
)
from sessiontrove.show_budget import BoundedOutput, ShowConfig, fit_within_budget
from sessiontrove.text_format import (
    encode_json,
    format_cli_command,
    format_timestamp,
    format_timezone_label,
    parse_timestamp,
    sanitize_line,
    truncate_text,
)
from sessiontrove.turn_render import (
    RenderOptions,
    compile_match_terms,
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
_HEADER_FIELD_MAX_CHARS = 200


def run_show(
    *,
    explicit_archive: Path | None,
    session_query: str,
    turns_spec: str | None,
    last: int | None = None,
    from_author: str | None = None,
    match: str | None = None,
    include_tools: bool,
    include_reasoning: bool,
    full: bool,
    max_chars: int,
    as_json: bool,
) -> int:
    """Show one archived session within ``max_chars`` and return the exit code."""
    try:
        check_non_negative("--max-chars", max_chars)
        _validate_last_and_turns(last, turns_spec)
        turn_range = _parse_turns(turns_spec)
        from_filter = parse_from_option(from_author)
        match_terms = _parse_match(match)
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
    except Exception as error:
        return error_exit_code(
            OSError(f"cannot read session {target.short_id}: {error}")
        )

    all_turns = group_turns(transcript.records)
    total_turns = count_turns(transcript.records)
    effective_range = _resolve_turn_range(
        turn_range, last=last, total_turns=total_turns
    )
    selected = select_turns(all_turns, effective_range)
    match_query = compile_match_terms(match_terms)
    render_options = RenderOptions(
        include_tools=include_tools,
        include_reasoning=include_reasoning,
        full=full,
        from_filter=from_filter,
        match_query=match_query,
        whole_word=True,
    )
    rendered_all = [
        item
        for turn in selected
        if (item := render_turn(turn, render_options)) is not None
    ]
    prefix_fallback = False
    if match_terms and not any(item.blocks for item in rendered_all):
        fallback_options = RenderOptions(
            include_tools=include_tools,
            include_reasoning=include_reasoning,
            full=full,
            from_filter=from_filter,
            match_query=match_query,
            whole_word=False,
        )
        fallback_rendered = [
            item
            for turn in selected
            if (item := render_turn(turn, fallback_options)) is not None
        ]
        if any(item.blocks for item in fallback_rendered):
            render_options = fallback_options
            rendered_all = fallback_rendered
            prefix_fallback = True
    config = ShowConfig(
        explicit_archive=explicit_archive,
        turn_range=effective_range,
        from_author=from_author,
        render=render_options,
        max_chars=max_chars,
        as_json=as_json,
        match_text=match,
    )
    omitted_items = sum(item.omitted_items for item in rendered_all)
    omitted_tools = sum(item.omitted_tools for item in rendered_all)
    rendered = (
        tuple(item for item in rendered_all if item.blocks)
        if match_terms
        else tuple(rendered_all)
    )
    tz_label = _show_timezone_label(target, rendered)
    header_lines = _format_header(
        target, total_turns, tz_label=tz_label, max_chars=max_chars
    )
    if transcript.note:
        header_lines.append(f"note: {sanitize_line(transcript.note)}")

    def render_output(candidate: BoundedOutput) -> str:
        if as_json:
            return encode_json(
                _build_json_payload(
                    root,
                    target,
                    total_turns,
                    candidate,
                    match_text=match,
                    prefix_fallback=prefix_fallback,
                    omitted_items=omitted_items,
                    tz_label=tz_label,
                    max_chars=max_chars,
                    note=transcript.note,
                )
            )
        return _render_full_text(
            header_lines,
            candidate,
            total_turns=total_turns,
            config=config,
            prefix_fallback=prefix_fallback,
            omitted_items=omitted_items,
            omitted_tools=omitted_tools,
        )

    bounded = fit_within_budget(
        rendered,
        all_turns=all_turns,
        target=target,
        config=config,
        render_output=render_output,
    )
    exit_code = _print_within_limit(render_output(bounded), max_chars)
    emit_freshness_warning(
        root,
        [item.session for item in indexed],
        explicit_archive=explicit_archive,
    )
    return exit_code


def _print_within_limit(output: str, max_chars: int) -> int:
    """Print ``output``, or an error when even its shortest form is too long."""
    if 0 < max_chars < len(output):
        # The output repeats the limit, so a longer number needs more room.
        needed = len(output) + len(str(len(output)))
        return error_exit_code(
            UsageError(
                f"--max-chars {max_chars} is too small for this session. "
                f"Use at least {needed}, or 0 for no limit."
            )
        )
    print(output)
    return 0


def _validate_last_and_turns(last: int | None, turns_spec: str | None) -> None:
    """Reject non-positive ``--last`` or using ``--last`` together with ``--turns``."""
    if last is None:
        return
    if turns_spec is not None:
        raise UsageError(
            "--last and --turns cannot be used together. Pass one or the other."
        )
    if last <= 0:
        raise UsageError(f"--last must be positive, got {last}.")


def _resolve_turn_range(
    turn_range: TurnRange | None, *, last: int | None, total_turns: int
) -> TurnRange | None:
    """Convert ``--last N`` into a tail :class:`TurnRange`, or return ``turn_range``."""
    if last is None or total_turns == 0:
        return turn_range
    return TurnRange(start=max(1, total_turns - last + 1), end=None)


def _parse_turns(turns_spec: str | None) -> TurnRange | None:
    """Parse ``--turns``, mapping invalid ranges to :class:`UsageError`."""
    if turns_spec is None:
        return None
    try:
        return parse_turn_range(turns_spec)
    except ValueError as error:
        raise UsageError(str(error)) from None


def _parse_match(match: str | None) -> tuple[str, ...]:
    """Parse ``--match TEXT`` into lowercased terms, rejecting blank input."""
    if match is None:
        return ()
    try:
        return parse_search_query(match)
    except ValueError:
        raise UsageError(
            '--match text must not be empty. Example: --match "rate limit".'
        ) from None


def _print_ambiguous_error(
    error: AmbiguousSessionError, *, explicit_archive: Path | None
) -> None:
    """Print ambiguous session candidates and an example ``show`` command."""
    print(f"error: {sanitize_line(str(error))}", file=sys.stderr)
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
        ["show"],
        explicit_archive=explicit_archive,
        positionals=(error.candidates[0].short_id,),
    )
    if example is not None:
        print(f"Example: {example}", file=sys.stderr)


def _show_timezone_label(target: IndexedSession, rendered: Sequence[Any]) -> str | None:
    """Return the local timezone label for displayed timestamps, or None if none."""
    stamps = [dt for dt in (target.started_at, target.activity_at) if dt is not None]
    for turn in rendered:
        for block in turn.blocks:
            parsed = parse_timestamp(block.data.get("timestamp"))
            if parsed is not None:
                stamps.append(parsed)
    return format_timezone_label(stamps) if stamps else None


def _bound_header_field(value: str, max_chars: int) -> str:
    """Clean one header value for text output, shortened when a limit is set."""
    limit = _HEADER_FIELD_MAX_CHARS if max_chars > 0 else 0
    return truncate_text(sanitize_line(value), limit, hint="pass --max-chars 0")[0]


def _bound_json_fields(fields: dict[str, Any]) -> dict[str, Any]:
    """Shorten long metadata values and name them in ``shortened``.

    Other values stay exactly as archived, so they can be used in a command. The
    id is never shortened.
    """
    bounded = {
        name: truncate_text(value, _HEADER_FIELD_MAX_CHARS, hint="pass --max-chars 0")
        for name, value in fields.items()
        if name != "id" and isinstance(value, str)
    }
    shortened = [name for name, (_, cut) in bounded.items() if cut]
    result = fields | {name: value for name, (value, _) in bounded.items()}
    return result | {"shortened": shortened} if shortened else result


def _format_header(
    target: IndexedSession,
    total_turns: int,
    *,
    tz_label: str | None = None,
    max_chars: int = 0,
) -> list[str]:
    """Build the sanitized header lines for one session."""
    session = target.session
    started_str = format_timestamp(target.started_at, session.started)
    updated_str = format_timestamp(target.activity_at, target.activity_raw)
    tz_part = f"  (times in {tz_label})" if tz_label else ""
    fork_part = (
        f"  forked from {_bound_header_field(target.forked_from, max_chars)}"
        if target.forked_from
        else ""
    )
    cwd_display = _bound_header_field(session.cwd or "-", max_chars)
    lines = [
        f"session: {sanitize_line(target.short_id)} "
        f"({_bound_header_field(target.native_id, max_chars)}){fork_part}",
        f"agent: {sanitize_line(session.agent or '-')}  "
        f"started: {started_str}  updated: {updated_str}  "
        f"turns: {total_turns}{tz_part}",
        f"cwd: {cwd_display}",
    ]
    if session.title:
        title_display = _bound_header_field(session.title, max_chars)
        lines.append(f"title: {title_display}")
    return lines


def _render_full_text(
    header_lines: Sequence[str],
    bounded: BoundedOutput,
    *,
    total_turns: int,
    config: ShowConfig,
    prefix_fallback: bool,
    omitted_items: int,
    omitted_tools: int,
) -> str:
    """Render the complete text output of ``show`` as a single string."""
    parts = ["\n".join(header_lines)]
    if not bounded.turns:
        parts.append(
            _empty_show_message(
                total_turns=total_turns,
                config=config,
                omitted_items=omitted_items,
                omitted_tools=omitted_tools,
            )
        )
        return "\n\n".join(parts)
    if prefix_fallback and config.match_text is not None:
        query = sanitize_line(config.match_text)
        parts.append(
            f"No whole-word matches for {query!r}; "
            "showing matches at the start of longer words."
        )
    parts.extend(format_turn_text(turn) for turn in bounded.turns)
    if config.match_text is not None:
        noun = "other item" if omitted_items == 1 else "other items"
        parts.append(f"[{omitted_items} {noun} omitted by --match]")
    if bounded.truncated and bounded.next_cmd is not None:
        parts.append(
            f"[output reached --max-chars {config.max_chars}]\n"
            f"Continue: {bounded.next_cmd}"
        )
    elif bounded.next_cmd is not None:
        parts.append(f"Next: {bounded.next_cmd}")
    return "\n\n".join(parts)


def _empty_show_message(
    *,
    total_turns: int,
    config: ShowConfig,
    omitted_items: int,
    omitted_tools: int,
) -> str:
    """Format the message shown when ``show`` has zero turns to display."""
    if config.match_text is not None:
        query = sanitize_line(config.match_text)
        hints: list[str] = []
        if config.from_author is None:
            if not config.render.include_tools and omitted_tools > 0:
                hints.append(f"add --tools ({omitted_tools} tool items skipped)")
            if not config.render.include_reasoning:
                hints.append("add --reasoning")
        suffix = f" Try: {'; '.join(hints)}." if hints else ""
        return (
            f"No items matching --match {query!r} "
            f"({omitted_items} other items omitted).{suffix}"
        )
    if config.from_author is not None:
        return f"No messages matching --from {sanitize_line(config.from_author)}."
    if config.turn_range is not None:
        return (
            f"No turns in range {config.turn_range.format()} "
            f"(session has {total_turns} turns)."
        )
    return "No messages in session."


def _build_json_payload(
    root: Path,
    target: IndexedSession,
    total_turns: int,
    bounded: BoundedOutput,
    *,
    match_text: str | None,
    prefix_fallback: bool,
    omitted_items: int,
    tz_label: str | None,
    max_chars: int = 0,
    note: str | None = None,
) -> dict[str, Any]:
    """Build the JSON payload for ``show --json``."""
    session_meta = session_json_fields(target, turns=total_turns)
    if max_chars > 0:
        session_meta = _bound_json_fields(session_meta)
    payload: dict[str, Any] = {
        "archive": str(root),
        "session": session_meta,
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
    if tz_label is not None:
        payload["timezone"] = tz_label
    if note is not None:
        payload["note"] = note
    if match_text is not None:
        payload["match"] = match_text
        if bounded.turns:
            payload["match_mode"] = "prefix" if prefix_fallback else "whole_word"
        payload["omitted_items"] = omitted_items
    return payload
