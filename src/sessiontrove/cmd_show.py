"""Implementation of ``sessiontrove show``."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sessiontrove.archive_query import (
    AmbiguousSessionError,
    IndexedSession,
    UsageError,
    check_non_negative,
    emit_freshness_warning,
    error_exit_code,
    load_indexed_sessions,
    parse_from_option,
    require_archive_dir,
    resolve_archive_path,
    resolve_session_id,
)
from sessiontrove.text_format import (
    DEFAULT_MAX_CHARS,
    encode_json,
    format_cli_command,
    format_timestamp,
    sanitize_line,
    truncate_text,
)
from sessiontrove.turn_render import (
    RenderedBlock,
    RenderedTurn,
    RenderOptions,
    format_turn_text,
    render_turn,
)
from sessiontrove.turns import (
    Turn,
    TurnRange,
    count_turns,
    group_turns,
    parse_turn_range,
    select_turns,
)

_MAX_AMBIGUOUS_CANDIDATES = 10


@dataclass(frozen=True, slots=True)
class _ShowConfig:
    """Formatting and continuation options for one ``show`` invocation."""

    explicit_archive: Path | None
    turn_range: TurnRange | None
    from_author: str | None
    render: RenderOptions
    max_chars: int
    as_json: bool


@dataclass(frozen=True, slots=True)
class _BoundedOutput:
    """Result of fitting rendered turns into ``max_chars``."""

    turns: tuple[RenderedTurn, ...]
    truncated: bool
    next_cmd: str | None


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
    config = _ShowConfig(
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
    bounded = _fit_within_budget(
        rendered,
        root=root,
        all_turns=all_turns,
        target=target,
        total_turns=total_turns,
        config=config,
        header_lines=header_lines,
    )

    if as_json:
        print(encode_json(_build_json_payload(root, target, total_turns, bounded)))
    else:
        _print_text(header_lines, bounded, total_turns=total_turns, config=config)

    emit_freshness_warning(root, indexed, explicit_archive=explicit_archive)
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


def _fit_within_budget(
    turns: Sequence[RenderedTurn],
    *,
    root: Path,
    all_turns: Sequence[Turn],
    target: IndexedSession,
    total_turns: int,
    config: _ShowConfig,
    header_lines: Sequence[str],
) -> _BoundedOutput:
    """Trim ``turns`` to ``config.max_chars`` at a turn or message boundary."""
    if not turns:
        return _BoundedOutput(turns=(), truncated=False, next_cmd=None)
    if config.max_chars == 0:
        next_cmd = _after_slice_command(turns[-1].number, all_turns, target, config)
        return _BoundedOutput(turns=tuple(turns), truncated=False, next_cmd=next_cmd)

    def fits(candidate: _BoundedOutput) -> bool:
        if config.as_json:
            payload = _build_json_payload(root, target, total_turns, candidate)
            return len(encode_json(payload)) <= config.max_chars
        return len(_render_full_text(header_lines, candidate, total_turns, config)) <= (
            config.max_chars
        )

    kept: list[RenderedTurn] = []
    for index, turn in enumerate(turns):
        is_last = index == len(turns) - 1
        if is_last:
            trial_next = _after_slice_command(turn.number, all_turns, target, config)
            trial = _BoundedOutput(
                turns=(*kept, turn), truncated=False, next_cmd=trial_next
            )
        else:
            trial_next = _continue_from_turn(turns[index + 1].number, target, config)
            trial = _BoundedOutput(
                turns=(*kept, turn), truncated=True, next_cmd=trial_next
            )
        if fits(trial):
            kept.append(turn)
            continue
        if kept:
            next_cmd = _continue_from_turn(turn.number, target, config)
            return _BoundedOutput(turns=tuple(kept), truncated=True, next_cmd=next_cmd)
        trimmed = _trim_single_turn(
            turn,
            root=root,
            target=target,
            total_turns=total_turns,
            config=config,
            header_lines=header_lines,
        )
        next_cmd = _continue_oversized_turn(turn.number, target, config)
        return _BoundedOutput(turns=(trimmed,), truncated=True, next_cmd=next_cmd)

    next_cmd = _after_slice_command(turns[-1].number, all_turns, target, config)
    return _BoundedOutput(turns=tuple(kept), truncated=False, next_cmd=next_cmd)


def _trim_single_turn(
    turn: RenderedTurn,
    *,
    root: Path,
    target: IndexedSession,
    total_turns: int,
    config: _ShowConfig,
    header_lines: Sequence[str],
) -> RenderedTurn:
    """Keep leading message blocks of one oversized turn within ``max_chars``."""
    next_cmd = _continue_oversized_turn(turn.number, target, config)

    def fits(blocks: Sequence[RenderedBlock]) -> bool:
        candidate = _BoundedOutput(
            turns=(
                RenderedTurn(
                    number=turn.number,
                    blocks=tuple(blocks),
                    omitted_tools=turn.omitted_tools,
                ),
            ),
            truncated=True,
            next_cmd=next_cmd,
        )
        if config.as_json:
            payload = _build_json_payload(root, target, total_turns, candidate)
            return len(encode_json(payload)) <= config.max_chars
        return len(_render_full_text(header_lines, candidate, total_turns, config)) <= (
            config.max_chars
        )

    kept: list[RenderedBlock] = []
    for block in turn.blocks:
        if fits((*kept, block)):
            kept.append(block)
            continue
        if not kept:
            overhead = len(
                _render_full_text(
                    header_lines,
                    _BoundedOutput(
                        turns=(RenderedTurn(turn.number, (), turn.omitted_tools),),
                        truncated=True,
                        next_cmd=next_cmd,
                    ),
                    total_turns,
                    config,
                )
            )
            remaining = max(80, config.max_chars - overhead - 40)
            cut_text, _ = truncate_text(
                block.text, remaining, hint="pass --max-chars 0"
            )
            kept.append(
                RenderedBlock(
                    text=cut_text,
                    data={
                        "role": block.data.get("role"),
                        "timestamp": block.data.get("timestamp"),
                        "truncated": True,
                        "text_preview": cut_text,
                    },
                )
            )
        break
    return RenderedTurn(
        number=turn.number, blocks=tuple(kept), omitted_tools=turn.omitted_tools
    )


def _continue_from_turn(
    turn_number: int, target: IndexedSession, config: _ShowConfig
) -> str:
    """Build the exact command that continues starting at ``turn_number``."""
    end = config.turn_range.end if config.turn_range is not None else None
    spec = f"{turn_number}-{end}" if end is not None else f"{turn_number}-"
    return _build_show_command(target.short_id, spec, config)


def _continue_oversized_turn(
    turn_number: int, target: IndexedSession, config: _ShowConfig
) -> str:
    """Build the command that shows all of one turn that exceeded ``--max-chars``."""
    return _build_show_command(
        target.short_id, str(turn_number), config, override_max_chars=0
    )


def _after_slice_command(
    last_shown: int,
    all_turns: Sequence[Turn],
    target: IndexedSession,
    config: _ShowConfig,
) -> str | None:
    """Suggest the remaining turns when ``--turns`` ended before the last turn."""
    later = [turn.number for turn in all_turns if turn.number > last_shown]
    if not later:
        return None
    return _build_show_command(target.short_id, f"{later[0]}-", config)


def _build_show_command(
    short_id: str,
    turns_spec: str,
    config: _ShowConfig,
    *,
    override_max_chars: int | None = None,
) -> str:
    """Assemble a ``sessiontrove show`` command preserving active flags."""
    parts = ["show", short_id, "--turns", turns_spec]
    if config.from_author is not None:
        parts.extend(["--from", config.from_author])
    if config.render.include_tools:
        parts.append("--tools")
    if config.render.include_reasoning:
        parts.append("--reasoning")
    if config.render.full:
        parts.append("--full")
    max_chars = (
        override_max_chars if override_max_chars is not None else config.max_chars
    )
    if max_chars != DEFAULT_MAX_CHARS:
        parts.extend(["--max-chars", str(max_chars)])
    return format_cli_command(parts, explicit_archive=config.explicit_archive)


def _render_full_text(
    header_lines: Sequence[str],
    bounded: _BoundedOutput,
    total_turns: int,
    config: _ShowConfig,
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


def _print_text(
    header_lines: Sequence[str],
    bounded: _BoundedOutput,
    *,
    total_turns: int,
    config: _ShowConfig,
) -> None:
    """Print the formatted conversation and continuation command as plain text."""
    print(_render_full_text(header_lines, bounded, total_turns, config))


def _build_json_payload(
    root: Path,
    target: IndexedSession,
    total_turns: int,
    bounded: _BoundedOutput,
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
