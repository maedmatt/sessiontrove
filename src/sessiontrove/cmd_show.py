"""Implementation of ``sessiontrove show``."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from sessiontrove.archive_query import (
    AmbiguousSessionError,
    IndexedSession,
    format_freshness_warning,
    load_indexed_sessions,
    require_archive_dir,
    resolve_archive_path,
    resolve_session_id,
)
from sessiontrove.text_format import (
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

DEFAULT_MAX_CHARS = 20000
_MAX_AMBIGUOUS_CANDIDATES = 10


@dataclass(frozen=True, slots=True)
class _ShowConfig:
    """Formatting and continuation options for one ``show`` invocation."""

    explicit_archive: Path | None
    turn_range: TurnRange | None
    render: RenderOptions
    max_chars: int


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
    include_tools: bool,
    include_reasoning: bool,
    full: bool,
    max_chars: int,
    as_json: bool,
) -> int:
    """Show one archived session within ``max_chars`` and return the exit code."""
    if max_chars < 0:
        print(
            f"error: --max-chars must be 0 or greater, got {max_chars}. "
            "Use 0 for no limit.",
            file=sys.stderr,
        )
        return 1
    try:
        turn_range = parse_turn_range(turns_spec) if turns_spec is not None else None
        root = require_archive_dir(resolve_archive_path(explicit_archive))
        indexed, harnesses = load_indexed_sessions(root)
        target = resolve_session_id(session_query, indexed)
    except AmbiguousSessionError as error:
        _print_ambiguous_error(error, explicit_archive=explicit_archive)
        return 1
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    harness = harnesses.get(target.session.agent or "")
    if harness is None:
        print(
            f"error: no reader registered for agent {target.session.agent!r}.",
            file=sys.stderr,
        )
        return 1
    try:
        transcript = harness.parse(target.session)
    except OSError as error:
        print(f"error: cannot read session {target.short_id}: {error}", file=sys.stderr)
        return 1

    all_turns = group_turns(transcript.records)
    selected = select_turns(all_turns, turn_range)
    total_turns = count_turns(transcript.records)
    render_options = RenderOptions(
        include_tools=include_tools,
        include_reasoning=include_reasoning,
        full=full,
    )
    config = _ShowConfig(
        explicit_archive=explicit_archive,
        turn_range=turn_range,
        render=render_options,
        max_chars=max_chars,
    )
    rendered = tuple(render_turn(turn, render_options) for turn in selected)
    header_lines = _format_header(target, total_turns)
    bounded = _fit_within_budget(
        rendered,
        all_turns=all_turns,
        target=target,
        config=config,
        header_len=len("\n".join(header_lines)) + 2,
    )

    if as_json:
        _print_json(root, target, total_turns, bounded)
    else:
        _print_text(header_lines, bounded, total_turns=total_turns, config=config)

    warning = format_freshness_warning(
        root, [item.session for item in indexed], explicit_archive=explicit_archive
    )
    if warning is not None:
        print(warning, file=sys.stderr)
    return 0


def _print_ambiguous_error(
    error: AmbiguousSessionError, *, explicit_archive: Path | None
) -> None:
    """Print ambiguous session candidates and an example ``show`` command."""
    print(f"error: {error}", file=sys.stderr)
    for candidate in error.candidates[:_MAX_AMBIGUOUS_CANDIDATES]:
        date_str = format_timestamp(candidate.started_at, candidate.session.started)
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
    date_str = format_timestamp(target.started_at, session.started)
    lines = [
        f"session: {sanitize_line(target.short_id)} "
        f"({sanitize_line(target.native_id)})",
        f"agent: {sanitize_line(session.agent or '-')}  "
        f"started: {date_str}  turns: {total_turns}",
        f"cwd: {sanitize_line(session.cwd or '-')}",
    ]
    if session.title:
        lines.append(f"title: {sanitize_line(session.title)}")
    return lines


def _fit_within_budget(
    turns: Sequence[RenderedTurn],
    *,
    all_turns: Sequence[Turn],
    target: IndexedSession,
    config: _ShowConfig,
    header_len: int,
) -> _BoundedOutput:
    """Trim ``turns`` to ``config.max_chars`` at a turn or message boundary."""
    if not turns:
        return _BoundedOutput(turns=(), truncated=False, next_cmd=None)
    if config.max_chars == 0:
        next_cmd = _after_slice_command(turns[-1].number, all_turns, target, config)
        return _BoundedOutput(turns=tuple(turns), truncated=False, next_cmd=next_cmd)

    budget = max(200, config.max_chars - header_len - 120)
    kept: list[RenderedTurn] = []
    used = 0
    for turn in turns:
        turn_len = len(format_turn_text(turn)) + 2
        if used + turn_len <= budget:
            kept.append(turn)
            used += turn_len
            continue
        if kept:
            next_cmd = _continue_from_turn(turn.number, target, config)
            return _BoundedOutput(turns=tuple(kept), truncated=True, next_cmd=next_cmd)
        trimmed_turn = _trim_single_turn(turn, budget)
        next_cmd = _continue_oversized_turn(turn.number, target, config)
        return _BoundedOutput(turns=(trimmed_turn,), truncated=True, next_cmd=next_cmd)

    next_cmd = _after_slice_command(turns[-1].number, all_turns, target, config)
    return _BoundedOutput(turns=tuple(kept), truncated=False, next_cmd=next_cmd)


def _trim_single_turn(turn: RenderedTurn, budget: int) -> RenderedTurn:
    """Keep leading message blocks of one oversized turn within ``budget``."""
    kept: list[RenderedBlock] = []
    used = len(f"--- turn {turn.number} ---\n")
    for block in turn.blocks:
        block_len = len(block.text) + 2
        if used + block_len <= budget:
            kept.append(block)
            used += block_len
            continue
        if not kept:
            remaining = max(80, budget - used)
            cut_text, _ = truncate_text(
                block.text, remaining, hint="pass --max-chars 0"
            )
            kept.append(
                RenderedBlock(
                    text=cut_text,
                    data={**block.data, "truncated": True, "text_preview": cut_text},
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


def _print_text(
    header_lines: Sequence[str],
    bounded: _BoundedOutput,
    *,
    total_turns: int,
    config: _ShowConfig,
) -> None:
    """Print the formatted conversation and continuation command as plain text."""
    print("\n".join(header_lines))
    if not bounded.turns:
        if config.turn_range is not None:
            print(
                f"\nNo turns in range {config.turn_range.format()} "
                f"(session has {total_turns} turns)."
            )
        else:
            print("\nNo messages in session.")
        return
    for turn in bounded.turns:
        print()
        print(format_turn_text(turn))
    if bounded.truncated and bounded.next_cmd is not None:
        print(f"\n[output reached --max-chars {config.max_chars}]")
        print(f"Continue: {bounded.next_cmd}")
    elif bounded.next_cmd is not None:
        print(f"\nNext: {bounded.next_cmd}")


def _print_json(
    root: Path,
    target: IndexedSession,
    total_turns: int,
    bounded: _BoundedOutput,
) -> None:
    """Print the ``show`` payload as JSON."""
    session = target.session
    payload = {
        "archive": str(root),
        "session": {
            "id": target.short_id,
            "native_id": target.native_id,
            "agent": session.agent,
            "machine": session.machine,
            "started": session.started,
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
    print(encode_json(payload))
