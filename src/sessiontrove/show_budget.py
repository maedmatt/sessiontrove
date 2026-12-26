"""Character-budget trimming and continuation commands for ``sessiontrove show``."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sessiontrove.session_index import IndexedSession
from sessiontrove.text_format import (
    DEFAULT_MAX_CHARS,
    format_cli_command,
    truncate_text,
)
from sessiontrove.turn_render import RenderedBlock, RenderedTurn, RenderOptions
from sessiontrove.turns import Turn, TurnRange

_FIELD_MAX_CHARS = 200


@dataclass(frozen=True, slots=True)
class ShowConfig:
    """Formatting and continuation options for one ``show`` invocation."""

    explicit_archive: Path | None
    turn_range: TurnRange | None
    from_author: str | None
    render: RenderOptions
    max_chars: int
    as_json: bool
    match_text: str | None = None


@dataclass(frozen=True, slots=True)
class BoundedOutput:
    """Result of fitting rendered turns into ``max_chars``."""

    turns: tuple[RenderedTurn, ...]
    truncated: bool
    next_cmd: str | None


def fit_within_budget(
    turns: Sequence[RenderedTurn],
    *,
    all_turns: Sequence[Turn],
    target: IndexedSession,
    config: ShowConfig,
    render_output: Callable[[BoundedOutput], str],
) -> BoundedOutput:
    """Trim ``turns`` to ``config.max_chars`` at a turn or message boundary."""
    if not turns:
        return BoundedOutput(turns=(), truncated=False, next_cmd=None)
    if config.max_chars == 0:
        next_cmd = after_slice_command(turns[-1].number, all_turns, target, config)
        return BoundedOutput(turns=tuple(turns), truncated=False, next_cmd=next_cmd)

    kept: list[RenderedTurn] = []
    for index, turn in enumerate(turns):
        is_last = index == len(turns) - 1
        if is_last:
            trial_next = after_slice_command(turn.number, all_turns, target, config)
            trial = BoundedOutput(
                turns=(*kept, turn), truncated=False, next_cmd=trial_next
            )
        else:
            trial_next = continue_from_turn(turns[index + 1].number, target, config)
            trial = BoundedOutput(
                turns=(*kept, turn), truncated=True, next_cmd=trial_next
            )
        if len(render_output(trial)) <= config.max_chars:
            kept.append(turn)
            continue
        if kept:
            next_cmd = continue_from_turn(turn.number, target, config)
            return BoundedOutput(turns=tuple(kept), truncated=True, next_cmd=next_cmd)
        trimmed = _trim_single_turn(
            turn, target=target, config=config, render_output=render_output
        )
        next_cmd = continue_oversized_turn(turn.number, target, config)
        return BoundedOutput(turns=(trimmed,), truncated=True, next_cmd=next_cmd)

    next_cmd = after_slice_command(turns[-1].number, all_turns, target, config)
    return BoundedOutput(turns=tuple(kept), truncated=False, next_cmd=next_cmd)


def _trim_single_turn(
    turn: RenderedTurn,
    *,
    target: IndexedSession,
    config: ShowConfig,
    render_output: Callable[[BoundedOutput], str],
) -> RenderedTurn:
    """Keep leading message blocks of one oversized turn within ``max_chars``."""
    next_cmd = continue_oversized_turn(turn.number, target, config)

    def candidate_for(blocks: Sequence[RenderedBlock]) -> BoundedOutput:
        return BoundedOutput(
            turns=(
                RenderedTurn(
                    number=turn.number,
                    blocks=tuple(blocks),
                    omitted_tools=turn.omitted_tools,
                    omitted_items=turn.omitted_items,
                ),
            ),
            truncated=True,
            next_cmd=next_cmd,
        )

    kept: list[RenderedBlock] = []
    for block in turn.blocks:
        if len(render_output(candidate_for((*kept, block)))) <= config.max_chars:
            kept.append(block)
            continue
        if not kept:
            kept.append(
                _fit_oversized_block(
                    block,
                    candidate_for=candidate_for,
                    render_output=render_output,
                    max_chars=config.max_chars,
                )
            )
        break
    return RenderedTurn(
        number=turn.number,
        blocks=tuple(kept),
        omitted_tools=turn.omitted_tools,
        omitted_items=turn.omitted_items,
    )


def _fit_oversized_block(
    block: RenderedBlock,
    *,
    candidate_for: Callable[[Sequence[RenderedBlock]], BoundedOutput],
    render_output: Callable[[BoundedOutput], str],
    max_chars: int,
) -> RenderedBlock:
    """Shorten ``block`` via binary search so rendered output stays <= ``max_chars``."""
    upper = max(len(block.text), _block_data_text_len(block.data))
    lo, hi = 0, upper
    best = _shorten_block(block, 0)
    while lo <= hi:
        mid = (lo + hi) // 2
        trial = _shorten_block(block, mid)
        if len(render_output(candidate_for((trial,)))) <= max_chars:
            best = trial
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def _block_data_text_len(data: dict[str, Any]) -> int:
    """Return the total length of the parts in ``data`` when written out."""
    parts = data.get("parts")
    if not isinstance(parts, list):
        return 0
    total = 0
    for part in parts:
        if not isinstance(part, dict):
            continue
        total += len(str(part))
    return total


def _shorten_block(block: RenderedBlock, char_limit: int) -> RenderedBlock:
    """Build a truncated copy of ``block`` keeping all structured JSON fields."""
    cut_text, _ = truncate_text(
        block.text, max(1, char_limit), hint="pass --max-chars 0"
    )
    new_data = {
        key: truncate_text(value, _FIELD_MAX_CHARS, hint="")[0]
        if isinstance(value, str)
        else value
        for key, value in block.data.items()
    }
    new_data["truncated"] = True
    parts = block.data.get("parts")
    if isinstance(parts, list):
        new_data["parts"] = _shorten_parts(parts, char_limit)
    return RenderedBlock(text=cut_text, data=new_data)


def _shorten_parts(parts: list[Any], char_limit: int) -> list[Any]:
    """Truncate text/argument fields across ``parts`` to fit ``char_limit`` chars."""
    remaining = max(0, char_limit)
    shortened: list[Any] = []
    for part in parts:
        if not isinstance(part, dict):
            shortened.append(part)
            continue
        copy = dict(part)
        key = "text" if isinstance(copy.get("text"), str) else None
        if key is None and isinstance(copy.get("arguments"), str):
            key = "arguments"
        if key is None:
            remaining -= len(str(copy))
            if remaining < 0:
                break
            shortened.append(copy)
            continue
        raw = copy[key]
        if remaining <= 0:
            if not shortened:
                copy[key], _ = truncate_text(raw, 1, hint="pass --max-chars 0")
                copy["truncated"] = True
                shortened.append(copy)
            break
        if len(raw) <= remaining:
            remaining -= len(raw)
            shortened.append(copy)
            continue
        copy[key], _ = truncate_text(raw, remaining, hint="pass --max-chars 0")
        copy["truncated"] = True
        shortened.append(copy)
        break
    return shortened


def continue_from_turn(
    turn_number: int, target: IndexedSession, config: ShowConfig
) -> str | None:
    """Build the exact command that continues starting at ``turn_number``."""
    end = config.turn_range.end if config.turn_range is not None else None
    spec = f"{turn_number}-{end}" if end is not None else f"{turn_number}-"
    return build_show_command(target.short_id, spec, config)


def continue_oversized_turn(
    turn_number: int, target: IndexedSession, config: ShowConfig
) -> str | None:
    """Build the command that shows all of one turn that exceeded ``--max-chars``."""
    return build_show_command(
        target.short_id, str(turn_number), config, override_max_chars=0
    )


def after_slice_command(
    last_shown: int,
    all_turns: Sequence[Turn],
    target: IndexedSession,
    config: ShowConfig,
) -> str | None:
    """Suggest the remaining turns when ``--turns`` ended before the last turn."""
    if config.turn_range is None or config.turn_range.end is None:
        return None
    boundary = max(last_shown, config.turn_range.end)
    later = [turn.number for turn in all_turns if turn.number > boundary]
    if not later:
        return None
    return build_show_command(target.short_id, f"{later[0]}-", config)


def build_show_command(
    short_id: str,
    turns_spec: str,
    config: ShowConfig,
    *,
    override_max_chars: int | None = None,
) -> str | None:
    """Assemble a ``sessiontrove show`` command preserving active flags."""
    parts = ["show", "--turns", turns_spec]
    if config.from_author is not None:
        parts.extend(["--from", config.from_author])
    if config.match_text is not None:
        parts.extend(["--match", config.match_text])
    if config.render.include_tools:
        parts.append("--tools")
    if config.render.include_reasoning:
        parts.append("--reasoning")
    if config.render.full:
        parts.append("--full")
    if config.as_json:
        parts.append("--json")
    max_chars = (
        override_max_chars if override_max_chars is not None else config.max_chars
    )
    if max_chars != DEFAULT_MAX_CHARS:
        parts.extend(["--max-chars", str(max_chars)])
    return format_cli_command(
        parts, explicit_archive=config.explicit_archive, positionals=(short_id,)
    )
