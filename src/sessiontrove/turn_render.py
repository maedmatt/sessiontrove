"""Render transcript turns and records into sanitized, bounded display blocks."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from sessiontrove.authors import format_author_label, matches_author_filter
from sessiontrove.records import (
    AssistantRecord,
    AttachmentPart,
    Author,
    CompactionRecord,
    ImagePart,
    Part,
    Record,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolResultRecord,
    UserRecord,
)
from sessiontrove.text_format import sanitize_line, sanitize_multiline, truncate_text
from sessiontrove.turns import Turn

TOOL_TEXT_LIMIT = 1000


@dataclass(frozen=True, slots=True)
class RenderOptions:
    """Formatting switches for rendering transcript turns."""

    include_tools: bool
    include_reasoning: bool
    full: bool
    from_filter: tuple[Author, str | None] | None = None


@dataclass(frozen=True, slots=True)
class RenderedBlock:
    """One formatted message block inside a turn, in text and JSON forms."""

    text: str
    data: dict[str, Any]


@dataclass(frozen=True, slots=True)
class RenderedTurn:
    """One formatted turn ready for bounded text or JSON output."""

    number: int
    blocks: tuple[RenderedBlock, ...]
    omitted_tools: int


def render_turn(turn: Turn, options: RenderOptions) -> RenderedTurn | None:
    """Convert one :class:`Turn` into formatted blocks, or None if filtered out."""
    from_filter = options.from_filter
    if from_filter is not None and from_filter[0] != "system":
        starter = turn.records[0] if turn.records else None
        if not isinstance(starter, UserRecord) or not matches_author_filter(
            starter.author, starter.sender, from_filter[0], from_filter[1]
        ):
            return None
    blocks: list[RenderedBlock] = []
    omitted_tools = 0
    for record in turn.records:
        if from_filter is not None and not _record_passes_from(record, from_filter):
            continue
        block, skipped = _render_record(record, options)
        omitted_tools += skipped
        if block is not None:
            blocks.append(block)
    if from_filter is not None and not blocks:
        return None
    return RenderedTurn(
        number=turn.number, blocks=tuple(blocks), omitted_tools=omitted_tools
    )


def _record_passes_from(record: Record, from_filter: tuple[Author, str | None]) -> bool:
    """Return whether ``record`` should appear under ``--from``."""
    filter_author, filter_sender = from_filter
    if filter_author == "system":
        return isinstance(record, UserRecord) and record.author == "system"
    if isinstance(record, UserRecord):
        return matches_author_filter(
            record.author, record.sender, filter_author, filter_sender
        )
    return True


def format_turn_text(turn: RenderedTurn) -> str:
    """Render one :class:`RenderedTurn` as plain text."""
    sections = [f"--- turn {turn.number} ---"]
    sections.extend(block.text for block in turn.blocks)
    if turn.omitted_tools > 0:
        noun = "tool item" if turn.omitted_tools == 1 else "tool items"
        sections.append(f"[{turn.omitted_tools} {noun} omitted; pass --tools]")
    return "\n\n".join(sections)


def _render_record(
    record: Record, options: RenderOptions
) -> tuple[RenderedBlock | None, int]:
    """Render one transcript record, returning ``(block, num_omitted_tools)``."""
    if isinstance(record, UserRecord):
        return _render_user(record), 0
    if isinstance(record, AssistantRecord):
        return _render_assistant(record, options)
    if isinstance(record, ToolResultRecord):
        if not options.include_tools:
            return None, 1
        return _render_tool_result(record, options), 0
    if isinstance(record, CompactionRecord):
        return (
            RenderedBlock(
                text="[context compacted]",
                data={"role": "compaction", "timestamp": record.header.timestamp},
            ),
            0,
        )
    return None, 0


def _render_user(record: UserRecord) -> RenderedBlock | None:
    """Render a user-side message with its author label and named media markers."""
    lines, parts_json = _render_common_parts(record.parts)
    if not lines:
        return None
    label = sanitize_line(format_author_label(record.author, record.sender))
    data: dict[str, Any] = {
        "role": "user",
        "author": record.author,
        "sender": record.sender,
        "timestamp": record.header.timestamp,
        "parts": parts_json,
    }
    return RenderedBlock(text=f"{label}:\n" + "\n".join(lines), data=data)


def _render_assistant(
    record: AssistantRecord, options: RenderOptions
) -> tuple[RenderedBlock | None, int]:
    """Render an assistant message, omitting reasoning and tools unless requested."""
    lines: list[str] = []
    parts_json: list[dict[str, Any]] = []
    omitted_tools = 0
    tool_limit = 0 if options.full else TOOL_TEXT_LIMIT
    for part in record.parts:
        if isinstance(part, ThinkingPart):
            if options.include_reasoning and part.text:
                cleaned = sanitize_multiline(part.text)
                lines.append(f"[reasoning]\n{cleaned}")
                parts_json.append({"type": "reasoning", "text": cleaned})
        elif isinstance(part, ToolCallPart):
            if not options.include_tools:
                omitted_tools += 1
                continue
            call_line, call_data = _format_tool_call(part, tool_limit)
            lines.append(call_line)
            parts_json.append(call_data)
        else:
            extra_lines, extra_json = _render_common_parts((part,))
            lines.extend(extra_lines)
            parts_json.extend(extra_json)
    if not lines:
        return None, omitted_tools
    label = (
        f"assistant ({sanitize_line(record.model)}):" if record.model else "assistant:"
    )
    data: dict[str, Any] = {
        "role": "assistant",
        "author": "assistant",
        "sender": None,
        "timestamp": record.header.timestamp,
        "model": record.model,
        "parts": parts_json,
    }
    return RenderedBlock(text=f"{label}\n" + "\n".join(lines), data=data), omitted_tools


def _render_tool_result(
    record: ToolResultRecord, options: RenderOptions
) -> RenderedBlock:
    """Render a tool result record, truncating text unless ``--full``."""
    tool_limit = 0 if options.full else TOOL_TEXT_LIMIT
    name = sanitize_line(record.tool_name or "tool")
    suffix = " (error)" if record.is_error else ""
    lines: list[str] = []
    parts_json: list[dict[str, Any]] = []
    for part in record.parts:
        if isinstance(part, TextPart):
            if part.text:
                cleaned = sanitize_multiline(part.text)
                bounded, cut = truncate_text(cleaned, tool_limit)
                lines.append(bounded)
                parts_json.append({"type": "text", "text": bounded, "truncated": cut})
        else:
            extra_lines, extra_json = _render_common_parts((part,))
            lines.extend(extra_lines)
            parts_json.extend(extra_json)
    body = "\n".join(lines) if lines else "(empty)"
    data: dict[str, Any] = {
        "role": "tool_result",
        "author": "tool_result",
        "sender": None,
        "timestamp": record.header.timestamp,
        "tool_name": record.tool_name,
        "is_error": record.is_error,
        "parts": parts_json,
    }
    return RenderedBlock(text=f"[tool result: {name}{suffix}]\n{body}", data=data)


def _render_common_parts(
    parts: Sequence[Part],
) -> tuple[list[str], list[dict[str, Any]]]:
    """Render text, image, and attachment parts without printing binary data."""
    lines: list[str] = []
    parts_json: list[dict[str, Any]] = []
    for part in parts:
        if isinstance(part, TextPart) and part.text:
            cleaned = sanitize_multiline(part.text)
            lines.append(cleaned)
            parts_json.append({"type": "text", "text": cleaned})
        elif isinstance(part, ImagePart):
            label = sanitize_line(part.name or part.file or part.mime_type or "image")
            lines.append(f"[image: {label}]")
            parts_json.append(
                {
                    "type": "image",
                    "name": part.name or part.file,
                    "mime_type": part.mime_type,
                }
            )
        elif isinstance(part, AttachmentPart):
            label = sanitize_line(
                part.name or part.file or part.mime_type or "attachment"
            )
            size_note = f" ({part.size} bytes)" if part.size is not None else ""
            lines.append(f"[attachment: {label}{size_note}]")
            parts_json.append(
                {
                    "type": "attachment",
                    "name": part.name or part.file,
                    "mime_type": part.mime_type,
                    "size": part.size,
                }
            )
    return lines, parts_json


def _format_tool_call(
    part: ToolCallPart, tool_limit: int
) -> tuple[str, dict[str, Any]]:
    """Format one tool invocation with bounded argument text."""
    name = sanitize_line(part.name or "tool")
    if part.arguments is None:
        return f"[tool call: {name}]", {"type": "tool_call", "name": part.name}
    raw_args = (
        part.arguments
        if isinstance(part.arguments, str)
        else _safe_json_dumps(part.arguments)
    )
    cleaned = sanitize_multiline(raw_args)
    bounded, cut = truncate_text(cleaned, tool_limit)
    return (
        f"[tool call: {name}]\n{bounded}",
        {
            "type": "tool_call",
            "name": part.name,
            "arguments": bounded,
            "truncated": cut,
        },
    )


def _safe_json_dumps(value: Any) -> str:
    """Serialize ``value`` cleanly for tool argument display."""
    try:
        return json.dumps(value, ensure_ascii=False)
    except TypeError, ValueError:
        return str(value)
