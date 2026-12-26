"""Render transcript turns and records into sanitized, bounded display blocks."""

from __future__ import annotations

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
from sessiontrove.search_engine import (
    join_text_parts,
    tool_call_text,
    tool_result_text,
)
from sessiontrove.search_query import (
    CompiledQuery,
    compile_query,
    extract_match_windows,
    matches_query,
)
from sessiontrove.text_format import (
    format_optional_timestamp,
    format_tool_arguments,
    indent_archived_text,
    sanitize_line,
    sanitize_multiline,
    truncate_text,
)
from sessiontrove.turns import Turn

TOOL_TEXT_LIMIT = 1000


@dataclass(frozen=True, slots=True)
class RenderOptions:
    """Formatting switches for rendering transcript turns."""

    include_tools: bool
    include_reasoning: bool
    full: bool
    from_filter: tuple[Author, str | None] | None = None
    match_query: CompiledQuery = CompiledQuery((), ())
    whole_word: bool = True

    @property
    def has_match(self) -> bool:
        """Return whether ``--match`` filtering is active."""
        return not self.match_query.is_empty


def compile_match_terms(terms: Sequence[str]) -> CompiledQuery:
    """Compile ``--match`` terms into a :class:`CompiledQuery`."""
    return compile_query(terms)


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
    omitted_items: int = 0


def render_turn(turn: Turn, options: RenderOptions) -> RenderedTurn | None:
    """Convert one :class:`Turn` into formatted blocks, or None if filtered out."""
    from_filter = options.from_filter
    blocks: list[RenderedBlock] = []
    omitted_tools = 0
    omitted_items = 0
    for record in turn.records:
        if from_filter is not None and not _record_passes_from(record, from_filter):
            continue
        block, skipped_tools, skipped_items = _render_record(record, options)
        omitted_tools += skipped_tools
        omitted_items += skipped_items
        if block is not None:
            blocks.append(block)
    if from_filter is not None and not blocks and omitted_items == 0:
        return None
    return RenderedTurn(
        number=turn.number,
        blocks=tuple(blocks),
        omitted_tools=omitted_tools,
        omitted_items=omitted_items,
    )


def _record_passes_from(record: Record, from_filter: tuple[Author, str | None]) -> bool:
    """Return whether ``record`` is a message authored by ``from_filter``."""
    return isinstance(record, UserRecord) and matches_author_filter(
        record.author, record.sender, from_filter[0], from_filter[1]
    )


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
) -> tuple[RenderedBlock | None, int, int]:
    """Render one record, returning ``(block, omitted_tools, omitted_items)``."""
    if isinstance(record, UserRecord):
        return _render_user(record, options)
    if isinstance(record, AssistantRecord):
        return _render_assistant(record, options)
    if isinstance(record, ToolResultRecord):
        if not options.include_tools:
            return None, 1, 0
        return _render_tool_result(record, options)
    if isinstance(record, CompactionRecord):
        if options.has_match and not matches_query(
            "context compacted", options.match_query, whole_word=options.whole_word
        ):
            return None, 0, 1
        stamp = format_optional_timestamp(record.header.timestamp)
        text = f"[context compacted] [{stamp}]" if stamp else "[context compacted]"
        return (
            RenderedBlock(
                text=text,
                data={"role": "compaction", "timestamp": record.header.timestamp},
            ),
            0,
            0,
        )
    return None, 0, 0


def _render_user(
    record: UserRecord, options: RenderOptions
) -> tuple[RenderedBlock | None, int, int]:
    """Render a user-side message, filtering by ``--match`` when set."""
    if options.has_match and not matches_query(
        join_text_parts(record.parts),
        options.match_query,
        whole_word=options.whole_word,
    ):
        has_any = any(
            (isinstance(p, TextPart) and p.text)
            or isinstance(p, (ImagePart, AttachmentPart))
            for p in record.parts
        )
        return None, 0, (1 if has_any else 0)
    lines, parts_json = _render_common_parts(record.parts, options)
    if not lines:
        return None, 0, 0
    label = sanitize_line(format_author_label(record.author, record.sender))
    stamp = format_optional_timestamp(record.header.timestamp)
    heading = f"{label} [{stamp}]:" if stamp else f"{label}:"
    data: dict[str, Any] = {
        "role": "user",
        "author": record.author,
        "sender": record.sender,
        "timestamp": record.header.timestamp,
        "parts": parts_json,
    }
    return RenderedBlock(text=f"{heading}\n" + "\n".join(lines), data=data), 0, 0


def _render_assistant(
    record: AssistantRecord, options: RenderOptions
) -> tuple[RenderedBlock | None, int, int]:
    """Render an assistant message, filtering items by ``--match`` when set."""
    lines, parts_json, omitted_tools, omitted_items = _collect_assistant_items(
        record.parts, options
    )
    if not lines:
        return None, omitted_tools, omitted_items
    label = (
        f"assistant ({sanitize_line(record.model)})" if record.model else "assistant"
    )
    stamp = format_optional_timestamp(record.header.timestamp)
    heading = f"{label} [{stamp}]:" if stamp else f"{label}:"
    data: dict[str, Any] = {
        "role": "assistant",
        "author": "assistant",
        "sender": None,
        "timestamp": record.header.timestamp,
        "model": record.model,
        "parts": parts_json,
    }
    block = RenderedBlock(text=f"{heading}\n" + "\n".join(lines), data=data)
    return block, omitted_tools, omitted_items


def _collect_assistant_items(
    parts: Sequence[Part], options: RenderOptions
) -> tuple[list[str], list[dict[str, Any]], int, int]:
    """Collect matching lines/JSON parts and omitted counts for an assistant record."""
    lines: list[str] = []
    parts_json: list[dict[str, Any]] = []
    omitted_tools = 0
    omitted_items = 0

    common_parts = [p for p in parts if not isinstance(p, (ThinkingPart, ToolCallPart))]
    common_lines, common_json = _render_common_parts(common_parts, options)
    if common_lines:
        if not options.has_match or matches_query(
            join_text_parts(common_parts),
            options.match_query,
            whole_word=options.whole_word,
        ):
            lines.extend(common_lines)
            parts_json.extend(common_json)
        else:
            omitted_items += 1

    for part in parts:
        if isinstance(part, ThinkingPart):
            if not (options.include_reasoning and part.text):
                continue
            if options.has_match and not matches_query(
                part.text, options.match_query, whole_word=options.whole_word
            ):
                omitted_items += 1
                continue
            reason_line, reason_data = _format_reasoning(part.text, options)
            lines.append(reason_line)
            parts_json.append(reason_data)
        elif isinstance(part, ToolCallPart):
            if not options.include_tools:
                omitted_tools += 1
                continue
            if options.has_match and not matches_query(
                tool_call_text(part),
                options.match_query,
                whole_word=options.whole_word,
            ):
                omitted_items += 1
                continue
            call_line, call_data = _format_tool_call(part, options)
            lines.append(call_line)
            parts_json.append(call_data)
    return lines, parts_json, omitted_tools, omitted_items


def _format_reasoning(text: str, options: RenderOptions) -> tuple[str, dict[str, Any]]:
    """Format one reasoning block, windowed on ``--match`` unless ``--full``."""
    raw_text, display_text, cut = _bound_text(sanitize_multiline(text), options)
    part_data: dict[str, Any] = {"type": "reasoning", "text": raw_text}
    if cut:
        part_data["truncated"] = True
    return f"[reasoning]\n{display_text}", part_data


def _render_tool_result(
    record: ToolResultRecord, options: RenderOptions
) -> tuple[RenderedBlock | None, int, int]:
    """Render a tool result record, windowed on ``--match`` unless ``--full``."""
    if options.has_match and not matches_query(
        tool_result_text(record),
        options.match_query,
        whole_word=options.whole_word,
    ):
        return None, 0, 1
    name = sanitize_line(record.tool_name or "tool")
    suffix = " (error)" if record.is_error else ""
    lines: list[str] = []
    parts_json: list[dict[str, Any]] = []
    for part in record.parts:
        if isinstance(part, TextPart):
            if part.text:
                cleaned = sanitize_multiline(part.text)
                raw_text, display_text, cut = _bound_text(
                    cleaned, options, is_tool=True
                )
                lines.append(display_text)
                parts_json.append({"type": "text", "text": raw_text, "truncated": cut})
        else:
            extra_lines, extra_json = _render_common_parts((part,), options)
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
    stamp = format_optional_timestamp(record.header.timestamp)
    heading = (
        f"[tool result: {name}{suffix}] [{stamp}]"
        if stamp
        else f"[tool result: {name}{suffix}]"
    )
    return RenderedBlock(text=f"{heading}\n{body}", data=data), 0, 0


def _render_common_parts(
    parts: Sequence[Part], options: RenderOptions
) -> tuple[list[str], list[dict[str, Any]]]:
    """Render text, image, and attachment parts without printing binary data."""
    lines: list[str] = []
    parts_json: list[dict[str, Any]] = []
    for part in parts:
        if isinstance(part, TextPart) and part.text:
            raw_text, display_text, cut = _bound_text(
                sanitize_multiline(part.text), options
            )
            lines.append(display_text)
            entry: dict[str, Any] = {"type": "text", "text": raw_text}
            if cut:
                entry["truncated"] = True
            parts_json.append(entry)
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
    part: ToolCallPart, options: RenderOptions
) -> tuple[str, dict[str, Any]]:
    """Format one tool invocation with bounded or windowed argument text."""
    name = sanitize_line(part.name or "tool")
    if part.arguments is None:
        return f"[tool call: {name}]", {"type": "tool_call", "name": part.name}
    cleaned = sanitize_multiline(format_tool_arguments(part.arguments))
    raw_text, display_text, cut = _bound_text(cleaned, options, is_tool=True)
    return (
        f"[tool call: {name}]\n{display_text}",
        {
            "type": "tool_call",
            "name": part.name,
            "arguments": raw_text,
            "truncated": cut,
        },
    )


def _bound_text(
    text: str, options: RenderOptions, *, is_tool: bool = False
) -> tuple[str, str, bool]:
    """Return ``(raw_text, indented_text, was_cut)`` for JSON and plain text."""
    if options.full:
        return text, indent_archived_text(text), False
    if options.has_match:
        raw_excerpt, cut = extract_match_windows(
            text, options.match_query, whole_word=options.whole_word
        )
        display_excerpt, _ = extract_match_windows(
            text,
            options.match_query,
            whole_word=options.whole_word,
            indent_body=True,
        )
        return raw_excerpt, display_excerpt, cut
    if is_tool:
        bounded, cut = truncate_text(text, TOOL_TEXT_LIMIT)
        return bounded, indent_archived_text(bounded), cut
    return text, indent_archived_text(text), False
