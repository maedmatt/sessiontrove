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
from sessiontrove.search_engine import tool_call_text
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
            blocks.append(_mark_reply(block, record.header.parent_turn))
    if from_filter is not None and not blocks and omitted_items == 0:
        return None
    return RenderedTurn(
        number=turn.number,
        blocks=tuple(blocks),
        omitted_tools=omitted_tools,
        omitted_items=omitted_items,
    )


def _mark_reply(block: RenderedBlock, parent_turn: int | None) -> RenderedBlock:
    """Say which turn a message answers when that is not the turn it stands in."""
    if parent_turn is None:
        return block
    return RenderedBlock(
        text=f"[answers turn {parent_turn}]\n{block.text}",
        data=block.data | {"answers_turn": parent_turn},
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
    """Render a user-side message, keeping only matching parts under ``--match``."""
    lines, parts_json, omitted_items = _render_common_parts(record.parts, options)
    if not lines:
        return None, 0, omitted_items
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
    return (
        RenderedBlock(text=f"{heading}\n" + "\n".join(lines), data=data),
        0,
        omitted_items,
    )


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

    for part in parts:
        if isinstance(part, ThinkingPart):
            if not (options.include_reasoning and part.text):
                continue
            cleaned_thinking = sanitize_multiline(part.text)
            if options.has_match and not matches_query(
                cleaned_thinking, options.match_query, whole_word=options.whole_word
            ):
                omitted_items += 1
                continue
            reason_line, reason_data = _format_reasoning(cleaned_thinking, options)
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
        else:
            common_lines, common_json, omitted = _render_common_parts((part,), options)
            lines.extend(common_lines)
            parts_json.extend(common_json)
            omitted_items += omitted
    return lines, parts_json, omitted_tools, omitted_items


def _format_reasoning(text: str, options: RenderOptions) -> tuple[str, dict[str, Any]]:
    """Format one reasoning block, windowed on ``--match`` unless ``--full``."""
    raw_text, display_text, cut = _bound_text(text, options)
    part_data: dict[str, Any] = {"type": "reasoning", "text": raw_text}
    if cut:
        part_data["truncated"] = True
    return f"[reasoning]\n{display_text}", part_data


def _render_tool_result(
    record: ToolResultRecord, options: RenderOptions
) -> tuple[RenderedBlock | None, int, int]:
    """Render a tool result record, keeping only matching parts under ``--match``."""
    raw_name = sanitize_line(record.tool_name) if record.tool_name else ""
    name = raw_name or "tool"
    suffix = " (error)" if record.is_error else ""
    lines, parts_json, omitted_items = _render_tool_result_parts(
        record.parts, raw_name, options
    )
    if options.has_match and not lines:
        name_matches = bool(
            not record.parts
            and raw_name
            and matches_query(
                raw_name, options.match_query, whole_word=options.whole_word
            )
        )
        if not name_matches:
            return None, 0, max(1, omitted_items)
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
    return RenderedBlock(text=f"{heading}\n{body}", data=data), 0, omitted_items


def _render_tool_result_parts(
    parts: Sequence[Part], raw_name: str, options: RenderOptions
) -> tuple[list[str], list[dict[str, Any]], int]:
    """Render tool result parts, omitting non-matching parts under ``--match``."""
    lines: list[str] = []
    parts_json: list[dict[str, Any]] = []
    omitted_items = 0
    for part in parts:
        if isinstance(part, TextPart):
            if not part.text:
                continue
            cleaned = sanitize_multiline(part.text)
            candidate = f"{raw_name}\n{cleaned}" if raw_name else cleaned
            if options.has_match and not matches_query(
                candidate, options.match_query, whole_word=options.whole_word
            ):
                omitted_items += 1
                continue
            raw_text, display_text, cut = _bound_text(cleaned, options, is_tool=True)
            lines.append(display_text)
            parts_json.append({"type": "text", "text": raw_text, "truncated": cut})
        else:
            extra_lines, extra_json, extra_omitted = _render_common_parts(
                (part,), options
            )
            lines.extend(extra_lines)
            parts_json.extend(extra_json)
            omitted_items += extra_omitted
    return lines, parts_json, omitted_items


def _render_common_parts(
    parts: Sequence[Part], options: RenderOptions
) -> tuple[list[str], list[dict[str, Any]], int]:
    """Render text, image, and attachment parts, filtering each under ``--match``."""
    lines: list[str] = []
    parts_json: list[dict[str, Any]] = []
    omitted_items = 0
    for part in parts:
        rendered, omitted = _render_one_common_part(part, options)
        omitted_items += omitted
        if rendered is not None:
            lines.append(rendered[0])
            parts_json.append(rendered[1])
    return lines, parts_json, omitted_items


def _render_one_common_part(
    part: Part, options: RenderOptions
) -> tuple[tuple[str, dict[str, Any]] | None, int]:
    """Render one text, image, or attachment part, returning ``(pair, omitted)``."""
    if isinstance(part, TextPart) and part.text:
        cleaned = sanitize_multiline(part.text)
        if options.has_match and not matches_query(
            cleaned, options.match_query, whole_word=options.whole_word
        ):
            return None, 1
        raw_text, display_text, cut = _bound_text(cleaned, options)
        entry: dict[str, Any] = {"type": "text", "text": raw_text}
        if cut:
            entry["truncated"] = True
        return (display_text, entry), 0
    if isinstance(part, ImagePart):
        label = sanitize_line(part.name or part.file or part.mime_type or "image")
        if options.has_match and not matches_query(
            label, options.match_query, whole_word=options.whole_word
        ):
            return None, 1
        return (
            f"[image: {label}]",
            {
                "type": "image",
                "name": part.name or part.file,
                "mime_type": part.mime_type,
            },
        ), 0
    if isinstance(part, AttachmentPart):
        label = sanitize_line(part.name or part.file or part.mime_type or "attachment")
        if options.has_match and not matches_query(
            label, options.match_query, whole_word=options.whole_word
        ):
            return None, 1
        size_note = f" ({part.size} bytes)" if part.size is not None else ""
        return (
            f"[attachment: {label}{size_note}]",
            {
                "type": "attachment",
                "name": part.name or part.file,
                "mime_type": part.mime_type,
                "size": part.size,
            },
        ), 0
    return None, 0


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
