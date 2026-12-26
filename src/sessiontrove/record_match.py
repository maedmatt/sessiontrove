"""Record-level text extraction and matching for search and turn rendering."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

from sessiontrove.authors import matches_author_filter
from sessiontrove.records import (
    AssistantRecord,
    Author,
    Record,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolResultRecord,
    UserRecord,
)
from sessiontrove.search_query import CompiledQuery, matches_query
from sessiontrove.text_format import format_tool_arguments

type HitSource = Literal["message", "tools", "reasoning"]


def match_record(
    record: Record,
    query: CompiledQuery,
    *,
    include_tools: bool,
    include_reasoning: bool,
    from_filter: tuple[Author, str | None] | None,
    whole_word: bool,
) -> tuple[str, str, str | None, str, HitSource] | None:
    """Return ``(role, author, sender, text, source)`` on match, else None."""
    if isinstance(record, UserRecord):
        return _match_user_record(record, query, from_filter, whole_word=whole_word)
    if from_filter is not None:
        return None
    if isinstance(record, AssistantRecord):
        return _match_assistant_record(
            record, query, include_tools, include_reasoning, whole_word=whole_word
        )
    if include_tools and isinstance(record, ToolResultRecord):
        text = tool_result_text(record)
        return (
            ("tool_result", "tool_result", None, text, "tools")
            if matches_query(text, query, whole_word=whole_word)
            else None
        )
    return None


def count_other_scopes(
    turns: Sequence[Any],
    query: CompiledQuery,
    *,
    check_tools: bool,
    check_reasoning: bool,
) -> tuple[int, int, int, int]:
    """Count turns matching ``query`` in tools and/or reasoning (whole and prefix)."""
    tools_whole = tools_sub = reasoning_whole = reasoning_sub = 0
    for turn in turns:
        if check_tools:
            level = _turn_tools_match_level(turn.records, query)
            if level == 2:
                tools_whole += 1
            elif level == 1:
                tools_sub += 1
        if check_reasoning:
            level = _turn_reasoning_match_level(turn.records, query)
            if level == 2:
                reasoning_whole += 1
            elif level == 1:
                reasoning_sub += 1
    return tools_whole, tools_sub, reasoning_whole, reasoning_sub


def join_text_parts(parts: Sequence[Any]) -> str:
    """Join non-empty :class:`TextPart` strings with newlines."""
    chunks = [part.text for part in parts if isinstance(part, TextPart) and part.text]
    return "\n".join(chunks)


def tool_call_text(part: ToolCallPart) -> str:
    """Combine a tool call's name and formatted arguments into one searchable string."""
    chunks = [part.name] if part.name else []
    if part.arguments is not None:
        chunks.append(format_tool_arguments(part.arguments))
    return "\n".join(chunks)


def tool_result_text(record: ToolResultRecord) -> str:
    """Combine tool result name and text parts into one searchable string."""
    chunks = [record.tool_name] if record.tool_name else []
    body = join_text_parts(record.parts)
    if body:
        chunks.append(body)
    return "\n".join(chunks)


def _match_user_record(
    record: UserRecord,
    query: CompiledQuery,
    from_filter: tuple[Author, str | None] | None,
    *,
    whole_word: bool,
) -> tuple[str, str, str | None, str, HitSource] | None:
    """Match a :class:`UserRecord` against ``query`` and optional ``from_filter``."""
    if from_filter is not None and not matches_author_filter(
        record.author, record.sender, from_filter[0], from_filter[1]
    ):
        return None
    text = join_text_parts(record.parts)
    if query.is_empty and not text and record.parts:
        text = "(attachment)"
    return (
        ("user", record.author, record.sender, text, "message")
        if matches_query(text, query, whole_word=whole_word)
        else None
    )


def _match_assistant_record(
    record: AssistantRecord,
    query: CompiledQuery,
    include_tools: bool,
    include_reasoning: bool,
    *,
    whole_word: bool,
) -> tuple[str, str, str | None, str, HitSource] | None:
    """Match an :class:`AssistantRecord` across text, reasoning, and tool calls."""
    plain = join_text_parts(record.parts)
    if matches_query(plain, query, whole_word=whole_word):
        return ("assistant", "assistant", None, plain, "message")
    if include_reasoning:
        for part in record.parts:
            if isinstance(part, ThinkingPart) and part.text:
                if matches_query(part.text, query, whole_word=whole_word):
                    return ("assistant", "assistant", None, part.text, "reasoning")
    if include_tools:
        for part in record.parts:
            if isinstance(part, ToolCallPart):
                call_text = tool_call_text(part)
                if matches_query(call_text, query, whole_word=whole_word):
                    return ("assistant", "assistant", None, call_text, "tools")
    return None


def _turn_tools_match_level(records: Sequence[Record], query: CompiledQuery) -> int:
    """Return 2 on whole-word tool match, 1 on word-prefix match, else 0."""
    level = 0
    for record in records:
        for text in _record_tool_texts(record):
            if matches_query(text, query, whole_word=True):
                return 2
            if level == 0 and matches_query(text, query, whole_word=False):
                level = 1
    return level


def _record_tool_texts(record: Record) -> list[str]:
    """Extract searchable tool call and tool result strings from ``record``."""
    if isinstance(record, ToolResultRecord):
        return [tool_result_text(record)]
    if isinstance(record, AssistantRecord):
        return [
            tool_call_text(part)
            for part in record.parts
            if isinstance(part, ToolCallPart)
        ]
    return []


def _turn_reasoning_match_level(records: Sequence[Record], query: CompiledQuery) -> int:
    """Return 2 on whole-word reasoning match, 1 on word-prefix match, else 0."""
    level = 0
    for record in records:
        if not isinstance(record, AssistantRecord):
            continue
        for part in record.parts:
            if not (isinstance(part, ThinkingPart) and part.text):
                continue
            if matches_query(part.text, query, whole_word=True):
                return 2
            if level == 0 and matches_query(part.text, query, whole_word=False):
                level = 1
    return level
