"""Parallel full-text search across parsed archived sessions."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal

from sessiontrove.archive_query import map_session_batches
from sessiontrove.authors import matches_author_filter
from sessiontrove.harness import Harness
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
from sessiontrove.session_index import IndexedSession
from sessiontrove.text_format import build_snippet, format_tool_arguments
from sessiontrove.turns import group_turns

type HitSource = Literal["message", "tools", "reasoning"]

_QUERY_TOKEN_RE = re.compile(r'"([^"]*)"|([^\s"]+)')
_PARALLEL_THRESHOLD = 16
_SNIPPET_CHARS = 200


@dataclass(frozen=True, slots=True)
class SearchHit:
    """One matching turn found in an archived session."""

    item: IndexedSession
    turn: int
    role: str
    author: str
    sender: str | None
    snippet: str
    source: HitSource


def parse_search_query(text: str) -> tuple[str, ...]:
    """Split ``text`` into lowercased words and double-quoted phrases."""
    terms: list[str] = []
    seen: set[str] = set()
    for match in _QUERY_TOKEN_RE.finditer(text):
        raw = match.group(1) if match.group(1) is not None else match.group(2)
        term = raw.strip().lower()
        if term and term not in seen:
            seen.add(term)
            terms.append(term)
    if not terms:
        raise ValueError(
            'search text must not be empty. Example: sessiontrove search "rate limit".'
        )
    return tuple(terms)


def search_sessions(
    items: Sequence[IndexedSession],
    harnesses: Mapping[str, Harness],
    *,
    terms: tuple[str, ...],
    include_tools: bool,
    include_reasoning: bool = False,
    from_filter: tuple[Author, str | None] | None = None,
) -> list[SearchHit]:
    """Search ``items`` in order, fanning out across processes for large lists."""
    worker = partial(
        _search_batch,
        terms=terms,
        include_tools=include_tools,
        include_reasoning=include_reasoning,
        from_filter=from_filter,
    )
    return map_session_batches(
        items,
        harnesses,
        worker,
        parallel_threshold=_PARALLEL_THRESHOLD,
        chunks_per_worker=4,
    )


def _search_batch(
    items: Sequence[IndexedSession],
    harnesses: Mapping[str, Harness],
    *,
    terms: tuple[str, ...],
    include_tools: bool,
    include_reasoning: bool,
    from_filter: tuple[Author, str | None] | None,
) -> list[SearchHit]:
    """Search a batch of sessions and return hits in session and turn order."""
    hits: list[SearchHit] = []
    for item in items:
        harness = harnesses.get(item.session.agent or "")
        if harness is None:
            continue
        try:
            transcript = harness.parse(item.session)
        except Exception:
            continue
        hits.extend(
            _search_records(
                item,
                transcript.records,
                terms,
                include_tools,
                include_reasoning,
                from_filter,
            )
        )
    return hits


def _search_records(
    item: IndexedSession,
    records: Sequence[Record],
    terms: tuple[str, ...],
    include_tools: bool,
    include_reasoning: bool,
    from_filter: tuple[Author, str | None] | None,
) -> list[SearchHit]:
    """Return at most one :class:`SearchHit` per matching turn of one transcript."""
    hits: list[SearchHit] = []
    for turn in group_turns(records):
        hit = _match_turn(
            item,
            turn.number,
            turn.records,
            terms,
            include_tools,
            include_reasoning,
            from_filter,
        )
        if hit is not None:
            hits.append(hit)
    return hits


def _match_turn(
    item: IndexedSession,
    turn_number: int,
    records: Sequence[Record],
    terms: tuple[str, ...],
    include_tools: bool,
    include_reasoning: bool,
    from_filter: tuple[Author, str | None] | None,
) -> SearchHit | None:
    """Return the first matching message in a turn, or None."""
    for record in records:
        matched = _match_record(
            record, terms, include_tools, include_reasoning, from_filter
        )
        if matched is not None:
            role, author, sender, text, source = matched
            return SearchHit(
                item=item,
                turn=turn_number,
                role=role,
                author=author,
                sender=sender,
                snippet=build_snippet(text, terms, max_chars=_SNIPPET_CHARS),
                source=source,
            )
    return None


def _match_record(
    record: Record,
    terms: tuple[str, ...],
    include_tools: bool,
    include_reasoning: bool,
    from_filter: tuple[Author, str | None] | None,
) -> tuple[str, str, str | None, str, HitSource] | None:
    """Return ``(role, author, sender, text, source)`` on match, else None."""
    if isinstance(record, UserRecord):
        return _match_user_record(record, terms, from_filter)
    if from_filter is not None:
        return None
    if isinstance(record, AssistantRecord):
        return _match_assistant_record(record, terms, include_tools, include_reasoning)
    if include_tools and isinstance(record, ToolResultRecord):
        text = tool_result_text(record)
        return (
            ("tool_result", "tool_result", None, text, "tools")
            if contains_all(text, terms)
            else None
        )
    return None


def _match_user_record(
    record: UserRecord,
    terms: tuple[str, ...],
    from_filter: tuple[Author, str | None] | None,
) -> tuple[str, str, str | None, str, HitSource] | None:
    """Match a :class:`UserRecord` against ``terms`` and optional ``from_filter``."""
    if from_filter is not None and not matches_author_filter(
        record.author, record.sender, from_filter[0], from_filter[1]
    ):
        return None
    text = join_text_parts(record.parts)
    if not terms and not text and record.parts:
        text = "(attachment)"
    return (
        ("user", record.author, record.sender, text, "message")
        if contains_all(text, terms)
        else None
    )


def _match_assistant_record(
    record: AssistantRecord,
    terms: tuple[str, ...],
    include_tools: bool,
    include_reasoning: bool,
) -> tuple[str, str, str | None, str, HitSource] | None:
    """Match an :class:`AssistantRecord` across text, reasoning, and tool calls."""
    plain = join_text_parts(record.parts)
    if contains_all(plain, terms):
        return ("assistant", "assistant", None, plain, "message")
    if include_reasoning:
        for part in record.parts:
            if isinstance(part, ThinkingPart) and part.text:
                if contains_all(part.text, terms):
                    return ("assistant", "assistant", None, part.text, "reasoning")
    if include_tools:
        for part in record.parts:
            if isinstance(part, ToolCallPart):
                call_text = tool_call_text(part)
                if contains_all(call_text, terms):
                    return ("assistant", "assistant", None, call_text, "tools")
    return None


def contains_all(text: str, terms: tuple[str, ...]) -> bool:
    """Return whether ``text`` contains every lowercased term in ``terms``."""
    if not text:
        return False
    if not terms:
        return True
    lowered = text.lower()
    return all(term in lowered for term in terms)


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
