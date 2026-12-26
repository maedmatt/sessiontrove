"""Parallel full-text search across parsed archived sessions."""

from __future__ import annotations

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
from sessiontrove.search_query import (
    CompiledQuery,
    build_query_snippet,
    compile_query,
    contains_all,
    matches_query,
    parse_search_query,
)
from sessiontrove.session_index import IndexedSession
from sessiontrove.text_format import format_tool_arguments
from sessiontrove.turns import group_turns

type HitSource = Literal["message", "tools", "reasoning"]

_PARALLEL_THRESHOLD = 16
_SNIPPET_CHARS = 200
MAX_HITS_PER_SESSION = 3

__all__ = [
    "HitSource",
    "MAX_HITS_PER_SESSION",
    "SearchHit",
    "SearchResult",
    "SessionHitGroup",
    "cap_hits_per_session",
    "contains_all",
    "join_text_parts",
    "parse_search_query",
    "search_sessions",
    "tool_call_text",
    "tool_result_text",
]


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
    timestamp: str | None = None
    whole_word: bool = True


@dataclass(frozen=True, slots=True)
class SearchResult:
    """Search hits paired with whether substring fallback was needed."""

    hits: tuple[SearchHit, ...]
    matched_substring_fallback: bool = False


@dataclass(frozen=True, slots=True)
class SessionHitGroup:
    """Displayed hits from one session plus the count and start turn of hidden hits."""

    item: IndexedSession
    hits: tuple[SearchHit, ...]
    more_count: int
    next_turn: int | None


def cap_hits_per_session(
    hits: Sequence[SearchHit],
    *,
    limit: int,
    per_session: int = MAX_HITS_PER_SESSION,
) -> tuple[SessionHitGroup, ...]:
    """Keep at most ``per_session`` hits per session and bound total printed hits."""
    grouped = _group_hits_by_session(hits)
    groups: list[SessionHitGroup] = []
    remaining = limit if limit > 0 else None
    for session_hits in grouped:
        cap = per_session if remaining is None else min(per_session, remaining)
        if cap <= 0:
            break
        kept = session_hits[:cap]
        hidden = session_hits[cap:]
        groups.append(
            SessionHitGroup(
                item=session_hits[0].item,
                hits=tuple(kept),
                more_count=len(hidden),
                next_turn=hidden[0].turn if hidden else None,
            )
        )
        if remaining is not None:
            remaining -= len(kept)
    return tuple(groups)


def _group_hits_by_session(hits: Sequence[SearchHit]) -> list[list[SearchHit]]:
    """Group contiguous hits belonging to the same session, preserving order."""
    grouped: list[list[SearchHit]] = []
    current_key: str | None = None
    for hit in hits:
        key = hit.item.session.id or hit.item.short_id
        if key != current_key:
            grouped.append([hit])
            current_key = key
        else:
            grouped[-1].append(hit)
    return grouped


def search_sessions(
    items: Sequence[IndexedSession],
    harnesses: Mapping[str, Harness],
    *,
    terms: tuple[str, ...],
    include_tools: bool,
    include_reasoning: bool = False,
    from_filter: tuple[Author, str | None] | None = None,
) -> SearchResult:
    """Search ``items`` whole-word first, falling back to substrings if empty."""
    query = compile_query(terms)
    worker = partial(
        _search_batch,
        query=query,
        include_tools=include_tools,
        include_reasoning=include_reasoning,
        from_filter=from_filter,
    )
    raw_hits = map_session_batches(
        items,
        harnesses,
        worker,
        parallel_threshold=_PARALLEL_THRESHOLD,
        chunks_per_worker=4,
    )
    if query.is_empty:
        return SearchResult(hits=tuple(raw_hits), matched_substring_fallback=False)
    whole_hits = tuple(hit for hit in raw_hits if hit.whole_word)
    if whole_hits:
        return SearchResult(hits=whole_hits, matched_substring_fallback=False)
    if raw_hits:
        return SearchResult(hits=tuple(raw_hits), matched_substring_fallback=True)
    return SearchResult(hits=(), matched_substring_fallback=False)


def _search_batch(
    items: Sequence[IndexedSession],
    harnesses: Mapping[str, Harness],
    *,
    query: CompiledQuery,
    include_tools: bool,
    include_reasoning: bool,
    from_filter: tuple[Author, str | None] | None,
) -> list[SearchHit]:
    """Search a batch, keeping substring hits only until whole-word hits appear."""
    hits: list[SearchHit] = []
    need_fallback = not query.is_empty
    for item in items:
        harness = harnesses.get(item.session.agent or "")
        if harness is None:
            continue
        try:
            transcript = harness.parse(item.session)
        except Exception:
            continue
        session_hits = _search_records(
            item,
            transcript.records,
            query,
            include_tools,
            include_reasoning,
            from_filter,
            collect_fallback=need_fallback,
        )
        if need_fallback and any(hit.whole_word for hit in session_hits):
            need_fallback = False
            hits = [hit for hit in hits if hit.whole_word]
            session_hits = [hit for hit in session_hits if hit.whole_word]
        hits.extend(session_hits)
    return hits


def _search_records(
    item: IndexedSession,
    records: Sequence[Record],
    query: CompiledQuery,
    include_tools: bool,
    include_reasoning: bool,
    from_filter: tuple[Author, str | None] | None,
    *,
    collect_fallback: bool,
) -> list[SearchHit]:
    """Return at most one :class:`SearchHit` per matching turn of one transcript."""
    hits: list[SearchHit] = []
    for turn in group_turns(records):
        hit = _match_turn(
            item,
            turn.number,
            turn.records,
            query,
            include_tools,
            include_reasoning,
            from_filter,
            collect_fallback=collect_fallback,
        )
        if hit is not None:
            hits.append(hit)
    return hits


def _match_turn(
    item: IndexedSession,
    turn_number: int,
    records: Sequence[Record],
    query: CompiledQuery,
    include_tools: bool,
    include_reasoning: bool,
    from_filter: tuple[Author, str | None] | None,
    *,
    collect_fallback: bool,
) -> SearchHit | None:
    """Return the first whole-word hit in a turn, else the first substring hit."""
    fallback_hit: SearchHit | None = None
    for record in records:
        matched = _match_record(
            record,
            query,
            include_tools,
            include_reasoning,
            from_filter,
            whole_word=True,
        )
        if matched is not None:
            return _build_hit(
                item,
                turn_number,
                matched,
                record.header.timestamp,
                query,
                whole_word=True,
            )
        if collect_fallback and fallback_hit is None:
            sub = _match_record(
                record,
                query,
                include_tools,
                include_reasoning,
                from_filter,
                whole_word=False,
            )
            if sub is not None:
                fallback_hit = _build_hit(
                    item,
                    turn_number,
                    sub,
                    record.header.timestamp,
                    query,
                    whole_word=False,
                )
    return fallback_hit


def _build_hit(
    item: IndexedSession,
    turn_number: int,
    matched: tuple[str, str, str | None, str, HitSource],
    timestamp: str | None,
    query: CompiledQuery,
    *,
    whole_word: bool,
) -> SearchHit:
    """Construct a :class:`SearchHit` with a match-centered snippet."""
    role, author, sender, text, source = matched
    return SearchHit(
        item=item,
        turn=turn_number,
        role=role,
        author=author,
        sender=sender,
        snippet=build_query_snippet(
            text, query, whole_word=whole_word, max_chars=_SNIPPET_CHARS
        ),
        source=source,
        timestamp=timestamp,
        whole_word=whole_word,
    )


def _match_record(
    record: Record,
    query: CompiledQuery,
    include_tools: bool,
    include_reasoning: bool,
    from_filter: tuple[Author, str | None] | None,
    *,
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
