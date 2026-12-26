"""Parallel full-text search across parsed archived sessions."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any

from sessiontrove.archive_query import IndexedSession
from sessiontrove.authors import matches_author_filter
from sessiontrove.harness import Harness
from sessiontrove.records import (
    AssistantRecord,
    Author,
    Record,
    TextPart,
    ToolCallPart,
    ToolResultRecord,
    UserRecord,
)
from sessiontrove.registry import load_harnesses
from sessiontrove.text_format import build_snippet
from sessiontrove.turns import group_turns

_QUERY_TOKEN_RE = re.compile(r'"([^"]*)"|([^\s"]+)')
_PARALLEL_THRESHOLD = 16
_MAX_WORKERS = 6
_SNIPPET_CHARS = 200

_WORKER_HARNESSES: dict[str, Harness] = {}


@dataclass(frozen=True, slots=True)
class SearchHit:
    """One matching turn found in an archived session."""

    item: IndexedSession
    turn: int
    role: str
    author: str
    sender: str | None
    snippet: str
    from_tools: bool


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
    from_filter: tuple[Author, str | None] | None = None,
) -> list[SearchHit]:
    """Search ``items`` in order, fanning out across processes for large lists."""
    if not items:
        return []
    if len(items) < _PARALLEL_THRESHOLD:
        return _search_batch(
            items,
            harnesses,
            terms=terms,
            include_tools=include_tools,
            from_filter=from_filter,
        )
    workers = min(_MAX_WORKERS, os.cpu_count() or 1)
    chunk_size = max(1, (len(items) + workers * 4 - 1) // (workers * 4))
    tasks = [
        (tuple(items[i : i + chunk_size]), terms, include_tools, from_filter)
        for i in range(0, len(items), chunk_size)
    ]
    hits: list[SearchHit] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for batch_hits in pool.map(_search_worker, tasks):
            hits.extend(batch_hits)
    return hits


def _search_worker(
    task: tuple[
        tuple[IndexedSession, ...],
        tuple[str, ...],
        bool,
        tuple[Author, str | None] | None,
    ],
) -> list[SearchHit]:
    """Top-level worker function for parallel session search."""
    items, terms, include_tools, from_filter = task
    if not _WORKER_HARNESSES:
        _WORKER_HARNESSES.update({h.name: h for h in load_harnesses()})
    return _search_batch(
        items,
        _WORKER_HARNESSES,
        terms=terms,
        include_tools=include_tools,
        from_filter=from_filter,
    )


def _search_batch(
    items: Sequence[IndexedSession],
    harnesses: Mapping[str, Harness],
    *,
    terms: tuple[str, ...],
    include_tools: bool,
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
            _search_records(item, transcript.records, terms, include_tools, from_filter)
        )
    return hits


def _search_records(
    item: IndexedSession,
    records: Sequence[Record],
    terms: tuple[str, ...],
    include_tools: bool,
    from_filter: tuple[Author, str | None] | None,
) -> list[SearchHit]:
    """Return at most one :class:`SearchHit` per matching turn of one transcript."""
    hits: list[SearchHit] = []
    for turn in group_turns(records):
        hit = _match_turn(
            item, turn.number, turn.records, terms, include_tools, from_filter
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
    from_filter: tuple[Author, str | None] | None,
) -> SearchHit | None:
    """Return the first matching message in a turn, or None."""
    for record in records:
        matched = _match_record(record, terms, include_tools, from_filter)
        if matched is not None:
            role, author, sender, text, from_tools = matched
            return SearchHit(
                item=item,
                turn=turn_number,
                role=role,
                author=author,
                sender=sender,
                snippet=build_snippet(text, terms, max_chars=_SNIPPET_CHARS),
                from_tools=from_tools,
            )
    return None


def _match_record(
    record: Record,
    terms: tuple[str, ...],
    include_tools: bool,
    from_filter: tuple[Author, str | None] | None,
) -> tuple[str, str, str | None, str, bool] | None:
    """Return ``(role, author, sender, text, from_tools)`` on match, else None."""
    if isinstance(record, UserRecord):
        return _match_user_record(record, terms, from_filter)
    if from_filter is not None:
        return None
    if isinstance(record, AssistantRecord):
        return _match_assistant_record(record, terms, include_tools)
    if include_tools and isinstance(record, ToolResultRecord):
        text = _tool_result_text(record)
        return (
            ("tool_result", "tool_result", None, text, True)
            if _contains_all(text, terms)
            else None
        )
    return None


def _match_user_record(
    record: UserRecord,
    terms: tuple[str, ...],
    from_filter: tuple[Author, str | None] | None,
) -> tuple[str, str, str | None, str, bool] | None:
    """Match a :class:`UserRecord` against ``terms`` and optional ``from_filter``."""
    if from_filter is not None and not matches_author_filter(
        record.author, record.sender, from_filter[0], from_filter[1]
    ):
        return None
    text = _join_text_parts(record.parts)
    return (
        ("user", record.author, record.sender, text, False)
        if _contains_all(text, terms)
        else None
    )


def _match_assistant_record(
    record: AssistantRecord, terms: tuple[str, ...], include_tools: bool
) -> tuple[str, str, str | None, str, bool] | None:
    """Match an :class:`AssistantRecord`, checking tool calls only when enabled."""
    plain = _join_text_parts(record.parts)
    if _contains_all(plain, terms):
        return ("assistant", "assistant", None, plain, False)
    if not include_tools:
        return None
    combined = _join_assistant_with_tools(plain, record.parts)
    return (
        ("assistant", "assistant", None, combined, True)
        if _contains_all(combined, terms)
        else None
    )


def _contains_all(text: str, terms: tuple[str, ...]) -> bool:
    """Return whether ``text`` contains every lowercased term in ``terms``."""
    if not text:
        return False
    lowered = text.lower()
    return all(term in lowered for term in terms)


def _join_text_parts(parts: Sequence[Any]) -> str:
    """Join non-empty :class:`TextPart` strings with newlines."""
    chunks = [part.text for part in parts if isinstance(part, TextPart) and part.text]
    return "\n".join(chunks)


def _join_assistant_with_tools(plain: str, parts: Sequence[Any]) -> str:
    """Combine assistant text with tool call names and arguments."""
    chunks = [plain] if plain else []
    for part in parts:
        if not isinstance(part, ToolCallPart):
            continue
        if part.name:
            chunks.append(part.name)
        if part.arguments is not None:
            chunks.append(_stringify_arguments(part.arguments))
    return "\n".join(chunks)


def _tool_result_text(record: ToolResultRecord) -> str:
    """Combine tool result name and text parts into one searchable string."""
    chunks = [record.tool_name] if record.tool_name else []
    body = _join_text_parts(record.parts)
    if body:
        chunks.append(body)
    return "\n".join(chunks)


def _stringify_arguments(arguments: Any) -> str:
    """Format tool call arguments as plain text for searching."""
    if isinstance(arguments, str):
        return arguments
    try:
        return json.dumps(arguments, ensure_ascii=False)
    except TypeError, ValueError:
        return str(arguments)
