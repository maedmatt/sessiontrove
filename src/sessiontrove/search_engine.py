"""Parallel full-text search across parsed archived sessions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

from sessiontrove.archive_query import map_session_batches
from sessiontrove.harness import Harness
from sessiontrove.record_match import (
    HitSource,
    count_other_scopes,
    join_text_parts,
    match_record,
    tool_call_text,
    tool_result_text,
)
from sessiontrove.records import Author, Record, UnknownRecord
from sessiontrove.search_query import (
    CompiledQuery,
    build_query_snippet,
    compile_query,
    parse_search_query,
)
from sessiontrove.session_index import IndexedSession, parse_session_records
from sessiontrove.turns import group_turns

_MAX_ORIGINALS = 3
_PARALLEL_THRESHOLD = 16
_SNIPPET_CHARS = 200
MAX_HITS_PER_SESSION = 3

__all__ = [
    "HitSource",
    "MAX_HITS_PER_SESSION",
    "OtherScopeCounts",
    "SearchHit",
    "SearchResult",
    "SessionHitGroup",
    "cap_hits_per_session",
    "join_text_parts",
    "parse_search_query",
    "search_sessions",
    "tool_call_text",
    "tool_result_text",
]


@dataclass(frozen=True, slots=True)
class OtherScopeCounts:
    """Turn-level match counts found in scopes excluded from the main search."""

    tools: int | None = None
    reasoning: int | None = None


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
    """Search hits, fallback flag, skipped count, and zero-match scope counts."""

    hits: tuple[SearchHit, ...]
    matched_prefix_fallback: bool = False
    other_scopes: OtherScopeCounts | None = None
    skipped: int = 0


@dataclass(frozen=True, slots=True)
class _BatchOutcome:
    """Hits, skipped session count, and unrequested-scope counts from one batch."""

    hits: tuple[SearchHit, ...]
    tools_whole: int = 0
    tools_sub: int = 0
    reasoning_whole: int = 0
    reasoning_sub: int = 0
    skipped: int = 0


@dataclass(frozen=True, slots=True)
class SessionHitGroup:
    """Displayed hits from one session plus the turn numbers of hidden hits."""

    item: IndexedSession
    hits: tuple[SearchHit, ...]
    hidden_turns: tuple[int, ...] = ()

    @property
    def more_count(self) -> int:
        """Return the number of matching turns omitted from this session."""
        return len(self.hidden_turns)


def cap_hits_per_session(
    hits: Sequence[SearchHit],
    *,
    limit: int,
    per_session: int = MAX_HITS_PER_SESSION,
) -> tuple[SessionHitGroup, ...]:
    """Keep the newest ``per_session`` hits per session in turn order."""
    grouped = _group_hits_by_session(hits)
    groups: list[SessionHitGroup] = []
    remaining = limit if limit > 0 else None
    for session_hits in grouped:
        cap = per_session if remaining is None else min(per_session, remaining)
        if cap <= 0:
            break
        kept = session_hits[-cap:]
        hidden = session_hits[:-cap]
        groups.append(
            SessionHitGroup(
                item=session_hits[0].item,
                hits=tuple(kept),
                hidden_turns=tuple(hit.turn for hit in hidden),
            )
        )
        if remaining is not None:
            remaining -= len(kept)
    return tuple(groups)


def _session_key(item: IndexedSession) -> str:
    """Return the stable archive key identifying one indexed session."""
    return item.session.id or item.short_id


def _group_hits_by_session(hits: Sequence[SearchHit]) -> list[list[SearchHit]]:
    """Group contiguous hits belonging to the same session, preserving order."""
    grouped: list[list[SearchHit]] = []
    current_key: str | None = None
    for hit in hits:
        key = _session_key(hit.item)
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
    all_items: Sequence[IndexedSession] | None = None,
) -> SearchResult:
    """Search ``items`` whole-word first, falling back to word prefixes if empty."""
    query = compile_query(terms)
    worker = partial(
        _search_batch,
        query=query,
        originals=_find_originals(items, items if all_items is None else all_items),
        include_tools=include_tools,
        include_reasoning=include_reasoning,
        from_filter=from_filter,
    )
    outcomes = map_session_batches(
        items,
        harnesses,
        worker,
        parallel_threshold=_PARALLEL_THRESHOLD,
        chunks_per_worker=4,
    )
    raw_hits = [hit for outcome in outcomes for hit in outcome.hits]
    skipped = sum(outcome.skipped for outcome in outcomes)
    if query.is_empty:
        return SearchResult(
            hits=tuple(raw_hits),
            matched_prefix_fallback=False,
            skipped=skipped,
        )
    whole_hits = tuple(hit for hit in raw_hits if hit.whole_word)
    if whole_hits:
        return SearchResult(
            hits=whole_hits,
            matched_prefix_fallback=False,
            skipped=skipped,
        )
    if raw_hits:
        return SearchResult(
            hits=tuple(raw_hits),
            matched_prefix_fallback=True,
            skipped=skipped,
        )
    other = _merge_other_scopes(
        outcomes,
        include_tools=include_tools,
        include_reasoning=include_reasoning,
        from_filter=from_filter,
    )
    return SearchResult(
        hits=(),
        matched_prefix_fallback=False,
        other_scopes=other,
        skipped=skipped,
    )


def _find_originals(
    items: Sequence[IndexedSession], all_items: Sequence[IndexedSession]
) -> dict[str, tuple[IndexedSession, ...]]:
    """Map each forked session to its nearest ancestors that are searched too.

    A fork copies the records of its parent, so one readable ancestor is enough.
    Sessions that name each other as parent have no original.
    """
    by_key = {_session_key(item): item for item in all_items}
    searched = {_session_key(item) for item in items}
    originals: dict[str, tuple[IndexedSession, ...]] = {}
    for item in items:
        seen: set[str] = set()
        nearest: list[IndexedSession] = []
        current = item.parent_id
        while current in by_key and current not in seen:
            seen.add(current)
            if current in searched and len(nearest) < _MAX_ORIGINALS:
                nearest.append(by_key[current])
            current = by_key[current].parent_id
        if nearest and _session_key(item) not in seen:
            originals[_session_key(item)] = tuple(nearest)
    return originals


def _read_original(
    originals: Sequence[IndexedSession], harnesses: Mapping[str, Harness]
) -> Sequence[Record]:
    """Return the records of the first of ``originals`` with a readable one."""
    for original in originals:
        records = parse_session_records(original, harnesses) or ()
        if not all(isinstance(record, UnknownRecord) for record in records):
            return records
    return ()


def _find_shared_ids(
    records: Sequence[Record], originals: Sequence[Record]
) -> frozenset[str]:
    """Return the ids under which both sessions hold exactly the same records."""
    own = _group_by_id(records)
    other = _group_by_id(originals)
    # repr() also tells 1 from True, which are equal in Python but not in the text.
    return frozenset(
        key
        for key, group in own.items()
        if other.get(key) == group and repr(other[key]) == repr(group)
    )


def _group_by_id(records: Sequence[Record]) -> dict[str, list[Record]]:
    """Group ``records`` by record id, which a damaged file can repeat."""
    groups: dict[str, list[Record]] = {}
    for record in records:
        groups.setdefault(record.header.id, []).append(record)
    return groups


def _merge_other_scopes(
    outcomes: Sequence[_BatchOutcome],
    *,
    include_tools: bool,
    include_reasoning: bool,
    from_filter: tuple[Author, str | None] | None,
) -> OtherScopeCounts | None:
    """Combine unrequested-scope counts across batches when primary hits are empty."""
    if from_filter is not None or (include_tools and include_reasoning):
        return None
    tools_count: int | None = None
    if not include_tools:
        tools_whole = sum(outcome.tools_whole for outcome in outcomes)
        tools_sub = sum(outcome.tools_sub for outcome in outcomes)
        tools_count = tools_whole if tools_whole > 0 else tools_sub
    reasoning_count: int | None = None
    if not include_reasoning:
        reasoning_whole = sum(outcome.reasoning_whole for outcome in outcomes)
        reasoning_sub = sum(outcome.reasoning_sub for outcome in outcomes)
        reasoning_count = reasoning_whole if reasoning_whole > 0 else reasoning_sub
    return OtherScopeCounts(tools=tools_count, reasoning=reasoning_count)


def _search_batch(
    items: Sequence[IndexedSession],
    harnesses: Mapping[str, Harness],
    *,
    query: CompiledQuery,
    originals: Mapping[str, tuple[IndexedSession, ...]],
    include_tools: bool,
    include_reasoning: bool,
    from_filter: tuple[Author, str | None] | None,
) -> list[_BatchOutcome]:
    """Search a batch, counting excluded scopes while primary hits remain empty."""
    hits: list[SearchHit] = []
    need_fallback = not query.is_empty
    check_tools = (not include_tools) and need_fallback and (from_filter is None)
    check_reasoning = (
        (not include_reasoning) and need_fallback and (from_filter is None)
    )
    tools_whole = tools_sub = reasoning_whole = reasoning_sub = skipped = 0
    for item in items:
        outcome = _search_one_session(
            item,
            harnesses,
            query=query,
            originals=originals.get(_session_key(item), ()),
            include_tools=include_tools,
            include_reasoning=include_reasoning,
            from_filter=from_filter,
            collect_fallback=need_fallback,
            check_tools=check_tools,
            check_reasoning=check_reasoning,
        )
        if outcome is None:
            skipped += 1
            continue
        session_hits, tw, ts, rw, rs = outcome
        if session_hits:
            check_tools = False
            check_reasoning = False
            if need_fallback and any(hit.whole_word for hit in session_hits):
                need_fallback = False
                hits = [hit for hit in hits if hit.whole_word]
                session_hits = [hit for hit in session_hits if hit.whole_word]
            hits.extend(session_hits)
        else:
            tools_whole += tw
            tools_sub += ts
            reasoning_whole += rw
            reasoning_sub += rs
    return [
        _BatchOutcome(
            hits=tuple(hits),
            tools_whole=tools_whole,
            tools_sub=tools_sub,
            reasoning_whole=reasoning_whole,
            reasoning_sub=reasoning_sub,
            skipped=skipped,
        )
    ]


def _search_one_session(
    item: IndexedSession,
    harnesses: Mapping[str, Harness],
    *,
    query: CompiledQuery,
    originals: Sequence[IndexedSession],
    include_tools: bool,
    include_reasoning: bool,
    from_filter: tuple[Author, str | None] | None,
    collect_fallback: bool,
    check_tools: bool,
    check_reasoning: bool,
) -> tuple[list[SearchHit], int, int, int, int] | None:
    """Search one session, returning None if parsing or matching fails."""
    try:
        records = parse_session_records(item, harnesses)
        if records is None:
            return None
        shared = _find_shared_ids(records, _read_original(originals, harnesses))
        turns = group_turns(records)
        session_hits = _search_turns(
            item,
            turns,
            query,
            include_tools,
            include_reasoning,
            from_filter,
            shared=shared,
            collect_fallback=collect_fallback,
        )
        if session_hits or not (check_tools or check_reasoning):
            return session_hits, 0, 0, 0, 0
        tw, ts, rw, rs = count_other_scopes(
            turns, query, check_tools=check_tools, check_reasoning=check_reasoning
        )
        return [], tw, ts, rw, rs
    except Exception:
        return None


def _search_turns(
    item: IndexedSession,
    turns: Sequence[Any],
    query: CompiledQuery,
    include_tools: bool,
    include_reasoning: bool,
    from_filter: tuple[Author, str | None] | None,
    *,
    shared: frozenset[str],
    collect_fallback: bool,
) -> list[SearchHit]:
    """Return at most one :class:`SearchHit` per matching turn."""
    hits: list[SearchHit] = []
    for turn in turns:
        hit = _match_turn(
            item,
            turn.number,
            [record for record in turn.records if record.header.id not in shared],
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
    """Return the first whole-word hit in a turn, else the first word-prefix hit."""
    fallback_hit: SearchHit | None = None
    for record in records:
        matched = match_record(
            record,
            query,
            include_tools=include_tools,
            include_reasoning=include_reasoning,
            from_filter=from_filter,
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
            sub = match_record(
                record,
                query,
                include_tools=include_tools,
                include_reasoning=include_reasoning,
                from_filter=from_filter,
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
