"""Query parsing, whole-word and word-prefix matching, and snippet building."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from sessiontrove.text_format import indent_archived_text, sanitize_line

_QUERY_TOKEN_RE = re.compile(r'"([^"]*)"|([^\s"]+)')
_WORD_CHAR_RE = re.compile(r"\w")
MATCH_WINDOW_CHARS = 600
_MATCH_JOIN_GAP = 120
_MAX_MATCH_WINDOWS = 8


@dataclass(frozen=True, slots=True)
class CompiledQuery:
    """Parsed search query with precompiled whole-word and word-prefix patterns."""

    terms: tuple[str, ...]
    word_patterns: tuple[re.Pattern[str], ...]
    prefix_patterns: tuple[re.Pattern[str], ...] = ()

    @property
    def is_empty(self) -> bool:
        """Return whether this query has no search terms."""
        return not self.terms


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


def compile_query(terms: Sequence[str]) -> CompiledQuery:
    """Compile lowercased ``terms`` into a :class:`CompiledQuery`."""
    cleaned = tuple(term.lower() for term in terms if term)
    word_patterns = tuple(
        _build_word_pattern(term, whole_word=True) for term in cleaned
    )
    prefix_patterns = tuple(
        _build_word_pattern(term, whole_word=False) for term in cleaned
    )
    return CompiledQuery(
        terms=cleaned,
        word_patterns=word_patterns,
        prefix_patterns=prefix_patterns,
    )


def _build_word_pattern(term: str, *, whole_word: bool) -> re.Pattern[str]:
    """Build a whole-word or word-prefix regex for one lowercased term."""
    escaped = re.escape(term)
    prefix = r"(?<!\w)" if _WORD_CHAR_RE.match(term[0]) else ""
    suffix = r"(?!\w)" if whole_word and _WORD_CHAR_RE.match(term[-1]) else ""
    return re.compile(f"{prefix}{escaped}{suffix}")


def matches_query(text: str, query: CompiledQuery, *, whole_word: bool = True) -> bool:
    """Return whether ``text`` matches every term in ``query``."""
    if not text:
        return False
    if query.is_empty:
        return True
    lowered = text.lower()
    if not all(term in lowered for term in query.terms):
        return False
    patterns = query.word_patterns if whole_word else query.prefix_patterns
    return all(pattern.search(lowered) is not None for pattern in patterns)


def find_match_spans(
    text: str, query: CompiledQuery, *, whole_word: bool = True
) -> list[tuple[int, int]]:
    """Return sorted ``(start, end)`` spans where ``query`` terms appear in ``text``."""
    if not text or query.is_empty:
        return []
    lowered = text.lower()
    patterns = query.word_patterns if whole_word else query.prefix_patterns
    spans: list[tuple[int, int]] = []
    for pattern in patterns:
        spans.extend((m.start(), m.end()) for m in pattern.finditer(lowered))
    spans.sort()
    return spans


def build_query_snippet(
    text: str,
    query: CompiledQuery,
    *,
    whole_word: bool = True,
    max_chars: int = 200,
) -> str:
    """Return a single-line snippet of about ``max_chars`` centered on a match."""
    cleaned = sanitize_line(text)
    if len(cleaned) <= max_chars:
        return cleaned
    anchor = _first_match_offset(cleaned, query, whole_word=whole_word)
    lead = max_chars // 3
    start = max(0, anchor - lead)
    end = start + max_chars
    if end > len(cleaned):
        end = len(cleaned)
        start = max(0, end - max_chars)
    snippet = cleaned[start:end]
    if start > 0:
        space = snippet.find(" ")
        if 0 < space < 20:
            snippet = snippet[space + 1 :]
        snippet = f"...{snippet}"
    if end < len(cleaned):
        space = snippet.rfind(" ")
        if len(snippet) - space < 20 and space > 0:
            snippet = snippet[:space]
        snippet = f"{snippet}..."
    return snippet


def _first_match_offset(cleaned: str, query: CompiledQuery, *, whole_word: bool) -> int:
    """Find the earliest match offset in ``cleaned``, or 0 when none."""
    if query.is_empty:
        return 0
    lowered = cleaned.lower()
    patterns = query.word_patterns if whole_word else query.prefix_patterns
    positions = [
        found.start()
        for pattern in patterns
        if (found := pattern.search(lowered)) is not None
    ]
    return min(positions) if positions else 0


def extract_match_windows(
    text: str,
    query: CompiledQuery,
    *,
    whole_word: bool = True,
    window_chars: int = MATCH_WINDOW_CHARS,
    join_gap: int = _MATCH_JOIN_GAP,
    max_windows: int = _MAX_MATCH_WINDOWS,
    indent_body: bool = False,
) -> tuple[str, bool]:
    """Return ``(excerpt, was_cut)`` showing ~``window_chars`` around each match."""
    if len(text) <= window_chars:
        return (indent_archived_text(text) if indent_body else text), False
    spans = find_match_spans(text, query, whole_word=whole_word)
    if not spans:
        omitted = len(text) - window_chars
        head = (
            indent_archived_text(text[:window_chars])
            if indent_body
            else text[:window_chars]
        )
        return (
            f"{head}\n[... {omitted} chars omitted; pass --full]",
            True,
        )
    merged = _merge_windows(
        spans, len(text), window_chars=window_chars, join_gap=join_gap
    )
    if merged == [(0, len(text))]:
        return (indent_archived_text(text) if indent_body else text), False
    shown = merged[:max_windows]
    extra = len(merged) - len(shown)
    return (
        _format_windows(text, shown, extra_windows=extra, indent_body=indent_body),
        True,
    )


def _merge_windows(
    spans: Sequence[tuple[int, int]],
    total_len: int,
    *,
    window_chars: int,
    join_gap: int,
) -> list[tuple[int, int]]:
    """Expand match spans to context windows and merge overlapping or close ones."""
    merged: list[tuple[int, int]] = []
    for match_start, match_end in spans:
        pad = max(window_chars // 4, (window_chars - (match_end - match_start)) // 2)
        win_start = max(0, match_start - pad)
        win_end = min(total_len, match_end + pad)
        if merged and win_start <= merged[-1][1] + join_gap:
            merged[-1] = (merged[-1][0], max(merged[-1][1], win_end))
        else:
            merged.append((win_start, win_end))
    return merged


def _format_windows(
    text: str,
    windows: Sequence[tuple[int, int]],
    *,
    extra_windows: int,
    indent_body: bool = False,
) -> str:
    """Join context windows with explicit omitted-character counts."""
    chunks: list[str] = []
    has_trailing = windows[-1][1] < len(text)
    first_start = windows[0][0]
    if first_start > 0:
        suffix = "" if has_trailing else "; pass --full"
        chunks.append(f"[... {first_start} chars omitted{suffix}]")
    for index, (start, end) in enumerate(windows):
        if index > 0:
            gap = start - windows[index - 1][1]
            chunks.append(f"[... {gap} chars omitted]")
        segment = text[start:end]
        chunks.append(indent_archived_text(segment) if indent_body else segment)
    if has_trailing:
        tail = len(text) - windows[-1][1]
        extra_note = ""
        if extra_windows > 0:
            noun = "match region" if extra_windows == 1 else "match regions"
            extra_note = f" ({extra_windows} more {noun})"
        chunks.append(f"[... {tail} chars omitted{extra_note}; pass --full]")
    return "\n".join(chunks)
