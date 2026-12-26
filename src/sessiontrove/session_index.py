"""Session indexing, short ID assignment, timestamp parsing, and ID lookup."""

from __future__ import annotations

import hashlib
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sessiontrove.archive_query import UsageError
from sessiontrove.harness import Harness
from sessiontrove.records import Record, Session
from sessiontrove.registry import load_harnesses
from sessiontrove.scan import scan_archive
from sessiontrove.text_format import (
    format_cli_command,
    format_timestamp,
    is_safe_cli_arg,
    sanitize_line,
)
from sessiontrove.text_format import (
    parse_timestamp as parse_timestamp,
)

_MAX_AMBIGUOUS_CANDIDATES = 10
_SHORT_ID_MIN_LEN = 8
_SHORT_ID_MAX_LEN = 64
_LAST_RESORT_ID_LEN = 16


class SessionNotFoundError(ValueError):
    """Raised when no archived session matches a requested id."""


class AmbiguousSessionError(ValueError):
    """Raised when several archived sessions match a requested id."""

    def __init__(self, query: str, candidates: Sequence[IndexedSession]) -> None:
        self.query = query
        self.candidates = tuple(candidates)
        super().__init__(
            f"session id {query!r} matches {len(self.candidates)} sessions. "
            "Pass a longer id from the list below."
        )


@dataclass(frozen=True, slots=True)
class IndexedSession:
    """One scanned session paired with its unique short id and parsed timestamps."""

    session: Session
    short_id: str
    native_id: str
    started_at: datetime | None
    updated_at: datetime | None = None
    forked_from: str | None = None
    parent_id: str | None = None

    @property
    def activity_at(self) -> datetime | None:
        """Return last activity time, falling back to ``started_at``."""
        return self.updated_at or self.started_at

    @property
    def activity_raw(self) -> str | None:
        """Return raw ISO timestamp of last activity, falling back to ``started``."""
        return self.session.updated or self.session.started


def native_session_id(session: Session) -> str:
    """Return the agent's own session identifier, falling back to name or archive id."""
    return session.session_id or session.name or session.id or ""


def _is_printable_id(value: str) -> bool:
    """Return whether ``value`` is printable, single-token, and terminal-safe."""
    return (
        bool(value) and is_safe_cli_arg(value) and not any(ch.isspace() for ch in value)
    )


def _safe_fallback_id(seed: str, length: int = _SHORT_ID_MIN_LEN) -> str:
    """Return a deterministic printable hash id for an unsafe session id."""
    digest = hashlib.sha256(seed.encode("utf-8", errors="surrogatepass")).hexdigest()
    return f"id-{digest[:length]}"


def assign_short_ids(sessions: Sequence[Session]) -> list[str]:
    """Assign each session a unique printable short id (>= 8 trailing chars).

    A colliding id grows up to ``_SHORT_ID_MAX_LEN`` characters. An unsafe or
    duplicate native id, or one that still collides, becomes the archive id or a
    hash of it. Archive ids are unique, see :func:`scan_archive`.
    """
    natives = [native_session_id(session) for session in sessions]
    counts = Counter(natives)
    usable = [counts[native] == 1 and _is_printable_id(native) for native in natives]

    def choose(index: int, length: int) -> str:
        native = natives[index]
        if usable[index] and (length <= len(native) or length == _SHORT_ID_MIN_LEN):
            return native[-length:]
        return _fallback_archive_id(sessions[index], native, length)

    short_ids = [choose(index, _SHORT_ID_MIN_LEN) for index in range(len(sessions))]
    for length in range(_SHORT_ID_MIN_LEN + 1, _SHORT_ID_MAX_LEN + 1):
        pending = _colliding_indices(short_ids)
        if not pending:
            return short_ids
        for index in pending:
            short_ids[index] = choose(index, length)
    for index in _colliding_indices(short_ids):
        seed = sessions[index].id or str(sessions[index].path)
        short_ids[index] = _safe_fallback_id(seed, _LAST_RESORT_ID_LEN)
    return short_ids


def _fallback_archive_id(session: Session, native: str, length: int) -> str:
    """Return printable ``session.id`` or a deterministic hash id."""
    archive_id = session.id or ""
    if _is_printable_id(archive_id):
        return archive_id
    seed = archive_id or native or str(session.path)
    return _safe_fallback_id(seed, length)


def _colliding_indices(values: Sequence[str]) -> list[int]:
    """Return indices whose value appears more than once or is empty."""
    counts = Counter(values)
    return [i for i, value in enumerate(values) if not value or counts[value] > 1]


def load_indexed_sessions(
    archive_root: Path, harnesses: Sequence[Harness] | None = None
) -> tuple[list[IndexedSession], dict[str, Harness]]:
    """Scan ``archive_root``, sort newest activity first, and attach short ids."""
    loaded = tuple(load_harnesses()) if harnesses is None else tuple(harnesses)
    scanned = scan_archive(archive_root, loaded)
    started_times = [parse_timestamp(session.started) for session in scanned]
    updated_times = [parse_timestamp(session.updated) for session in scanned]
    epoch_min = datetime.min.replace(tzinfo=UTC)
    order = sorted(
        range(len(scanned)),
        key=lambda i: (
            (updated_times[i] or started_times[i]) is not None,
            updated_times[i] or started_times[i] or epoch_min,
            started_times[i] or epoch_min,
            scanned[i].id or "",
        ),
        reverse=True,
    )
    ordered_sessions = [scanned[i] for i in order]
    short_ids = assign_short_ids(ordered_sessions)
    fork_links = _resolve_fork_links(ordered_sessions, short_ids)
    indexed = [
        IndexedSession(
            session=ordered_sessions[pos],
            short_id=short_ids[pos],
            native_id=native_session_id(ordered_sessions[pos]),
            started_at=started_times[orig],
            updated_at=updated_times[orig],
            forked_from=fork_links[pos][0],
            parent_id=fork_links[pos][1],
        )
        for pos, orig in enumerate(order)
    ]
    return indexed, {harness.name: harness for harness in loaded}


def _resolve_fork_links(
    sessions: Sequence[Session], short_ids: Sequence[str]
) -> list[tuple[str | None, str | None]]:
    """Return ``(forked_from, parent_id)`` for each session in ``sessions``."""
    by_native: dict[str, list[int]] = {}
    by_name: dict[str, list[int]] = {}
    for index, session in enumerate(sessions):
        native = native_session_id(session)
        if native:
            by_native.setdefault(native, []).append(index)
        if session.name:
            by_name.setdefault(session.name, []).append(index)

    links: list[tuple[str | None, str | None]] = []
    for index, session in enumerate(sessions):
        ref = session.parent_session
        if not ref:
            links.append((None, None))
            continue
        parent_idx = _find_parent_index(index, session, sessions, by_native, by_name)
        if parent_idx is not None:
            parent = sessions[parent_idx]
            links.append((short_ids[parent_idx], parent.id or short_ids[parent_idx]))
        else:
            links.append((_fallback_fork_id(ref), None))
    return links


def _find_parent_index(
    index: int,
    session: Session,
    sessions: Sequence[Session],
    by_native: Mapping[str, list[int]],
    by_name: Mapping[str, list[int]],
) -> int | None:
    """Resolve ``session.parent_session`` to the index of its parent session."""
    ref = session.parent_session or ""
    candidates = [i for i in _parent_candidates(ref, by_native, by_name) if i != index]
    if not candidates:
        return None
    for cand in candidates:
        other = sessions[cand]
        if other.agent == session.agent and other.machine == session.machine:
            return cand
    for cand in candidates:
        if sessions[cand].agent == session.agent:
            return cand
    return candidates[0]


def _parent_candidates(
    ref: str,
    by_native: Mapping[str, list[int]],
    by_name: Mapping[str, list[int]],
) -> list[int]:
    """Look up candidate parent indices by native id, file stem, or ``_id`` suffix."""
    if matches := by_native.get(ref):
        return matches
    if matches := by_name.get(ref):
        return matches
    if "_" in ref:
        suffix = ref.rsplit("_", 1)[-1]
        if matches := by_native.get(suffix):
            return matches
    return []


def _fallback_fork_id(ref: str) -> str:
    """Derive a short display id when the parent session is absent from the archive."""
    token = ref.rsplit("_", 1)[-1] if "_" in ref else ref
    return token[-_SHORT_ID_MIN_LEN:] if len(token) > _SHORT_ID_MIN_LEN else token


def resolve_session_id(query: str, indexed: Sequence[IndexedSession]) -> IndexedSession:
    """Resolve ``query`` against short id, native id, archive id, or unique part."""
    cleaned = query.strip()
    if not cleaned:
        raise UsageError(
            "session id must not be empty. Run 'sessiontrove list' to see session ids."
        )
    lowered = cleaned.lower()
    predicates: tuple[Callable[[IndexedSession], bool], ...] = (
        lambda item: item.short_id == cleaned,
        lambda item: item.native_id == cleaned,
        lambda item: item.session.id == cleaned,
        lambda item: cleaned in item.native_id,
        lambda item: lowered in item.native_id.lower(),
        lambda item: item.session.id is not None and lowered in item.session.id.lower(),
    )
    for predicate in predicates:
        matches = [item for item in indexed if predicate(item)]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise AmbiguousSessionError(cleaned, matches)
    raise SessionNotFoundError(
        f"no session matching {cleaned!r}. "
        "Run 'sessiontrove list' or 'sessiontrove search' to find session ids."
    )


def print_ambiguous_error(
    error: AmbiguousSessionError, *, command: str, explicit_archive: Path | None
) -> None:
    """Print ambiguous session candidates and an example for ``command``."""
    print(f"error: {sanitize_line(str(error))}", file=sys.stderr)
    for candidate in error.candidates[:_MAX_AMBIGUOUS_CANDIDATES]:
        date_str = format_timestamp(candidate.activity_at, candidate.activity_raw)
        agent = sanitize_line(candidate.session.agent or "-")
        cwd = sanitize_line(candidate.session.cwd or "-")
        print(
            f"  {sanitize_line(candidate.short_id)}  {date_str}  {agent}  {cwd}",
            file=sys.stderr,
        )
    if len(error.candidates) > _MAX_AMBIGUOUS_CANDIDATES:
        extra = len(error.candidates) - _MAX_AMBIGUOUS_CANDIDATES
        print(f"  ... and {extra} more", file=sys.stderr)
    example = format_cli_command(
        [command],
        explicit_archive=explicit_archive,
        positionals=(error.candidates[0].short_id,),
    )
    if example is not None:
        print(f"Example: {example}", file=sys.stderr)


def parse_session_records(
    item: IndexedSession, harnesses: Mapping[str, Harness]
) -> tuple[Record, ...] | None:
    """Parse ``item`` records, returning None when unreadable or unsupported.

    A note from the reader, such as the use of an older copy, goes to stderr.
    """
    harness = harnesses.get(item.session.agent or "")
    if harness is None:
        return None
    try:
        transcript = harness.parse(item.session)
    except Exception:
        return None
    if transcript.note:
        note = sanitize_line(transcript.note)
        print(f"note: session {item.short_id}: {note}", file=sys.stderr)
    return transcript.records


def session_json_fields(
    item: IndexedSession, *, turns: int | None = None, include_preview: bool = False
) -> dict[str, Any]:
    """Return the canonical JSON metadata dict for one indexed session."""
    session = item.session
    data: dict[str, Any] = {
        "id": item.short_id,
        "native_id": item.native_id,
        "agent": session.agent,
        "machine": session.machine,
        "started": session.started,
        "updated": session.updated,
        "author": session.author,
        "sender": session.sender,
        "cwd": session.cwd,
        "title": session.title,
    }
    if include_preview:
        data["preview"] = session.preview
    if item.forked_from is not None:
        data["forked_from"] = item.forked_from
    data["turns"] = turns
    return data
