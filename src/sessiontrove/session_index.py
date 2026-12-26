"""Session indexing, short ID assignment, timestamp parsing, and ID lookup."""

from __future__ import annotations

import hashlib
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
    is_safe_cli_arg,
)
from sessiontrove.text_format import (
    parse_timestamp as parse_timestamp,
)

_SHORT_ID_MIN_LEN = 8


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

    Unsafe or duplicate ids fall back immediately to a printable archive id
    or hash id without extending identical suffixes.
    """
    natives = [native_session_id(session) for session in sessions]
    native_counts = Counter(natives)
    short_ids = [
        _initial_short_id(session, native, is_duplicate=native_counts[native] > 1)
        for session, native in zip(sessions, natives, strict=True)
    ]
    pending = _colliding_indices(short_ids)
    length = _SHORT_ID_MIN_LEN + 1
    while pending:
        advanced: list[int] = []
        for idx in pending:
            native = natives[idx]
            is_extensible = (
                native_counts[native] == 1
                and _is_printable_id(native)
                and length <= len(native)
            )
            if is_extensible:
                short_ids[idx] = native[-length:]
                advanced.append(idx)
            else:
                short_ids[idx] = _fallback_archive_id(sessions[idx], native, length)
                if not _is_printable_id(sessions[idx].id or ""):
                    advanced.append(idx)
        if not advanced:
            break
        pending = _colliding_indices(short_ids)
        length += 1
    return short_ids


def _initial_short_id(
    session: Session, native: str, *, is_duplicate: bool = False
) -> str:
    """Choose the starting short id for ``session``, replacing unsafe or dup ids."""
    if not is_duplicate and _is_printable_id(native):
        return native[-_SHORT_ID_MIN_LEN:]
    return _fallback_archive_id(session, native, _SHORT_ID_MIN_LEN)


def _fallback_archive_id(session: Session, native: str, length: int) -> str:
    """Return printable ``session.id`` or a deterministic hash id."""
    archive_id = session.id or ""
    if _is_printable_id(archive_id):
        return archive_id
    seed = archive_id or native or str(session.path)
    return _safe_fallback_id(seed, min(length, 64))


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


def parse_session_records(
    item: IndexedSession, harnesses: Mapping[str, Harness]
) -> tuple[Record, ...] | None:
    """Parse ``item`` records, returning None when unreadable or unsupported."""
    harness = harnesses.get(item.session.agent or "")
    if harness is None:
        return None
    try:
        return harness.parse(item.session).records
    except Exception:
        return None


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
