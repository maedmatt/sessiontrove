"""Session indexing, short ID assignment, timestamp parsing, and ID lookup."""

from __future__ import annotations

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
from sessiontrove.text_format import parse_timestamp as parse_timestamp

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


def assign_short_ids(sessions: Sequence[Session]) -> list[str]:
    """Assign each session the shortest unique suffix of its native id (>= 8 chars).

    When two sessions share the exact same native id, they fall back to their
    unique archive id.
    """
    natives = [native_session_id(session) for session in sessions]
    short_ids = [native[-_SHORT_ID_MIN_LEN:] for native in natives]
    pending = _colliding_indices(short_ids)
    length = _SHORT_ID_MIN_LEN + 1
    while pending:
        advanced: list[int] = []
        for idx in pending:
            native = natives[idx]
            if length <= len(native):
                short_ids[idx] = native[-length:]
                advanced.append(idx)
            else:
                short_ids[idx] = sessions[idx].id or native
        if not advanced:
            break
        pending = _colliding_indices(short_ids)
        length += 1
    return short_ids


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
    indexed = [
        IndexedSession(
            session=ordered_sessions[pos],
            short_id=short_ids[pos],
            native_id=native_session_id(ordered_sessions[pos]),
            started_at=started_times[orig],
            updated_at=updated_times[orig],
        )
        for pos, orig in enumerate(order)
    ]
    return indexed, {harness.name: harness for harness in loaded}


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
    data["turns"] = turns
    return data
