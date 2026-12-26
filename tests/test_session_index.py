"""Tests for :mod:`sessiontrove.session_index`."""

from __future__ import annotations

from pathlib import Path

import pytest

from sessiontrove.records import Session
from sessiontrove.session_index import (
    AmbiguousSessionError,
    IndexedSession,
    SessionNotFoundError,
    assign_short_ids,
    resolve_session_id,
)


def _session(
    tmp_path: Path, *, archive_id: str, session_id: str | None = None
) -> Session:
    return Session(
        path=tmp_path / archive_id,
        id=archive_id,
        agent="codex",
        machine="laptop",
        name=Path(archive_id).stem,
        session_id=session_id,
    )


def test_assign_short_ids_uses_last_8_and_grows_on_collision(tmp_path: Path) -> None:
    """Short IDs use 8 trailing chars, grow when ambiguous, and fall back on dupes."""
    sessions = [
        _session(tmp_path, archive_id="m/a.jsonl", session_id="aaaa-00001111"),
        _session(tmp_path, archive_id="m/b.jsonl", session_id="bbbb-99998888"),
        _session(tmp_path, archive_id="m/c.jsonl", session_id="cccc-99998888"),
        _session(tmp_path, archive_id="m/d1.jsonl", session_id="same-deadbeef"),
        _session(tmp_path, archive_id="m/d2.jsonl", session_id="same-deadbeef"),
    ]

    short_ids = assign_short_ids(sessions)

    assert short_ids[0] == "00001111"
    assert short_ids[1] == "b-99998888"
    assert short_ids[2] == "c-99998888"
    assert short_ids[3] == "m/d1.jsonl"
    assert short_ids[4] == "m/d2.jsonl"


def test_resolve_session_id_matches_short_full_unique_and_reports_ambiguous(
    tmp_path: Path,
) -> None:
    """Resolution accepts short, full, or unique parts and flags ambiguity."""
    sessions = [
        _session(tmp_path, archive_id="m/a.jsonl", session_id="alpha-11112222"),
        _session(tmp_path, archive_id="m/b.jsonl", session_id="beta-33332222"),
    ]
    short_ids = assign_short_ids(sessions)
    indexed = [
        IndexedSession(s, sid, s.session_id or "", None)
        for s, sid in zip(sessions, short_ids, strict=True)
    ]

    assert resolve_session_id("11112222", indexed) == indexed[0]
    assert resolve_session_id("alpha-11112222", indexed) == indexed[0]
    assert resolve_session_id("beta-", indexed) == indexed[1]

    with pytest.raises(AmbiguousSessionError) as exc_info:
        resolve_session_id("2222", indexed)
    assert len(exc_info.value.candidates) == 2

    with pytest.raises(SessionNotFoundError, match="sessiontrove list"):
        resolve_session_id("zzzz", indexed)
