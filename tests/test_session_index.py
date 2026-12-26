"""Tests for :mod:`sessiontrove.session_index`."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from sessiontrove.records import Session
from sessiontrove.session_index import (
    AmbiguousSessionError,
    IndexedSession,
    SessionNotFoundError,
    assign_short_ids,
    load_indexed_sessions,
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


def test_load_indexed_sessions_falls_back_when_fork_parent_is_missing(
    tmp_path: Path,
) -> None:
    """An orphan Pi fork still gets a short ``forked_from`` id with no parent link."""
    archive = tmp_path / "arc"
    fork = archive / "laptop/pi/sessions/proj/fork.jsonl"
    fork.parent.mkdir(parents=True)
    fork.write_text(
        '{"type":"session","id":"fork-1111aaaa","timestamp":"2026-12-18T10:00:00Z",'
        '"parentSession":"/old/2026-12-10T10-00-00Z_orig-9999ffff.jsonl"}\n'
        '{"type":"message","id":"m1","message":{"role":"user","content":"hi"}}\n',
        encoding="utf-8",
    )

    indexed, _ = load_indexed_sessions(archive)

    assert len(indexed) == 1
    assert indexed[0].forked_from == "9999ffff"
    assert indexed[0].parent_id is None


def test_unsafe_session_id_gets_unique_printable_fallback_without_collision(
    tmp_path: Path,
) -> None:
    """An id with escapes gets a unique printable fallback distinct from plain ids."""
    sessions = [
        _session(tmp_path, archive_id="m/clean.jsonl", session_id="bad"),
        _session(tmp_path, archive_id="m/dirty.jsonl", session_id="\x1b[2Jbad"),
    ]

    short_ids = assign_short_ids(sessions)
    indexed = [
        IndexedSession(s, sid, s.session_id or "", None)
        for s, sid in zip(sessions, short_ids, strict=True)
    ]

    assert short_ids[0] == "bad"
    assert short_ids[1] != "bad"
    assert "\x1b" not in short_ids[1]
    assert resolve_session_id("bad", indexed) == indexed[0]
    assert resolve_session_id(short_ids[1], indexed) == indexed[1]


def test_assign_short_ids_handles_equal_long_ids_immediately(tmp_path: Path) -> None:
    """Two identical 250,000-character native ids resolve in milliseconds."""
    huge_id = "x" * 250_000
    sessions = [
        _session(tmp_path, archive_id="m/a.jsonl", session_id=huge_id),
        _session(tmp_path, archive_id="m/b.jsonl", session_id=huge_id),
    ]

    start = time.perf_counter()
    short_ids = assign_short_ids(sessions)
    elapsed = time.perf_counter() - start

    assert short_ids == ["m/a.jsonl", "m/b.jsonl"]
    assert elapsed < 0.2
