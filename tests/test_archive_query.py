"""Tests for :mod:`sessiontrove.archive_query`."""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from sessiontrove.archive_query import (
    ARCHIVE_ENV_VAR,
    AmbiguousSessionError,
    IndexedSession,
    SessionNotFoundError,
    archive_last_updated,
    assign_short_ids,
    filter_sessions,
    format_freshness_warning,
    parse_since,
    require_archive_dir,
    resolve_archive_path,
    resolve_session_id,
)
from sessiontrove.records import Session


def _session(
    tmp_path: Path,
    *,
    archive_id: str,
    session_id: str | None = None,
    agent: str = "codex",
    machine: str = "laptop",
    started: str | None = "2026-12-18T12:00:00Z",
    cwd: str | None = "/work/proj",
) -> Session:
    return Session(
        path=tmp_path / archive_id,
        id=archive_id,
        agent=agent,
        machine=machine,
        name=Path(archive_id).stem,
        session_id=session_id,
        started=started,
        cwd=cwd,
    )


def test_resolve_archive_path_priority(tmp_path: Path) -> None:
    """Explicit path wins over env var, which wins over ``~/.sessiontrove``."""
    explicit = tmp_path / "explicit"
    env_dir = tmp_path / "from-env"
    assert resolve_archive_path(explicit, {ARCHIVE_ENV_VAR: str(env_dir)}) == explicit
    assert resolve_archive_path(None, {ARCHIVE_ENV_VAR: str(env_dir)}) == env_dir
    assert resolve_archive_path(None, {ARCHIVE_ENV_VAR: "   "}) == (
        Path("~/.sessiontrove").expanduser()
    )
    assert resolve_archive_path(None, {}) == Path("~/.sessiontrove").expanduser()


def test_require_archive_dir_names_archive_command_when_missing(tmp_path: Path) -> None:
    """A missing archive raises ValueError pointing to ``sessiontrove archive``."""
    missing = tmp_path / "missing"
    with pytest.raises(ValueError, match="sessiontrove archive"):
        require_archive_dir(missing)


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


def test_parse_since_accepts_durations_and_dates() -> None:
    """Durations like ``7d`` and ``24h`` and ISO dates parse into UTC datetimes."""
    now = datetime(2026, 12, 20, 15, 0, tzinfo=UTC)
    assert parse_since("7d", now=now) == now - timedelta(days=7)
    assert parse_since("24h", now=now) == now - timedelta(hours=24)
    assert parse_since("2026-12-01", now=now) == datetime(2026, 12, 1, 0, 0, tzinfo=UTC)

    with pytest.raises(ValueError, match="invalid --since"):
        parse_since("last-week", now=now)
    with pytest.raises(ValueError, match="must be positive"):
        parse_since("0d", now=now)


def test_filter_sessions_by_agent_project_and_since(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Filters compose and resolve ``.`` and relative paths against the working dir."""
    project_dir = tmp_path / "workspace/app"
    project_dir.mkdir(parents=True)
    sibling_dir = tmp_path / "workspace/app2"
    sibling_dir.mkdir(parents=True)
    monkeypatch.chdir(project_dir)

    now = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)
    s1 = _session(
        tmp_path,
        archive_id="m/1.jsonl",
        session_id="11111111",
        agent="codex",
        started="2026-12-19T12:00:00Z",
        cwd=str(project_dir),
    )
    s2 = _session(
        tmp_path,
        archive_id="m/2.jsonl",
        session_id="22222222",
        agent="pi",
        started="2026-12-19T12:00:00Z",
        cwd=str(project_dir / "sub"),
    )
    s3 = _session(
        tmp_path,
        archive_id="m/3.jsonl",
        session_id="33333333",
        agent="codex",
        started="2026-12-01T12:00:00Z",
        cwd=str(sibling_dir),
    )
    indexed = [
        IndexedSession(
            s,
            s.session_id or "",
            s.session_id or "",
            datetime.fromisoformat(s.started or ""),
        )
        for s in (s1, s2, s3)
    ]

    # "." resolves to project_dir and matches exact dir and subdirs, not sibling app2.
    matched_dot = filter_sessions(
        indexed,
        agents=(),
        project=".",
        since=None,
        known_agents=("codex", "pi"),
        now=now,
    )
    assert [item.short_id for item in matched_dot] == ["11111111", "22222222"]

    # Plain substring matches both app and app2.
    matched_sub = filter_sessions(
        indexed,
        agents=("codex",),
        project="workspace/app",
        since="7d",
        known_agents=("codex", "pi"),
        now=now,
    )
    assert [item.short_id for item in matched_sub] == ["11111111"]

    with pytest.raises(ValueError, match="Available agents"):
        filter_sessions(
            indexed,
            agents=("unknown",),
            project=None,
            since=None,
            known_agents=("codex", "pi"),
        )


def test_since_matches_last_activity_not_start_time(tmp_path: Path) -> None:
    """A session started long ago but updated recently matches ``--since``."""
    now = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)
    session = _session(
        tmp_path,
        archive_id="m/old-start.jsonl",
        session_id="11112222",
        started="2026-10-01T10:00:00Z",
    )
    indexed = [
        IndexedSession(
            session,
            "11112222",
            "11112222",
            started_at=datetime(2026, 10, 1, 10, 0, tzinfo=UTC),
            updated_at=datetime(2026, 12, 19, 12, 0, tzinfo=UTC),
        )
    ]

    matched = filter_sessions(
        indexed,
        agents=(),
        project=None,
        since="7d",
        known_agents=("codex",),
        now=now,
    )
    assert [item.short_id for item in matched] == ["11112222"]


def test_freshness_warning_only_when_archive_older_than_one_day(
    tmp_path: Path,
) -> None:
    """Freshness warns once past 24 hours and stays quiet when recent."""
    machine_dir = tmp_path / "laptop"
    machine_dir.mkdir()
    now_s = 1_800_000_000.0
    two_days_ago = now_s - 2 * 86400
    os.utime(machine_dir, (two_days_ago, two_days_ago))
    sessions = [_session(tmp_path, archive_id="laptop/a.jsonl", machine="laptop")]

    assert archive_last_updated(tmp_path, sessions) == pytest.approx(two_days_ago)
    warning = format_freshness_warning(
        tmp_path, sessions, explicit_archive=None, now_s=now_s
    )
    assert warning is not None
    assert "2 days ago" in warning
    assert "sessiontrove archive" in warning

    recent = now_s - 3600
    os.utime(machine_dir, (recent, recent))
    assert (
        format_freshness_warning(tmp_path, sessions, explicit_archive=None, now_s=now_s)
        is None
    )
