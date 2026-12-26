"""Tests for :mod:`sessiontrove.session_filters`."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest

from sessiontrove.archive_query import UsageError
from sessiontrove.filter_hints import describe_outside_filters
from sessiontrove.records import Session
from sessiontrove.session_filters import (
    SessionFilter,
    filter_sessions,
    filter_sessions_with_note,
    parse_since,
)
from sessiontrove.session_index import IndexedSession


def _session(
    tmp_path: Path,
    *,
    archive_id: str,
    session_id: str | None = None,
    agent: str = "codex",
    started: str | None = "2026-12-18T12:00:00Z",
    cwd: str | None = "/work/proj",
) -> Session:
    return Session(
        path=tmp_path / archive_id,
        id=archive_id,
        agent=agent,
        machine="laptop",
        name=Path(archive_id).stem,
        session_id=session_id,
        started=started,
        cwd=cwd,
    )


def test_parse_since_accepts_durations_and_dates() -> None:
    """Durations, local-midnight dates, and overflowing durations are handled."""
    now = datetime(2026, 12, 20, 15, 0, tzinfo=UTC)
    cet = timezone(timedelta(hours=1), "CET")
    assert parse_since("7d", now=now) == now - timedelta(days=7)
    assert parse_since("24h", now=now) == now - timedelta(hours=24)
    assert parse_since("2026-12-01", now=now, tz=cet) == datetime(
        2026, 11, 30, 23, 0, tzinfo=UTC
    )
    assert parse_since("2026-12-01T00:00:00Z", now=now, tz=cet) == datetime(
        2026, 12, 1, 0, 0, tzinfo=UTC
    )

    with pytest.raises(UsageError, match="invalid --since"):
        parse_since("last-week", now=now)
    with pytest.raises(UsageError, match="must be positive"):
        parse_since("0d", now=now)
    with pytest.raises(UsageError, match="out of range"):
        parse_since("99999999d", now=now)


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

    matched_dot = filter_sessions(
        indexed,
        agents=(),
        project=".",
        since=None,
        known_agents=("codex", "pi"),
        now=now,
    )
    assert [item.short_id for item in matched_dot] == ["11111111", "22222222"]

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


def test_describe_outside_filters_reports_older_agent_sessions_and_other_agents(
    tmp_path: Path,
) -> None:
    """Zero-match diagnostics name sessions just outside ``--since`` or ``--agent``."""
    now = datetime(2026, 12, 26, 12, 0, tzinfo=UTC)
    old_oc = _session(
        tmp_path,
        archive_id="m/oc.jsonl",
        session_id="oc-11111111",
        agent="opencode",
        started="2026-05-26T09:52:00Z",
        cwd="/work/holo",
    )
    new_pi = _session(
        tmp_path,
        archive_id="m/pi.jsonl",
        session_id="pi-22222222",
        agent="pi",
        started="2026-12-25T10:00:00Z",
        cwd="/work/app",
    )
    indexed = [
        IndexedSession(
            new_pi, "22222222", "pi-22222222", datetime(2026, 12, 25, 10, 0, tzinfo=UTC)
        ),
        IndexedSession(
            old_oc, "11111111", "oc-11111111", datetime(2026, 5, 26, 9, 52, tzinfo=UTC)
        ),
    ]

    hint_since = describe_outside_filters(
        indexed,
        SessionFilter(agents=("opencode",), since="14d"),
        known_agents=("opencode", "pi", "codex"),
        now=now,
    )
    assert hint_since is not None
    assert hint_since.message == "1 opencode session exists, last used 2026-05-26."
    assert hint_since.relaxed_args == ("--agent", "opencode")

    hint_agent = describe_outside_filters(
        indexed,
        SessionFilter(agents=("codex",)),
        known_agents=("opencode", "pi", "codex"),
        now=now,
    )
    assert hint_agent is not None
    assert "for other agents" in hint_agent.message
    assert "pi" in hint_agent.message
    assert "2026-12-25" in hint_agent.message


def test_project_prefers_exact_folder_names_others_and_supports_wildcards(
    tmp_path: Path,
) -> None:
    """``--project NAME`` picks the exact folder when present and notes siblings."""
    entries = [
        ("11111111", "/work/locosonic"),
        ("22222222", "/work/locosonic/scripts"),
        ("33333333", "/work/locosonic-video"),
        ("44444444", "/work/locosonic-website"),
        ("55555555", "/work/thesis/LocoSonic_ICRA_2026"),
        ("66666666", "/work/matt-portfolio"),
    ]
    indexed = [
        IndexedSession(
            _session(
                tmp_path,
                archive_id=f"m/{sid}.jsonl",
                session_id=sid,
                cwd=cwd,
            ),
            sid,
            sid,
            datetime(2026, 12, 20, 12, 0, tzinfo=UTC),
        )
        for sid, cwd in entries
    ]

    # Exact folder "locosonic" matches locosonic and its subdir, noting 3 others.
    exact, note = filter_sessions_with_note(
        indexed,
        agents=(),
        project="locosonic",
        since=None,
        known_agents=("codex",),
    )
    assert [item.short_id for item in exact] == ["11111111", "22222222"]
    assert note is not None
    assert "Matched folder 'locosonic' only" in note.message
    assert "3 other folders contain 'locosonic'" in note.message
    assert "locosonic-video" in note.message
    assert "--project '*locosonic*'" in note.message

    # Wildcard "*locosonic*" includes all folders containing "locosonic".
    broad, broad_note = filter_sessions_with_note(
        indexed,
        agents=(),
        project="*locosonic*",
        since=None,
        known_agents=("codex",),
    )
    assert [item.short_id for item in broad] == [
        "11111111",
        "22222222",
        "33333333",
        "44444444",
        "55555555",
    ]
    assert broad_note is None

    # No exact folder named "portfolio" -> falls back to substring without a note.
    fallback, fallback_note = filter_sessions_with_note(
        indexed,
        agents=(),
        project="portfolio",
        since=None,
        known_agents=("codex",),
    )
    assert [item.short_id for item in fallback] == ["66666666"]
    assert fallback_note is None
