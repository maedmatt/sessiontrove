"""Tests for the Grok harness."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

from sessiontrove.archive import archive
from sessiontrove.harness import Host
from sessiontrove.harnesses.grok import HARNESS


def _write_database(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("create table ItemTable (key text primary key, value text)")
        connection.execute("insert into ItemTable values ('k', 'v')")
        connection.commit()


def test_sources_honor_grok_home(tmp_path: Path) -> None:
    """``GROK_HOME`` moves every Grok source."""
    grok_home = tmp_path / "grok-home"
    host = Host(home=tmp_path / "home", environ={"GROK_HOME": str(grok_home)})

    assert [source.path for source in HARNESS.sources(host)] == [
        grok_home / "sessions",
        grok_home / "agent-host/sessions",
        grok_home / "agent-host/sessions",
        grok_home / "agent-host/projects",
        grok_home / "projects",
    ]


def test_archives_sessions_databases_transcripts_and_tool_outputs_only(
    tmp_path: Path,
    machine: str,
    write: Callable[..., None],
    list_files: Callable[[Path], set[str]],
) -> None:
    """Selected session stores are copied; locks, search index, and auth are skipped."""
    home = tmp_path / "home"
    grok_dir = home / ".grok"
    write(grok_dir / "sessions/proj/s1/events.jsonl")
    write(grok_dir / "sessions/proj/s1/summary.json")
    write(grok_dir / "sessions/proj/s1/summary.json.lock", "lock")
    write(grok_dir / "sessions/proj/prompt_history.jsonl")
    _write_database(grok_dir / "sessions/session_search.sqlite")
    write(grok_dir / "sessions/session_search.sqlite-wal", "index wal")
    _write_database(grok_dir / "agent-host/sessions/s1/session.sqlite")
    write(grok_dir / "agent-host/sessions/s1/meta.json")
    write(grok_dir / "agent-host/sessions/s1/usage.json.lock", "lock")
    write(grok_dir / "agent-host/sessions/s1/grok-session-model", "state")
    write(grok_dir / "agent-host/daemon-1.remote-settings.json", "daemon")
    write(grok_dir / "agent-host/projects/.agent-data-cleanup-2026-12-25", "marker")
    write(
        grok_dir / "agent-host/projects/proj/agent-transcripts/s1/s1.jsonl",
        "transcript",
    )
    write(grok_dir / "agent-host/projects/proj/other/skip.txt", "skip")
    write(grok_dir / "projects/proj/agent-tools/tool-1.txt", "tool output")
    write(grok_dir / "projects/proj/terminals/1.txt", "terminal")
    write(grok_dir / "auth.json", "secret")
    write(grok_dir / "worktrees.db", "not a session")
    destination = tmp_path / "archive"

    report = archive(destination, machine, (HARNESS,), host=Host(home=home))

    assert report.failures == []
    assert report.num_copied == {"grok": 7}
    assert list_files(destination / machine / "grok") == {
        "agent-host/projects/proj/agent-transcripts/s1/s1.jsonl",
        "agent-host/sessions/s1/meta.json",
        "agent-host/sessions/s1/session.sqlite",
        "projects/proj/agent-tools/tool-1.txt",
        "sessions/proj/prompt_history.jsonl",
        "sessions/proj/s1/events.jsonl",
        "sessions/proj/s1/summary.json",
    }
    archived_db = destination / machine / "grok/agent-host/sessions/s1/session.sqlite"
    with closing(sqlite3.connect(archived_db)) as connection:
        assert connection.execute("select key, value from ItemTable").fetchall() == [
            ("k", "v")
        ]
