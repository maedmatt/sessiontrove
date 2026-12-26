"""Tests for the OMP harness."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from sessiontrove.archive import archive
from sessiontrove.harness import Host
from sessiontrove.harnesses.omp import HARNESS
from sessiontrove.records import Session, UserRecord
from sessiontrove.scan import scan_archive

LINES = [
    {
        "type": "title",
        "v": 1,
        "title": "Identify the AI model",
        "source": "auto",
        "pad": " ",
    },
    {
        "type": "session",
        "version": 3,
        "id": "sess-1",
        "timestamp": "2026-08-20T10:00:00.000Z",
        "cwd": "/home/user/project",
        "title": "Identify the AI model",
        "titleSource": "auto",
    },
    {
        "type": "message",
        "id": "a",
        "parentId": None,
        "timestamp": "2026-08-20T10:01:00.000Z",
        "message": {
            "role": "user",
            "content": [{"type": "text", "text": "which model are you?"}],
        },
    },
]


def write_lines(path: Path, lines: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8"
    )


def test_sources_honor_the_agent_directory_variable(tmp_path: Path) -> None:
    """``PI_CODING_AGENT_DIR`` moves the sessions and the blobs."""
    agent_dir = tmp_path / "omp-agent"
    host = Host(home=tmp_path / "home", environ={"PI_CODING_AGENT_DIR": str(agent_dir)})

    assert [source.path for source in HARNESS.sources(host)] == [
        agent_dir / "sessions",
        agent_dir / "blobs",
    ]


def test_sources_honor_the_session_directory_variable(tmp_path: Path) -> None:
    """``PI_CODING_AGENT_SESSION_DIR`` moves the sessions and leaves the blobs."""
    sessions_dir = tmp_path / "elsewhere"
    host = Host(
        home=tmp_path / "home",
        environ={"PI_CODING_AGENT_SESSION_DIR": str(sessions_dir)},
    )

    assert [source.path for source in HARNESS.sources(host)] == [
        sessions_dir,
        tmp_path / "home/.omp/agent/blobs",
    ]


def test_archives_sessions_and_blobs_without_temporary_files(
    tmp_path: Path,
    machine: str,
    write: Callable[..., None],
    list_files: Callable[[Path], set[str]],
) -> None:
    """Every session file and blob is copied; lock, tmp, and other state are not."""
    home = tmp_path / "home"
    agent_dir = home / ".omp/agent"
    write(agent_dir / "sessions/project/session.jsonl")
    write(agent_dir / "sessions/project/session/worker.jsonl")
    write(agent_dir / "sessions/project/session/worker.md")
    write(agent_dir / "sessions/project/session/1.bash.log")
    write(agent_dir / "sessions/project/session.jsonl.lock", "ephemeral")
    write(agent_dir / "sessions/project/session.jsonl.123.tmp", "ephemeral")
    write(agent_dir / "blobs/sha256")
    write(agent_dir / "history.db", "not a conversation")
    destination = tmp_path / "archive"

    report = archive(destination, machine, (HARNESS,), host=Host(home=home))

    assert report.num_copied == {"omp": 5}
    assert list_files(destination / machine / "omp") == {
        "sessions/project/session.jsonl",
        "sessions/project/session/worker.jsonl",
        "sessions/project/session/worker.md",
        "sessions/project/session/1.bash.log",
        "blobs/sha256",
    }


def test_find_reads_the_omp_store_with_titles(tmp_path: Path) -> None:
    """Sessions come from the OMP store, and a leading title record sets the title."""
    root = tmp_path / "archive"
    write_lines(root / "mac/omp/sessions/project/a.jsonl", LINES)
    attachment = root / "mac/omp/sessions/project/a-dir/notes.md"
    attachment.parent.mkdir(parents=True)
    attachment.write_text("sidecar attachment", encoding="utf-8")

    found = scan_archive(root, (HARNESS,))

    assert [session.id for session in found] == ["mac/omp/sessions/project/a.jsonl"]
    session = found[0]
    assert session.agent == "omp"
    assert session.machine == "mac"
    assert session.title == "Identify the AI model"
    assert session.preview == "which model are you?"


def test_find_hides_spawned_subagent_sessions(tmp_path: Path) -> None:
    """The task session of a spawned subagent is not listed."""
    root = tmp_path / "archive"
    write_lines(root / "mac/omp/sessions/chat.jsonl", LINES)
    subagent = [
        LINES[1],
        {
            "type": "session_init",
            "id": "i",
            "parentId": None,
            "timestamp": "t",
            "task": "Complete the assignment below, thoroughly:",
            "tools": ["read", "bash"],
        },
        LINES[2],
    ]
    write_lines(root / "mac/omp/sessions/task.jsonl", subagent)

    found = scan_archive(root, (HARNESS,))

    assert [session.id for session in found] == ["mac/omp/sessions/chat.jsonl"]


def test_parse_keeps_the_title_and_agent(tmp_path: Path) -> None:
    """The parsed session carries the title and the harness name ``omp``."""
    session = tmp_path / "session.jsonl"
    write_lines(session, LINES)

    parsed = HARNESS.parse(Session(path=session))

    assert parsed.agent == "omp"
    assert parsed.title == "Identify the AI model"
    assert parsed.session_id == "sess-1"
    assert [type(record) for record in parsed.records] == [UserRecord]
