"""Tests for the OMP harness."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from sessiontrove.archive import archive
from sessiontrove.harness import Host
from sessiontrove.harnesses.omp import HARNESS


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
