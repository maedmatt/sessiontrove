"""Tests for the OMP harness."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from sessiontrove.archive import archive
from sessiontrove.harnesses.omp import HARNESS


def test_sources_honor_the_agent_directory_variable(tmp_path: Path) -> None:
    """``PI_CODING_AGENT_DIR`` moves the sessions and the blobs."""
    agent_dir = tmp_path / "omp-agent"

    sources = HARNESS.sources(
        tmp_path / "home", {"PI_CODING_AGENT_DIR": str(agent_dir)}
    )

    assert [source.path for source in sources] == [
        agent_dir / "sessions",
        agent_dir / "blobs",
    ]


def test_archives_sessions_and_blobs_without_lock_files(
    tmp_path: Path,
    machine: str,
    write: Callable[..., None],
    list_files: Callable[[Path], set[str]],
) -> None:
    """Every session file and blob is copied, lock files and other state are not."""
    home = tmp_path / "home"
    agent_dir = home / ".omp/agent"
    write(agent_dir / "sessions/project/session.jsonl")
    write(agent_dir / "sessions/project/session/worker.jsonl")
    write(agent_dir / "sessions/project/session/worker.md")
    write(agent_dir / "sessions/project/session/1.bash.log")
    write(agent_dir / "sessions/project/session.jsonl.lock", "ephemeral")
    write(agent_dir / "blobs/sha256")
    write(agent_dir / "history.db", "not a conversation")
    destination = tmp_path / "archive"

    num_copied = archive(destination, machine, (HARNESS,), home=home, environ={})

    assert num_copied == {"omp": 5}
    assert list_files(destination / machine / "omp") == {
        "sessions/project/session.jsonl",
        "sessions/project/session/worker.jsonl",
        "sessions/project/session/worker.md",
        "sessions/project/session/1.bash.log",
        "blobs/sha256",
    }
