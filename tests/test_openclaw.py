"""Tests for the OpenClaw harness."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

import pytest

from sessiontrove.archive import archive
from sessiontrove.harness import Host, Source
from sessiontrove.harnesses.openclaw import HARNESS


def test_archives_the_sessions_directory_of_every_agent(
    tmp_path: Path,
    machine: str,
    write: Callable[..., None],
    list_files: Callable[[Path], set[str]],
) -> None:
    """Each agent with a sessions directory is a source, without temporary files."""
    state = tmp_path / "openclaw-state"
    main_sessions = state / "agents/main/sessions"
    worker_sessions = state / "agents/worker/sessions"
    write(main_sessions / "sessions.json")
    write(main_sessions / "session.jsonl")
    write(main_sessions / "session.jsonl.reset.2026-08-24T18-00-00.000Z")
    write(main_sessions / "session.jsonl.deleted.2026-08-24T18-00-00.000Z")
    write(main_sessions / "session.trajectory.jsonl")
    write(main_sessions / "session.trajectory-path.json")
    write(main_sessions / ".usage-cost-cache.json")
    write(main_sessions / "sessions.json.bak.repair")
    write(main_sessions / "session.jsonl.migrated")
    write(main_sessions / "session.jsonl.lock", "ephemeral")
    write(main_sessions / ".usage-cost-cache.json.123.tmp", "ephemeral")
    write(state / "agents/main/agent/auth-profiles.json", "secret")
    write(state / "agents/main/agent/codex-home/sessions/rollout.jsonl", "duplicate")
    write(worker_sessions / "worker.jsonl")
    write(state / "agents/no-sessions/agent/runtime.json", "unrelated")
    host = Host(home=tmp_path / "home", environ={"OPENCLAW_STATE_DIR": str(state)})

    assert HARNESS.sources(host) == (
        Source(
            path=main_sessions,
            target=Path("agents/main/sessions"),
            exclude_patterns=("*.lock", "*.tmp"),
        ),
        Source(
            path=worker_sessions,
            target=Path("agents/worker/sessions"),
            exclude_patterns=("*.lock", "*.tmp"),
        ),
    )

    destination = tmp_path / "archive"
    report = archive(destination, machine, (HARNESS,), host=host)

    assert report.num_copied == {"openclaw": 10}
    assert list_files(destination / machine / "openclaw") == {
        "agents/main/sessions/.usage-cost-cache.json",
        "agents/main/sessions/session.jsonl",
        "agents/main/sessions/session.jsonl.deleted.2026-08-24T18-00-00.000Z",
        "agents/main/sessions/session.jsonl.migrated",
        "agents/main/sessions/session.jsonl.reset.2026-08-24T18-00-00.000Z",
        "agents/main/sessions/session.trajectory-path.json",
        "agents/main/sessions/session.trajectory.jsonl",
        "agents/main/sessions/sessions.json",
        "agents/main/sessions/sessions.json.bak.repair",
        "agents/worker/sessions/worker.jsonl",
    }


def test_defaults_to_the_state_directory_under_home(tmp_path: Path) -> None:
    """Without ``OPENCLAW_STATE_DIR`` the agents are read from ``~/.openclaw``."""
    sessions = tmp_path / ".openclaw/agents/main/sessions"
    sessions.mkdir(parents=True)

    host = Host(home=tmp_path)

    assert [source.path for source in HARNESS.sources(host)] == [sessions]


def test_no_sources_without_an_agents_directory(tmp_path: Path) -> None:
    """A machine without OpenClaw has no sources."""
    assert HARNESS.sources(Host(home=tmp_path)) == ()


def test_unreadable_agent_is_reported_and_the_other_agents_are_archived(
    tmp_path: Path, machine: str, write: Callable[..., None]
) -> None:
    """One agent directory without permission does not hide the healthy agents."""
    if os.geteuid() == 0:
        pytest.skip("root can read every file")
    agents = tmp_path / ".openclaw/agents"
    write(agents / "bad/sessions/session.jsonl")
    write(agents / "good/sessions/session.jsonl")
    os.chmod(agents / "bad", 0o000)

    try:
        report = archive(
            tmp_path / "archive", machine, (HARNESS,), host=Host(home=tmp_path)
        )
    finally:
        os.chmod(agents / "bad", 0o700)

    assert report.num_copied == {"openclaw": 1}
    assert [failure.path for failure in report.failures] == [agents / "bad/sessions"]


def test_linked_agents_directory_is_followed_and_linked_agents_are_skipped(
    tmp_path: Path, write: Callable[..., None]
) -> None:
    """The agents directory may be a link, and a linked agent is not a source."""
    write(tmp_path / "moved/main/sessions/session.jsonl")
    (tmp_path / ".openclaw").mkdir()
    (tmp_path / ".openclaw/agents").symlink_to(tmp_path / "moved")
    (tmp_path / "moved/alias").symlink_to(tmp_path / "moved/main")

    sources = HARNESS.sources(Host(home=tmp_path))

    assert [source.target for source in sources] == [Path("agents/main/sessions")]
