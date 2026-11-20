"""Tests for the OpenClaw harness."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from sessiontrove.archive import archive
from sessiontrove.harness import Source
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
    home = tmp_path / "home"
    environ = {"OPENCLAW_STATE_DIR": str(state)}

    assert HARNESS.sources(home, environ) == (
        Source(
            path=main_sessions,
            target=Path("agents/main/sessions"),
            patterns=("*",),
            exclude_patterns=("*.lock", "*.tmp"),
        ),
        Source(
            path=worker_sessions,
            target=Path("agents/worker/sessions"),
            patterns=("*",),
            exclude_patterns=("*.lock", "*.tmp"),
        ),
    )

    destination = tmp_path / "archive"
    num_copied = archive(destination, machine, (HARNESS,), home=home, environ=environ)

    assert num_copied == {"openclaw": 10}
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

    assert [source.path for source in HARNESS.sources(tmp_path, {})] == [sessions]


def test_no_sources_without_an_agents_directory(tmp_path: Path) -> None:
    """A machine without OpenClaw has no sources."""
    assert HARNESS.sources(tmp_path, {}) == ()
