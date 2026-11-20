"""Tests for the Claude Code harness."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from sessiontrove.archive import archive
from sessiontrove.harness import Source
from sessiontrove.harnesses.claude_code import HARNESS


def test_sources_honor_the_config_directory_variable(tmp_path: Path) -> None:
    """``CLAUDE_CONFIG_DIR`` moves both sources."""
    config_dir = tmp_path / "claude"

    sources = HARNESS.sources(tmp_path / "home", {"CLAUDE_CONFIG_DIR": str(config_dir)})

    assert sources == (
        Source(
            path=config_dir / "projects",
            target=Path("projects"),
            patterns=("*.jsonl", "agent-*.meta.json"),
        ),
        Source(
            path=config_dir / "history.jsonl",
            target=Path("history.jsonl"),
            patterns=("*.jsonl",),
        ),
    )


def test_archives_transcripts_and_history_only(
    tmp_path: Path,
    machine: str,
    write: Callable[..., None],
    list_files: Callable[[Path], set[str]],
) -> None:
    """Transcripts, subagent files, and the history are copied, settings are not."""
    home = tmp_path / "home"
    claude = home / ".claude"
    write(claude / "history.jsonl", '{"display":"old prompt"}\n')
    write(claude / "projects/project/session.jsonl")
    write(claude / "projects/project/session/subagents/agent-one.jsonl")
    write(claude / "projects/project/session/subagents/agent-one.meta.json")
    write(claude / "projects/project/sessions-index.json", "not a conversation")
    write(claude / "settings.json", "not a conversation")
    destination = tmp_path / "archive"

    num_copied = archive(destination, machine, (HARNESS,), home=home, environ={})

    assert num_copied == {"claude-code": 4}
    assert list_files(destination / machine / "claude-code") == {
        "history.jsonl",
        "projects/project/session.jsonl",
        "projects/project/session/subagents/agent-one.jsonl",
        "projects/project/session/subagents/agent-one.meta.json",
    }
