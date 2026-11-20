"""Tests for the Claude Code harness."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from sessiontrove.archive import archive
from sessiontrove.harness import Host
from sessiontrove.harnesses.claude_code import HARNESS


def test_sources_honor_the_config_directory_variable(tmp_path: Path) -> None:
    """``CLAUDE_CONFIG_DIR`` moves both sources."""
    config_dir = tmp_path / "claude"
    host = Host(home=tmp_path / "home", environ={"CLAUDE_CONFIG_DIR": str(config_dir)})

    assert [source.path for source in HARNESS.sources(host)] == [
        config_dir / "projects",
        config_dir / "history.jsonl",
    ]


def test_archives_transcripts_tool_results_and_history_only(
    tmp_path: Path,
    machine: str,
    write: Callable[..., None],
    list_files: Callable[[Path], set[str]],
) -> None:
    """Transcripts, their tool results, and the history are copied; settings are not."""
    home = tmp_path / "home"
    claude = home / ".claude"
    write(claude / "history.jsonl", '{"display":"old prompt"}\n')
    write(claude / "projects/project/session.jsonl")
    write(claude / "projects/project/session/subagents/agent-one.jsonl")
    write(claude / "projects/project/session/subagents/agent-one.meta.json")
    write(claude / "projects/project/session/tool-results/output.txt")
    write(claude / "projects/project/session/tool-results/pdf-one/page-1.jpg")
    write(claude / "projects/project/sessions-index.json", "not a conversation")
    write(claude / "projects/project/memory/notes.md", "not a conversation")
    write(claude / "settings.json", "not a conversation")
    destination = tmp_path / "archive"

    report = archive(destination, machine, (HARNESS,), host=Host(home=home))

    assert report.num_copied == {"claude-code": 6}
    assert list_files(destination / machine / "claude-code") == {
        "history.jsonl",
        "projects/project/session.jsonl",
        "projects/project/session/subagents/agent-one.jsonl",
        "projects/project/session/subagents/agent-one.meta.json",
        "projects/project/session/tool-results/output.txt",
        "projects/project/session/tool-results/pdf-one/page-1.jpg",
    }
