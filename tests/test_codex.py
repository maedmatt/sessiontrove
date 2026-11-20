"""Tests for the Codex harness."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from sessiontrove.archive import archive
from sessiontrove.harness import Host
from sessiontrove.harnesses.codex import HARNESS


def test_sources_honor_the_codex_home_variable(tmp_path: Path) -> None:
    """``CODEX_HOME`` moves every source."""
    codex_home = tmp_path / "codex-home"
    host = Host(home=tmp_path / "home", environ={"CODEX_HOME": str(codex_home)})

    assert [source.path for source in HARNESS.sources(host)] == [
        codex_home / "sessions",
        codex_home / "archived_sessions",
        codex_home / "history.jsonl",
        codex_home / "session_index.jsonl",
    ]


def test_archives_rollouts_history_and_thread_names_only(
    tmp_path: Path,
    machine: str,
    write: Callable[..., None],
    list_files: Callable[[Path], set[str]],
) -> None:
    """Plain and compressed rollouts and both index files are copied; secrets are not."""
    home = tmp_path / "home"
    write(home / ".codex/sessions/2026/08/24/rollout.jsonl")
    write(home / ".codex/sessions/2026/06/22/rollout.jsonl.zst")
    write(home / ".codex/archived_sessions/archived.jsonl")
    write(home / ".codex/archived_sessions/archived.jsonl.zst")
    write(home / ".codex/history.jsonl", '{"text":"old prompt"}\n')
    write(home / ".codex/session_index.jsonl", '{"thread_name":"title"}\n')
    write(home / ".codex/auth.json", "secret")
    destination = tmp_path / "archive"

    report = archive(destination, machine, (HARNESS,), host=Host(home=home))

    assert report.num_copied == {"codex": 6}
    assert list_files(destination / machine / "codex") == {
        "archived_sessions/archived.jsonl",
        "archived_sessions/archived.jsonl.zst",
        "history.jsonl",
        "session_index.jsonl",
        "sessions/2026/06/22/rollout.jsonl.zst",
        "sessions/2026/08/24/rollout.jsonl",
    }
