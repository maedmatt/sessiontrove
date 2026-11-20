"""Tests for the Codex harness."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from sessiontrove.archive import archive
from sessiontrove.harnesses.codex import HARNESS


def test_archives_rollouts_and_history_only(
    tmp_path: Path,
    machine: str,
    write: Callable[..., None],
    list_files: Callable[[Path], set[str]],
) -> None:
    """Rollouts, the history, and the thread-name index are copied, secrets are not."""
    home = tmp_path / "home"
    write(home / ".codex/sessions/2026/08/24/rollout.jsonl")
    write(home / ".codex/sessions/2026/06/22/rollout.jsonl.zst")
    write(home / ".codex/archived_sessions/archived.jsonl")
    write(home / ".codex/history.jsonl", '{"text":"old prompt"}\n')
    write(home / ".codex/session_index.jsonl", '{"id":"a","thread_name":"b"}\n')
    write(home / ".codex/auth.json", "secret")
    destination = tmp_path / "archive"

    num_copied = archive(destination, machine, (HARNESS,), home=home, environ={})

    assert num_copied == {"codex": 5}
    assert list_files(destination / machine / "codex") == {
        "archived_sessions/archived.jsonl",
        "history.jsonl",
        "session_index.jsonl",
        "sessions/2026/06/22/rollout.jsonl.zst",
        "sessions/2026/08/24/rollout.jsonl",
    }
