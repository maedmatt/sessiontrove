"""Tests for the Pi harness."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from sessiontrove.archive import archive
from sessiontrove.harnesses.pi import HARNESS


def test_archives_sessions_only(
    tmp_path: Path,
    machine: str,
    write: Callable[..., None],
    list_files: Callable[[Path], set[str]],
) -> None:
    """Session transcripts are copied, settings are not."""
    home = tmp_path / "home"
    write(home / ".pi/agent/sessions/project/session.jsonl")
    write(home / ".pi/agent/settings.json", "not a conversation")
    destination = tmp_path / "archive"

    num_copied = archive(destination, machine, (HARNESS,), home=home, environ={})

    assert num_copied == {"pi": 1}
    assert list_files(destination / machine / "pi") == {
        "sessions/project/session.jsonl"
    }
