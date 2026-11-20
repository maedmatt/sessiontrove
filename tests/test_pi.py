"""Tests for the Pi harness."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from sessiontrove.archive import archive
from sessiontrove.harness import Host
from sessiontrove.harnesses.pi import HARNESS


@pytest.mark.parametrize(
    ("environ", "expected"),
    [
        ({}, "home/.pi/agent/sessions"),
        ({"PI_CODING_AGENT_DIR": "{tmp}/agent"}, "agent/sessions"),
        ({"PI_CODING_AGENT_SESSION_DIR": "{tmp}/elsewhere"}, "elsewhere"),
    ],
)
def test_sources_honor_the_directory_variables(
    tmp_path: Path, environ: dict[str, str], expected: str
) -> None:
    """The agent directory and the session directory can each be moved."""
    environ = {key: value.format(tmp=tmp_path) for key, value in environ.items()}
    host = Host(home=tmp_path / "home", environ=environ)

    assert [source.path for source in HARNESS.sources(host)] == [tmp_path / expected]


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

    report = archive(destination, machine, (HARNESS,), host=Host(home=home))

    assert report.num_copied == {"pi": 1}
    assert list_files(destination / machine / "pi") == {
        "sessions/project/session.jsonl"
    }
