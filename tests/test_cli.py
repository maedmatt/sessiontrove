"""Tests for the command line in :mod:`sessiontrove.cli`."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from sessiontrove.cli import main
from sessiontrove.harness import Harness, Source


def test_command_archives_sessions_and_reports_updates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    write: Callable[..., None],
    make_harness: Callable[..., Harness],
) -> None:
    """The command copies the sessions and prints one line per harness."""
    session = tmp_path / "source/session.jsonl"
    write(session, "conversation")
    source = Source(path=session.parent, target=Path("sessions"), patterns=("*.jsonl",))
    monkeypatch.setattr(
        "sessiontrove.cli.load_harnesses", lambda: (make_harness("pi", source),)
    )
    destination = tmp_path / "archive"

    assert main([str(destination), "--machine", "macbookpro-m4"]) == 0
    assert capsys.readouterr().out == "pi: 1 files updated\n"
    archived = destination / "macbookpro-m4/pi/sessions/session.jsonl"
    assert archived.read_text() == "conversation"


def test_command_fails_when_no_harness_has_sessions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The command exits with 1 and an error when nothing can be archived."""
    monkeypatch.setattr("sessiontrove.cli.load_harnesses", lambda: ())

    assert main([str(tmp_path / "archive"), "--machine", "macbookpro-m4"]) == 1
    assert capsys.readouterr().err == "error: no supported session stores found\n"
