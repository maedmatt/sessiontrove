"""Tests for the command line in :mod:`sessiontrove.cli`."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from sessiontrove.cli import main
from sessiontrove.harness import Harness, Source


def test_archive_command_archives_sessions_and_reports_updates(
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

    assert main(["archive", str(destination), "--machine", "macbookpro-m4"]) == 0
    assert capsys.readouterr().out == "pi: 1 files updated\n"
    archived = destination / "macbookpro-m4/pi/sessions/session.jsonl"
    assert archived.read_text() == "conversation"


def test_archive_command_fails_when_no_harness_has_sessions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The command exits with 1 and an error when nothing can be archived."""
    monkeypatch.setattr("sessiontrove.cli.load_harnesses", lambda: ())

    exit_code = main(["archive", str(tmp_path / "archive"), "--machine", "mac"])

    assert exit_code == 1
    assert capsys.readouterr().err == "error: no supported session stores found\n"


def test_view_command_serves_the_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The view command passes the directory, port, and browser flag to the server."""
    calls: dict[str, tuple[Path, int, bool]] = {}

    def fake_serve(root: Path, port: int, *, open_browser: bool) -> int:
        calls["args"] = (root, port, open_browser)
        return 0

    monkeypatch.setattr("sessiontrove.cli.serve", fake_serve)

    assert main(["view", str(tmp_path), "--port", "8123", "--no-browser"]) == 0
    assert calls["args"] == (tmp_path, 8123, False)


def test_view_command_requires_an_existing_directory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A missing archive directory exits with 1 and an error."""
    assert main(["view", str(tmp_path / "missing")]) == 1
    assert "not a directory" in capsys.readouterr().err
