"""Tests for the command line in :mod:`sessiontrove.cli`."""

from __future__ import annotations

import os
import signal
from collections.abc import Callable
from pathlib import Path

import pytest

from sessiontrove.cli import main
from sessiontrove.file_copy import ArchiveWriter
from sessiontrove.harness import Harness, Source


@pytest.fixture
def session_harness(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write: Callable[..., None],
    make_harness: Callable[..., Harness],
) -> Path:
    """Register one harness named pi with one session and return the session."""
    session = tmp_path / "source/session.jsonl"
    write(session, "conversation")
    source = Source(path=session.parent, target=Path("sessions"))
    monkeypatch.setattr(
        "sessiontrove.cli.load_harnesses", lambda: (make_harness("pi", source),)
    )
    return session


def test_archive_copies_sessions_and_reports_updates(
    tmp_path: Path, session_harness: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The command copies the sessions and prints one line per harness."""
    destination = tmp_path / "archive"

    assert main(["archive", str(destination), "--machine", "macbookpro-m4"]) == 0

    assert capsys.readouterr().out == (
        f"archive: {destination}/macbookpro-m4\npi: 1 files updated\n"
    )
    archived = destination / "macbookpro-m4/pi/sessions/session.jsonl"
    assert archived.read_text() == "conversation"


def test_machine_defaults_to_the_hostname(
    tmp_path: Path, session_harness: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without ``--machine`` the hostname without its domain names the directory."""
    monkeypatch.setattr("socket.gethostname", lambda: "workstation.example.org")
    destination = tmp_path / "archive"

    assert main(["archive", str(destination)]) == 0
    assert (destination / "workstation/pi/sessions/session.jsonl").is_file()


def test_unusable_hostname_asks_for_a_machine_name(
    tmp_path: Path,
    session_harness: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A hostname that is not a safe directory name fails with a hint."""
    monkeypatch.setattr("socket.gethostname", lambda: "my laptop")

    assert main(["archive", str(tmp_path / "archive")]) == 1
    assert "Pass a name with --machine" in capsys.readouterr().err


def test_dry_run_reports_and_writes_nothing(
    tmp_path: Path, session_harness: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--dry-run`` prints the files to update and creates no archive."""
    destination = tmp_path / "archive"

    assert main(["archive", str(destination), "--machine", "m", "--dry-run"]) == 0
    assert "pi: 1 files to update\n" in capsys.readouterr().out
    assert not destination.exists()


def test_unknown_harness_filter_fails(
    tmp_path: Path, session_harness: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--harness`` with an unknown name exits with 1 and names the harnesses."""
    arguments = ["archive", str(tmp_path / "archive"), "--harness", "cursor"]

    assert main(arguments) == 1
    assert capsys.readouterr().err == (
        "error: unknown harness: cursor. Available harnesses: pi.\n"
    )


def test_failed_file_gives_exit_code_1_after_the_other_files(
    tmp_path: Path, session_harness: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A file that cannot be read is printed as an error and the run exits with 1."""
    if os.geteuid() == 0:
        pytest.skip("root can read every file")
    locked = session_harness.with_name("locked.jsonl")
    locked.write_text("conversation", encoding="utf-8")
    os.chmod(locked, 0o000)

    assert main(["archive", str(tmp_path / "archive"), "--machine", "m"]) == 1

    captured = capsys.readouterr()
    assert captured.err == f"error: pi: {locked}: Permission denied\n"
    assert "pi: 1 files updated\n" in captured.out


def test_failures_alone_do_not_claim_that_no_sessions_exist(
    tmp_path: Path, session_harness: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """When the only source cannot be read, the error names that source."""
    if os.geteuid() == 0:
        pytest.skip("root can read every file")
    os.chmod(session_harness.parent.parent, 0o000)

    try:
        code = main(["archive", str(tmp_path / "archive"), "--machine", "m"])
    finally:
        os.chmod(session_harness.parent.parent, 0o700)

    assert code == 1
    assert capsys.readouterr().err == (
        f"error: pi: {session_harness.parent}: Permission denied\n"
    )


def test_fails_when_no_harness_has_sessions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The command exits with 1 and an error when nothing can be archived."""
    monkeypatch.setattr("sessiontrove.cli.load_harnesses", lambda: ())

    assert main(["archive", str(tmp_path / "archive"), "--machine", "m"]) == 1
    assert capsys.readouterr().err == "error: no supported session stores found\n"


def test_version_flag_prints_the_version(capsys: pytest.CaptureFixture[str]) -> None:
    """``--version`` prints the program name and a version number."""
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])

    assert exit_info.value.code == 0
    assert capsys.readouterr().out.startswith("sessiontrove ")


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


def test_termination_signal_becomes_an_exit(
    tmp_path: Path, session_harness: Path
) -> None:
    """SIGTERM raises ``SystemExit``, so temporary files are cleaned up."""
    previous = signal.getsignal(signal.SIGTERM)
    try:
        main(["archive", str(tmp_path / "archive"), "--machine", "m", "--dry-run"])
        handler = signal.getsignal(signal.SIGTERM)
        assert callable(handler)
        with pytest.raises(SystemExit) as exit_info:
            handler(signal.SIGTERM, None)
        assert exit_info.value.code == 128 + signal.SIGTERM
    finally:
        signal.signal(signal.SIGTERM, previous)


def test_prints_previous_versions_kept_only_when_nonzero(
    tmp_path: Path,
    session_harness: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Kept versions are printed with singular and plural nouns, omitted for zero."""
    destination = tmp_path / "archive"
    second = session_harness.with_name("second.jsonl")
    second.write_text("long second conversation", encoding="utf-8")

    assert main(["archive", str(destination), "--machine", "m"]) == 0
    assert capsys.readouterr().out == (
        f"archive: {destination}/m\npi: 2 files updated\n"
    )

    session_harness.write_text("short", encoding="utf-8")
    assert main(["archive", str(destination), "--machine", "m"]) == 0
    assert capsys.readouterr().out == (
        f"archive: {destination}/m\npi: 1 files updated, 1 previous version kept\n"
    )

    session_harness.write_text("s", encoding="utf-8")
    second.write_text("s", encoding="utf-8")
    assert main(["archive", str(destination), "--machine", "m"]) == 0
    assert capsys.readouterr().out == (
        f"archive: {destination}/m\npi: 2 files updated, 2 previous versions kept\n"
    )


def test_locked_machine_dir_exits_with_error_and_changes_nothing(
    tmp_path: Path,
    session_harness: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A concurrent run against a locked machine directory exits 1 without writing."""
    destination = tmp_path / "archive"
    machine_dir = destination / "m"

    with ArchiveWriter(machine_dir):
        code = main(["archive", str(destination), "--machine", "m"])

    assert code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("error: ")
    assert "locked" in captured.err
    assert not (machine_dir / "pi").exists()
