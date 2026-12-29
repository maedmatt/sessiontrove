"""Tests for :mod:`sessiontrove.cmd_archive` and :mod:`sessiontrove.cmd_view`."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path

import pytest

from sessiontrove.archive_query import archive_last_updated
from sessiontrove.cmd_archive import run_archive
from sessiontrove.cmd_view import run_view
from sessiontrove.harness import Harness, Source
from sessiontrove.private_files import mark_backup, read_last_backup


def test_run_archive_json_prints_report_and_next(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write: Callable[..., None],
    make_harness: Callable[..., Harness],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``archive --json`` returns structured counts and a ``next`` list command."""
    session = tmp_path / "source/session.jsonl"
    write(session, "conversation")
    source = Source(path=session.parent, target=Path("sessions"))
    monkeypatch.setattr(
        "sessiontrove.cmd_archive.load_harnesses",
        lambda: (make_harness("pi", source),),
    )
    destination = tmp_path / "archive"

    code = run_archive(
        explicit_archive=destination,
        machine="m",
        agent_names=(),
        dry_run=False,
        as_json=True,
    )

    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["agents"] == {"pi": {"updated": 1, "previous_kept": 0}}
    assert payload["next"] == f"sessiontrove list --archive {destination}"


def test_run_view_warns_when_stale_and_calls_serve(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``view`` checks freshness on stderr and delegates to :func:`serve`."""
    archive = tmp_path / "arc"
    machine_dir = archive / "laptop"
    machine_dir.mkdir(parents=True)
    old_ts = 1_700_000_000.0
    os.utime(machine_dir, (old_ts, old_ts))

    calls: list[tuple[Path, int, bool]] = []

    def fake_serve(root: Path, port: int, *, open_browser: bool) -> int:
        calls.append((root, port, open_browser))
        return 0

    monkeypatch.setattr("sessiontrove.cmd_view.serve", fake_serve)

    code = run_view(explicit_archive=archive, port=8123, no_browser=True)

    assert code == 0
    assert calls == [(archive, 8123, False)]
    assert "sessiontrove archive" in capsys.readouterr().err


def test_archive_json_sends_failures_to_stderr_and_broken_pipe_exits_nonzero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write: Callable[..., None],
    make_harness: Callable[..., Harness],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``archive --json`` prints failures to stderr; broken pipe still returns 1."""
    if os.geteuid() == 0:
        pytest.skip("root can read every file")
    session = tmp_path / "source/ok.jsonl"
    locked = tmp_path / "source/locked.jsonl"
    write(session, "conversation")
    write(locked, "locked")
    os.chmod(locked, 0o000)
    source = Source(path=session.parent, target=Path("sessions"))
    monkeypatch.setattr(
        "sessiontrove.cmd_archive.load_harnesses",
        lambda: (make_harness("pi", source),),
    )
    destination = tmp_path / "archive"

    try:
        code = run_archive(
            explicit_archive=destination,
            machine="m",
            agent_names=(),
            dry_run=False,
            as_json=True,
        )
        captured = capsys.readouterr()
        assert code == 1
        assert "Permission denied" in captured.err
        assert len(json.loads(captured.out)["failures"]) == 1

        # Simulate closing the pipe before printing the report on a healthy archive.
        os.chmod(locked, 0o600)

        def fail_write(_text: str) -> int:
            raise BrokenPipeError("pipe closed")

        monkeypatch.setattr("sys.stdout.write", fail_write)
        monkeypatch.setattr(
            "sessiontrove.cmd_archive.silence_broken_pipe", lambda: None
        )
        pipe_code = run_archive(
            explicit_archive=destination,
            machine="m",
            agent_names=(),
            dry_run=False,
            as_json=True,
        )
        assert pipe_code == 1
        assert "broken pipe" in capsys.readouterr().err
    finally:
        os.chmod(locked, 0o600)


def test_a_named_pipe_in_place_of_the_marker_is_refused(tmp_path: Path) -> None:
    """The backup must not wait for a program that reads the pipe."""
    os.mkfifo(tmp_path / ".last-backup")
    with pytest.raises(OSError, match=r"last-backup"):
        mark_backup(tmp_path)


@pytest.mark.parametrize("make_link", [os.symlink, os.link])
def test_a_link_in_place_of_the_marker_is_refused(
    tmp_path: Path, make_link: Callable[[Path, Path], None]
) -> None:
    """The date of another file is neither read nor changed."""
    other = tmp_path / "other"
    other.touch()
    os.utime(other, (1_797_000_000, 1_797_000_000))
    make_link(other, tmp_path / ".last-backup")
    with pytest.raises(OSError, match=r"last-backup"):
        mark_backup(tmp_path)
    assert read_last_backup(tmp_path) is None
    assert other.stat().st_mtime == 1_797_000_000


def test_only_a_complete_backup_counts_as_the_last_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run that failed, or left out agents, must not make the archive look fresh."""
    if os.geteuid() == 0:
        pytest.skip("root can read every file")
    source = tmp_path / "codex/sessions"
    source.mkdir(parents=True)
    (source / "rollout-a.jsonl").write_text("{}\n")
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    machine_dir = tmp_path / "arc/m"

    def run(agent_names: tuple[str, ...] = (), *, dry_run: bool = False) -> int:
        return run_archive(
            explicit_archive=tmp_path / "arc",
            machine="m",
            agent_names=agent_names,
            dry_run=dry_run,
            as_json=False,
        )

    assert run(("codex",)) == 0
    assert read_last_backup(machine_dir) is None
    unreadable = source / "rollout-b.jsonl"
    unreadable.write_text("{}\n")
    unreadable.chmod(0)
    assert run() == 1
    assert read_last_backup(machine_dir) is None
    unreadable.chmod(0o600)
    assert run() == 0
    assert read_last_backup(machine_dir) is not None

    marker = machine_dir / ".last-backup"
    os.utime(marker, (1_797_000_000, 1_797_000_000))
    unreadable.write_text("{}\n{}\n")
    unreadable.chmod(0)
    assert run() == 1
    assert run(dry_run=True) in (0, 1)
    assert archive_last_updated(machine_dir.parent, []) == 1_797_000_000
    unreadable.unlink()
    assert run() == 0
    assert read_last_backup(machine_dir) != 1_797_000_000
