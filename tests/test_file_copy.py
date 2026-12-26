"""Tests for :mod:`sessiontrove.file_copy`."""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

import pytest

from sessiontrove.file_copy import ArchiveWriter


def _mode(path: Path) -> int:
    return os.stat(path).st_mode & 0o777


def _write_rollback_database(path: Path) -> None:
    with closing(sqlite3.connect(path)) as writer:
        writer.execute("create table steps (text)")
        writer.execute("insert into steps values ('first')")
        writer.commit()


def test_archive_is_private_and_leaves_no_temporary_files(
    tmp_path: Path,
    machine: str,
    write: Callable[..., None],
    list_files: Callable[[Path], set[str]],
) -> None:
    """Directories get mode 0700, files get mode 0600, and only copies remain."""
    source = tmp_path / "sessions/project/nested/session.jsonl"
    write(source)
    os.chmod(source, 0o644)
    destination = tmp_path / "archive"
    writer = ArchiveWriter.create(destination / machine)

    assert writer.copy(source, "agent", Path("sessions/project/nested/session.jsonl"))

    nested = destination / machine / "agent/sessions/project/nested"
    for directory in (destination, destination / machine, nested.parent, nested):
        assert _mode(directory) == 0o700
    assert _mode(nested / "session.jsonl") == 0o600
    assert list_files(destination) == {
        f"{machine}/agent/sessions/project/nested/session.jsonl"
    }


def test_coarse_archive_timestamps_do_not_cause_a_recopy(
    tmp_path: Path,
    machine: str,
    monkeypatch: pytest.MonkeyPatch,
    write: Callable[..., None],
) -> None:
    """An archive filesystem that stores whole seconds still skips unchanged files."""
    monkeypatch.setattr(
        "sessiontrove.file_copy.measure_mtime_step",
        lambda directory, **kwargs: 1_000_000_000,
    )
    session = tmp_path / "sessions/session.jsonl"
    write(session)
    os.utime(session, ns=(1_700_000_000_123_456_789, 1_700_000_000_123_456_789))
    machine_dir = tmp_path / "archive" / machine
    writer = ArchiveWriter.create(machine_dir)
    assert writer.copy(session, "agent", Path("sessions/session.jsonl"))
    copied = machine_dir / "agent/sessions/session.jsonl"
    os.utime(copied, ns=(1_700_000_000_000_000_000, 1_700_000_000_000_000_000))

    assert not ArchiveWriter.create(machine_dir).copy(
        session, "agent", Path("sessions/session.jsonl")
    )

    os.utime(session, ns=(1_700_000_001_500_000_000, 1_700_000_001_500_000_000))
    assert ArchiveWriter.create(machine_dir).copy(
        session, "agent", Path("sessions/session.jsonl")
    )


def test_same_size_rewrite_within_two_seconds_is_copied(
    tmp_path: Path, machine: str, write: Callable[..., None]
) -> None:
    """A whole-second source time does not hide a later change of equal size."""
    session = tmp_path / "sessions/session.jsonl"
    write(session, "AAAA")
    os.utime(session, ns=(1_700_000_000_000_000_000, 1_700_000_000_000_000_000))
    machine_dir = tmp_path / "archive" / machine
    assert ArchiveWriter.create(machine_dir).copy(
        session, "agent", Path("sessions/session.jsonl")
    )

    session.write_text("BBBB", encoding="utf-8")
    os.utime(session, ns=(1_700_000_001_500_000_000, 1_700_000_001_500_000_000))

    assert ArchiveWriter.create(machine_dir).copy(
        session, "agent", Path("sessions/session.jsonl")
    )
    copied = machine_dir / "agent/sessions/session.jsonl"
    assert copied.read_text(encoding="utf-8") == "BBBB"


def test_dry_run_agrees_with_a_real_run_on_whole_second_times(
    tmp_path: Path, machine: str, write: Callable[..., None]
) -> None:
    """A dry run counts a same-size rewrite that a real run would copy."""
    session = tmp_path / "sessions/session.jsonl"
    write(session, "AAAA")
    os.utime(session, ns=(1_700_000_000_000_000_000, 1_700_000_000_000_000_000))
    machine_dir = tmp_path / "archive" / machine
    ArchiveWriter.create(machine_dir).copy(
        session, "agent", Path("sessions/session.jsonl")
    )
    session.write_text("BBBB", encoding="utf-8")
    os.utime(session, ns=(1_700_000_001_500_000_000, 1_700_000_001_500_000_000))

    dry_writer = ArchiveWriter.create(machine_dir, dry_run=True)

    assert dry_writer.copy(session, "agent", Path("sessions/session.jsonl"))
    assert ArchiveWriter.create(machine_dir).copy(
        session, "agent", Path("sessions/session.jsonl")
    )


def test_stale_temporary_files_are_removed(
    tmp_path: Path, machine: str, write: Callable[..., None]
) -> None:
    """A temporary file that a killed run left behind is deleted after an hour."""
    session = tmp_path / "sessions/session.jsonl"
    write(session)
    machine_dir = tmp_path / "archive" / machine
    archived_dir = machine_dir / "agent/sessions"
    write(archived_dir / ".sessiontrove-stale", "partial")
    write(archived_dir / ".sessiontrove-fresh", "partial")
    os.utime(archived_dir / ".sessiontrove-stale", (0, 0))

    ArchiveWriter.create(machine_dir).copy(
        session, "agent", Path("sessions/session.jsonl")
    )

    assert sorted(os.listdir(archived_dir)) == [".sessiontrove-fresh", "session.jsonl"]


def test_stale_probe_file_in_the_machine_directory_is_removed(
    tmp_path: Path, machine: str, write: Callable[..., None]
) -> None:
    """A temporary file that a killed run left in the machine directory goes."""
    session = tmp_path / "sessions/session.jsonl"
    write(session)
    machine_dir = tmp_path / "archive" / machine
    write(machine_dir / ".sessiontrove-stale", "")
    os.utime(machine_dir / ".sessiontrove-stale", (0, 0))

    ArchiveWriter.create(machine_dir).copy(
        session, "agent", Path("sessions/session.jsonl")
    )

    assert os.listdir(machine_dir) == ["agent"]


def test_symlink_inside_the_archive_is_not_followed(
    tmp_path: Path, machine: str, write: Callable[..., None]
) -> None:
    """A linked harness directory in the archive fails instead of redirecting."""
    session = tmp_path / "sessions/session.jsonl"
    write(session)
    (tmp_path / "elsewhere").mkdir()
    machine_dir = tmp_path / "archive" / machine
    machine_dir.mkdir(parents=True)
    (machine_dir / "agent").symlink_to(tmp_path / "elsewhere")
    writer = ArchiveWriter.create(machine_dir)

    with pytest.raises(OSError, match="is a symbolic link"):
        writer.copy(session, "agent", Path("sessions/session.jsonl"))
    assert os.listdir(tmp_path / "elsewhere") == []


def test_machine_directory_cannot_be_a_symlink(tmp_path: Path, machine: str) -> None:
    """A machine directory that is a link is rejected before anything is copied."""
    destination = tmp_path / "archive"
    destination.mkdir()
    (tmp_path / "elsewhere").mkdir()
    (destination / machine).symlink_to(tmp_path / "elsewhere")

    with pytest.raises(ValueError, match="is a symbolic link"):
        ArchiveWriter.create(destination / machine)
    assert os.listdir(tmp_path / "elsewhere") == []


def test_replaced_sqlite_snapshot_loses_the_log_files_of_the_old_one(
    tmp_path: Path,
    machine: str,
    write: Callable[..., None],
    list_files: Callable[[Path], set[str]],
) -> None:
    """Log files next to an archived database are removed when it is replaced."""
    store = tmp_path / "store"
    store.mkdir()
    database = store / "conversation.db"
    _write_rollback_database(database)
    machine_dir = tmp_path / "archive" / machine
    assert ArchiveWriter.create(machine_dir).copy(
        database, "agent", Path("store/conversation.db"), "sqlite"
    )
    archived = machine_dir / "agent/store"
    write(archived / "conversation.db-wal", "left by a reader")
    write(archived / "conversation.db-shm", "left by a reader")

    with closing(sqlite3.connect(database)) as writer:
        writer.execute("insert into steps values ('second')")
        writer.commit()
    assert ArchiveWriter.create(machine_dir).copy(
        database, "agent", Path("store/conversation.db"), "sqlite"
    )

    assert list_files(archived) == {"conversation.db"}
