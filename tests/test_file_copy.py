"""Tests for :mod:`sessiontrove.file_copy`."""

from __future__ import annotations

import errno
import os
import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

import pytest

from sessiontrove.file_copy import ArchiveWriter, CopyOutcome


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

    outcome = writer.copy(
        source, "agent", Path("sessions/project/nested/session.jsonl")
    )

    assert outcome == CopyOutcome(copied=True, kept_previous=False)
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
    assert writer.copy(session, "agent", Path("sessions/session.jsonl")).copied
    copied = machine_dir / "agent/sessions/session.jsonl"
    os.utime(copied, ns=(1_700_000_000_000_000_000, 1_700_000_000_000_000_000))

    assert (
        not ArchiveWriter.create(machine_dir)
        .copy(session, "agent", Path("sessions/session.jsonl"))
        .copied
    )

    os.utime(session, ns=(1_700_000_001_500_000_000, 1_700_000_001_500_000_000))
    assert (
        ArchiveWriter.create(machine_dir)
        .copy(session, "agent", Path("sessions/session.jsonl"))
        .copied
    )


def test_same_size_rewrite_within_two_seconds_is_copied(
    tmp_path: Path, machine: str, write: Callable[..., None]
) -> None:
    """A whole-second source time does not hide a later change of equal size."""
    session = tmp_path / "sessions/session.jsonl"
    write(session, "AAAA")
    os.utime(session, ns=(1_700_000_000_000_000_000, 1_700_000_000_000_000_000))
    machine_dir = tmp_path / "archive" / machine
    assert (
        ArchiveWriter.create(machine_dir)
        .copy(session, "agent", Path("sessions/session.jsonl"))
        .copied
    )

    session.write_text("BBBB", encoding="utf-8")
    os.utime(session, ns=(1_700_000_001_500_000_000, 1_700_000_001_500_000_000))

    outcome = ArchiveWriter.create(machine_dir).copy(
        session, "agent", Path("sessions/session.jsonl")
    )
    assert outcome == CopyOutcome(copied=True, kept_previous=False)
    copied = machine_dir / "agent/sessions/session.jsonl"
    assert copied.read_text(encoding="utf-8") == "BBBB"
    assert not (machine_dir / "agent/.previous").exists()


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

    assert dry_writer.copy(session, "agent", Path("sessions/session.jsonl")).copied
    assert (
        ArchiveWriter.create(machine_dir)
        .copy(session, "agent", Path("sessions/session.jsonl"))
        .copied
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
    assert (
        ArchiveWriter.create(machine_dir)
        .copy(database, "agent", Path("store/conversation.db"), "sqlite")
        .copied
    )
    archived = machine_dir / "agent/store"
    write(archived / "conversation.db-wal", "left by a reader")
    write(archived / "conversation.db-shm", "left by a reader")

    with closing(sqlite3.connect(database)) as writer:
        writer.execute("insert into steps values ('second')")
        writer.commit()
    assert (
        ArchiveWriter.create(machine_dir)
        .copy(database, "agent", Path("store/conversation.db"), "sqlite")
        .copied
    )

    assert list_files(archived) == {"conversation.db"}


def test_shrunk_file_keeps_previous_version_with_utc_timestamp_and_private_modes(
    tmp_path: Path,
    machine: str,
    write: Callable[..., None],
    list_files: Callable[[Path], set[str]],
) -> None:
    """A shorter replacement moves the old copy under ``.previous`` with modes."""
    session = tmp_path / "sessions/a.jsonl"
    write(session, "first line\nsecond line\n")
    first_ns = 1_798_280_100_123_456_789  # 2026-12-26T10:15:00.123456789Z
    os.utime(session, ns=(first_ns, first_ns))
    machine_dir = tmp_path / "archive" / machine
    writer = ArchiveWriter.create(machine_dir)
    assert writer.copy(session, "agent", Path("sessions/a.jsonl")) == CopyOutcome(
        copied=True, kept_previous=False
    )

    session.write_text("short\n", encoding="utf-8")
    second_ns = first_ns + 1_000_000_000
    os.utime(session, ns=(second_ns, second_ns))
    outcome = ArchiveWriter.create(machine_dir).copy(
        session, "agent", Path("sessions/a.jsonl")
    )

    assert outcome == CopyOutcome(copied=True, kept_previous=True)
    previous = (
        machine_dir / "agent/.previous/sessions/a.jsonl.20261226T101500.123456789Z"
    )
    assert previous.read_text(encoding="utf-8") == "first line\nsecond line\n"
    assert (machine_dir / "agent/sessions/a.jsonl").read_text(
        encoding="utf-8"
    ) == "short\n"
    assert _mode(machine_dir / "agent/.previous") == 0o700
    assert _mode(previous.parent) == 0o700
    assert _mode(previous) == 0o600
    assert list_files(machine_dir / "agent") == {
        ".previous/sessions/a.jsonl.20261226T101500.123456789Z",
        "sessions/a.jsonl",
    }


def test_unchanged_rerun_after_shrink_does_not_keep_another_version(
    tmp_path: Path,
    machine: str,
    write: Callable[..., None],
    list_files: Callable[[Path], set[str]],
) -> None:
    """An unchanged rerun after a shrink skips the file and adds no backup."""
    session = tmp_path / "sessions/a.jsonl"
    write(session, "long original content")
    machine_dir = tmp_path / "archive" / machine
    ArchiveWriter.create(machine_dir).copy(session, "agent", Path("sessions/a.jsonl"))

    session.write_text("short", encoding="utf-8")
    assert ArchiveWriter.create(machine_dir).copy(
        session, "agent", Path("sessions/a.jsonl")
    ) == CopyOutcome(copied=True, kept_previous=True)

    assert ArchiveWriter.create(machine_dir).copy(
        session, "agent", Path("sessions/a.jsonl")
    ) == CopyOutcome(copied=False, kept_previous=False)
    assert len(list_files(machine_dir / "agent/.previous")) == 1


def test_shrinking_twice_keeps_both_previous_versions_without_overwriting(
    tmp_path: Path,
    machine: str,
    write: Callable[..., None],
    list_files: Callable[[Path], set[str]],
) -> None:
    """Two shrinks keep both earlier versions, even when timestamps collide."""
    session = tmp_path / "sessions/a.jsonl"
    stamp_ns = 1_798_280_100_123_456_789
    write(session, "ten bytes!")
    os.utime(session, ns=(stamp_ns, stamp_ns))
    machine_dir = tmp_path / "archive" / machine
    ArchiveWriter.create(machine_dir).copy(session, "agent", Path("sessions/a.jsonl"))

    session.write_text("five!", encoding="utf-8")
    os.utime(session, ns=(stamp_ns, stamp_ns))
    assert ArchiveWriter.create(machine_dir).copy(
        session, "agent", Path("sessions/a.jsonl")
    ) == CopyOutcome(copied=True, kept_previous=True)

    session.write_text("hi", encoding="utf-8")
    os.utime(session, ns=(stamp_ns, stamp_ns))
    assert ArchiveWriter.create(machine_dir).copy(
        session, "agent", Path("sessions/a.jsonl")
    ) == CopyOutcome(copied=True, kept_previous=True)

    previous_dir = machine_dir / "agent/.previous/sessions"
    assert list_files(previous_dir) == {
        "a.jsonl.20261226T101500.123456789Z",
        "a.jsonl.20261226T101500.123456789Z.1",
    }
    assert (previous_dir / "a.jsonl.20261226T101500.123456789Z").read_text(
        encoding="utf-8"
    ) == "ten bytes!"
    assert (previous_dir / "a.jsonl.20261226T101500.123456789Z.1").read_text(
        encoding="utf-8"
    ) == "five!"
    assert (machine_dir / "agent/sessions/a.jsonl").read_text(encoding="utf-8") == "hi"


def test_dry_run_on_shrunk_file_writes_nothing(
    tmp_path: Path, machine: str, write: Callable[..., None]
) -> None:
    """A dry run reports the update and creates no ``.previous`` directory."""
    session = tmp_path / "sessions/a.jsonl"
    write(session, "long original content")
    machine_dir = tmp_path / "archive" / machine
    ArchiveWriter.create(machine_dir).copy(session, "agent", Path("sessions/a.jsonl"))

    session.write_text("tiny", encoding="utf-8")
    outcome = ArchiveWriter.create(machine_dir, dry_run=True).copy(
        session, "agent", Path("sessions/a.jsonl")
    )

    assert outcome == CopyOutcome(copied=True, kept_previous=False)
    assert not (machine_dir / "agent/.previous").exists()
    assert (machine_dir / "agent/sessions/a.jsonl").read_text(
        encoding="utf-8"
    ) == "long original content"


def test_rename_fallback_keeps_previous_versions_without_hard_links(
    tmp_path: Path,
    machine: str,
    monkeypatch: pytest.MonkeyPatch,
    write: Callable[..., None],
    list_files: Callable[[Path], set[str]],
) -> None:
    """When hard links are unsupported, previous versions are kept by renaming."""

    def refuse_link(src: Path, dst: Path) -> None:
        raise OSError(errno.EOPNOTSUPP, "hard links unsupported")

    monkeypatch.setattr("os.link", refuse_link)
    session = tmp_path / "sessions/a.jsonl"
    stamp_ns = 1_798_280_100_123_456_789
    write(session, "ten bytes!")
    os.utime(session, ns=(stamp_ns, stamp_ns))
    machine_dir = tmp_path / "archive" / machine
    ArchiveWriter.create(machine_dir).copy(session, "agent", Path("sessions/a.jsonl"))

    session.write_text("five!", encoding="utf-8")
    os.utime(session, ns=(stamp_ns, stamp_ns))
    assert ArchiveWriter.create(machine_dir).copy(
        session, "agent", Path("sessions/a.jsonl")
    ) == CopyOutcome(copied=True, kept_previous=True)

    session.write_text("hi", encoding="utf-8")
    os.utime(session, ns=(stamp_ns, stamp_ns))
    assert ArchiveWriter.create(machine_dir).copy(
        session, "agent", Path("sessions/a.jsonl")
    ) == CopyOutcome(copied=True, kept_previous=True)

    previous_dir = machine_dir / "agent/.previous/sessions"
    assert list_files(previous_dir) == {
        "a.jsonl.20261226T101500.123456789Z",
        "a.jsonl.20261226T101500.123456789Z.1",
    }
