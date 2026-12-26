"""Tests for :mod:`sessiontrove.private_files`."""

from __future__ import annotations

import errno
import os
from collections.abc import Callable
from pathlib import Path

import pytest

from sessiontrove.file_copy import ArchiveWriter, CopyOutcome


def _mode(path: Path) -> int:
    return os.stat(path).st_mode & 0o777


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
    writer = ArchiveWriter(destination / machine)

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

    ArchiveWriter(machine_dir).copy(session, "agent", Path("sessions/session.jsonl"))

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

    ArchiveWriter(machine_dir).copy(session, "agent", Path("sessions/session.jsonl"))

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
    writer = ArchiveWriter(machine_dir)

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
        ArchiveWriter(destination / machine)
    assert os.listdir(tmp_path / "elsewhere") == []


def test_machine_dir_lock_blocks_second_writer_until_released(
    tmp_path: Path, machine: str, write: Callable[..., None]
) -> None:
    """A second writer fails while the first holds the lock and succeeds after close."""
    session = tmp_path / "sessions/session.jsonl"
    write(session, "conversation")
    machine_dir = tmp_path / "archive" / machine

    with ArchiveWriter(machine_dir) as first:
        assert first.copy(session, "agent", Path("sessions/session.jsonl")).copied
        with pytest.raises(OSError, match="locked"):
            ArchiveWriter(machine_dir)
        # Dry run takes no lock and succeeds while a real run holds the lock.
        dry = ArchiveWriter(machine_dir, dry_run=True)
        assert not dry.copy(session, "agent", Path("sessions/session.jsonl")).copied

    # After the context exits, a new writer acquires the lock cleanly.
    with ArchiveWriter(machine_dir) as second:
        assert not second.copy(session, "agent", Path("sessions/session.jsonl")).copied


def test_lock_released_when_init_fails(
    tmp_path: Path, machine: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An error during writer setup releases the lock so a later run succeeds."""
    machine_dir = tmp_path / "archive" / machine

    def fail_measure(*args: object, **kwargs: object) -> int:
        raise OSError("probe failed")

    monkeypatch.setattr("sessiontrove.file_copy.measure_mtime_step", fail_measure)
    with pytest.raises(OSError, match="probe failed"):
        ArchiveWriter(machine_dir)

    monkeypatch.undo()
    with ArchiveWriter(machine_dir):
        pass


def test_unsupported_lock_warns_and_continues(
    tmp_path: Path,
    machine: str,
    monkeypatch: pytest.MonkeyPatch,
    write: Callable[..., None],
) -> None:
    """When the filesystem rejects flock, a warning is recorded and archiving runs."""
    session = tmp_path / "sessions/session.jsonl"
    write(session, "conversation")
    machine_dir = tmp_path / "archive" / machine
    warnings: list[str] = []

    def refuse_flock(fd: int, op: int) -> None:
        raise OSError(errno.ENOTSUP, "Operation not supported")

    monkeypatch.setattr("sessiontrove.private_files.fcntl.flock", refuse_flock)
    with ArchiveWriter(machine_dir, warnings=warnings) as writer:
        assert writer.copy(session, "agent", Path("sessions/session.jsonl")).copied

    assert any("cannot lock" in warning for warning in warnings)
