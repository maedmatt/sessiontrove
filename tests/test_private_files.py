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


def test_archived_files_with_sessiontrove_prefix_are_never_deleted(
    tmp_path: Path, machine: str, write: Callable[..., None]
) -> None:
    """Old archived files starting with ``.sessiontrove-`` are kept untouched."""
    session = tmp_path / "sessions/new.jsonl"
    write(session, "new")
    machine_dir = tmp_path / "archive" / machine
    archived_dir = machine_dir / "agent/sessions"
    preserved = archived_dir / ".sessiontrove-notes.jsonl"
    write(preserved, "keep me")
    os.utime(preserved, (0, 0))
    machine_file = machine_dir / ".sessiontrove-other"
    write(machine_file, "keep me too")
    os.utime(machine_file, (0, 0))

    with ArchiveWriter(machine_dir) as writer:
        writer.copy(session, "agent", Path("sessions/new.jsonl"))

    assert sorted(os.listdir(archived_dir)) == [
        ".sessiontrove-notes.jsonl",
        "new.jsonl",
    ]
    assert preserved.read_text(encoding="utf-8") == "keep me"
    assert machine_file.read_text(encoding="utf-8") == "keep me too"


def test_temp_dir_is_emptied_at_start_and_end_under_lock(
    tmp_path: Path, machine: str, write: Callable[..., None]
) -> None:
    """Leftover files in ``.sessiontrove-tmp`` are cleared at start and end."""
    session = tmp_path / "sessions/session.jsonl"
    write(session)
    machine_dir = tmp_path / "archive" / machine
    temp_dir = machine_dir / ".sessiontrove-tmp"
    write(temp_dir / "copy-abcd1234", "partial")

    with ArchiveWriter(machine_dir) as writer:
        assert os.listdir(temp_dir) == []
        write(temp_dir / "copy-abcd1234-wal", "partial")
        writer.copy(session, "agent", Path("sessions/session.jsonl"))

    assert not temp_dir.exists()
    assert os.listdir(machine_dir) == ["agent"]


def test_symlinked_temp_dir_is_rejected_without_touching_target(
    tmp_path: Path, machine: str, write: Callable[..., None]
) -> None:
    """A symlink at ``.sessiontrove-tmp`` fails and leaves its target intact."""
    elsewhere = tmp_path / "elsewhere"
    write(elsewhere / "important.txt", "keep")
    machine_dir = tmp_path / "archive" / machine
    machine_dir.mkdir(parents=True)
    (machine_dir / ".sessiontrove-tmp").symlink_to(elsewhere)

    with pytest.raises(OSError, match="is not a real directory"):
        ArchiveWriter(machine_dir)

    assert (elsewhere / "important.txt").read_text(encoding="utf-8") == "keep"


def test_temp_dir_is_not_emptied_when_locking_is_unsupported(
    tmp_path: Path,
    machine: str,
    monkeypatch: pytest.MonkeyPatch,
    write: Callable[..., None],
) -> None:
    """Without a lock, pre-existing files in ``.sessiontrove-tmp`` are left alone."""
    session = tmp_path / "sessions/session.jsonl"
    write(session, "conversation")
    machine_dir = tmp_path / "archive" / machine
    other_run_tmp = machine_dir / ".sessiontrove-tmp/copy-other_01"
    write(other_run_tmp, "in use")

    def refuse_flock(fd: int, op: int) -> None:
        raise OSError(errno.ENOTSUP, "Operation not supported")

    monkeypatch.setattr("sessiontrove.private_files.fcntl.flock", refuse_flock)
    with ArchiveWriter(machine_dir, warnings=[]) as writer:
        assert writer.copy(session, "agent", Path("sessions/session.jsonl")).copied

    assert other_run_tmp.read_text(encoding="utf-8") == "in use"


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


def test_temp_dir_with_foreign_content_is_refused_and_kept(
    tmp_path: Path, machine: str, write: Callable[..., None]
) -> None:
    """Data that no run created is never deleted, even in the temporary directory."""
    temp_dir = tmp_path / "archive" / machine / ".sessiontrove-tmp"
    write(temp_dir / "kept/only.jsonl", "archived earlier")
    write(temp_dir / "copy-abcd1234", "partial")

    with pytest.raises(OSError, match="is reserved for temporary files"):
        ArchiveWriter(tmp_path / "archive" / machine)

    kept = temp_dir / "kept/only.jsonl"
    assert kept.read_text(encoding="utf-8") == "archived earlier"


def test_probe_left_by_a_crash_does_not_stop_later_runs(
    tmp_path: Path, machine: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The file that a killed run used to measure times is recognized and removed."""
    machine_dir = tmp_path / "archive" / machine
    seen: list[str] = []

    def record_name(probe: Path) -> int:
        seen.append(probe.name)
        return 1

    monkeypatch.setattr("sessiontrove.file_copy.measure_mtime_step", record_name)
    ArchiveWriter(machine_dir).close()
    temp_dir = machine_dir / ".sessiontrove-tmp"
    temp_dir.mkdir()
    (temp_dir / seen[0]).touch()

    ArchiveWriter(machine_dir).close()

    assert not temp_dir.exists()


def test_refused_temp_dir_is_not_cleaned(
    tmp_path: Path, machine: str, write: Callable[..., None]
) -> None:
    """A refused link or directory loses nothing, not even a matching name."""
    elsewhere = tmp_path / "elsewhere"
    write(elsewhere / "notes.txt")
    write(elsewhere / "copy-20261226")
    machine_dir = tmp_path / "archive" / machine
    machine_dir.mkdir(parents=True)
    (machine_dir / ".sessiontrove-tmp").symlink_to(elsewhere)

    with pytest.raises(OSError, match="is not a real directory"):
        ArchiveWriter(machine_dir)

    assert sorted(os.listdir(elsewhere)) == ["copy-20261226", "notes.txt"]
