"""Tests for :mod:`sessiontrove.file_copy`."""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

import pytest

from sessiontrove.file_copy import ArchiveWriter, CopyOutcome


def _write_rollback_database(path: Path) -> None:
    with closing(sqlite3.connect(path)) as writer:
        writer.execute("create table steps (text)")
        writer.execute("insert into steps values ('first')")
        writer.commit()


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
    assert (
        ArchiveWriter(machine_dir)
        .copy(session, "agent", Path("sessions/session.jsonl"))
        .copied
    )
    copied = machine_dir / "agent/sessions/session.jsonl"
    os.utime(copied, ns=(1_700_000_000_000_000_000, 1_700_000_000_000_000_000))

    assert (
        not ArchiveWriter(machine_dir)
        .copy(session, "agent", Path("sessions/session.jsonl"))
        .copied
    )

    os.utime(session, ns=(1_700_000_001_500_000_000, 1_700_000_001_500_000_000))
    assert (
        ArchiveWriter(machine_dir)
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
        ArchiveWriter(machine_dir)
        .copy(session, "agent", Path("sessions/session.jsonl"))
        .copied
    )

    session.write_text("BBBB", encoding="utf-8")
    os.utime(session, ns=(1_700_000_001_500_000_000, 1_700_000_001_500_000_000))

    outcome = ArchiveWriter(machine_dir).copy(
        session, "agent", Path("sessions/session.jsonl")
    )
    assert outcome == CopyOutcome(copied=True, kept_previous=True)
    copied = machine_dir / "agent/sessions/session.jsonl"
    assert copied.read_text(encoding="utf-8") == "BBBB"
    previous = list((machine_dir / "agent/.previous/sessions").iterdir())
    assert [path.read_text(encoding="utf-8") for path in previous] == ["AAAA"]


def test_dry_run_agrees_with_a_real_run_on_whole_second_times(
    tmp_path: Path, machine: str, write: Callable[..., None]
) -> None:
    """A dry run counts a same-size rewrite that a real run would copy."""
    session = tmp_path / "sessions/session.jsonl"
    write(session, "AAAA")
    os.utime(session, ns=(1_700_000_000_000_000_000, 1_700_000_000_000_000_000))
    machine_dir = tmp_path / "archive" / machine
    ArchiveWriter(machine_dir).copy(session, "agent", Path("sessions/session.jsonl"))
    session.write_text("BBBB", encoding="utf-8")
    os.utime(session, ns=(1_700_000_001_500_000_000, 1_700_000_001_500_000_000))

    dry_writer = ArchiveWriter(machine_dir, dry_run=True)

    assert dry_writer.copy(session, "agent", Path("sessions/session.jsonl")).copied
    assert (
        ArchiveWriter(machine_dir)
        .copy(session, "agent", Path("sessions/session.jsonl"))
        .copied
    )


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
        ArchiveWriter(machine_dir)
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
        ArchiveWriter(machine_dir)
        .copy(database, "agent", Path("store/conversation.db"), "sqlite")
        .copied
    )

    assert list_files(archived) == {"conversation.db"}


def test_writer_refuses_to_replace_the_source_file_itself(
    tmp_path: Path, machine: str, write: Callable[..., None]
) -> None:
    """``ArchiveWriter.copy`` refuses when source and destination share an inode."""
    machine_dir = tmp_path / "archive" / machine
    archived = machine_dir / "agent/opencode.db"
    write(archived, "live database")
    hardlink = tmp_path / "live/opencode.db"
    hardlink.parent.mkdir()
    os.link(archived, hardlink)
    inode_before = os.stat(hardlink).st_ino

    with ArchiveWriter(machine_dir) as writer:
        with pytest.raises(ValueError, match="same file as source"):
            writer.copy(hardlink, "agent", Path("opencode.db"))

    assert os.stat(hardlink).st_ino == inode_before
    assert hardlink.read_text(encoding="utf-8") == "live database"
