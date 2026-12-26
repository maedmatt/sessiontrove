"""Tests for :mod:`sessiontrove.sqlite_snapshot`."""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

import pytest

from sessiontrove.archive import archive
from sessiontrove.harness import Harness, Source


def _write_rollback_database(path: Path) -> None:
    with closing(sqlite3.connect(path)) as writer:
        writer.execute("create table steps (text)")
        writer.execute("insert into steps values ('first')")
        writer.commit()


def _sqlite_source(store: Path) -> Source:
    return Source(path=store, target=Path("store"), patterns=("*.db",), kind="sqlite")


def test_sqlite_source_is_copied_with_its_write_ahead_log(
    tmp_path: Path,
    machine: str,
    list_files: Callable[[Path], set[str]],
    make_harness: Callable[..., Harness],
) -> None:
    """A database snapshot holds rows that are still in the write-ahead log."""
    store = tmp_path / "store"
    store.mkdir()
    harnesses = (make_harness("agent", _sqlite_source(store)),)
    destination = tmp_path / "archive"
    copied = destination / machine / "agent/store/conversation.db"

    with closing(sqlite3.connect(store / "conversation.db")) as writer:
        writer.execute("pragma journal_mode=wal")
        writer.execute("create table steps (text)")
        writer.execute("insert into steps values ('first')")
        writer.commit()
        assert (store / "conversation.db-wal").stat().st_size > 0

        assert archive(destination, machine, harnesses).num_copied == {"agent": 1}
        assert archive(destination, machine, harnesses).num_copied == {"agent": 0}
        with closing(sqlite3.connect(copied)) as reader:
            assert reader.execute("select text from steps").fetchall() == [("first",)]

        writer.execute("insert into steps values ('second')")
        writer.commit()
        assert archive(destination, machine, harnesses).num_copied == {"agent": 1}
        with closing(sqlite3.connect(copied)) as reader:
            assert reader.execute("select count(*) from steps").fetchone() == (2,)

    assert list_files(destination / machine / "agent") == {"store/conversation.db"}


def test_sqlite_source_without_a_log_leaves_its_directory_unchanged(
    tmp_path: Path,
    machine: str,
    list_files: Callable[[Path], set[str]],
    make_harness: Callable[..., Harness],
) -> None:
    """A closed database is copied without SQLite creating files next to it."""
    store = tmp_path / "store"
    store.mkdir()
    with closing(sqlite3.connect(store / "conversation.db")) as writer:
        writer.execute("pragma journal_mode=wal")
        writer.execute("create table steps (text)")
        writer.commit()
    harnesses = (make_harness("agent", _sqlite_source(store)),)
    destination = tmp_path / "archive"

    assert archive(destination, machine, harnesses).num_copied == {"agent": 1}
    assert archive(destination, machine, harnesses).num_copied == {"agent": 0}
    assert list_files(store) == {"conversation.db"}
    copied = destination / machine / "agent/store/conversation.db"
    assert tuple(copied.read_bytes()[18:20]) == (1, 1)
    os.chmod(copied.parent, 0o500)
    try:
        with closing(sqlite3.connect(f"{copied.as_uri()}?mode=ro", uri=True)) as reader:
            assert reader.execute("select count(*) from steps").fetchone() == (0,)
    finally:
        os.chmod(copied.parent, 0o700)
    assert list_files(copied.parent) == {"conversation.db"}


def test_sqlite_snapshot_is_not_in_write_ahead_mode(
    tmp_path: Path, machine: str, make_harness: Callable[..., Harness]
) -> None:
    """A snapshot taken through the backup API is a plain single-file database."""
    store = tmp_path / "store"
    store.mkdir()
    destination = tmp_path / "archive"
    with closing(sqlite3.connect(store / "conversation.db")) as writer:
        writer.execute("pragma journal_mode=wal")
        writer.execute("create table steps (text)")
        writer.commit()

        archive(destination, machine, (make_harness("agent", _sqlite_source(store)),))

    header = (destination / machine / "agent/store/conversation.db").read_bytes()[:20]
    assert (header[18], header[19]) == (1, 1)


def test_locked_database_is_reported_and_the_rest_is_archived(
    tmp_path: Path,
    machine: str,
    monkeypatch: pytest.MonkeyPatch,
    list_files: Callable[[Path], set[str]],
    make_harness: Callable[..., Harness],
) -> None:
    """A database that stays locked fails after the timeout and keeps its snapshot."""
    monkeypatch.setattr("sessiontrove.sqlite_snapshot._SQLITE_LOCK_TIMEOUT_S", 0.2)
    store = tmp_path / "store"
    store.mkdir()
    _write_rollback_database(store / "a-locked.db")
    _write_rollback_database(store / "b-free.db")
    harnesses = (make_harness("agent", _sqlite_source(store)),)
    destination = tmp_path / "archive"
    assert archive(destination, machine, harnesses).num_copied == {"agent": 2}
    archived = destination / machine / "agent/store"
    good_snapshot = (archived / "a-locked.db").read_bytes()

    for name in ("a-locked.db", "b-free.db"):
        with closing(sqlite3.connect(store / name)) as writer:
            writer.execute("insert into steps values ('second')")
            writer.commit()
    with closing(sqlite3.connect(store / "a-locked.db")) as holder:
        holder.execute("begin exclusive")
        report = archive(destination, machine, harnesses)

    assert report.num_copied == {"agent": 1}
    assert [failure.path for failure in report.failures] == [store / "a-locked.db"]
    assert (archived / "a-locked.db").read_bytes() == good_snapshot
    assert list_files(archived) == {"a-locked.db", "b-free.db"}


def test_file_that_is_not_a_database_is_reported_without_touching_its_directory(
    tmp_path: Path,
    machine: str,
    write: Callable[..., None],
    list_files: Callable[[Path], set[str]],
    make_harness: Callable[..., Harness],
) -> None:
    """A SQLite source rejects other files before SQLite opens them."""
    store = tmp_path / "store"
    write(store / "text.db", "this is not a database, only a long line of text")
    write(store / "text.db-wal", "junk")
    write(store / "empty.db", "")
    write(store / "empty.db-wal", "junk")
    harnesses = (make_harness("agent", _sqlite_source(store)),)
    destination = tmp_path / "archive"

    report = archive(destination, machine, harnesses)

    assert report.num_copied == {"agent": 1}
    assert [(failure.path, failure.reason) for failure in report.failures] == [
        (store / "text.db", "file is not a SQLite database")
    ]
    assert list_files(store) == {
        "text.db",
        "text.db-wal",
        "empty.db",
        "empty.db-wal",
    }
    assert list_files(destination / machine / "agent") == {"store/empty.db"}
