"""Tests for :mod:`sessiontrove.sqlite_snapshot`."""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

import pytest

from sessiontrove.archive import archive
from sessiontrove.file_copy import copy_bytes
from sessiontrove.harness import Harness, Source
from sessiontrove.sqlite_snapshot import has_sqlite_data_loss, snapshot_sqlite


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
        report = archive(destination, machine, harnesses)
        assert report.num_copied == {"agent": 1}
        assert report.num_previous_kept == {"agent": 0}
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


def test_sqlite_dropped_table_keeps_previous_version(
    tmp_path: Path,
    machine: str,
    list_files: Callable[[Path], set[str]],
    make_harness: Callable[..., Harness],
) -> None:
    """A snapshot missing a table moves the archived snapshot to ``.previous``."""
    store = tmp_path / "store"
    store.mkdir()
    database = store / "conversation.db"
    with closing(sqlite3.connect(database)) as writer:
        writer.execute("create table sessions (id text primary key)")
        writer.execute("create table messages (id text primary key)")
        writer.execute("insert into sessions values ('s1')")
        writer.commit()
    harnesses = (make_harness("agent", _sqlite_source(store)),)
    destination = tmp_path / "archive"
    archive(destination, machine, harnesses)

    with closing(sqlite3.connect(database)) as writer:
        writer.execute("drop table messages")
        writer.commit()
    report = archive(destination, machine, harnesses)

    assert report.num_copied == {"agent": 1}
    assert report.num_previous_kept == {"agent": 1}
    previous_files = list_files(destination / machine / "agent/.previous/store")
    assert len(previous_files) == 1


def test_sqlite_deleted_row_without_primary_key_keeps_previous_version(
    tmp_path: Path,
    machine: str,
    make_harness: Callable[..., Harness],
) -> None:
    """A table without a declared primary key uses rowid to detect deleted rows."""
    store = tmp_path / "store"
    store.mkdir()
    database = store / "conversation.db"
    with closing(sqlite3.connect(database)) as writer:
        writer.execute("create table steps (text)")
        writer.execute("insert into steps values ('first')")
        writer.execute("insert into steps values ('second')")
        writer.commit()
    harnesses = (make_harness("agent", _sqlite_source(store)),)
    destination = tmp_path / "archive"
    archive(destination, machine, harnesses)

    with closing(sqlite3.connect(database)) as writer:
        writer.execute("delete from steps where text = 'first'")
        writer.commit()
    report = archive(destination, machine, harnesses)

    assert report.num_copied == {"agent": 1}
    assert report.num_previous_kept == {"agent": 1}


def test_sqlite_deleted_row_with_reused_rowid_keeps_previous_version(
    tmp_path: Path,
    machine: str,
    make_harness: Callable[..., Harness],
) -> None:
    """A deleted row is detected by its declared primary key even if rowid is reused."""
    store = tmp_path / "store"
    store.mkdir()
    database = store / "conversation.db"
    with closing(sqlite3.connect(database)) as writer:
        writer.execute("create table sessions (id text primary key, body text)")
        writer.execute("insert into sessions values ('old-session', 'first')")
        writer.commit()
        assert writer.execute("select rowid from sessions").fetchall() == [(1,)]
    harnesses = (make_harness("agent", _sqlite_source(store)),)
    destination = tmp_path / "archive"
    archive(destination, machine, harnesses)

    with closing(sqlite3.connect(database)) as writer:
        writer.execute("delete from sessions where id = 'old-session'")
        writer.execute("insert into sessions values ('new-session', 'second')")
        writer.commit()
        # SQLite reuses rowid 1 after the only row is deleted.
        assert writer.execute("select rowid from sessions").fetchall() == [(1,)]
    report = archive(destination, machine, harnesses)

    assert report.num_copied == {"agent": 1}
    assert report.num_previous_kept == {"agent": 1}


def test_sqlite_composite_primary_key_deletion_is_detected(tmp_path: Path) -> None:
    """A missing key in a composite ``WITHOUT ROWID`` primary key counts as loss."""
    archived = tmp_path / "archived.db"
    candidate = tmp_path / "candidate.db"
    for path in (archived, candidate):
        with closing(sqlite3.connect(path)) as connection:
            connection.execute(
                "create table parts (sid text, seq int, body text, "
                "primary key (sid, seq)) without rowid"
            )
            connection.execute("insert into parts values ('s1', 1, 'a')")
            connection.execute("insert into parts values ('s1', 2, 'b')")
            connection.commit()

    assert not has_sqlite_data_loss(archived, candidate)

    with closing(sqlite3.connect(candidate)) as connection:
        connection.execute("delete from parts where sid = 's1' and seq = 2")
        connection.commit()

    assert has_sqlite_data_loss(archived, candidate)


def test_sqlite_virtual_and_shadow_table_deletions_do_not_keep_previous_version(
    tmp_path: Path,
    machine: str,
    make_harness: Callable[..., Harness],
) -> None:
    """Rows dropped from virtual FTS tables and their shadow tables are ignored."""
    store = tmp_path / "store"
    store.mkdir()
    database = store / "conversation.db"
    with closing(sqlite3.connect(database)) as writer:
        writer.execute("create table messages (id integer primary key, body text)")
        writer.execute("create virtual table messages_fts using fts5(body)")
        writer.execute("insert into messages values (1, 'hello world')")
        writer.execute("insert into messages_fts values ('hello world')")
        writer.commit()
    harnesses = (make_harness("agent", _sqlite_source(store)),)
    destination = tmp_path / "archive"
    archive(destination, machine, harnesses)

    with closing(sqlite3.connect(database)) as writer:
        writer.execute("delete from messages_fts")
        writer.execute("insert into messages values (2, 'second message')")
        writer.commit()
    report = archive(destination, machine, harnesses)

    assert report.num_copied == {"agent": 1}
    assert report.num_previous_kept == {"agent": 0}
    assert not (destination / machine / "agent/.previous").exists()


def test_sqlite_damaged_archived_copy_is_kept_when_comparison_fails(
    tmp_path: Path,
    machine: str,
    list_files: Callable[[Path], set[str]],
    make_harness: Callable[..., Harness],
) -> None:
    """When comparing against a damaged archived database fails, it is kept."""
    store = tmp_path / "store"
    store.mkdir()
    database = store / "conversation.db"
    _write_rollback_database(database)
    harnesses = (make_harness("agent", _sqlite_source(store)),)
    destination = tmp_path / "archive"
    archive(destination, machine, harnesses)

    archived_db = destination / machine / "agent/store/conversation.db"
    archived_db.write_bytes(b"corrupted bytes")
    with closing(sqlite3.connect(database)) as writer:
        writer.execute("insert into steps values ('second')")
        writer.commit()
    report = archive(destination, machine, harnesses)

    assert report.num_copied == {"agent": 1}
    assert report.num_previous_kept == {"agent": 1}
    previous_dir = destination / machine / "agent/.previous/store"
    previous_names = list_files(previous_dir)
    assert len(previous_names) == 1
    kept_name = next(iter(previous_names))
    assert (previous_dir / kept_name).read_bytes() == b"corrupted bytes"
    with closing(sqlite3.connect(archived_db)) as reader:
        assert reader.execute("select count(*) from steps").fetchone() == (2,)


def test_sqlite_comparison_uses_temporary_copy_never_source(
    tmp_path: Path,
    machine: str,
    monkeypatch: pytest.MonkeyPatch,
    make_harness: Callable[..., Harness],
) -> None:
    """Data-loss comparison receives the temporary snapshot, never the source file."""
    store = tmp_path / "store"
    store.mkdir()
    database = store / "conversation.db"
    _write_rollback_database(database)
    harnesses = (make_harness("agent", _sqlite_source(store)),)
    destination = tmp_path / "archive"
    archive(destination, machine, harnesses)

    seen_candidates: list[Path] = []
    original = has_sqlite_data_loss

    def spy(archived: Path, candidate: Path) -> bool:
        seen_candidates.append(candidate)
        return original(archived, candidate)

    monkeypatch.setattr("sessiontrove.previous_versions.has_sqlite_data_loss", spy)
    with closing(sqlite3.connect(database)) as writer:
        writer.execute("insert into steps values ('second')")
        writer.commit()
    archive(destination, machine, harnesses)

    assert len(seen_candidates) == 1
    assert seen_candidates[0] != database
    assert seen_candidates[0].parent == destination / machine / ".sessiontrove-tmp"


def test_sqlite_snapshot_and_data_loss_accept_relative_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Relative paths work for both ``snapshot_sqlite`` and ``has_sqlite_data_loss``."""
    monkeypatch.chdir(tmp_path)
    source = Path("source.db")
    _write_rollback_database(source)
    copy_a = Path("copy_a.db")
    copy_b = Path("copy_b.db")

    snapshot_sqlite(source, copy_a, copy_bytes)
    snapshot_sqlite(source, copy_b, copy_bytes)

    assert not has_sqlite_data_loss(copy_a, copy_b)


@pytest.mark.parametrize("sidecar_suffix", ["-shm", "-wal"])
@pytest.mark.parametrize("kind", ["hardlink", "symlink"])
def test_sqlite_refuses_unsafe_wal_or_shm_sidecars(
    tmp_path: Path,
    machine: str,
    make_harness: Callable[..., Harness],
    sidecar_suffix: str,
    kind: str,
) -> None:
    """A hard-linked or symlinked ``-shm`` or ``-wal`` fails without being modified."""
    store = tmp_path / "store"
    store.mkdir()
    database = store / "conversation.db"
    # Create a WAL database with committed data left in the WAL file.
    with closing(sqlite3.connect(database)) as writer:
        writer.execute("pragma journal_mode=wal")
        writer.execute("create table steps (text)")
        writer.execute("insert into steps values ('committed')")
        writer.commit()
        wal_bytes = (store / "conversation.db-wal").read_bytes()
    assert wal_bytes
    (store / "conversation.db-wal").write_bytes(wal_bytes)

    fixture = tmp_path / "fixture.txt"
    fixture_bytes = b"fifteen bytes!!"
    fixture.write_bytes(fixture_bytes)
    sidecar = store / f"conversation.db{sidecar_suffix}"
    sidecar.unlink(missing_ok=True)
    if kind == "hardlink":
        os.link(fixture, sidecar)
    else:
        sidecar.symlink_to(fixture)

    harnesses = (make_harness("agent", _sqlite_source(store)),)
    report = archive(tmp_path / "archive", machine, harnesses)

    assert report.num_copied == {"agent": 0}
    assert len(report.failures) == 1
    assert report.failures[0].path == database
    assert fixture.read_bytes() == fixture_bytes


def test_sqlite_deleted_null_primary_key_row_keeps_previous_version(
    tmp_path: Path,
    machine: str,
    make_harness: Callable[..., Harness],
) -> None:
    """Deleting one of several rows with a NULL primary key keeps the old snapshot."""
    store = tmp_path / "store"
    store.mkdir()
    database = store / "conversation.db"
    with closing(sqlite3.connect(database)) as writer:
        writer.execute("create table items (id text primary key, body text)")
        writer.execute("insert into items values (null, 'first')")
        writer.execute("insert into items values (null, 'second')")
        writer.commit()
    harnesses = (make_harness("agent", _sqlite_source(store)),)
    destination = tmp_path / "archive"
    archive(destination, machine, harnesses)

    with closing(sqlite3.connect(database)) as writer:
        writer.execute("insert into items values (null, 'third')")
        writer.commit()
    assert archive(destination, machine, harnesses).num_previous_kept == {"agent": 0}

    with closing(sqlite3.connect(database)) as writer:
        writer.execute("delete from items where body = 'first'")
        writer.commit()
    report = archive(destination, machine, harnesses)

    assert report.num_copied == {"agent": 1}
    assert report.num_previous_kept == {"agent": 1}


def test_sqlite_composite_null_key_deletion_is_detected(tmp_path: Path) -> None:
    """A drop in any distinct NULL-containing composite key tuple counts as loss."""
    archived = tmp_path / "archived.db"
    candidate = tmp_path / "candidate.db"
    for path in (archived, candidate):
        with closing(sqlite3.connect(path)) as connection:
            connection.execute(
                "create table parts (a text, b text, body text, primary key (a, b))"
            )
            connection.execute("insert into parts values ('s1', null, 'a')")
            connection.execute("insert into parts values ('s1', null, 'b')")
            connection.execute("insert into parts values ('s2', null, 'c')")
            connection.commit()

    assert not has_sqlite_data_loss(archived, candidate)

    with closing(sqlite3.connect(candidate)) as connection:
        connection.execute("delete from parts where body = 'a'")
        connection.execute("insert into parts values ('s2', null, 'd')")
        connection.commit()

    assert has_sqlite_data_loss(archived, candidate)
