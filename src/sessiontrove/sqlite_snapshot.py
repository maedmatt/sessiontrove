"""Consistent snapshots of SQLite databases."""

from __future__ import annotations

import os
import sqlite3
import stat
import time
from contextlib import closing
from pathlib import Path
from typing import Literal, Protocol

# Files that SQLite can leave next to a database it has opened.
SQLITE_COMPANION_SUFFIXES = ("-journal", "-wal", "-shm")
_SQLITE_HEADER = b"SQLite format 3\x00"
# Value of header bytes 18 and 19 of a database in write-ahead mode.
_SQLITE_WAL_VERSION = 2
# Time after which a locked database is reported instead of waited for.
_SQLITE_LOCK_TIMEOUT_S = 10.0


class ByteCopier(Protocol):
    """Copy the bytes of a source file into a temporary file."""

    def __call__(
        self, source: Path, temporary: Path, *, must_be_stable: bool = False
    ) -> int: ...


def find_write_ahead_log(database: Path) -> Path | None:
    """Return the write-ahead log of a SQLite database if it holds any data."""
    wal = database.with_name(database.name + "-wal")
    try:
        return wal if os.lstat(wal).st_size > 0 else None
    except FileNotFoundError, NotADirectoryError:
        return None


def read_sqlite_mtime(database: Path) -> int:
    """Return the newer modification time of ``database`` and its write-ahead log."""
    status = os.lstat(database)
    wal = find_write_ahead_log(database)
    wal_mtime_ns = os.lstat(wal).st_mtime_ns if wal is not None else 0
    return max(status.st_mtime_ns, wal_mtime_ns)


def read_sqlite_mode(database: Path) -> Literal["empty", "rollback", "wal"]:
    """Return the journal mode in the header of a SQLite database file."""
    descriptor = os.open(database, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    with open(descriptor, "rb") as handle:
        header = handle.read(20)
    if not header:
        return "empty"
    if len(header) < 20 or not header.startswith(_SQLITE_HEADER):
        raise sqlite3.DatabaseError("file is not a SQLite database")
    is_wal = _SQLITE_WAL_VERSION in (header[18], header[19])
    return "wal" if is_wal else "rollback"


def snapshot_sqlite(source: Path, temporary: Path, copy_bytes: ByteCopier) -> int:
    """Copy a SQLite database and return the modification time the copy matches.

    A database in write-ahead mode whose log is empty is complete in its one
    file. Its bytes are copied without SQLite touching its directory, and only
    the journal mode in the header of the copy is changed. Every other database
    is read through the SQLite backup API, which waits for a transaction to end
    and merges the log into the copy. SQLite may update the ``-shm`` index file
    next to a database that has a log. The database and its log are opened
    read-only and stay as they are.
    """
    mode = read_sqlite_mode(source)
    if mode == "empty":
        return copy_bytes(source, temporary)
    if mode == "wal" and find_write_ahead_log(source) is None:
        mtime_ns = copy_bytes(source, temporary, must_be_stable=True)
        _leave_write_ahead_mode(temporary)
        return mtime_ns
    _check_sqlite_sidecars(source)
    mtime_ns = read_sqlite_mtime(source)
    deadline_s = time.monotonic() + _SQLITE_LOCK_TIMEOUT_S

    def stop_when_locked(status: int, remaining: int, total: int) -> None:
        is_locked = status in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)
        if is_locked and time.monotonic() > deadline_s:
            raise TimeoutError("the database stayed locked")

    read_only_uri = _file_uri(source, "mode=ro")
    with (
        closing(
            sqlite3.connect(read_only_uri, uri=True, timeout=_SQLITE_LOCK_TIMEOUT_S)
        ) as reader,
        closing(sqlite3.connect(temporary)) as writer,
    ):
        reader.backup(writer, progress=stop_when_locked)
    _leave_write_ahead_mode(temporary)
    return mtime_ns


def _check_sqlite_sidecars(database: Path) -> None:
    """Raise when a source database has an unsafe ``-wal`` or ``-shm`` sidecar."""
    for suffix in ("-wal", "-shm"):
        sidecar = database.with_name(database.name + suffix)
        try:
            status = os.lstat(sidecar)
        except FileNotFoundError, NotADirectoryError:
            continue
        if not stat.S_ISREG(status.st_mode):
            raise OSError(f"{sidecar} is not a regular file")
        if status.st_nlink > 1:
            raise OSError(f"{sidecar} has more than one hard link")


def _leave_write_ahead_mode(snapshot: Path) -> None:
    """Mark an archived database copy as a plain single-file database.

    A copy marked as write-ahead mode gets log files of its own the first time
    something opens it, and cannot be opened in a read-only archive.
    """
    with closing(sqlite3.connect(snapshot)) as connection:
        connection.execute("pragma journal_mode=delete")


def has_sqlite_data_loss(archived: Path, candidate: Path) -> bool:
    """Return whether ``candidate`` dropped any table or row from ``archived``.

    Virtual, shadow, and internal ``sqlite_*`` tables are ignored. Keys that
    contain ``NULL`` are compared by row count per distinct key tuple, so
    dropping one duplicate ``NULL`` key is flagged too. Any error while opening
    or querying either database counts as data loss, so the archived copy is
    kept when in doubt.
    """
    try:
        return _check_sqlite_data_loss(archived, candidate)
    except OSError, sqlite3.Error:
        return True


def _check_sqlite_data_loss(archived: Path, candidate: Path) -> bool:
    """Compare user tables and primary keys in ``archived`` against ``candidate``."""
    archived_uri = _file_uri(archived, "mode=ro&immutable=1")
    candidate_uri = _file_uri(candidate, "mode=ro&immutable=1")
    with closing(sqlite3.connect(archived_uri, uri=True)) as connection:
        connection.execute("attach database ? as candidate", (candidate_uri,))
        archived_tables = _list_user_tables(connection, "main")
        candidate_tables = _list_user_tables(connection, "candidate")
        if archived_tables - candidate_tables:
            return True
        return any(
            _has_missing_rows(connection, table) for table in sorted(archived_tables)
        )


def _list_user_tables(connection: sqlite3.Connection, schema: str) -> set[str]:
    """Return the regular non-internal tables in ``schema``."""
    rows = connection.execute(f"pragma {schema}.table_list").fetchall()
    return {
        name
        for row_schema, name, table_type, *_ in rows
        if row_schema == schema
        and table_type == "table"
        and not name.startswith("sqlite_")
    }


def _has_missing_rows(connection: sqlite3.Connection, table: str) -> bool:
    """Return whether ``main.table`` has any key absent from ``candidate.table``."""
    archived_keys = _key_columns(connection, "main", table)
    candidate_keys = _key_columns(connection, "candidate", table)
    if archived_keys != candidate_keys:
        return True
    quoted_table = _quote_identifier(table)
    match = " and ".join(
        f"cur.{_quote_identifier(col)} is old.{_quote_identifier(col)}"
        for col in archived_keys
    )
    query = (
        f"select 1 from main.{quoted_table} as old "
        f"where not exists ("
        f"select 1 from candidate.{quoted_table} as cur where {match}"
        f") limit 1"
    )
    if connection.execute(query).fetchone() is not None:
        return True
    return _has_fewer_null_keys(connection, quoted_table, archived_keys)


def _has_fewer_null_keys(
    connection: sqlite3.Connection,
    quoted_table: str,
    keys: tuple[str, ...],
) -> bool:
    """Return whether ``candidate`` has fewer rows for any key containing NULL."""
    cols = ", ".join(_quote_identifier(col) for col in keys)
    null_filter = " or ".join(f"{_quote_identifier(col)} is null" for col in keys)
    archived_rows = connection.execute(
        f"select {cols}, count(*) from main.{quoted_table} "
        f"where {null_filter} group by {cols}"
    ).fetchall()
    if not archived_rows:
        return False
    candidate_rows = connection.execute(
        f"select {cols}, count(*) from candidate.{quoted_table} "
        f"where {null_filter} group by {cols}"
    ).fetchall()
    candidate_counts = {row[:-1]: row[-1] for row in candidate_rows}
    return any(row[-1] > candidate_counts.get(row[:-1], 0) for row in archived_rows)


def _key_columns(
    connection: sqlite3.Connection, schema: str, table: str
) -> tuple[str, ...]:
    """Return the primary key columns of ``table``, or its rowid alias."""
    quoted_table = _quote_identifier(table)
    rows = connection.execute(f"pragma {schema}.table_xinfo({quoted_table})").fetchall()
    primary = sorted((row[5], row[1]) for row in rows if row[5] > 0)
    if primary:
        return tuple(name for _, name in primary)
    column_names = {row[1].lower() for row in rows}
    for alias in ("rowid", "_rowid_", "oid"):
        if alias not in column_names:
            return (alias,)
    raise sqlite3.DatabaseError(f"table {table!r} hides every rowid alias")


def _file_uri(path: Path, query: str) -> str:
    """Return a SQLite ``file://`` URI for ``path`` with ``query`` parameters."""
    return f"{Path(os.path.realpath(path)).as_uri()}?{query}"


def _quote_identifier(name: str) -> str:
    """Quote a SQLite table or column identifier with double quotes."""
    return '"' + name.replace('"', '""') + '"'
