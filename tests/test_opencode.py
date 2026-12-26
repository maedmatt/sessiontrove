"""Tests for the OpenCode harness."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

from sessiontrove.archive import archive
from sessiontrove.harness import Host
from sessiontrove.harnesses.opencode import HARNESS


def _write_database(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("pragma journal_mode=wal")
        connection.execute("create table session (id text primary key)")
        connection.execute("insert into session values ('ses_1')")
        connection.commit()


def test_sources_honor_xdg_data_home(tmp_path: Path) -> None:
    """``XDG_DATA_HOME`` moves both the database and legacy storage sources."""
    xdg_data = tmp_path / "xdg-data"
    host = Host(home=tmp_path / "home", environ={"XDG_DATA_HOME": str(xdg_data)})

    assert [source.path for source in HARNESS.sources(host)] == [
        xdg_data / "opencode/opencode.db",
        xdg_data / "opencode/storage",
    ]


def test_archives_database_and_storage_json_only(
    tmp_path: Path,
    machine: str,
    write: Callable[..., None],
    list_files: Callable[[Path], set[str]],
) -> None:
    """Only ``opencode.db`` and JSON files under ``storage`` are copied."""
    home = tmp_path / "home"
    data_dir = home / ".local/share/opencode"
    _write_database(data_dir / "opencode.db")
    write(data_dir / "storage/session/global/ses_1.json", '{"id":"ses_1"}')
    write(data_dir / "storage/message/ses_1/msg_1.json", '{"id":"msg_1"}')
    write(data_dir / "storage/part/msg_1/prt_1.json", '{"id":"prt_1"}')
    write(data_dir / "storage/todo/ses_1.json", "[]")
    write(data_dir / "storage/migration", "1")
    write(data_dir / "auth.json", "secret")
    write(data_dir / "log/2026-12-26.log", "log")
    write(data_dir / "bin/rg", "binary")
    write(data_dir / "repos/repo/file.txt", "repo")
    write(data_dir / "snapshot/snap.bin", "snapshot")
    destination = tmp_path / "archive"

    report = archive(destination, machine, (HARNESS,), host=Host(home=home))

    assert report.failures == []
    assert report.num_copied == {"opencode": 5}
    assert list_files(destination / machine / "opencode") == {
        "opencode.db",
        "storage/message/ses_1/msg_1.json",
        "storage/part/msg_1/prt_1.json",
        "storage/session/global/ses_1.json",
        "storage/todo/ses_1.json",
    }
    archived_db = destination / machine / "opencode/opencode.db"
    with closing(sqlite3.connect(archived_db)) as connection:
        assert connection.execute("select id from session").fetchall() == [("ses_1",)]
