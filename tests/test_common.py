"""Tests for shared harness helpers in ``harnesses._common``."""

from __future__ import annotations

import io
import json
import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path

import pytest

from sessiontrove.harnesses._common import (
    LINE_LIMIT,
    OVERSIZED_LINE,
    PREVIEW_CHARS,
    chain_records,
    file_uri_to_path,
    follow_redirects,
    format_preview,
    iter_head_records,
    iter_sessions,
    list_files,
    list_subdirs,
    non_empty_str,
    open_sqlite_readonly,
    read_last_timestamp,
    real_dir,
    safe_convert,
    timestamp_from_epoch,
    unreadable_line_record,
    unwrap_prompt,
)
from sessiontrove.records import (
    RecordHeader,
    Session,
    TextPart,
    UnknownRecord,
    UserRecord,
)
from sessiontrove.registry import load_harnesses
from sessiontrove.scan import scan_archive


def test_format_preview_collapses_whitespace_and_truncates() -> None:
    """Whitespace becomes single spaces and long text is trimmed to the limit."""
    assert format_preview("  hello \n\t world  ") == "hello world"
    assert len(format_preview("a" * 300)) == PREVIEW_CHARS


def test_non_empty_str_and_timestamp_and_file_uri() -> None:
    """Shared string, epoch-millisecond, and ``file://`` helpers normalize inputs."""
    assert non_empty_str("ok") == "ok"
    assert non_empty_str("") is None
    assert non_empty_str(123) is None

    assert (
        timestamp_from_epoch(1_765_000_000_000, milliseconds=True)
        == "2025-12-06T05:46:40+00:00"
    )
    assert timestamp_from_epoch(1_765_000_000) == "2025-12-06T05:46:40+00:00"
    assert timestamp_from_epoch("2026-01-12T00:38:00Z") == "2026-01-12T00:38:00Z"
    assert timestamp_from_epoch(True) is None
    assert timestamp_from_epoch("") is None

    assert file_uri_to_path("file:///Users/dev/my%20repo") == "/Users/dev/my repo"
    assert file_uri_to_path("/work/proj") == "/work/proj"
    assert file_uri_to_path("") is None


def test_open_sqlite_readonly_leaves_no_wal_sidecars(tmp_path: Path) -> None:
    """Opening a WAL database read-only and immutable creates no sidecar files."""
    db_path = tmp_path / "test.db"
    with closing(sqlite3.connect(db_path)) as connection:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("CREATE TABLE items (name TEXT)")
        connection.execute("INSERT INTO items VALUES ('ok')")
        connection.commit()
    for suffix in ("-wal", "-shm"):
        sidecar = db_path.with_name(db_path.name + suffix)
        if sidecar.exists():
            sidecar.unlink()

    with open_sqlite_readonly(db_path) as connection:
        rows = connection.execute("SELECT name FROM items").fetchall()

    assert rows == [("ok",)]
    assert not db_path.with_name("test.db-wal").exists()
    assert not db_path.with_name("test.db-shm").exists()


def test_list_files_and_subdirs_skip_hidden_directories_and_symlinks(
    tmp_path: Path,
) -> None:
    """Hidden directories like ``.previous`` and symlinks are never descended into."""
    (tmp_path / "visible/sub").mkdir(parents=True)
    (tmp_path / "visible/a.jsonl").write_text("{}\n", encoding="utf-8")
    (tmp_path / "visible/sub/b.jsonl").write_text("{}\n", encoding="utf-8")
    (tmp_path / ".previous").mkdir()
    (tmp_path / ".previous/old.jsonl").write_text("{}\n", encoding="utf-8")
    (tmp_path / "visible/.hidden").mkdir()
    (tmp_path / "visible/.hidden/skip.jsonl").write_text("{}\n", encoding="utf-8")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "c.jsonl").write_text("{}\n", encoding="utf-8")
    (tmp_path / "visible/link").symlink_to(outside, target_is_directory=True)

    assert list_subdirs(tmp_path) == [tmp_path / "outside", tmp_path / "visible"]
    assert list_files(tmp_path / "visible") == [
        tmp_path / "visible/a.jsonl",
        tmp_path / "visible/sub/b.jsonl",
    ]
    assert list_files(tmp_path / "visible", recursive=False) == [
        tmp_path / "visible/a.jsonl"
    ]
    assert real_dir(tmp_path, ".previous") is None
    assert real_dir(tmp_path, "visible", "link") is None
    assert real_dir(tmp_path, "visible", "sub") == tmp_path / "visible/sub"


def test_chain_records_links_records_linearly() -> None:
    """Chained records point each record to the immediately preceding record id."""
    records = [
        UserRecord(header=RecordHeader(id="r1"), parts=(TextPart(text="a"),)),
        UserRecord(header=RecordHeader(id="r2"), parts=(TextPart(text="b"),)),
        UserRecord(header=RecordHeader(id="r3"), parts=(TextPart(text="c"),)),
    ]

    chained = chain_records(records)

    assert [record.header.parent_id for record in chained] == [None, "r1", "r2"]


def test_follow_redirects_walks_chains_and_stops_on_cycles() -> None:
    """Skipped ancestors collapse to the nearest kept parent without looping."""
    redirects: dict[str, str | None] = {"b": "a", "c": "b", "x": "y", "y": "x"}

    assert follow_redirects(None, redirects) is None
    assert follow_redirects("c", redirects) == "a"
    assert follow_redirects("x", redirects) in ("x", "y")


def test_unreadable_line_record_builds_unknown_record() -> None:
    """An unreadable line keeps its line number, parent id, and raw text."""
    assert unreadable_line_record(4, "bad json", "p1") == UnknownRecord(
        header=RecordHeader(id="line-4", parent_id="p1", timestamp=None),
        raw="bad json",
    )


def test_unwrap_prompt_returns_the_text_inside_the_tag() -> None:
    """Context that the harness adds around the prompt is dropped."""
    text = "<USER_REQUEST>\nfix it\n</USER_REQUEST>\n<META>\ntime\n</META>"

    assert unwrap_prompt(text, "USER_REQUEST").strip() == "fix it"
    assert unwrap_prompt("plain prompt", "USER_REQUEST") == "plain prompt"


def test_unwrap_prompt_stays_linear_on_repeated_open_tags() -> None:
    """100,000 characters of unclosed opening tags finish without backtracking."""
    text = "<USER_REQUEST>" * 7_500
    assert len(text) > 100_000
    start = time.perf_counter()
    result = unwrap_prompt(text, "USER_REQUEST")
    elapsed_s = time.perf_counter() - start
    assert result == text
    assert elapsed_s < 0.5, f"unwrap_prompt took {elapsed_s:.3f}s"


def test_iter_sessions_skips_failing_items(tmp_path: Path) -> None:
    """One item raising a reader error does not prevent later items from listing."""
    good = tmp_path / "good.jsonl"

    def summarize(item: str) -> Session | None:
        if item == "bad_type":
            raise TypeError("unexpected shape")
        if item == "bad_attr":
            raise AttributeError("missing method")
        if item == "skip":
            return None
        return Session(path=good, name=item)

    found = list(
        iter_sessions(["bad_type", "ok1", "skip", "bad_attr", "ok2"], summarize)
    )

    assert [session.name for session in found] == ["ok1", "ok2"]


def test_safe_convert_falls_back_to_unknown_record_on_data_error() -> None:
    """A conversion data error produces one UnknownRecord carrying the raw payload."""
    header = RecordHeader(id="line-3", parent_id="line-2")

    def broken() -> UserRecord:
        raise TypeError("unhashable type: 'list'")

    records = safe_convert(broken, header, {"type": ["bad"]})

    assert records == [UnknownRecord(header=header, raw={"type": ["bad"]})]


def test_unreadable_directory_returns_empty_lists(tmp_path: Path) -> None:
    """An unreadable directory yields empty lists instead of raising PermissionError."""
    if os.geteuid() == 0:
        return
    locked = tmp_path / "locked"
    locked.mkdir()
    os.chmod(locked, 0o000)
    try:
        assert list_subdirs(locked) == []
        assert list_files(locked, recursive=False) == []
    finally:
        os.chmod(locked, 0o700)


def test_iter_head_records_skips_overlong_lines_as_one_record() -> None:
    """An overlong JSON line yields ``OVERSIZED_LINE`` once and keeps reading."""
    handle = io.StringIO(
        '{"big": "' + "a" * 200 + '"}\n{"ok": 1}\n' + "not json " * 40 + '\n{"ok": 2}'
    )

    records = list(iter_head_records(handle, max_records=4, line_limit=50))

    assert records == [OVERSIZED_LINE, {"ok": 1}, None, {"ok": 2}]


@pytest.mark.parametrize(
    "tail",
    [
        "",
        '{"type": "title"}\n',
        '{"timestamp": "not a date"}\n{"timestamp": 5}\n',
        '{"timestamp": "9999-12-31T23:59:59Z"}\n',
        "\n" * 2_000_000,
        '{"timestamp": "2026-12-24T10:00:00Z", "unfini',
        json.dumps({"output": "x" * 100_000}) + "\n",
        json.dumps({"output": "\u00e9" * 2_000_000}, ensure_ascii=False) + "\n",
    ],
    ids=[
        "none",
        "no date",
        "bad date",
        "far future",
        "blank",
        "partial",
        "over 64 KiB",
        "over 1 MiB",
    ],
)
def test_last_timestamp_ignores_what_follows_the_last_dated_record(
    tmp_path: Path, tail: str
) -> None:
    """Undated, invalid, partial, and long records at the end are passed over."""
    path = tmp_path / "session.jsonl"
    first = '{"timestamp": "2026-12-20T10:00:00Z"}\n'
    last = '{"timestamp": "2026-12-22T10:00:00Z"}\n'
    path.write_text(first + last + tail, encoding="utf-8")
    assert read_last_timestamp(path) == "2026-12-22T10:00:00Z"


@pytest.mark.parametrize("content", ["", "\n", '{"type": "title"}\n', "[1]\n"])
def test_last_timestamp_is_none_without_a_dated_record(
    tmp_path: Path, content: str
) -> None:
    """The caller then falls back to the modification time."""
    path = tmp_path / "session.jsonl"
    path.write_text(content)
    assert read_last_timestamp(path) is None


def test_last_timestamp_reads_a_record_that_begins_exactly_at_the_limit(
    tmp_path: Path,
) -> None:
    """A complete first line of the last part counts, a cut one does not."""
    path = tmp_path / "session.jsonl"
    record = '{"timestamp": "2026-12-22T10:00:00Z"}\n'
    filler = LINE_LIMIT - len(record)
    path.write_text("{}\n" + record + " " * filler)
    assert read_last_timestamp(path) == "2026-12-22T10:00:00Z"
    path.write_text("{}\n" + record + " " * (filler + 1))
    assert read_last_timestamp(path) is None


def test_sessions_stay_listed_when_the_end_of_a_file_cannot_be_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Claude Code then has the date of the file, and Pi the start."""

    def fail(*_: object) -> None:
        raise OSError("read error")

    monkeypatch.setattr("sessiontrove.harnesses._common._find_last_timestamp", fail)
    date = "2026-12-01T10:00:00Z"
    claude = {"type": "user", "timestamp": date, "uuid": "u", "sessionId": "a"}
    claude["message"] = {"role": "user", "content": "hi"}
    pi = {"type": "session", "id": "p", "timestamp": date, "cwd": "/w"}
    for name, record in (
        ("claude-code/projects/w/a.jsonl", claude),
        ("pi/sessions/w/b.jsonl", pi),
    ):
        path = tmp_path / "m" / name
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(record) + "\n")
        os.utime(path, (1_797_000_000, 1_797_000_000))
    updated = {s.path.name: s.updated for s in scan_archive(tmp_path, load_harnesses())}
    assert updated.keys() == {"a.jsonl", "b.jsonl"}
    assert updated["b.jsonl"] == date
    assert str(updated["a.jsonl"]).startswith("2026-12-1")
