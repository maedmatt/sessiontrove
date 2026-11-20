"""Tests for the copying rules of :func:`sessiontrove.archive.archive`."""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

import pytest

from sessiontrove.archive import _is_same_mtime, _measure_mtime_step, archive
from sessiontrove.harness import Harness, Host, Source


def _jsonl_source(path: Path) -> Source:
    return Source(path=path, target=Path("sessions"), patterns=("*.jsonl",))


def _mode(path: Path) -> int:
    return os.stat(path).st_mode & 0o777


def test_machine_directories_keep_shared_archives_separate(
    tmp_path: Path, write: Callable[..., None], make_harness: Callable[..., Harness]
) -> None:
    """Two machines archive the same session path into separate directories."""
    session = tmp_path / "source/session.jsonl"
    write(session, "from mac")
    harnesses = (make_harness("pi", _jsonl_source(session.parent)),)
    destination = tmp_path / "archive"

    assert archive(destination, "macbookpro-m4", harnesses).num_copied == {"pi": 1}
    session.write_text("from linux", encoding="utf-8")
    assert archive(destination, "linux-workstation", harnesses).num_copied == {"pi": 1}

    mac = destination / "macbookpro-m4/pi/sessions/session.jsonl"
    linux = destination / "linux-workstation/pi/sessions/session.jsonl"
    assert mac.read_text() == "from mac"
    assert linux.read_text() == "from linux"


def test_reruns_update_changed_sessions_but_keep_deleted_sessions(
    tmp_path: Path,
    machine: str,
    write: Callable[..., None],
    make_harness: Callable[..., Harness],
) -> None:
    """A rerun copies changed files only, and a deleted original stays archived."""
    root = tmp_path / "sessions"
    session = root / "project/session.jsonl"
    write(session, "first")
    write(root / "project/notes.txt", "ignore")
    harnesses = (make_harness("agent", _jsonl_source(root)),)
    destination = tmp_path / "archive"

    assert archive(destination, machine, harnesses).num_copied == {"agent": 1}
    assert archive(destination, machine, harnesses).num_copied == {"agent": 0}

    copied = destination / machine / "agent/sessions/project/session.jsonl"
    assert copied.read_text(encoding="utf-8") == "first"
    assert not copied.with_name("notes.txt").exists()

    session.write_text("second version", encoding="utf-8")
    assert archive(destination, machine, harnesses).num_copied == {"agent": 1}
    assert copied.read_text(encoding="utf-8") == "second version"

    session.unlink()
    assert archive(destination, machine, harnesses).num_copied == {"agent": 0}
    assert copied.read_text(encoding="utf-8") == "second version"


def test_archive_is_private_and_leaves_no_temporary_files(
    tmp_path: Path,
    machine: str,
    write: Callable[..., None],
    list_files: Callable[[Path], set[str]],
    make_harness: Callable[..., Harness],
) -> None:
    """Directories get mode 0700, files get mode 0600, and only copies remain."""
    root = tmp_path / "sessions"
    write(root / "project/nested/session.jsonl")
    os.chmod(root / "project/nested/session.jsonl", 0o644)
    destination = tmp_path / "archive"

    archive(destination, machine, (make_harness("agent", _jsonl_source(root)),))

    nested = destination / machine / "agent/sessions/project/nested"
    for directory in (destination, destination / machine, nested.parent, nested):
        assert _mode(directory) == 0o700
    assert _mode(nested / "session.jsonl") == 0o600
    assert list_files(destination) == {
        f"{machine}/agent/sessions/project/nested/session.jsonl"
    }


def test_symlinks_below_a_source_are_skipped(
    tmp_path: Path,
    machine: str,
    write: Callable[..., None],
    list_files: Callable[[Path], set[str]],
    make_harness: Callable[..., Harness],
) -> None:
    """A linked file and a linked directory inside a source are not copied."""
    root = tmp_path / "sessions"
    write(root / "project/session.jsonl")
    write(tmp_path / "elsewhere/secret.jsonl")
    (root / "project/linked.jsonl").symlink_to(root / "project/session.jsonl")
    (root / "linked-dir").symlink_to(tmp_path / "elsewhere")
    destination = tmp_path / "archive"

    archive(destination, machine, (make_harness("agent", _jsonl_source(root)),))

    assert list_files(destination / machine / "agent") == {
        "sessions/project/session.jsonl"
    }


def test_symlinked_source_path_is_followed(
    tmp_path: Path,
    machine: str,
    write: Callable[..., None],
    make_harness: Callable[..., Harness],
) -> None:
    """A source whose own path is a symlink is archived from the link target."""
    write(tmp_path / "moved/session.jsonl")
    (tmp_path / "sessions").symlink_to(tmp_path / "moved")
    harnesses = (make_harness("agent", _jsonl_source(tmp_path / "sessions")),)
    destination = tmp_path / "archive"

    assert archive(destination, machine, harnesses).num_copied == {"agent": 1}
    assert (destination / machine / "agent/sessions/session.jsonl").is_file()


def test_patterns_with_a_slash_match_the_relative_path(
    tmp_path: Path,
    machine: str,
    write: Callable[..., None],
    list_files: Callable[[Path], set[str]],
    make_harness: Callable[..., Harness],
) -> None:
    """A glob with a slash selects by directory, and an exclude glob wins."""
    root = tmp_path / "store"
    write(root / "one/logs/output.txt")
    write(root / "one/logs/deep/output.txt")
    write(root / "one/scratch/logs/output.txt")
    write(root / "one/notes.txt")
    source = Source(
        path=root,
        target=Path("store"),
        patterns=("*/logs/*",),
        exclude_patterns=("*/scratch/*",),
    )
    destination = tmp_path / "archive"

    archive(destination, machine, (make_harness("agent", source),))

    assert list_files(destination / machine / "agent/store") == {
        "one/logs/output.txt",
        "one/logs/deep/output.txt",
    }


def test_unreadable_file_is_reported_and_the_rest_is_archived(
    tmp_path: Path,
    machine: str,
    write: Callable[..., None],
    make_harness: Callable[..., Harness],
) -> None:
    """One file that cannot be read does not stop the other files."""
    if os.geteuid() == 0:
        pytest.skip("root can read every file")
    root = tmp_path / "sessions"
    write(root / "a-locked.jsonl")
    write(root / "b-readable.jsonl")
    os.chmod(root / "a-locked.jsonl", 0o000)
    destination = tmp_path / "archive"

    report = archive(
        destination, machine, (make_harness("agent", _jsonl_source(root)),)
    )

    assert report.num_copied == {"agent": 1}
    assert [(failure.harness, failure.path) for failure in report.failures] == [
        ("agent", root / "a-locked.jsonl")
    ]
    assert os.listdir(destination / machine / "agent/sessions") == ["b-readable.jsonl"]


class _UnreadableHarness(Harness):
    """A harness whose data directory cannot be listed."""

    name = "unreadable"

    def sources(self, host: Host) -> tuple[Source, ...]:
        raise PermissionError(13, "Permission denied", "/private/store")


def test_harness_that_cannot_list_its_sources_is_reported(
    tmp_path: Path,
    machine: str,
    write: Callable[..., None],
    make_harness: Callable[..., Harness],
) -> None:
    """An error in one harness does not stop the other harnesses."""
    write(tmp_path / "sessions/session.jsonl")
    healthy = make_harness("healthy", _jsonl_source(tmp_path / "sessions"))

    report = archive(tmp_path / "archive", machine, (_UnreadableHarness(), healthy))

    assert report.num_copied == {"healthy": 1}
    assert [(failure.harness, failure.path) for failure in report.failures] == [
        ("unreadable", Path("/private/store"))
    ]


def test_coarse_archive_timestamps_do_not_cause_a_recopy(
    tmp_path: Path,
    machine: str,
    monkeypatch: pytest.MonkeyPatch,
    write: Callable[..., None],
    make_harness: Callable[..., Harness],
) -> None:
    """An archive filesystem that stores whole seconds still skips unchanged files."""
    monkeypatch.setattr(
        "sessiontrove.archive._measure_mtime_step", lambda directory: 1_000_000_000
    )
    session = tmp_path / "sessions/session.jsonl"
    write(session)
    os.utime(session, ns=(1_700_000_000_123_456_789, 1_700_000_000_123_456_789))
    harnesses = (make_harness("agent", _jsonl_source(session.parent)),)
    destination = tmp_path / "archive"
    archive(destination, machine, harnesses)
    copied = destination / machine / "agent/sessions/session.jsonl"
    os.utime(copied, ns=(1_700_000_000_000_000_000, 1_700_000_000_000_000_000))

    assert archive(destination, machine, harnesses).num_copied == {"agent": 0}

    os.utime(session, ns=(1_700_000_001_500_000_000, 1_700_000_001_500_000_000))
    assert archive(destination, machine, harnesses).num_copied == {"agent": 1}


def test_same_size_rewrite_within_two_seconds_is_copied(
    tmp_path: Path,
    machine: str,
    write: Callable[..., None],
    make_harness: Callable[..., Harness],
) -> None:
    """A whole-second source time does not hide a later change of equal size."""
    session = tmp_path / "sessions/session.jsonl"
    write(session, "AAAA")
    os.utime(session, ns=(1_700_000_000_000_000_000, 1_700_000_000_000_000_000))
    harnesses = (make_harness("agent", _jsonl_source(session.parent)),)
    destination = tmp_path / "archive"
    archive(destination, machine, harnesses)

    session.write_text("BBBB", encoding="utf-8")
    os.utime(session, ns=(1_700_000_001_500_000_000, 1_700_000_001_500_000_000))

    assert archive(destination, machine, harnesses).num_copied == {"agent": 1}
    copied = destination / machine / "agent/sessions/session.jsonl"
    assert copied.read_text(encoding="utf-8") == "BBBB"


@pytest.mark.parametrize(
    ("source_ns", "archived_ns", "step_ns", "expected"),
    [
        (1_795_164_633_914_309_357, 1_795_164_633_914_309_357, 1, True),
        (1_795_164_633_914_309_357, 1_795_164_633_914_309_358, 1, False),
        (1_795_164_633_914_309_357, 1_795_164_633_910_000_000, 10_000_000, True),
        (1_795_164_633_914_309_357, 1_795_164_633_920_000_000, 10_000_000, True),
        (1_795_164_633_914_309_357, 1_795_164_633_900_000_000, 10_000_000, False),
        (1_795_164_633_000_000_000, 1_795_164_632_000_000_000, 2_000_000_000, True),
        (1_795_164_634_000_000_000, 1_795_164_632_000_000_000, 2_000_000_000, False),
    ],
)
def test_archived_time_is_compared_in_the_step_of_the_archive(
    source_ns: int, archived_ns: int, step_ns: int, expected: bool
) -> None:
    """A stored time equals the source time truncated or rounded to the step."""
    assert _is_same_mtime(source_ns, archived_ns, step_ns) is expected


def test_measures_the_time_step_of_the_archive_filesystem(tmp_path: Path) -> None:
    """The probe finds a step that the filesystem of the tests can store."""
    step_ns = _measure_mtime_step(tmp_path)

    assert step_ns in (1, 100, 1_000, 1_000_000, 10_000_000, 10**9, 2 * 10**9)
    assert os.listdir(tmp_path) == []


def test_sqlite_source_is_copied_with_its_write_ahead_log(
    tmp_path: Path,
    machine: str,
    list_files: Callable[[Path], set[str]],
    make_harness: Callable[..., Harness],
) -> None:
    """A database snapshot holds rows that are still in the write-ahead log."""
    store = tmp_path / "store"
    store.mkdir()
    source = Source(path=store, target=Path("store"), patterns=("*.db",), kind="sqlite")
    harnesses = (make_harness("agent", source),)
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
    source = Source(path=store, target=Path("store"), patterns=("*.db",), kind="sqlite")
    harnesses = (make_harness("agent", source),)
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


def _write_rollback_database(path: Path) -> None:
    with closing(sqlite3.connect(path)) as writer:
        writer.execute("create table steps (text)")
        writer.execute("insert into steps values ('first')")
        writer.commit()


def _sqlite_source(store: Path) -> Source:
    return Source(path=store, target=Path("store"), patterns=("*.db",), kind="sqlite")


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
    monkeypatch.setattr("sessiontrove.archive._SQLITE_LOCK_TIMEOUT_S", 0.2)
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


def test_directory_without_search_permission_is_reported(
    tmp_path: Path,
    machine: str,
    write: Callable[..., None],
    make_harness: Callable[..., Harness],
) -> None:
    """Files that cannot be reached are failures, and the other files are copied."""
    if os.geteuid() == 0:
        pytest.skip("root can read every file")
    root = tmp_path / "sessions"
    write(root / "locked/inner.jsonl")
    write(root / "open/session.jsonl")
    os.chmod(root / "locked", 0o600)
    destination = tmp_path / "archive"

    try:
        report = archive(
            destination, machine, (make_harness("agent", _jsonl_source(root)),)
        )
    finally:
        os.chmod(root / "locked", 0o700)

    assert report.num_copied == {"agent": 1}
    assert [failure.path for failure in report.failures] == [
        root / "locked/inner.jsonl"
    ]


def test_file_deleted_after_listing_is_not_a_failure(
    tmp_path: Path,
    machine: str,
    monkeypatch: pytest.MonkeyPatch,
    write: Callable[..., None],
    make_harness: Callable[..., Harness],
) -> None:
    """A file that the harness removes during the run is skipped quietly."""
    session = tmp_path / "sessions/session.jsonl"
    write(session)

    def delete_then_fail(source: Path, temporary: Path) -> int:
        source.unlink()
        raise FileNotFoundError(2, "No such file or directory", str(source))

    monkeypatch.setattr("sessiontrove.archive._copy_bytes", delete_then_fail)
    harnesses = (make_harness("agent", _jsonl_source(session.parent)),)

    report = archive(tmp_path / "archive", machine, harnesses)

    assert report.num_copied == {"agent": 0}
    assert report.failures == []


def test_stale_temporary_files_are_removed(
    tmp_path: Path,
    machine: str,
    write: Callable[..., None],
    make_harness: Callable[..., Harness],
) -> None:
    """A temporary file that a killed run left behind is deleted after an hour."""
    session = tmp_path / "sessions/session.jsonl"
    write(session)
    archived_dir = tmp_path / "archive" / machine / "agent/sessions"
    write(archived_dir / ".sessiontrove-stale", "partial")
    write(archived_dir / ".sessiontrove-fresh", "partial")
    os.utime(archived_dir / ".sessiontrove-stale", (0, 0))
    harnesses = (make_harness("agent", _jsonl_source(session.parent)),)

    archive(tmp_path / "archive", machine, harnesses)

    assert sorted(os.listdir(archived_dir)) == [".sessiontrove-fresh", "session.jsonl"]


def test_symlink_inside_the_archive_is_not_followed(
    tmp_path: Path,
    machine: str,
    write: Callable[..., None],
    make_harness: Callable[..., Harness],
) -> None:
    """A linked harness directory in the archive fails instead of redirecting."""
    write(tmp_path / "sessions/session.jsonl")
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "archive" / machine).mkdir(parents=True)
    (tmp_path / "archive" / machine / "agent").symlink_to(tmp_path / "elsewhere")
    harnesses = (make_harness("agent", _jsonl_source(tmp_path / "sessions")),)

    report = archive(tmp_path / "archive", machine, harnesses)

    assert report.num_copied == {"agent": 0}
    assert "is a symbolic link" in report.failures[0].reason
    assert os.listdir(tmp_path / "elsewhere") == []


def test_single_file_source_behind_a_symlink_is_matched_by_its_own_name(
    tmp_path: Path,
    machine: str,
    write: Callable[..., None],
    make_harness: Callable[..., Harness],
) -> None:
    """The patterns see the name of the source path, not of the link target."""
    write(tmp_path / "real.txt")
    (tmp_path / "history.jsonl").symlink_to(tmp_path / "real.txt")
    source = Source(
        path=tmp_path / "history.jsonl",
        target=Path("history.jsonl"),
        patterns=("*.jsonl",),
    )

    report = archive(tmp_path / "archive", machine, (make_harness("agent", source),))

    assert report.num_copied == {"agent": 1}
    assert (tmp_path / "archive" / machine / "agent/history.jsonl").is_file()


def test_replaced_sqlite_snapshot_loses_the_log_files_of_the_old_one(
    tmp_path: Path,
    machine: str,
    write: Callable[..., None],
    list_files: Callable[[Path], set[str]],
    make_harness: Callable[..., Harness],
) -> None:
    """Log files next to an archived database are removed when it is replaced."""
    store = tmp_path / "store"
    store.mkdir()
    _write_rollback_database(store / "conversation.db")
    harnesses = (make_harness("agent", _sqlite_source(store)),)
    destination = tmp_path / "archive"
    archive(destination, machine, harnesses)
    archived = destination / machine / "agent/store"
    write(archived / "conversation.db-wal", "left by a reader")
    write(archived / "conversation.db-shm", "left by a reader")

    with closing(sqlite3.connect(store / "conversation.db")) as writer:
        writer.execute("insert into steps values ('second')")
        writer.commit()
    assert archive(destination, machine, harnesses).num_copied == {"agent": 1}

    assert list_files(archived) == {"conversation.db"}


def test_excluded_directory_is_not_read(
    tmp_path: Path,
    machine: str,
    write: Callable[..., None],
    list_files: Callable[[Path], set[str]],
    make_harness: Callable[..., Harness],
) -> None:
    """A directory excluded by a glob ending in a slash and star may be unreadable."""
    if os.geteuid() == 0:
        pytest.skip("root can read every file")
    root = tmp_path / "brain"
    write(root / "one/logs/transcript.jsonl")
    write(root / "one/scratch/locked/secret.txt")
    os.chmod(root / "one/scratch/locked", 0o000)
    source = Source(path=root, target=Path("brain"), exclude_patterns=("*/scratch/*",))
    destination = tmp_path / "archive"

    try:
        report = archive(destination, machine, (make_harness("agent", source),))
    finally:
        os.chmod(root / "one/scratch/locked", 0o700)

    assert report.failures == []
    assert list_files(destination / machine / "agent") == {
        "brain/one/logs/transcript.jsonl"
    }


def test_dry_run_agrees_with_a_real_run_on_whole_second_times(
    tmp_path: Path,
    machine: str,
    write: Callable[..., None],
    make_harness: Callable[..., Harness],
) -> None:
    """A dry run counts a same-size rewrite that a real run would copy."""
    session = tmp_path / "sessions/session.jsonl"
    write(session, "AAAA")
    os.utime(session, ns=(1_700_000_000_000_000_000, 1_700_000_000_000_000_000))
    harnesses = (make_harness("agent", _jsonl_source(session.parent)),)
    destination = tmp_path / "archive"
    archive(destination, machine, harnesses)
    session.write_text("BBBB", encoding="utf-8")
    os.utime(session, ns=(1_700_000_001_500_000_000, 1_700_000_001_500_000_000))

    dry = archive(destination, machine, harnesses, dry_run=True)

    assert dry.num_copied == {"agent": 1}
    assert archive(destination, machine, harnesses).num_copied == {"agent": 1}


def test_stale_probe_file_in_the_machine_directory_is_removed(
    tmp_path: Path,
    machine: str,
    write: Callable[..., None],
    make_harness: Callable[..., Harness],
) -> None:
    """A temporary file that a killed run left in the machine directory goes."""
    write(tmp_path / "sessions/session.jsonl")
    machine_dir = tmp_path / "archive" / machine
    write(machine_dir / ".sessiontrove-stale", "")
    os.utime(machine_dir / ".sessiontrove-stale", (0, 0))
    harnesses = (make_harness("agent", _jsonl_source(tmp_path / "sessions")),)

    archive(tmp_path / "archive", machine, harnesses)

    assert os.listdir(machine_dir) == ["agent"]


def test_dry_run_counts_files_and_writes_nothing(
    tmp_path: Path,
    machine: str,
    write: Callable[..., None],
    make_harness: Callable[..., Harness],
) -> None:
    """A dry run reports the files to copy and does not create the archive."""
    write(tmp_path / "sessions/session.jsonl")
    harnesses = (make_harness("agent", _jsonl_source(tmp_path / "sessions")),)
    destination = tmp_path / "archive"

    report = archive(destination, machine, harnesses, dry_run=True)

    assert report.num_copied == {"agent": 1}
    assert not destination.exists()


def test_harness_without_session_data_is_left_out(
    tmp_path: Path, machine: str, make_harness: Callable[..., Harness]
) -> None:
    """A harness whose sources do not exist has no entry and creates nothing."""
    harnesses = (make_harness("absent", _jsonl_source(tmp_path / "missing")),)
    destination = tmp_path / "archive"

    assert archive(destination, machine, harnesses).num_copied == {}
    assert not destination.exists()


def test_destination_cannot_be_inside_a_source(
    tmp_path: Path, machine: str, make_harness: Callable[..., Harness]
) -> None:
    """An archive inside a session directory is rejected."""
    harnesses = (make_harness("agent", _jsonl_source(tmp_path)),)

    with pytest.raises(ValueError, match="destination cannot be inside"):
        archive(tmp_path / "archive", machine, harnesses)


def test_destination_cannot_reach_a_source_through_a_symlink(
    tmp_path: Path,
    machine: str,
    write: Callable[..., None],
    make_harness: Callable[..., Harness],
) -> None:
    """A linked archive directory that points into a source is rejected."""
    root = tmp_path / "sessions"
    write(root / "session.jsonl")
    (root / "backup").mkdir()
    (tmp_path / "archive").symlink_to(root / "backup")
    harnesses = (make_harness("agent", _jsonl_source(root)),)

    with pytest.raises(ValueError, match="destination cannot be inside"):
        archive(tmp_path / "archive", machine, harnesses)


def test_machine_directory_cannot_be_a_source(
    tmp_path: Path,
    write: Callable[..., None],
    make_harness: Callable[..., Harness],
) -> None:
    """A machine name that makes the machine directory a source is rejected."""
    root = tmp_path / "codex/sessions"
    write(root / "rollout.jsonl")
    harnesses = (make_harness("codex", _jsonl_source(root)),)

    with pytest.raises(ValueError, match="destination cannot be inside"):
        archive(tmp_path / "codex", "sessions", harnesses)


def test_destination_cannot_contain_a_source(
    tmp_path: Path,
    machine: str,
    write: Callable[..., None],
    make_harness: Callable[..., Harness],
) -> None:
    """A source below the machine directory is rejected."""
    root = tmp_path / "archive" / machine / "store/sessions"
    write(root / "session.jsonl")
    harnesses = (make_harness("agent", _jsonl_source(root)),)

    with pytest.raises(ValueError, match="destination cannot contain"):
        archive(tmp_path / "archive", machine, harnesses)


def test_symlinked_source_inside_the_archive_is_rejected(
    tmp_path: Path,
    machine: str,
    write: Callable[..., None],
    make_harness: Callable[..., Harness],
) -> None:
    """A source path that links into the machine directory is rejected."""
    inside = tmp_path / "archive" / machine / "agent/sessions"
    write(inside / "session.jsonl")
    (tmp_path / "link").symlink_to(inside)
    harnesses = (make_harness("agent", _jsonl_source(tmp_path / "link")),)

    with pytest.raises(ValueError, match="destination cannot contain"):
        archive(tmp_path / "archive", machine, harnesses)


def test_machine_directory_cannot_be_a_symlink(
    tmp_path: Path,
    machine: str,
    write: Callable[..., None],
    make_harness: Callable[..., Harness],
) -> None:
    """A machine directory that is a link is rejected before anything is copied."""
    write(tmp_path / "sessions/session.jsonl")
    destination = tmp_path / "archive"
    destination.mkdir()
    (tmp_path / "elsewhere").mkdir()
    (destination / machine).symlink_to(tmp_path / "elsewhere")
    harnesses = (make_harness("agent", _jsonl_source(tmp_path / "sessions")),)

    with pytest.raises(ValueError, match="is a symbolic link"):
        archive(destination, machine, harnesses)
    assert os.listdir(tmp_path / "elsewhere") == []


@pytest.mark.parametrize("unsafe_name", ["", "../other", "mac/book", "mac book"])
def test_machine_is_a_single_safe_directory_name(
    tmp_path: Path, unsafe_name: str
) -> None:
    """A machine name that is not one plain directory name is rejected."""
    with pytest.raises(ValueError, match="machine must start with"):
        archive(tmp_path / "archive", unsafe_name, ())


def test_harness_name_is_a_single_safe_directory_name(
    tmp_path: Path, machine: str, make_harness: Callable[..., Harness]
) -> None:
    """A harness name that is not one plain directory name is rejected."""
    harnesses = (make_harness("../escape", _jsonl_source(tmp_path / "sessions")),)

    with pytest.raises(ValueError, match="harness name '../escape' must start"):
        archive(tmp_path / "archive", machine, harnesses)
