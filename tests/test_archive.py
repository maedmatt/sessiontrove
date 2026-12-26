"""Tests for orchestration and safety checks in :mod:`sessiontrove.archive`."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

import pytest

from sessiontrove.archive import archive
from sessiontrove.harness import Harness, Host, Source


def _jsonl_source(path: Path) -> Source:
    return Source(path=path, target=Path("sessions"), patterns=("*.jsonl",))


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

    monkeypatch.setattr("sessiontrove.file_copy.copy_bytes", delete_then_fail)
    harnesses = (make_harness("agent", _jsonl_source(session.parent)),)

    report = archive(tmp_path / "archive", machine, harnesses)

    assert report.num_copied == {"agent": 0}
    assert report.failures == []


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


def test_destination_cannot_contain_a_single_file_source(
    tmp_path: Path,
    write: Callable[..., None],
    make_harness: Callable[..., Harness],
) -> None:
    """A machine directory that contains a single-file source is rejected."""
    database = tmp_path / "local/share/opencode/opencode.db"
    write(database, "live")
    source = Source(path=database, target=Path("opencode.db"))
    harnesses = (make_harness("opencode", source),)

    with pytest.raises(ValueError, match="destination cannot contain"):
        archive(tmp_path / "local", "share", harnesses)


def test_archive_root_cannot_contain_a_source_even_for_a_new_machine(
    tmp_path: Path,
    write: Callable[..., None],
    make_harness: Callable[..., Harness],
) -> None:
    """An archive root that already contains a source is rejected before writing."""
    database = tmp_path / "local/share/opencode/opencode.db"
    write(database, "live")
    source = Source(path=database, target=Path("opencode.db"))
    harnesses = (make_harness("opencode", source),)

    with pytest.raises(ValueError, match="destination cannot contain"):
        archive(tmp_path / "local/share", "new-machine", harnesses)
    assert not (tmp_path / "local/share/new-machine").exists()


def test_destination_cannot_be_at_or_below_a_single_file_source(
    tmp_path: Path,
    write: Callable[..., None],
    make_harness: Callable[..., Harness],
) -> None:
    """A destination path at or inside a single-file source is rejected."""
    history = tmp_path / "codex/history.jsonl"
    write(history, "prompt")
    source = Source(path=history, target=Path("history.jsonl"))
    harnesses = (make_harness("codex", source),)

    with pytest.raises(ValueError, match="destination cannot be inside"):
        archive(tmp_path / "codex", "history.jsonl", harnesses)


def test_symlink_source_located_inside_destination_is_rejected(
    tmp_path: Path,
    machine: str,
    write: Callable[..., None],
    make_harness: Callable[..., Harness],
) -> None:
    """A symlink inside the machine directory pointing outside is still rejected."""
    outside = tmp_path / "outside.jsonl"
    write(outside, "prompt")
    inside_link = tmp_path / "archive" / machine / "agent/history.jsonl"
    inside_link.parent.mkdir(parents=True)
    inside_link.symlink_to(outside)
    source = Source(path=inside_link, target=Path("history.jsonl"))
    harnesses = (make_harness("agent", source),)

    with pytest.raises(ValueError, match="destination cannot contain"):
        archive(tmp_path / "archive", machine, harnesses)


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


def test_noop_archive_run_updates_machine_dir_mtime(
    tmp_path: Path,
    machine: str,
    write: Callable[..., None],
    make_harness: Callable[..., Harness],
) -> None:
    """An archive run that copies nothing still updates the machine directory mtime."""
    session = tmp_path / "source/session.jsonl"
    write(session, "conversation")
    harnesses = (make_harness("pi", _jsonl_source(session.parent)),)
    destination = tmp_path / "archive"

    first = archive(destination, machine, harnesses)
    assert first.num_copied == {"pi": 1}

    old_time = 1_700_000_000.0
    os.utime(first.machine_dir, (old_time, old_time))
    assert os.stat(first.machine_dir).st_mtime == pytest.approx(old_time)

    second = archive(destination, machine, harnesses)
    assert second.num_copied == {"pi": 0}
    assert os.stat(second.machine_dir).st_mtime > old_time + 1000


def test_dot_dot_after_a_symlink_does_not_hide_an_overlap(
    tmp_path: Path, write: Callable[..., None], make_harness: Callable[..., Harness]
) -> None:
    """The live file behind ``link/..`` is protected, not a file of a similar name."""
    write(tmp_path / "live/share/agent/data.jsonl", "live")
    write(tmp_path / "other/share/agent/data.jsonl", "a different file")
    (tmp_path / "live/child").mkdir()
    (tmp_path / "other/link").symlink_to(tmp_path / "live/child")
    source = Source(
        path=tmp_path / "other/link/../share/agent/data.jsonl",
        target=Path("data.jsonl"),
        is_file=True,
    )

    with pytest.raises(ValueError, match="destination cannot"):
        archive(tmp_path / "live", "share", (make_harness("agent", source),))

    live = tmp_path / "live/share/agent/data.jsonl"
    assert live.read_text(encoding="utf-8") == "live"


def test_destination_with_dot_dot_after_a_symlink_is_followed(
    tmp_path: Path,
    machine: str,
    write: Callable[..., None],
    make_harness: Callable[..., Harness],
) -> None:
    """The archive is written where the system resolves the path."""
    write(tmp_path / "sessions/session.jsonl")
    (tmp_path / "live/child").mkdir(parents=True)
    (tmp_path / "other").mkdir()
    (tmp_path / "other/link").symlink_to(tmp_path / "live/child")
    harnesses = (make_harness("agent", _jsonl_source(tmp_path / "sessions")),)

    archive(tmp_path / "other/link/../archive", machine, harnesses)

    copied = tmp_path / "live/archive" / machine / "agent/sessions/session.jsonl"
    assert copied.is_file()
    assert not (tmp_path / "other/archive").exists()
