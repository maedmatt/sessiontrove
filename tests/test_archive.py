"""Tests for the copying rules of :func:`sessiontrove.archive.archive`."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

import pytest

from sessiontrove.archive import archive
from sessiontrove.harness import Harness, Source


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

    assert archive(destination, "macbookpro-m4", harnesses) == {"pi": 1}
    session.write_text("from linux", encoding="utf-8")
    assert archive(destination, "linux-workstation", harnesses) == {"pi": 1}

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
    linked = root / "project/linked.jsonl"
    write(session, "first")
    write(root / "project/notes.txt", "ignore")
    linked.symlink_to(session)
    harnesses = (make_harness("agent", _jsonl_source(root)),)
    destination = tmp_path / "archive"

    assert archive(destination, machine, harnesses) == {"agent": 1}
    assert archive(destination, machine, harnesses) == {"agent": 0}

    archived_project = destination / machine / "agent/sessions/project"
    copied = archived_project / "session.jsonl"
    assert copied.read_text(encoding="utf-8") == "first"
    assert not (archived_project / "notes.txt").exists()
    assert not (archived_project / "linked.jsonl").exists()
    assert os.stat(destination).st_mode & 0o777 == 0o700
    assert os.stat(destination / machine).st_mode & 0o777 == 0o700
    assert os.stat(copied).st_mode & 0o777 == 0o600

    session.write_text("second version", encoding="utf-8")
    assert archive(destination, machine, harnesses) == {"agent": 1}
    assert copied.read_text(encoding="utf-8") == "second version"

    session.unlink()
    assert archive(destination, machine, harnesses) == {"agent": 0}
    assert copied.read_text(encoding="utf-8") == "second version"


def test_harness_without_session_data_is_left_out(
    tmp_path: Path, machine: str, make_harness: Callable[..., Harness]
) -> None:
    """A harness whose sources do not exist has no entry in the result."""
    harnesses = (make_harness("absent", _jsonl_source(tmp_path / "missing")),)

    assert archive(tmp_path / "archive", machine, harnesses) == {}


def test_destination_cannot_be_inside_a_source(
    tmp_path: Path, machine: str, make_harness: Callable[..., Harness]
) -> None:
    """An archive inside a session directory is rejected."""
    harnesses = (make_harness("agent", _jsonl_source(tmp_path)),)

    with pytest.raises(ValueError, match="destination cannot be inside"):
        archive(tmp_path / "archive", machine, harnesses)


@pytest.mark.parametrize("unsafe_name", ["", "../other", "mac/book", "mac book"])
def test_machine_is_a_single_safe_directory_name(
    tmp_path: Path, unsafe_name: str
) -> None:
    """A machine name that is not one plain directory name is rejected."""
    with pytest.raises(ValueError, match="machine must contain only"):
        archive(tmp_path / "archive", unsafe_name, ())


def test_harness_name_is_a_single_safe_directory_name(
    tmp_path: Path, machine: str, make_harness: Callable[..., Harness]
) -> None:
    """A harness name that is not one plain directory name is rejected."""
    harnesses = (make_harness("../escape", _jsonl_source(tmp_path / "sessions")),)

    with pytest.raises(ValueError, match="harness name '../escape' must contain"):
        archive(tmp_path / "archive", machine, harnesses)
