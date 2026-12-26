"""Tests for :mod:`sessiontrove.source_files`."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

import pytest

from sessiontrove.harness import Source
from sessiontrove.source_files import list_source_files


def _jsonl_source(path: Path) -> Source:
    return Source(path=path, target=Path("sessions"), patterns=("*.jsonl",))


def test_symlinks_below_a_source_are_skipped(
    tmp_path: Path, write: Callable[..., None]
) -> None:
    """A linked file and a linked directory inside a source are not listed."""
    root = tmp_path / "sessions"
    write(root / "project/session.jsonl")
    write(tmp_path / "elsewhere/secret.jsonl")
    (root / "project/linked.jsonl").symlink_to(root / "project/session.jsonl")
    (root / "linked-dir").symlink_to(tmp_path / "elsewhere")
    errors: list[OSError] = []

    files = list_source_files(_jsonl_source(root), errors.append)

    assert errors == []
    assert [relative.as_posix() for _, relative in files] == [
        "sessions/project/session.jsonl"
    ]


def test_symlinked_source_path_is_followed(
    tmp_path: Path, write: Callable[..., None]
) -> None:
    """A source whose own path is a symlink is listed from the link target."""
    write(tmp_path / "moved/session.jsonl")
    (tmp_path / "sessions").symlink_to(tmp_path / "moved")
    errors: list[OSError] = []

    files = list_source_files(_jsonl_source(tmp_path / "sessions"), errors.append)

    assert errors == []
    assert [relative.as_posix() for _, relative in files] == ["sessions/session.jsonl"]


def test_single_file_source_behind_a_symlink_is_matched_by_its_own_name(
    tmp_path: Path, write: Callable[..., None]
) -> None:
    """The patterns see the name of the source path, not of the link target."""
    write(tmp_path / "real.txt")
    (tmp_path / "history.jsonl").symlink_to(tmp_path / "real.txt")
    source = Source(
        path=tmp_path / "history.jsonl",
        target=Path("history.jsonl"),
        patterns=("*.jsonl",),
    )
    errors: list[OSError] = []

    files = list_source_files(source, errors.append)

    assert errors == []
    assert files == [(tmp_path / "real.txt", Path("history.jsonl"))]


def test_patterns_with_a_slash_match_the_relative_path(
    tmp_path: Path, write: Callable[..., None]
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
    errors: list[OSError] = []

    files = list_source_files(source, errors.append)

    assert errors == []
    assert {relative.as_posix() for _, relative in files} == {
        "store/one/logs/output.txt",
        "store/one/logs/deep/output.txt",
    }


def test_excluded_directory_is_not_read(
    tmp_path: Path, write: Callable[..., None]
) -> None:
    """A directory excluded by a glob ending in a slash and star may be unreadable."""
    if os.geteuid() == 0:
        pytest.skip("root can read every file")
    root = tmp_path / "brain"
    write(root / "one/logs/transcript.jsonl")
    write(root / "one/scratch/locked/secret.txt")
    os.chmod(root / "one/scratch/locked", 0o000)
    source = Source(path=root, target=Path("brain"), exclude_patterns=("*/scratch/*",))
    errors: list[OSError] = []

    try:
        files = list_source_files(source, errors.append)
    finally:
        os.chmod(root / "one/scratch/locked", 0o700)

    assert errors == []
    assert [relative.as_posix() for _, relative in files] == [
        "brain/one/logs/transcript.jsonl"
    ]


def test_directory_without_search_permission_is_reported(
    tmp_path: Path, write: Callable[..., None]
) -> None:
    """Files that cannot be reached are reported, and the other files are listed."""
    if os.geteuid() == 0:
        pytest.skip("root can read every file")
    root = tmp_path / "sessions"
    write(root / "locked/inner.jsonl")
    write(root / "open/session.jsonl")
    os.chmod(root / "locked", 0o600)
    errors: list[OSError] = []

    try:
        files = list_source_files(_jsonl_source(root), errors.append)
    finally:
        os.chmod(root / "locked", 0o700)

    assert [relative.as_posix() for _, relative in files] == [
        "sessions/open/session.jsonl"
    ]
    assert [Path(os.fsdecode(error.filename)) for error in errors] == [
        root / "locked/inner.jsonl"
    ]
