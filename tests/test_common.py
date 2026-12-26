"""Tests for shared harness helpers in ``harnesses._common``."""

from __future__ import annotations

from pathlib import Path

from sessiontrove.harnesses._common import (
    PREVIEW_CHARS,
    follow_redirects,
    format_preview,
    list_files,
    list_subdirs,
    real_dir,
    unreadable_line_record,
)
from sessiontrove.records import RecordHeader, UnknownRecord


def test_format_preview_collapses_whitespace_and_truncates() -> None:
    """Whitespace becomes single spaces and long text is trimmed to the limit."""
    assert format_preview("  hello \n\t world  ") == "hello world"
    assert len(format_preview("a" * 300)) == PREVIEW_CHARS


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
