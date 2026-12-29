"""Tests for archive scanning in :mod:`sessiontrove.scan`."""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest

from sessiontrove.harness import Harness, Host, Source
from sessiontrove.records import Session, Transcript
from sessiontrove.registry import load_harnesses
from sessiontrove.scan import list_machine_dirs, scan_archive


class _NotesHarness(Harness):
    """Minimal reader used to test archive scanning."""

    name = "notes"

    def sources(self, host: Host) -> Sequence[Source]:
        return ()

    def find_sessions(self, store_dir: Path) -> Iterator[Session]:
        for path in sorted(store_dir.glob("*.txt")):
            yield Session(path=path, name=path.stem)

    def parse(self, session: Session) -> Transcript:
        return Transcript(agent=self.name)


def test_list_machine_dirs_starts_with_the_root(tmp_path: Path) -> None:
    """The root comes first without a machine name, then real non-hidden dirs."""
    (tmp_path / "mac").mkdir()
    (tmp_path / "linux").mkdir()
    (tmp_path / ".previous").mkdir()
    (tmp_path / "notes.txt").write_text("not a machine", encoding="utf-8")
    (tmp_path / "link").symlink_to(tmp_path / "mac", target_is_directory=True)

    assert list_machine_dirs(tmp_path) == [
        ("", tmp_path),
        ("linux", tmp_path / "linux"),
        ("mac", tmp_path / "mac"),
    ]


def test_scan_archive_skips_hidden_dirs_and_symlinks_and_sets_metadata(
    tmp_path: Path,
) -> None:
    """Archive scan handles machines, ignores .previous and symlinks, sets ids."""
    root = tmp_path / "archive"
    (root / "mac/notes").mkdir(parents=True)
    (root / "mac/notes/a.txt").write_text("hi", encoding="utf-8")
    (root / ".previous/notes").mkdir(parents=True)
    (root / ".previous/notes/old.txt").write_text("old", encoding="utf-8")
    (root / "linux/notes").mkdir(parents=True)
    (root / "linux/notes/b.txt").write_text("hi", encoding="utf-8")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "c.txt").write_text("secret", encoding="utf-8")
    (root / "mac/linked").symlink_to(outside, target_is_directory=True)

    found = scan_archive(root, (_NotesHarness(),))

    assert [(s.id, s.agent, s.machine) for s in found] == [
        ("linux/notes/b.txt", "notes", "linux"),
        ("mac/notes/a.txt", "notes", "mac"),
    ]


def test_scan_archive_isolates_a_failing_harness(tmp_path: Path) -> None:
    """A harness that raises while listing does not hide other harnesses."""

    class _BrokenHarness(Harness):
        name = "broken"

        def sources(self, host: Host) -> Sequence[Source]:
            return ()

        def find_sessions(self, store_dir: Path) -> Iterator[Session]:
            raise RuntimeError("boom")

    root = tmp_path / "archive"
    (root / "mac/broken").mkdir(parents=True)
    (root / "mac/notes").mkdir(parents=True)
    (root / "mac/notes/a.txt").write_text("hi", encoding="utf-8")

    with pytest.warns(UserWarning, match="cannot list the sessions of broken"):
        found = scan_archive(root, (_BrokenHarness(), _NotesHarness()))

    assert [session.id for session in found] == ["mac/notes/a.txt"]


def test_scan_archive_skips_symlinked_session_files(tmp_path: Path) -> None:
    """``scan_archive()`` filters out symlinked session files for every harness."""
    root = tmp_path / "archive"
    (root / "mac/notes").mkdir(parents=True)
    (root / "mac/notes/real.txt").write_text("hi", encoding="utf-8")
    outside = tmp_path / "secret.txt"
    outside.write_text("secret", encoding="utf-8")
    (root / "mac/notes/link.txt").symlink_to(outside)

    found = scan_archive(root, (_NotesHarness(),))

    assert [session.id for session in found] == ["mac/notes/real.txt"]


def test_scan_archive_isolates_a_failing_store_dir_within_same_harness(
    tmp_path: Path,
) -> None:
    """One failing machine store does not hide healthy stores of the same harness."""

    class _PartialBrokenHarness(Harness):
        name = "notes"

        def sources(self, host: Host) -> Sequence[Source]:
            return ()

        def find_sessions(self, store_dir: Path) -> Iterator[Session]:
            if store_dir.parent.name == "alpha":
                raise OSError("corrupt store")
            for path in sorted(store_dir.glob("*.txt")):
                yield Session(path=path, name=path.stem)

    root = tmp_path / "archive"
    (root / "alpha/notes").mkdir(parents=True)
    (root / "beta/notes").mkdir(parents=True)
    (root / "beta/notes/ok.txt").write_text("hi", encoding="utf-8")

    with pytest.warns(UserWarning, match="cannot list the sessions of notes"):
        found = scan_archive(root, (_PartialBrokenHarness(),))

    assert [session.id for session in found] == ["beta/notes/ok.txt"]


def _write_lines(path: Path, *records: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(record) + "\n" for record in records))


def _scan_updated(archive: Path) -> str | None:
    [session] = scan_archive(archive, load_harnesses())
    return session.updated


def test_touched_claude_session_keeps_the_date_of_its_last_record(
    tmp_path: Path,
) -> None:
    """A new modification time does not make an old session look recent."""
    base = {"sessionId": "s", "cwd": "/w", "type": "user"}
    message = {"role": "user", "content": "hi"}
    _write_lines(
        tmp_path / "laptop/claude-code/projects/p/s.jsonl",
        base | {"uuid": "1", "timestamp": "2026-12-01T10:00:00Z", "message": message},
        base | {"uuid": "2", "timestamp": "2026-12-02T10:00:00Z", "message": message},
        {"type": "last-prompt", "sessionId": "s"},
    )
    assert _scan_updated(tmp_path) == "2026-12-02T10:00:00Z"


@pytest.mark.parametrize(
    ("record_date", "expected"),
    [("2026-12-02T10:00:00Z", "2026-12-10T10:00:00Z")]
    + [("2026-12-12T10:00:00Z", "2026-12-12T10:00:00Z")],
    ids=["only copied records", "new record"],
)
def test_pi_fork_is_never_older_than_its_start(
    tmp_path: Path, record_date: str, expected: str
) -> None:
    """The records that a fork copies keep the dates of the original."""
    message = {"role": "user", "content": "hi"}
    _write_lines(
        tmp_path / "laptop/pi/sessions/p/fork.jsonl",
        {
            "type": "session",
            "id": "fork",
            "timestamp": "2026-12-10T10:00:00Z",
            "parentSession": "/s/original.jsonl",
        },
        {"type": "message", "id": "1", "timestamp": record_date, "message": message},
    )
    assert _scan_updated(tmp_path) == expected
