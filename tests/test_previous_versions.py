"""Tests for :mod:`sessiontrove.previous_versions`."""

from __future__ import annotations

import errno
import os
from collections.abc import Callable
from pathlib import Path

import pytest

from sessiontrove.file_copy import ArchiveWriter, CopyOutcome
from sessiontrove.previous_versions import install_copy


def _mode(path: Path) -> int:
    return os.stat(path).st_mode & 0o777


def test_shrunk_file_keeps_previous_version_with_utc_timestamp_and_private_modes(
    tmp_path: Path,
    machine: str,
    write: Callable[..., None],
    list_files: Callable[[Path], set[str]],
) -> None:
    """A shorter replacement moves the old copy under ``.previous`` with modes."""
    session = tmp_path / "sessions/a.jsonl"
    write(session, "first line\nsecond line\n")
    first_ns = 1_798_280_100_123_456_789  # 2026-12-26T10:15:00.123456789Z
    os.utime(session, ns=(first_ns, first_ns))
    machine_dir = tmp_path / "archive" / machine
    assert ArchiveWriter(machine_dir).copy(
        session, "agent", Path("sessions/a.jsonl")
    ) == CopyOutcome(copied=True, kept_previous=False)

    session.write_text("short\n", encoding="utf-8")
    second_ns = first_ns + 1_000_000_000
    os.utime(session, ns=(second_ns, second_ns))
    outcome = ArchiveWriter(machine_dir).copy(
        session, "agent", Path("sessions/a.jsonl")
    )

    assert outcome == CopyOutcome(copied=True, kept_previous=True)
    previous = (
        machine_dir / "agent/.previous/sessions/a.jsonl.20261226T101500.123456789Z"
    )
    assert previous.read_text(encoding="utf-8") == "first line\nsecond line\n"
    assert (machine_dir / "agent/sessions/a.jsonl").read_text(
        encoding="utf-8"
    ) == "short\n"
    assert _mode(machine_dir / "agent/.previous") == 0o700
    assert _mode(previous.parent) == 0o700
    assert _mode(previous) == 0o600
    assert list_files(machine_dir / "agent") == {
        ".previous/sessions/a.jsonl.20261226T101500.123456789Z",
        "sessions/a.jsonl",
    }


def test_unchanged_rerun_after_shrink_does_not_keep_another_version(
    tmp_path: Path,
    machine: str,
    write: Callable[..., None],
    list_files: Callable[[Path], set[str]],
) -> None:
    """An unchanged rerun after a shrink skips the file and adds no backup."""
    session = tmp_path / "sessions/a.jsonl"
    write(session, "long original content")
    machine_dir = tmp_path / "archive" / machine
    ArchiveWriter(machine_dir).copy(session, "agent", Path("sessions/a.jsonl"))

    session.write_text("short", encoding="utf-8")
    assert ArchiveWriter(machine_dir).copy(
        session, "agent", Path("sessions/a.jsonl")
    ) == CopyOutcome(copied=True, kept_previous=True)

    assert ArchiveWriter(machine_dir).copy(
        session, "agent", Path("sessions/a.jsonl")
    ) == CopyOutcome(copied=False, kept_previous=False)
    assert len(list_files(machine_dir / "agent/.previous")) == 1


def test_shrinking_twice_keeps_both_previous_versions_without_overwriting(
    tmp_path: Path,
    machine: str,
    write: Callable[..., None],
    list_files: Callable[[Path], set[str]],
) -> None:
    """Two shrinks keep both earlier versions, even when timestamps collide."""
    session = tmp_path / "sessions/a.jsonl"
    stamp_ns = 1_798_280_100_123_456_789
    write(session, "ten bytes!")
    os.utime(session, ns=(stamp_ns, stamp_ns))
    machine_dir = tmp_path / "archive" / machine
    ArchiveWriter(machine_dir).copy(session, "agent", Path("sessions/a.jsonl"))

    session.write_text("five!", encoding="utf-8")
    os.utime(session, ns=(stamp_ns, stamp_ns))
    assert ArchiveWriter(machine_dir).copy(
        session, "agent", Path("sessions/a.jsonl")
    ) == CopyOutcome(copied=True, kept_previous=True)

    session.write_text("hi", encoding="utf-8")
    os.utime(session, ns=(stamp_ns, stamp_ns))
    assert ArchiveWriter(machine_dir).copy(
        session, "agent", Path("sessions/a.jsonl")
    ) == CopyOutcome(copied=True, kept_previous=True)

    previous_dir = machine_dir / "agent/.previous/sessions"
    assert list_files(previous_dir) == {
        "a.jsonl.20261226T101500.123456789Z",
        "a.jsonl.20261226T101500.123456789Z.1",
    }
    assert (previous_dir / "a.jsonl.20261226T101500.123456789Z").read_text(
        encoding="utf-8"
    ) == "ten bytes!"
    assert (previous_dir / "a.jsonl.20261226T101500.123456789Z.1").read_text(
        encoding="utf-8"
    ) == "five!"
    assert (machine_dir / "agent/sessions/a.jsonl").read_text(encoding="utf-8") == "hi"


def test_dry_run_on_shrunk_file_writes_nothing(
    tmp_path: Path, machine: str, write: Callable[..., None]
) -> None:
    """A dry run reports the update and creates no ``.previous`` directory."""
    session = tmp_path / "sessions/a.jsonl"
    write(session, "long original content")
    machine_dir = tmp_path / "archive" / machine
    ArchiveWriter(machine_dir).copy(session, "agent", Path("sessions/a.jsonl"))

    session.write_text("tiny", encoding="utf-8")
    outcome = ArchiveWriter(machine_dir, dry_run=True).copy(
        session, "agent", Path("sessions/a.jsonl")
    )

    assert outcome == CopyOutcome(copied=True, kept_previous=False)
    assert not (machine_dir / "agent/.previous").exists()
    assert (machine_dir / "agent/sessions/a.jsonl").read_text(
        encoding="utf-8"
    ) == "long original content"


@pytest.mark.parametrize("link_errno", [errno.ENOTSUP, errno.EOPNOTSUPP, errno.EPERM])
def test_rename_fallback_keeps_previous_versions_without_hard_links(
    tmp_path: Path,
    machine: str,
    monkeypatch: pytest.MonkeyPatch,
    write: Callable[..., None],
    list_files: Callable[[Path], set[str]],
    link_errno: int,
) -> None:
    """When hard links are unsupported, previous versions are kept by renaming."""

    def refuse_link(src: Path, dst: Path) -> None:
        raise OSError(link_errno, "hard links unsupported")

    monkeypatch.setattr("os.link", refuse_link)
    session = tmp_path / "sessions/a.jsonl"
    stamp_ns = 1_798_280_100_123_456_789
    write(session, "ten bytes!")
    os.utime(session, ns=(stamp_ns, stamp_ns))
    machine_dir = tmp_path / "archive" / machine
    ArchiveWriter(machine_dir).copy(session, "agent", Path("sessions/a.jsonl"))

    session.write_text("five!", encoding="utf-8")
    os.utime(session, ns=(stamp_ns, stamp_ns))
    assert ArchiveWriter(machine_dir).copy(
        session, "agent", Path("sessions/a.jsonl")
    ) == CopyOutcome(copied=True, kept_previous=True)

    session.write_text("hi", encoding="utf-8")
    os.utime(session, ns=(stamp_ns, stamp_ns))
    assert ArchiveWriter(machine_dir).copy(
        session, "agent", Path("sessions/a.jsonl")
    ) == CopyOutcome(copied=True, kept_previous=True)

    previous_dir = machine_dir / "agent/.previous/sessions"
    assert list_files(previous_dir) == {
        "a.jsonl.20261226T101500.123456789Z",
        "a.jsonl.20261226T101500.123456789Z.1",
    }


@pytest.mark.parametrize("support_hard_links", [True, False])
def test_replace_failure_leaves_original_at_destination(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write: Callable[..., None],
    support_hard_links: bool,
) -> None:
    """If ``os.replace`` fails, the original stays at ``destination``."""
    destination = tmp_path / "archive/sessions/a.jsonl"
    temporary = tmp_path / "archive/.sessiontrove-tmp/tmp"
    previous_dir = tmp_path / "archive/.previous/sessions"
    write(destination, "original content")
    write(temporary, "short")

    if not support_hard_links:

        def refuse_link(src: Path, dst: Path) -> None:
            raise OSError(errno.EOPNOTSUPP, "hard links unsupported")

        monkeypatch.setattr("os.link", refuse_link)

    def fail_replace(src: Path, dst: Path) -> None:
        raise OSError(errno.EIO, "disk write failed")

    monkeypatch.setattr("os.replace", fail_replace)

    with pytest.raises(OSError, match="disk write failed"):
        install_copy(
            temporary,
            destination,
            previous_dir,
            "file",
            lambda directory: directory.mkdir(parents=True, exist_ok=True),
        )

    assert destination.read_text(encoding="utf-8") == "original content"
    if support_hard_links:
        # Kept hard link is never deleted; an extra backup copy is harmless.
        assert len(os.listdir(previous_dir)) == 1
    else:
        assert os.listdir(previous_dir) == []


@pytest.mark.parametrize("support_hard_links", [True, False])
def test_interrupted_after_replace_keeps_preserved_previous_version(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write: Callable[..., None],
    support_hard_links: bool,
) -> None:
    """A signal arriving right after ``os.replace`` never deletes the backup."""
    destination = tmp_path / "archive/sessions/a.jsonl"
    temporary = tmp_path / "archive/.sessiontrove-tmp/tmp"
    previous_dir = tmp_path / "archive/.previous/sessions"
    write(destination, "original content")
    write(temporary, "short")

    if not support_hard_links:

        def refuse_link(src: Path, dst: Path) -> None:
            raise OSError(errno.EOPNOTSUPP, "hard links unsupported")

        monkeypatch.setattr("os.link", refuse_link)

    real_replace = os.replace

    def interrupt_after_replace(src: Path, dst: Path) -> None:
        real_replace(src, dst)
        raise SystemExit(143)

    monkeypatch.setattr("os.replace", interrupt_after_replace)

    with pytest.raises(SystemExit) as exit_info:
        install_copy(
            temporary,
            destination,
            previous_dir,
            "file",
            lambda directory: directory.mkdir(parents=True, exist_ok=True),
        )

    assert exit_info.value.code == 143
    assert destination.read_text(encoding="utf-8") == "short"
    kept = os.listdir(previous_dir)
    assert len(kept) == 1
    assert (previous_dir / kept[0]).read_text(encoding="utf-8") == "original content"


def test_rotated_larger_jsonl_keeps_previous_version(
    tmp_path: Path,
    machine: str,
    write: Callable[..., None],
    list_files: Callable[[Path], set[str]],
) -> None:
    """A larger ``.jsonl`` file that drops earlier lines keeps the archived copy."""
    history = tmp_path / "history.jsonl"
    original = '{"prompt":"first entry"}\n{"prompt":"second entry"}\n'
    write(history, original)
    first_ns = 1_798_280_100_000_000_000
    os.utime(history, ns=(first_ns, first_ns))
    machine_dir = tmp_path / "archive" / machine
    assert ArchiveWriter(machine_dir).copy(
        history, "codex", Path("history.jsonl")
    ) == CopyOutcome(copied=True, kept_previous=False)

    rotated = (
        '{"prompt":"second entry"}\n'
        '{"prompt":"a much longer third entry that grows the file"}\n'
    )
    assert len(rotated) > len(original)
    history.write_text(rotated, encoding="utf-8")
    os.utime(history, ns=(first_ns + 1_000_000_000, first_ns + 1_000_000_000))
    outcome = ArchiveWriter(machine_dir).copy(history, "codex", Path("history.jsonl"))

    assert outcome == CopyOutcome(copied=True, kept_previous=True)
    previous_files = list_files(machine_dir / "codex/.previous")
    assert len(previous_files) == 1
    [previous_rel] = previous_files
    assert (machine_dir / "codex/.previous" / previous_rel).read_text(
        encoding="utf-8"
    ) == original
    assert (machine_dir / "codex/history.jsonl").read_text(encoding="utf-8") == rotated


def test_appended_jsonl_and_rewritten_non_jsonl_do_not_keep_previous(
    tmp_path: Path,
    machine: str,
    write: Callable[..., None],
) -> None:
    """Appending to a ``.jsonl`` file or growing a non-``.jsonl`` file keeps no copy."""
    log = tmp_path / "history.jsonl"
    blob = tmp_path / "thread.json"
    first_ns = 1_798_280_100_000_000_000
    write(log, '{"n":1}\n' * 10_000)
    write(blob, '{"messages":["one"]}')
    os.utime(log, ns=(first_ns, first_ns))
    os.utime(blob, ns=(first_ns, first_ns))
    machine_dir = tmp_path / "archive" / machine
    writer = ArchiveWriter(machine_dir)
    writer.copy(log, "agent", Path("history.jsonl"))
    writer.copy(blob, "agent", Path("thread.json"))

    log.write_text('{"n":1}\n' * 10_000 + '{"n":2}\n', encoding="utf-8")
    blob.write_text('{"messages":["replaced","longer"]}', encoding="utf-8")
    second_ns = first_ns + 1_000_000_000
    os.utime(log, ns=(second_ns, second_ns))
    os.utime(blob, ns=(second_ns, second_ns))

    assert writer.copy(log, "agent", Path("history.jsonl")) == CopyOutcome(
        copied=True, kept_previous=False
    )
    assert writer.copy(blob, "agent", Path("thread.json")) == CopyOutcome(
        copied=True, kept_previous=False
    )
    assert not (machine_dir / "agent/.previous").exists()
