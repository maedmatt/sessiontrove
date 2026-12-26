"""Tests for the interface in :mod:`sessiontrove.harness`."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest

from sessiontrove.harness import (
    Harness,
    Host,
    Source,
    check_directory_name,
    list_machine_dirs,
    scan_archive,
)
from sessiontrove.records import Session, Transcript


class ArchiveOnlyHarness(Harness):
    """A harness that implements the archive side only."""

    name = "archive-only"

    def sources(self, host: Host) -> Sequence[Source]:
        return ()


def test_resolve_directory_reads_the_variable() -> None:
    """A set variable names the directory."""
    host = Host(home=Path("/home/user"), environ={"AGENT_DIR": "/data/agent"})

    assert host.resolve_directory("AGENT_DIR", host.home / ".agent") == Path(
        "/data/agent"
    )


@pytest.mark.parametrize("environ", [{}, {"AGENT_DIR": ""}, {"AGENT_DIR": "  "}])
def test_resolve_directory_falls_back_when_blank(environ: dict[str, str]) -> None:
    """An unset or blank variable gives the default directory."""
    host = Host(home=Path("/home/user"), environ=environ)

    assert host.resolve_directory("AGENT_DIR", host.home / ".agent") == Path(
        "/home/user/.agent"
    )


def test_resolve_directory_expands_a_tilde_to_the_home_of_the_host() -> None:
    """A leading ``~`` stands for the home of the host, not of the process."""
    host = Host(home=Path("/fake/home"), environ={"AGENT_DIR": "~/.agent-alt"})

    assert host.resolve_directory("AGENT_DIR", Path("/unused")) == Path(
        "/fake/home/.agent-alt"
    )


def test_current_host_uses_the_home_of_the_user() -> None:
    """The current host points at the real home directory."""
    assert Host.current().home == Path.home()


def test_archive_only_harness_has_no_sessions_to_view(tmp_path: Path) -> None:
    """Without a reader, a harness finds nothing and serves no attachment."""
    harness = ArchiveOnlyHarness()

    assert list(harness.find_sessions(tmp_path)) == []
    assert scan_archive(tmp_path, (harness,)) == []
    assert harness.asset(Session(path=tmp_path / "session.jsonl"), "file.dat") is None
    with pytest.raises(NotImplementedError, match="must implement parse"):
        harness.parse(Session(path=tmp_path / "session.jsonl"))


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


@pytest.mark.parametrize("target", ["/etc/sessions", "../other-harness", "a/../../b"])
def test_source_target_stays_inside_the_harness_directory(target: str) -> None:
    """A target that is absolute or climbs with ``..`` is rejected."""
    with pytest.raises(ValueError, match="target must be a relative path"):
        Source(path=Path("/data"), target=Path(target))


@pytest.mark.parametrize("name", ["", ".hidden", "_private", "a/b", "a b"])
def test_check_directory_name_rejects_unsafe_names(name: str) -> None:
    """A name must start with a letter or number and hold no separator."""
    with pytest.raises(ValueError, match="machine must start with a letter or number"):
        check_directory_name("machine", name)
