"""Tests for the helpers in :mod:`sessiontrove.harness`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

from sessiontrove.harness import (
    Harness,
    SessionRef,
    Source,
    list_machine_dirs,
    resolve_directory,
)


class ArchiveOnlyHarness(Harness):
    """A harness that implements the archive side only."""

    name = "archive-only"

    def sources(self, home: Path, environ: Mapping[str, str]) -> Sequence[Source]:
        return ()


def test_resolve_directory_reads_the_variable() -> None:
    """A set variable names the directory."""
    environ = {"AGENT_DIR": "/data/agent"}

    assert resolve_directory(environ, "AGENT_DIR", Path("/home/user/.agent")) == Path(
        "/data/agent"
    )


@pytest.mark.parametrize("environ", [{}, {"AGENT_DIR": ""}, {"AGENT_DIR": "  "}])
def test_resolve_directory_falls_back_when_blank(environ: dict[str, str]) -> None:
    """An unset or blank variable gives the default directory."""
    default = Path("/home/user/.agent")

    assert resolve_directory(environ, "AGENT_DIR", default) == default


def test_archive_only_harness_has_no_sessions_to_view(tmp_path: Path) -> None:
    """Without a reader, a harness finds nothing and serves no attachment."""
    harness = ArchiveOnlyHarness()

    assert harness.find(tmp_path) == []
    assert harness.asset(SessionRef(tmp_path / "session.jsonl"), "file.dat") is None
    with pytest.raises(NotImplementedError, match="must implement parse"):
        harness.parse(SessionRef(tmp_path / "session.jsonl"))


def test_list_machine_dirs_starts_with_the_root(tmp_path: Path) -> None:
    """The root comes first without a machine name, then its real directories."""
    (tmp_path / "mac").mkdir()
    (tmp_path / "linux").mkdir()
    (tmp_path / "notes.txt").write_text("not a machine", encoding="utf-8")
    (tmp_path / "link").symlink_to(tmp_path / "mac", target_is_directory=True)

    assert list_machine_dirs(tmp_path) == [
        ("", tmp_path),
        ("linux", tmp_path / "linux"),
        ("mac", tmp_path / "mac"),
    ]


@pytest.mark.parametrize("target", ["/etc/sessions", "../other-harness", "a/../../b"])
def test_source_target_stays_inside_the_harness_directory(target: str) -> None:
    """A target that is absolute or climbs with ``..`` is rejected."""
    with pytest.raises(ValueError, match="target must be a relative path"):
        Source(path=Path("/data"), target=Path(target), patterns=("*",))
