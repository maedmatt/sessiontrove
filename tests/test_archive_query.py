"""Tests for :mod:`sessiontrove.archive_query`."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from sessiontrove.archive_query import (
    ARCHIVE_ENV_VAR,
    UsageError,
    archive_last_updated,
    format_freshness_warning,
    require_archive_dir,
    resolve_archive_path,
    validate_agent_names,
)
from sessiontrove.records import Session


def _session(tmp_path: Path, *, archive_id: str, machine: str = "laptop") -> Session:
    return Session(
        path=tmp_path / archive_id,
        id=archive_id,
        agent="codex",
        machine=machine,
        name=Path(archive_id).stem,
    )


def test_resolve_archive_path_priority(tmp_path: Path) -> None:
    """Explicit path wins over env var, which wins over ``~/.sessiontrove``."""
    explicit = tmp_path / "explicit"
    env_dir = tmp_path / "from-env"
    assert resolve_archive_path(explicit, {ARCHIVE_ENV_VAR: str(env_dir)}) == explicit
    assert resolve_archive_path(None, {ARCHIVE_ENV_VAR: str(env_dir)}) == env_dir
    assert resolve_archive_path(None, {}) == Path("~/.sessiontrove").expanduser()

    for blank in ("", "   "):
        with pytest.raises(UsageError, match="--archive must not be empty"):
            resolve_archive_path(blank, {})
        with pytest.raises(UsageError, match=ARCHIVE_ENV_VAR):
            resolve_archive_path(None, {ARCHIVE_ENV_VAR: blank})


def test_require_archive_dir_names_archive_command_when_missing(tmp_path: Path) -> None:
    """A missing archive raises ValueError; a symlink root resolves to its target."""
    missing = tmp_path / "missing"
    with pytest.raises(ValueError, match="sessiontrove archive"):
        require_archive_dir(missing)

    real_dir = tmp_path / "real-archive"
    real_dir.mkdir()
    link = tmp_path / "link-archive"
    link.symlink_to(real_dir)
    assert require_archive_dir(link) == real_dir.resolve()


def test_validate_agent_names_rejects_unknown_with_available_list() -> None:
    """Unknown ``--agent`` names fail with a UsageError listing known agents."""
    assert validate_agent_names((), ("codex", "pi")) is None
    assert validate_agent_names(("codex",), ("codex", "pi")) == frozenset({"codex"})
    with pytest.raises(ValueError, match="Available agents: codex, pi"):
        validate_agent_names(("unknown",), ("codex", "pi"))


def test_freshness_warning_only_when_archive_older_than_three_weeks(
    tmp_path: Path,
) -> None:
    """Freshness stays quiet between two scheduled backups and warns after that."""
    machine_dir = tmp_path / "laptop"
    machine_dir.mkdir()
    now_s = 1_800_000_000.0
    long_ago = now_s - 22 * 86400
    os.utime(machine_dir, (long_ago, long_ago))
    sessions = [_session(tmp_path, archive_id="laptop/a.jsonl", machine="laptop")]

    assert archive_last_updated(tmp_path, sessions) == pytest.approx(long_ago)
    warning = format_freshness_warning(
        tmp_path, sessions, explicit_archive=None, now_s=now_s
    )
    assert warning is not None
    assert "22 days ago" in warning
    assert "sessiontrove archive" in warning

    recent = now_s - 17 * 86400
    os.utime(machine_dir, (recent, recent))
    assert (
        format_freshness_warning(tmp_path, sessions, explicit_archive=None, now_s=now_s)
        is None
    )
