"""Tests for the helpers in :mod:`sessiontrove.harness`."""

from __future__ import annotations

from pathlib import Path

import pytest

from sessiontrove.harness import Source, resolve_directory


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


@pytest.mark.parametrize("target", ["/etc/sessions", "../other-harness", "a/../../b"])
def test_source_target_stays_inside_the_harness_directory(target: str) -> None:
    """A target that is absolute or climbs with ``..`` is rejected."""
    with pytest.raises(ValueError, match="target must be a relative path"):
        Source(path=Path("/data"), target=Path(target), patterns=("*",))
